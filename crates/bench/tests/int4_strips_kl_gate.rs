//! KL gate for `TURBOSPARK_INT4_STRIPS=1` on a real dense Qwen install with a
//! DFlash2 drafter. On the largest matrices the strip kernels split K another
//! way (`docs/designs/int4-strips.md`), so they are held to a bound, not to
//! bits. Bounds as in `qwen36_resident_kl_gate.rs`, never widened.
//!
//!   TURBOSPARK_DFLASH_INSTALL_DIR=~/models/qwen38-27b-dflash2.gturbo \
//!     cargo test --release -p turbospark-bench --test int4_strips_kl_gate \
//!     -- --ignored --nocapture --test-threads=1
//!
//! - Reference: weights as stored, plain decode (the one-row GEMV), the
//!   prompt a token at a time, then its own greedy tokens.
//! - Floor: the same tokens on the 8-row tile, which DFlash2 runs already take.
//! - Candidates, on strips: the tile, and the GEMV plain runs take.
//! - Per candidate, over every decoded row: median and p90 KL at most
//!   `QUANTILE_HEADROOM` times the floor's, top-1 at most `TOP1_SLACK` rows
//!   below it.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use foundation::LogitValue;
use runtime::{
    DflashDraftPolicy, DraftPolicies, LogitProducer, MtpDraftPolicy, RealForwardRunner,
    SpeculativeProducer,
};
use turbospark_bench::real_model::open_model_runner_speculative;

const QUANTILE_HEADROOM: f64 = 2.0;
const TOP1_SLACK: usize = 1;
const PROMPTS: &[&str] = &[
    "prose_inkling2_notes.txt",
    "prose_lamq.txt",
    "code_inkling2_reference.rs.txt",
    "code_moe_shader.metal.txt",
];
const PROMPT_LEN: usize = 128;
const DECODE: usize = 48;
const SLOTS: usize = 16;

type Row = Vec<LogitValue>;

fn argmax(row: &[LogitValue]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
        .unwrap()
        .0
}

fn kl(p: &[LogitValue], q: &[LogitValue]) -> f64 {
    let wide = |row: &[LogitValue]| row.iter().map(|v| v.to_f64()).collect::<Vec<_>>();
    turbospark_bench::logit_compare::compare(&wide(p), &wide(q)).kl
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

/// `ids` a token at a time, then `forced`, or `DECODE` greedy tokens when
/// there are none. One row per position from the last prompt token.
fn walk(runner: &mut RealForwardRunner, ids: &[i32], forced: Option<&[i32]>) -> Vec<Row> {
    runner.reset();
    let mut row = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    for (pos, &id) in ids.iter().enumerate() {
        runner.produce(id, pos, &mut row).expect("produce");
    }
    let mut rows = vec![row.clone()];
    for i in 0..DECODE {
        let next = forced.map_or_else(|| argmax(&row) as i32, |f| f[i]);
        runner
            .produce(next, ids.len() + i, &mut row)
            .expect("decode");
        rows.push(row.clone());
    }
    rows
}

#[test]
#[ignore = "needs a real DFlash2 install via TURBOSPARK_DFLASH_INSTALL_DIR"]
fn strips_stay_within_the_shipped_tiles_kl_bound() {
    let dir = PathBuf::from(
        std::env::var_os("TURBOSPARK_DFLASH_INSTALL_DIR").expect("TURBOSPARK_DFLASH_INSTALL_DIR"),
    );
    let open = |strips: bool| {
        if strips {
            std::env::set_var("TURBOSPARK_INT4_STRIPS", "1");
        } else {
            std::env::remove_var("TURBOSPARK_INT4_STRIPS");
        }
        let policies = DraftPolicies {
            mtp: MtpDraftPolicy::Off,
            dflash: DflashDraftPolicy::Auto,
        };
        let (runner, tok) = open_model_runner_speculative(&dir, SLOTS, policies).expect("open");
        assert_eq!(
            runner.int4_strips().active,
            strips,
            "the switch did not take"
        );
        (runner, tok)
    };

    let (mut runner, tok) = open(false);
    let fixtures =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../runtime/tests/fixtures/inkling2_kl");
    let prompts: Vec<Vec<i32>> = PROMPTS
        .iter()
        .map(|name| {
            let text = std::fs::read_to_string(fixtures.join(name)).expect("fixture");
            let mut ids = tok.encode(&text, false);
            assert!(ids.len() >= PROMPT_LEN, "{name}: {} tokens", ids.len());
            ids.truncate(PROMPT_LEN);
            ids
        })
        .collect();
    let want: Vec<Vec<Row>> = prompts.iter().map(|p| walk(&mut runner, p, None)).collect();
    let streams: Vec<Vec<i32>> = want
        .iter()
        .map(|rows| rows[..DECODE].iter().map(|r| argmax(r) as i32).collect())
        .collect();
    let forced = |runner: &mut RealForwardRunner, tile: bool| -> Vec<Vec<Row>> {
        runner.set_speculating(tile);
        let rows = prompts
            .iter()
            .zip(&streams)
            .map(|(p, s)| walk(runner, p, Some(s)))
            .collect();
        runner.set_speculating(false);
        rows
    };
    let floor = forced(&mut runner, true);
    drop(runner);
    let (mut runner, _) = open(true);
    let tile = forced(&mut runner, true);
    let gemv = forced(&mut runner, false);
    drop(runner);

    let score = |name: &str, got: &[Vec<Row>]| {
        let mut kls = Vec::new();
        let mut top1 = 0;
        for (w, g) in want.iter().flatten().zip(got.iter().flatten()) {
            kls.push(kl(w, g));
            top1 += usize::from(argmax(w) == argmax(g));
        }
        let (median, p90) = (quantile(&kls, 0.5), quantile(&kls, 0.9));
        eprintln!(
            "{name}: median {median:.3e} p90 {p90:.3e} max {:.3e} top-1 {top1}/{}",
            quantile(&kls, 1.0),
            kls.len()
        );
        (median, p90, top1)
    };
    let (fm, f9, ft) = score("shipped tile (floor)", &floor);
    assert!(
        fm > 0.0,
        "the floor gave the reference's bits: is it engaged?"
    );
    for (name, got) in [("tile on strips", &tile), ("GEMV on strips", &gemv)] {
        let (m, p9, t) = score(name, got);
        assert!(m > 0.0, "{name} gave the reference's bits: is it engaged?");
        assert!(m <= fm * QUANTILE_HEADROOM, "{name}: median {m:.3e}");
        assert!(p9 <= f9 * QUANTILE_HEADROOM, "{name}: p90 {p9:.3e}");
        assert!(t + TOP1_SLACK >= ft, "{name}: top-1 {t} against {ft}");
    }
}
