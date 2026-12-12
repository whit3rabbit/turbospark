//! KL gate for Qwen 3.6 resident experts (`--expert-residency resident`):
//! decode routing on the GPU, whose routing weights differ from the host's by
//! one f16 ulp on about 1 in 8,000 weights (`docs/EXPERT_RESIDENCY.md`), so
//! the greedy stream is not bit-identical to streamed and a KL bound is the
//! gate. After `qwen4exp_prefill_mma_kl_gate.rs`, same bounds.
//!
//!   TURBOSPARK_QWEN36_INSTALL_DIR=~/models/qwen36-35b-a3b-dflash2.gturbo \
//!     cargo test --release -p turbospark-bench --test qwen36_resident_kl_gate \
//!     -- --ignored --nocapture --test-threads=1
//!
//! The resident open needs the install to pass the residency fit guard
//! (`model_io::mapped_residency_fits`); it is refused, by name, where it
//! does not.
//!
//! Design:
//! - Four frozen prompts (the Inkling 2 gate's fixtures, two prose, two
//!   code), truncated to 1,100 tokens of this tokenizer.
//! - Reference: streamed residency, the prompt through `produce` one token
//!   at a time (bit-exact), then 64 greedy tokens.
//! - Candidate: resident residency, the same prompt walk and the
//!   reference's tokens teacher-forced, so every row's whole history was
//!   routed on the GPU. It must have engaged (`qwen_gpu_routed_layers`).
//! - Floor: this family's own shipped KL-bounded deviation, the default
//!   chunked prefill (128-token chunks, Steel and the MoE chunked driver;
//!   not bit-equal to a walk, root `AGENTS.md`), then the same tokens. The
//!   barrier attention floor of the qwen4 gate does not apply: barrier is
//!   already this family's decode kernel, so it would equal the reference.
//! - Pooled median and p90 KL over all rows (4 x 65), each at most
//!   QUANTILE_HEADROOM x the floor's; pooled top-1 at most TOP1_SLACK rows
//!   below the floor's. Never widened to make a run pass.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use foundation::LogitValue;
use runtime::{
    ChunkedPrefillRunner, DraftPolicies, ExpertCacheSlots, ExpertResidency, KvQuant, LogitProducer,
    RealForwardRunner, SteeringPolicy,
};
use turbospark_bench::real_model::open_model_runner_with_context;

const QUANTILE_HEADROOM: f64 = 2.0;
const TOP1_SLACK: usize = 1;
const PROMPTS: &[&str] = &[
    "prose_inkling2_notes.txt",
    "prose_lamq.txt",
    "code_inkling2_reference.rs.txt",
    "code_moe_shader.metal.txt",
];
const PROMPT_LEN: usize = 1100;
const DECODE: usize = 64;
const SLOTS: usize = 64;
const MAX_CONTEXT: u32 = 2048;
const FLOOR_CHUNK: usize = 128;

fn install_dir() -> Option<PathBuf> {
    std::env::var_os("TURBOSPARK_QWEN36_INSTALL_DIR").map(PathBuf::from)
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../runtime/tests/fixtures/inkling2_kl")
}

fn argmax(row: &[LogitValue]) -> usize {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
        .unwrap()
        .0
}

fn log_softmax(row: &[LogitValue]) -> Vec<f64> {
    let m = row
        .iter()
        .map(|v| v.to_f64())
        .fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = row.iter().map(|v| (v.to_f64() - m).exp()).sum();
    let lz = z.ln() + m;
    row.iter().map(|v| v.to_f64() - lz).collect()
}

fn kl(p_row: &[LogitValue], q_row: &[LogitValue]) -> f64 {
    let (lp, lq) = (log_softmax(p_row), log_softmax(q_row));
    lp.iter()
        .zip(&lq)
        .map(|(a, b)| {
            if a.is_finite() {
                a.exp() * (a - b)
            } else {
                0.0
            }
        })
        .sum::<f64>()
        .max(0.0)
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

/// `ids` one token at a time, then `forced` teacher-forced: the last prompt
/// row and every decode row.
fn walk(runner: &mut RealForwardRunner, ids: &[i32], forced: &[i32]) -> Vec<Vec<LogitValue>> {
    runner.reset();
    let mut row = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    for (pos, &id) in ids.iter().enumerate() {
        runner.produce(id, pos, &mut row).expect("produce");
    }
    let mut rows = vec![row.clone()];
    for (i, &t) in forced.iter().enumerate() {
        runner.produce(t, ids.len() + i, &mut row).expect("decode");
        rows.push(row.clone());
    }
    rows
}

/// The shipped prefill: `ids` in `FLOOR_CHUNK` chunks, then `forced`.
fn chunked(runner: &mut RealForwardRunner, ids: &[i32], forced: &[i32]) -> Vec<Vec<LogitValue>> {
    runner.reset();
    let mut row = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    for (n, chunk) in ids.chunks(FLOOR_CHUNK).enumerate() {
        runner
            .prefill_chunk(chunk, n * FLOOR_CHUNK, &mut row)
            .expect("prefill_chunk");
    }
    let mut rows = vec![row.clone()];
    for (i, &t) in forced.iter().enumerate() {
        runner.produce(t, ids.len() + i, &mut row).expect("decode");
        rows.push(row.clone());
    }
    rows
}

#[test]
#[ignore = "needs a real Qwen 3.6 MoE install (TURBOSPARK_QWEN36_INSTALL_DIR) that fits resident"]
fn resident_gpu_routing_stays_within_the_pooled_kl_bound() {
    let Some(install) = install_dir() else {
        eprintln!("qwen36_resident_kl_gate: no install; skipping");
        return;
    };
    assert!(
        std::env::var_os("TURBOSPARK_EXPERT_RESIDENCY").is_none(),
        "the arms set their residency explicitly"
    );

    // Reference and floor on streamed residency.
    let (mut streamed, tok) =
        open_model_runner_with_context(&install, SLOTS, MAX_CONTEXT).expect("open streamed");
    assert_eq!(
        streamed.resolved_expert_residency(),
        model_io::ResolvedExpertResidency::Streamed
    );
    let vocab = streamed.vocab_size();
    let mut runs = Vec::new();
    for &name in PROMPTS {
        let text = std::fs::read_to_string(fixtures().join(name)).expect("fixture");
        let mut ids = tok.encode(&text, false);
        assert!(ids.len() >= PROMPT_LEN, "{name}: {} tokens", ids.len());
        ids.truncate(PROMPT_LEN);
        streamed.reset();
        let mut row = vec![LogitValue::from_f32(0.0); vocab];
        for (pos, &id) in ids.iter().enumerate() {
            streamed.produce(id, pos, &mut row).expect("produce");
        }
        let mut want = vec![row.clone()];
        let mut stream = Vec::with_capacity(DECODE);
        for i in 0..DECODE {
            let next = argmax(&row) as i32;
            stream.push(next);
            streamed
                .produce(next, PROMPT_LEN + i, &mut row)
                .expect("decode");
            want.push(row.clone());
        }
        let floor = chunked(&mut streamed, &ids, &stream);
        runs.push((name, ids, stream, want, floor));
    }
    drop(streamed);

    // Candidate: resident experts, GPU routing.
    let arch = repack::peek_manifest_arch(&install).expect("manifest");
    let mut resident = RealForwardRunner::open_with_residency(
        &install,
        arch,
        MAX_CONTEXT as usize,
        ExpertCacheSlots::Fixed(SLOTS),
        DraftPolicies::off(),
        SteeringPolicy::off(),
        1,
        KvQuant::Off,
        ExpertResidency::Resident,
    )
    .expect("resident opens (the install must fit the residency guard)");
    assert_eq!(
        resident.resolved_expert_residency(),
        model_io::ResolvedExpertResidency::Resident
    );

    let (mut cand, mut floor) = (Vec::new(), Vec::new());
    let (mut top1_c, mut top1_f, mut rows) = (0usize, 0usize, 0usize);
    let kls = |a: &[Vec<LogitValue>], b: &[Vec<LogitValue>]| -> Vec<f64> {
        a.iter().zip(b).map(|(w, g)| kl(w, g)).collect()
    };
    let top1 = |a: &[Vec<LogitValue>], b: &[Vec<LogitValue>]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(w, g)| argmax(w) == argmax(g))
            .count()
    };
    for (name, ids, stream, want, fl) in &runs {
        let before = resident
            .qwen_gpu_routed_layers()
            .expect("GPU routing state");
        let got = walk(&mut resident, ids, stream);
        let routed = resident.qwen_gpu_routed_layers().unwrap() - before;
        assert!(
            routed >= (ids.len() + stream.len()) as u64,
            "{name}: only {routed} GPU-routed layers; is resident engaged?"
        );
        let bit_equal = got
            .iter()
            .zip(want.iter())
            .filter(|(g, w)| {
                g.iter()
                    .zip(w.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            })
            .count();
        let (kc, kf) = (kls(want, &got), kls(want, fl));
        let (tc, tf) = (top1(want, &got), top1(want, fl));
        eprintln!(
            "{name}: candidate median {:.3e} p90 {:.3e} max {:.3e} top-1 {tc}/{} \
             (bit-equal rows {bit_equal}); floor median {:.3e} p90 {:.3e} max {:.3e} \
             top-1 {tf}/{}",
            quantile(&kc, 0.5),
            quantile(&kc, 0.9),
            quantile(&kc, 1.0),
            kc.len(),
            quantile(&kf, 0.5),
            quantile(&kf, 0.9),
            quantile(&kf, 1.0),
            kf.len()
        );
        top1_c += tc;
        top1_f += tf;
        rows += kc.len();
        cand.extend(kc);
        floor.extend(kf);
    }
    let (cm, c9, cx) = (
        quantile(&cand, 0.5),
        quantile(&cand, 0.9),
        quantile(&cand, 1.0),
    );
    let (fm, f9, fx) = (
        quantile(&floor, 0.5),
        quantile(&floor, 0.9),
        quantile(&floor, 1.0),
    );
    eprintln!(
        "pooled over {rows} rows: candidate median {cm:.3e} p90 {c9:.3e} max {cx:.3e} top-1 \
         {top1_c}; floor median {fm:.3e} p90 {f9:.3e} max {fx:.3e} top-1 {top1_f}"
    );
    assert!(
        cm <= fm * QUANTILE_HEADROOM,
        "pooled median KL {cm:.3e} over {QUANTILE_HEADROOM}x the floor's {fm:.3e}"
    );
    assert!(
        c9 <= f9 * QUANTILE_HEADROOM,
        "pooled p90 KL {c9:.3e} over {QUANTILE_HEADROOM}x the floor's {f9:.3e}"
    );
    assert!(
        top1_c + TOP1_SLACK >= top1_f,
        "pooled top-1 {top1_c} more than {TOP1_SLACK} rows below the floor's {top1_f}"
    );
}
