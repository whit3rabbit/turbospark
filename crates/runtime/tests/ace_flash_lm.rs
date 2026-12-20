#![cfg(target_os = "macos")]
//! The ACE Music V1 Flash language model against upstream's MLX backend.
//!
//! The tiny checkpoint and its arrays come from
//! `crates/audio/tools/gen_ace_flash_lm_fixtures.py`, which also wrote the
//! bounds into `manifest.json` before this port produced a logit. The loop
//! is what these gates are for: run it once too few, or with two visits'
//! states swapped, and the model still writes fluent music tokens.
//! The `#[ignore]`d gate runs the released weights. Nothing here downloads.

use std::path::{Path, PathBuf};

use audio::music::ace_flash::lm::InitialState;
use foundation::LogitValue;
use model_io::ArchConfig;
use turbospark_runtime::ace_flash_lm::AceFlashLm;
use turbospark_runtime::RealForwardRunner;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ace_flash_lm")
}

/// A little-endian f4, i4 or i8 array and its shape.
fn npy(path: &Path) -> (Vec<f64>, Vec<usize>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let end = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..end]).unwrap();
    assert!(header.contains("'fortran_order': False"), "{header}");
    let shape = header.split_once("'shape': (").unwrap().1;
    let shape = shape.split_once(')').unwrap().0.split(',');
    let shape = shape.filter_map(|n| n.trim().parse().ok()).collect();
    let body = &bytes[end..];
    let word = |c: &[u8]| <[u8; 4]>::try_from(c).unwrap();
    let values = if header.contains("'<f4'") {
        let each = body.chunks_exact(4);
        each.map(|c| f32::from_le_bytes(word(c)) as f64).collect()
    } else if header.contains("'<i4'") {
        let each = body.chunks_exact(4);
        each.map(|c| i32::from_le_bytes(word(c)) as f64).collect()
    } else {
        assert!(header.contains("'<i8'"), "{header}");
        let each = body.chunks_exact(8);
        each.map(|c| i64::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect()
    };
    (values, shape)
}

struct Reference {
    root: PathBuf,
    ids: Vec<i32>,
    scored_from: usize,
    bounds: serde_json::Value,
}

impl Reference {
    fn load(root: PathBuf) -> Self {
        let text = std::fs::read_to_string(root.join("manifest.json")).unwrap();
        let manifest: serde_json::Value = serde_json::from_str(&text).unwrap();
        let ids = npy(&root.join("ids.npy")).0;
        Reference {
            root,
            ids: ids.into_iter().map(|v| v as i32).collect(),
            scored_from: manifest["scored_from"].as_u64().unwrap() as usize,
            bounds: manifest["bounds"].clone(),
        }
    }

    fn bound(&self, name: &str) -> f64 {
        self.bounds[name].as_f64().unwrap()
    }

    /// One row per scored position.
    fn logits(&self, depth: u32) -> Vec<Vec<f64>> {
        let (values, shape) = npy(&self.root.join(format!("logits_d{depth}.npy")));
        assert_eq!(shape.len(), 2);
        assert_eq!(shape[0], self.ids.len() - self.scored_from);
        values.chunks(shape[1]).map(<[f64]>::to_vec).collect()
    }
}

struct Install {
    dir: PathBuf,
    arch: ArchConfig,
}

impl Drop for Install {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn install(source: &Path, name: &str) -> Install {
    let dir = std::env::temp_dir().join(format!("ace-flash-lm-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let (arch, _) =
        turbospark_repack::write_ace_flash_lm_install(source, &dir, "ace-flash-lm-test", |_| {})
            .unwrap();
    Install { dir, arch }
}

fn tiny(name: &str) -> (Install, Reference) {
    let install = install(&fixtures().join("lm-mlx-4bit"), name);
    (install, Reference::load(fixtures()))
}

fn open(install: &Install, depth: u32, context: usize) -> AceFlashLm {
    AceFlashLm::open(&install.dir, install.arch.clone(), Some(depth), context).unwrap()
}

fn widen(row: &[LogitValue]) -> Vec<f64> {
    row.iter().map(|v| v.to_f64()).collect()
}

/// Logits of `ids[scored_from..]`, the first rows through `prefill` and the
/// rest through `step`.
fn run(lm: &mut AceFlashLm, ids: &[i32], scored_from: usize) -> Vec<Vec<f64>> {
    let mut logits = vec![LogitValue::ZERO; lm.vocab_size()];
    lm.reset();
    let mut rows = Vec::new();
    if scored_from > 0 {
        lm.prefill(&ids[..scored_from], &mut logits).unwrap();
    }
    for &id in &ids[scored_from..] {
        lm.step(id, &mut logits).unwrap();
        rows.push(widen(&logits));
    }
    rows
}

fn worst(got: &[Vec<f64>], want: &[Vec<f64>]) -> f64 {
    assert_eq!(got.len(), want.len());
    let pairs = got.iter().zip(want);
    pairs
        .flat_map(|(g, w)| {
            assert_eq!(g.len(), w.len());
            g.iter().zip(w).map(|(a, b)| (a - b).abs())
        })
        .fold(0.0, |m, d| {
            if d.is_finite() {
                f64::max(m, d)
            } else {
                f64::INFINITY
            }
        })
}

#[test]
fn tiny_logits_match_mlx_at_every_depth() {
    let (install, reference) = tiny("logits");
    let bound = reference.bound("tiny_max_abs_logit");
    for depth in 1..=3 {
        let mut lm = open(&install, depth, 64);
        let want = reference.logits(depth);
        let err = worst(&run(&mut lm, &reference.ids, 0), &want);
        println!("tiny depth {depth}: worst logit difference {err:e}");
        assert!(err < bound, "depth {depth}: {err:e}");
        // The bound has to tell the depths apart, or it gates nothing here.
        let other = reference.logits(if depth == 1 { 2 } else { depth - 1 });
        assert!(worst(&want, &other) > 10.0 * bound);
    }
}

#[test]
fn a_prompt_gives_the_logits_of_its_tokens() {
    let (install, reference) = tiny("prompt");
    let bound = reference.bound("tiny_max_abs_logit");
    // Longer than one micro-batch of either arm's 16 rows.
    let cut = 37;
    let ids = &reference.ids;
    for depth in 1..=3 {
        let mut lm = open(&install, depth, 64);
        let stepped = run(&mut lm, ids, 0);
        assert_eq!(run(&mut lm, ids, cut), stepped[cut..], "depth {depth}");
        for steel in [false, true] {
            let mut lm = open(&install, depth, 64);
            lm.set_batched_prefill(steel);
            let err = worst(&run(&mut lm, ids, cut), &stepped[cut..]);
            println!("tiny depth {depth} steel {steel}: {err:e} from stepping");
            assert!(err < bound, "depth {depth}, steel {steel}: {err:e}");
        }
    }
}

#[test]
fn a_reset_forgets_every_visit() {
    let (install, reference) = tiny("reset");
    let mut lm = open(&install, 3, 64);
    let first = run(&mut lm, &reference.ids, 0);
    assert_eq!(run(&mut lm, &reference.ids, 0), first);
}

#[test]
fn the_install_records_the_default_depth() {
    let (install, _) = tiny("depth");
    let lm = AceFlashLm::open(&install.dir, install.arch.clone(), None, 64).unwrap();
    assert_eq!(lm.depth(), 2);
}

#[test]
fn only_the_music_entry_point_opens_it() {
    let (install, _) = tiny("refuse");
    let chat = RealForwardRunner::open(&install.dir, install.arch.clone());
    let why = chat.err().expect("a chat open must refuse").to_string();
    assert!(why.contains("ace_flash_loop"), "{why}");

    // The family is the caller's claim, checked against the manifest.
    let mut plain = install.arch.clone();
    plain.family = model_io::ModelFamily::QwenGdnDense;
    assert!(RealForwardRunner::open(&install.dir, plain.clone()).is_err());
    assert!(AceFlashLm::open(&install.dir, plain, Some(2), 64).is_err());

    let at = |depth, context| {
        AceFlashLm::open(&install.dir, install.arch.clone(), Some(depth), context).is_err()
    };
    assert!(at(0, 64) && at(4, 64), "a depth it was not trained for");
    assert!(at(2, 24_577), "more positions than starting states");
    std::fs::remove_file(install.dir.join("ace_flash_loop.json")).unwrap();
    assert!(at(2, 64), "no loop settings");
}

#[test]
fn the_context_is_a_limit() {
    let (install, reference) = tiny("limit");
    let mut lm = open(&install, 2, 8);
    let mut logits = vec![LogitValue::ZERO; lm.vocab_size()];
    assert!(lm.prefill(&reference.ids[..9], &mut logits).is_err());
    lm.prefill(&reference.ids[..8], &mut logits).unwrap();
    assert!(lm.step(reference.ids[8], &mut logits).is_err());
}

#[test]
fn starting_states_match_mlx() {
    let width = 64;
    let state = InitialState::new(42, 24_576, width);
    for (name, from) in [("head", 0), ("tail", 24_574)] {
        let (want, shape) = npy(&fixtures().join(format!("initial_state_{name}.npy")));
        assert_eq!(shape[1], width);
        for (i, want) in want.chunks(width).enumerate() {
            let got: Vec<f64> = state.row(from + i).iter().map(|&v| v as f64).collect();
            assert_eq!(got, want, "{name} row {i}");
        }
    }
}

/// KL(want || got) in nats, and whether both name the same best token.
fn compare(got: &[f64], want: &[f64]) -> (f64, bool) {
    let logp = |row: &[f64]| {
        let max = row.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v));
        let sum: f64 = row.iter().map(|v| (v - max).exp()).sum();
        row.iter().map(|v| v - max - sum.ln()).collect::<Vec<_>>()
    };
    let best = |row: &[f64]| (0..row.len()).max_by(|&a, &b| row[a].total_cmp(&row[b]));
    assert!(got.iter().all(|v| v.is_finite()) && got.len() == want.len());
    let (p, q) = (logp(want), logp(got));
    let kl = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
    (kl, best(got) == best(want))
}

/// `(mean KL, max KL, top-1 agreement)` over the scored positions.
fn score(got: &[Vec<f64>], want: &[Vec<f64>]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len());
    let rows: Vec<_> = got.iter().zip(want).map(|(g, w)| compare(g, w)).collect();
    let n = rows.len() as f64;
    (
        rows.iter().map(|r| r.0).sum::<f64>() / n,
        rows.iter().map(|r| r.0).fold(0.0, f64::max),
        rows.iter().filter(|r| r.1).count() as f64 / n,
    )
}

/// `TURBOSPARK_ACE_FLASH`: the weights root holding `lm-mlx-4bit/`.
/// `TURBOSPARK_ACE_FLASH_REF`: the folder whose `lm/` the generator's
/// `--real` mode wrote.
#[test]
#[ignore = "needs the released weights and their reference arrays"]
fn released_weights_match_mlx_at_every_depth() {
    let env = |name: &str| PathBuf::from(std::env::var_os(name).expect(name));
    let source = env("TURBOSPARK_ACE_FLASH").join("lm-mlx-4bit");
    let reference = Reference::load(env("TURBOSPARK_ACE_FLASH_REF").join("lm"));

    let state = InitialState::new(42, 24_576, 2048);
    let (table, _) = npy(&reference.root.join("initial_state.npy"));
    let rows = table.chunks(2048).enumerate();
    // MLX drew the reference on the GPU, whose `ln` rounds differently from
    // the host's now and then, which can tip a bf16 halfway case. 40 of
    // 50,331,648 values differed when this was measured. One bf16 step in every row moves the
    // depth-2 logits by a mean KL of 1e-12, so this is not worth a table.
    let mut differing = Vec::new();
    for (position, want) in rows {
        for (got, &want) in state.row(position).iter().zip(want) {
            let want = want as f32;
            if *got != want {
                differing.push(position);
                let step = (got.to_bits() >> 16).abs_diff(want.to_bits() >> 16);
                assert!(step <= 2, "position {position}: {got} against {want}");
            }
        }
    }
    println!(
        "starting states: {} values differ, at positions {differing:?}",
        differing.len()
    );
    assert!(differing.len() <= 40);

    let install = install(&source, "real");
    let ids = &reference.ids;
    let mut failures = Vec::new();
    for depth in 1..=3 {
        let want = reference.logits(depth);
        let mut lm = open(&install, depth, ids.len());
        let got = run(&mut lm, ids, reference.scored_from);
        let (mean, max, top1) = score(&got, &want);
        println!("depth {depth}: mean KL {mean:e}, max {max:e}, top-1 {top1}");
        let shipped = reference.root.join(format!("logits_d{depth}_shipped.npy"));
        let (values, shape) = npy(&shipped);
        let shipped: Vec<_> = values.chunks(shape[1]).map(<[f64]>::to_vec).collect();
        let (a, b, c) = score(&shipped, &want);
        println!("  upstream as shipped: mean KL {a:e}, max {b:e}, top-1 {c}");
        for steel in [false, true] {
            let mut lm = open(&install, depth, ids.len());
            lm.set_batched_prefill(steel);
            let batched = run(&mut lm, ids, reference.scored_from);
            let (a, b, c) = score(&batched, &want);
            println!("  batched prefill, steel {steel}: mean KL {a:e}, max {b:e}, top-1 {c}");
        }
        for (what, value, limit, above) in [
            ("mean KL", mean, reference.bound("real_mean_kl"), false),
            ("max KL", max, reference.bound("real_max_kl"), false),
            ("top-1", top1, reference.bound("real_top1"), true),
        ] {
            if (above && value < limit) || (!above && value > limit) {
                failures.push(format!("depth {depth} {what} {value:e}, bound {limit:e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
