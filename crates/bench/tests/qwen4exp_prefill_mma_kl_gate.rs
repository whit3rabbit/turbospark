//! KL gate for the qwen4_exp matrix-unit prefill arms (opt-in) on a real
//! K-quant install: the grouped routed pair (`TURBOSPARK_QWEN4_PREFILL_MMA`),
//! the Q8_0 trunk GEMMs (`TURBOSPARK_QWEN4_PREFILL_Q8_MMA`), and both. After `crates/runtime/tests/real_forward_inkling2_prefill_mma.rs`.
//!
//!   TURBOSPARK_QWEN4EXP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
//!     cargo test --release -p turbospark-bench --test qwen4exp_prefill_mma_kl_gate \
//!     -- --ignored --nocapture --test-threads=1
//!
//! Design:
//! - Four frozen prompts (the Inkling 2 gate's fixtures, two prose, two
//!   code), truncated to 1,100 tokens of this tokenizer.
//! - Reference: the prompt through `produce` one token at a time (the
//!   bit-exact path), then 64 greedy decode tokens. Candidate: the prompt
//!   through `prefill_chunk` with the arm's exact base (routed batch and
//!   grouped pair, plus the batched cb1 for the Q8_0 arms) and its matrix
//!   units, then the reference's tokens teacher-forced.
//! - Floor: the same tokens sequentially with
//!   `TURBOSPARK_ATTN_DECODE_KERNEL=barrier`, i.e. without the GQA-shared
//!   decode attention, a KL-bounded deviation this family already ships by
//!   default (docs/QWEN4_EXP.md). The switch is read once per process, so the
//!   floor runs in a child process (this binary's `floor_rows` helper).
//! - Pooled median and p90 KL over all prompts' rows (4 x 65), each at most
//!   QUANTILE_HEADROOM x the floor's; pooled top-1 at most TOP1_SLACK rows
//!   below the floor's; each prompt's last prompt row (the prefill's own
//!   output) at most QUANTILE_HEADROOM x the floor's pooled p90.
//! - Chunking independence, bit for bit, on the first prompt.
//!
//! The bounds are tighter than Inkling 2's (3x, 2 rows) on purpose: this is
//! the plan's bar. Never widened to make a run pass.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use foundation::LogitValue;
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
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

fn install_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("TURBOSPARK_QWEN4EXP_INSTALL_DIR") {
        return Some(dir.into());
    }
    let default = PathBuf::from(std::env::var_os("HOME")?)
        .join(".turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo");
    default.exists().then_some(default)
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
fn sequential(runner: &mut RealForwardRunner, ids: &[i32], forced: &[i32]) -> Vec<Vec<LogitValue>> {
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

fn chunked(runner: &mut RealForwardRunner, ids: &[i32], chunks: &[usize]) -> Vec<LogitValue> {
    runner.reset();
    let mut row = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let mut at = 0usize;
    for &n in chunks {
        runner
            .prefill_chunk(&ids[at..at + n], at, &mut row)
            .expect("prefill_chunk");
        at += n;
    }
    assert_eq!(at, ids.len());
    row
}

fn write_ids(path: &Path, prompts: &[(Vec<i32>, Vec<i32>)]) {
    let mut out = String::new();
    for (ids, stream) in prompts {
        let line = |v: &[i32]| v.iter().map(i32::to_string).collect::<Vec<_>>().join(",");
        out.push_str(&format!("{}\n{}\n", line(ids), line(stream)));
    }
    std::fs::write(path, out).expect("write ids");
}

fn read_ids(path: &Path) -> Vec<(Vec<i32>, Vec<i32>)> {
    let text = std::fs::read_to_string(path).expect("read ids");
    let parse = |l: &str| -> Vec<i32> { l.split(',').map(|s| s.parse().unwrap()).collect() };
    let lines: Vec<&str> = text.lines().collect();
    lines
        .chunks(2)
        .map(|p| (parse(p[0]), parse(p[1])))
        .collect()
}

fn write_rows(path: &Path, rows: &[Vec<LogitValue>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    std::fs::write(path, bytes).expect("write rows");
}

fn read_rows(path: &Path, vocab: usize) -> Vec<Vec<LogitValue>> {
    let bytes = std::fs::read(path).expect("read rows");
    bytes
        .chunks(2 * vocab)
        .map(|r| {
            r.chunks(2)
                .map(|b| LogitValue::from_bits(u16::from_le_bytes([b[0], b[1]])))
                .collect()
        })
        .collect()
}

/// Child-process helper: the floor rows with the barrier attention kernel.
/// Runs only when the gate spawns it (`QWEN4_KL_FLOOR_DIR` set).
#[test]
#[ignore = "spawned by the KL gate"]
fn floor_rows() {
    let Some(dir) = std::env::var_os("QWEN4_KL_FLOOR_DIR").map(PathBuf::from) else {
        return;
    };
    assert_eq!(
        std::env::var("TURBOSPARK_ATTN_DECODE_KERNEL").as_deref(),
        Ok("barrier"),
        "the floor needs the barrier attention kernel"
    );
    let install = install_dir().expect("install");
    let (mut runner, _) =
        open_model_runner_with_context(&install, SLOTS, MAX_CONTEXT).expect("open");
    assert_eq!(
        runner.decode_attention_kernel(),
        gpu::DecodeAttentionKernel::Barrier,
        "the floor runner did not take the barrier kernel"
    );
    for (i, (ids, stream)) in read_ids(&dir.join("ids.txt")).iter().enumerate() {
        let rows = sequential(&mut runner, ids, stream);
        write_rows(&dir.join(format!("floor_{i}.bin")), &rows);
    }
}

/// The exact routed half every arm builds on: the routed batch and the
/// grouped pair, bit-identical to the reference. The matrix-unit pair is
/// pinned off because it is the default (2026-12-06), and the batched cb1
/// because it is too.
fn exact_routed(runner: &mut RealForwardRunner) {
    runner.set_routed_batch_prefill(true);
    runner.set_qwen4_grouped_moe(true);
    runner.set_qwen4_prefill_mma(false);
    runner.set_batched_gemv_prefill(false);
}

/// The same plus the batched cb1 (`TURBOSPARK_BATCHED_GEMV`), also exact.
fn exact_batched(runner: &mut RealForwardRunner) {
    exact_routed(runner);
    runner.set_batched_gemv_prefill(true);
}

#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn mma_prefill_stays_within_the_pooled_kl_bound_and_is_chunking_independent() {
    kl_gate("routed MMA", exact_routed, |runner, on| {
        runner.set_qwen4_prefill_mma(on)
    });
}

/// The shipped default (2026-12-06): the matrix-unit grouped pair over the
/// exact batched cb1. The only KL-bounded part is the routed pair.
#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn the_default_mma_prefill_stays_within_the_pooled_kl_bound_and_is_chunking_independent() {
    kl_gate(
        "default: routed MMA + batched cb1",
        exact_batched,
        |runner, on| runner.set_qwen4_prefill_mma(on),
    );
}

/// `TURBOSPARK_QWEN4_PREFILL_Q8_MMA`: the batched cb1's and shared expert's
/// Q8_0 GEMMs on matrix units, routed half exact.
///
/// FAILS as of 2026-12-06: pooled top-1 250 against the floor's 254 (slack
/// 1), median 1.12x and p90 1.58x within bounds. The arm is experimental and
/// slower (`docs/QWEN4_EXP.md`); this test records the bar it has to clear,
/// and the bound is not to be widened to pass it.
#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn q8_mma_prefill_stays_within_the_pooled_kl_bound_and_is_chunking_independent() {
    kl_gate("Q8_0 MMA", exact_batched, |runner, on| {
        runner.set_qwen4_prefill_q8_mma(on)
    });
}

/// Both matrix-unit arms at once, the fastest configuration, held to the
/// same bounds as each alone.
#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn both_mma_arms_stay_within_the_pooled_kl_bound_and_are_chunking_independent() {
    kl_gate("routed + Q8_0 MMA", exact_batched, |runner, on| {
        runner.set_qwen4_prefill_mma(on);
        runner.set_qwen4_prefill_q8_mma(on);
    });
}

/// The gate for one candidate: `exact` sets the bit-exact base, `candidate`
/// turns the KL-bounded part on or off.
fn kl_gate(
    label: &str,
    exact: fn(&mut RealForwardRunner),
    candidate: fn(&mut RealForwardRunner, bool),
) {
    eprintln!("qwen4exp_prefill_mma_kl_gate: {label}");
    let Some(install) = install_dir() else {
        eprintln!("qwen4exp_prefill_mma_kl_gate: no install; skipping");
        return;
    };
    assert!(
        std::env::var_os("TURBOSPARK_ATTN_DECODE_KERNEL").is_none(),
        "the reference must run the shipped default attention kernel"
    );
    let (mut runner, tok) =
        open_model_runner_with_context(&install, SLOTS, MAX_CONTEXT).expect("open");
    let vocab = runner.vocab_size();
    exact(&mut runner);
    candidate(&mut runner, true);

    struct Run {
        name: &'static str,
        ids: Vec<i32>,
        stream: Vec<i32>,
        want: Vec<Vec<LogitValue>>,
        got: Vec<Vec<LogitValue>>,
    }
    let mut runs = Vec::new();
    for &name in PROMPTS {
        let text = std::fs::read_to_string(fixtures().join(name)).expect("fixture");
        let mut ids = tok.encode(&text, false);
        assert!(ids.len() >= PROMPT_LEN, "{name}: {} tokens", ids.len());
        ids.truncate(PROMPT_LEN);

        // Greedy reference: the forced tokens are its own argmaxes.
        runner.reset();
        let mut row = vec![LogitValue::from_f32(0.0); vocab];
        for (pos, &id) in ids.iter().enumerate() {
            runner.produce(id, pos, &mut row).expect("produce");
        }
        let mut want = vec![row.clone()];
        let mut stream = Vec::with_capacity(DECODE);
        for i in 0..DECODE {
            let next = argmax(&row) as i32;
            stream.push(next);
            runner
                .produce(next, PROMPT_LEN + i, &mut row)
                .expect("decode");
            want.push(row.clone());
        }

        let before = runner.phase_counters().grouped_sub_batches;
        let mut row = chunked(&mut runner, &ids, &[13, 512, 300, 275]);
        assert!(
            runner.phase_counters().grouped_sub_batches > before,
            "{name}: the grouped pair never ran"
        );
        let mut got = vec![row.clone()];
        for (i, &t) in stream.iter().enumerate() {
            runner.produce(t, PROMPT_LEN + i, &mut row).expect("decode");
            got.push(row.clone());
        }
        runs.push(Run {
            name,
            ids,
            stream,
            want,
            got,
        });
    }

    // Chunking independence, bit for bit, on the first prompt.
    for chunks in [&[PROMPT_LEN][..], &[31, 33, 1, 1035][..]] {
        let row = chunked(&mut runner, &runs[0].ids, chunks);
        assert!(
            row.iter()
                .zip(&runs[0].got[0])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{label}: the prefill depends on how the prompt is chunked ({chunks:?})"
        );
    }
    // The candidate must not be the exact pair under another name.
    candidate(&mut runner, false);
    let exact = chunked(&mut runner, &runs[0].ids, &[13, 512, 300, 275]);
    assert!(
        exact
            .iter()
            .zip(&runs[0].want[0])
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{label}: the exact base is not bit-identical to the reference"
    );
    assert!(
        exact
            .iter()
            .zip(&runs[0].got[0])
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "{label}: the candidate produced the exact base's bits: is it engaged?"
    );
    drop(runner);

    // Floor, in a child process with the barrier attention kernel.
    let dir = std::env::temp_dir().join(format!("qwen4-kl-floor-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("floor dir");
    let pairs: Vec<(Vec<i32>, Vec<i32>)> = runs
        .iter()
        .map(|r| (r.ids.clone(), r.stream.clone()))
        .collect();
    write_ids(&dir.join("ids.txt"), &pairs);
    let status = std::process::Command::new(std::env::current_exe().expect("exe"))
        .args([
            "--ignored",
            "--exact",
            "floor_rows",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("QWEN4_KL_FLOOR_DIR", &dir)
        .env("TURBOSPARK_ATTN_DECODE_KERNEL", "barrier")
        .env("TURBOSPARK_QWEN4EXP_INSTALL_DIR", &install)
        .status()
        .expect("spawn floor");
    assert!(status.success(), "floor child failed: {status}");

    let (mut cand, mut floor) = (Vec::new(), Vec::new());
    let (mut top1_c, mut top1_f, mut rows) = (0usize, 0usize, 0usize);
    let mut last_rows = Vec::new();
    let kls = |a: &[Vec<LogitValue>], b: &[Vec<LogitValue>]| -> Vec<f64> {
        a.iter().zip(b).map(|(w, g)| kl(w, g)).collect()
    };
    let top1 = |a: &[Vec<LogitValue>], b: &[Vec<LogitValue>]| -> usize {
        a.iter()
            .zip(b)
            .filter(|(w, g)| argmax(w) == argmax(g))
            .count()
    };
    for (i, r) in runs.iter().enumerate() {
        let fl = read_rows(&dir.join(format!("floor_{i}.bin")), vocab);
        assert_eq!(fl.len(), r.want.len(), "{}: floor rows", r.name);
        let (kc, kf) = (kls(&r.want, &r.got), kls(&r.want, &fl));
        let (tc, tf) = (top1(&r.want, &r.got), top1(&r.want, &fl));
        eprintln!(
            "{}: candidate median {:.3e} p90 {:.3e} max {:.3e} last-row {:.3e} top-1 {tc}/{}; \
             floor median {:.3e} p90 {:.3e} max {:.3e} last-row {:.3e} top-1 {tf}/{}",
            r.name,
            quantile(&kc, 0.5),
            quantile(&kc, 0.9),
            quantile(&kc, 1.0),
            kc[0],
            kc.len(),
            quantile(&kf, 0.5),
            quantile(&kf, 0.9),
            quantile(&kf, 1.0),
            kf[0],
            kf.len()
        );
        last_rows.push((r.name, kc[0]));
        top1_c += tc;
        top1_f += tf;
        rows += kc.len();
        cand.extend(kc);
        floor.extend(kf);
    }
    let _ = std::fs::remove_dir_all(&dir);
    let (cm, c9) = (quantile(&cand, 0.5), quantile(&cand, 0.9));
    let (fm, f9) = (quantile(&floor, 0.5), quantile(&floor, 0.9));
    eprintln!(
        "pooled over {rows} rows: candidate median {cm:.3e} p90 {c9:.3e} top-1 {top1_c}; floor \
         median {fm:.3e} p90 {f9:.3e} top-1 {top1_f}; ratios {:.2}x, {:.2}x",
        cm / fm,
        c9 / f9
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
    for (name, k) in last_rows {
        assert!(
            k <= f9 * QUANTILE_HEADROOM,
            "{name}: last prompt row KL {k:.3e} over {QUANTILE_HEADROOM}x the floor's pooled \
             p90 {f9:.3e}"
        );
    }
}
