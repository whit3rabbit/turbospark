//! KL gate for the qwen4_exp speculative verify on the matrix-unit grouped
//! pair (`TURBOSPARK_QWEN4_VERIFY_MMA=1`, opt-in) on a real K-quant install.
//! The exact verify is held to sequential `produce` bit for bit by
//! `qwen4exp_verify_gate.rs`; this arm is not exact, so it is held to the bar
//! the shipped matrix-unit prefill clears in `qwen4exp_prefill_mma_kl_gate.rs`:
//! the same floor, the same bounds.
//!
//!   TURBOSPARK_QWEN4EXP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
//!     cargo test --release -p turbospark-bench --test qwen4exp_verify_mma_kl_gate \
//!     -- --ignored --nocapture --test-threads=1
//!
//! Design:
//! - The prefill gate's four frozen prompts (two prose, two code), truncated
//!   to PROMPT_LEN tokens of this tokenizer.
//! - Reference: the prompt through `produce` one token at a time, then
//!   DECODE greedy tokens; one row per position from the last prompt token.
//! - Candidate: the prompt's state reached by the exact chunked prefill, then
//!   verify blocks of WIDTH rows over the reference's tokens. Each block is
//!   verified with the matrix-unit pair (the candidate rows), rolled back,
//!   and verified again exactly, which advances the state bit-identically to
//!   `produce` (checked here too), so every block starts from an exact state.
//! - Floor: the same tokens sequentially with
//!   `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` in a child process, the floor the
//!   prefill gate uses.
//! - Pooled median and p90 KL over all prompts' candidate rows, each at most
//!   QUANTILE_HEADROOM x the floor's over the same rows; pooled top-1 at most
//!   TOP1_SLACK rows below the floor's.
//!
//! The bounds are the prefill gate's. Never widened to make a run pass.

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
const PROMPT_LEN: usize = 512;
/// Verify width: block 7, past the adaptive default's depth 4.
const WIDTH: usize = 8;
const BLOCKS: usize = 4;
/// Greedy tokens past the prompt: the last block's last row is at
/// `PROMPT_LEN - 1 + WIDTH * BLOCKS - 1`, whose token the stream must hold.
const DECODE: usize = WIDTH * BLOCKS;
const SLOTS: usize = 64;
const MAX_CONTEXT: u32 = 2048;
const CHUNK: usize = 128;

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

fn same_bits(a: &[LogitValue], b: &[LogitValue]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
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
/// Runs only when the gate spawns it (`QWEN4_VERIFY_KL_FLOOR_DIR` set).
#[test]
#[ignore = "spawned by the KL gate"]
fn floor_rows() {
    let Some(dir) = std::env::var_os("QWEN4_VERIFY_KL_FLOOR_DIR").map(PathBuf::from) else {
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

#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn mma_verify_stays_within_the_prefill_gates_kl_bound() {
    let Some(install) = install_dir() else {
        eprintln!("qwen4exp_verify_mma_kl_gate: no install; skipping");
        return;
    };
    assert!(
        std::env::var_os("TURBOSPARK_ATTN_DECODE_KERNEL").is_none(),
        "the reference must run the shipped default attention kernel"
    );
    let (mut runner, tok) =
        open_model_runner_with_context(&install, SLOTS, MAX_CONTEXT).expect("open");
    let vocab = runner.vocab_size();
    // The exact prefill reaches the first block's base; the verify takes
    // the matrix-unit pair only through its own switch.
    runner.set_qwen4_prefill_mma(true);
    assert!(
        runner.qwen4_resolved_prefill_arms().3,
        "the matrix-unit pair does not qualify on this install"
    );

    struct Run {
        name: &'static str,
        ids: Vec<i32>,
        stream: Vec<i32>,
        want: Vec<Vec<LogitValue>>,
        got: Vec<Vec<LogitValue>>,
    }
    let mut runs = Vec::new();
    let mut engaged = false;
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
        let tokens: Vec<i32> = ids.iter().chain(&stream).copied().collect();

        // The exact prefill to the last prompt token's position.
        runner.reset();
        runner.set_qwen4_prefill_mma(false);
        let mut at = 0;
        while at < PROMPT_LEN - 1 {
            let end = (at + CHUNK).min(PROMPT_LEN - 1);
            runner
                .prefill_chunk(&tokens[at..end], at, &mut row)
                .expect("prefill_chunk");
            at = end;
        }
        runner.set_qwen4_prefill_mma(true);

        let mut got = Vec::with_capacity(WIDTH * BLOCKS);
        let mut block = vec![LogitValue::from_f32(0.0); WIDTH * vocab];
        for b in 0..BLOCKS {
            let base = PROMPT_LEN - 1 + b * WIDTH;
            let feed = &tokens[base..base + WIDTH];
            let point = runner.checkpoint();
            runner.set_qwen4_verify_mma(true);
            runner
                .produce_batched(feed, base, &mut block)
                .expect("matrix-unit verify");
            for r in 0..WIDTH {
                got.push(block[r * vocab..(r + 1) * vocab].to_vec());
            }
            runner.rollback(&point);
            runner.set_qwen4_verify_mma(false);
            runner
                .produce_batched(feed, base, &mut block)
                .expect("exact verify");
            for r in 0..WIDTH {
                let exact = &block[r * vocab..(r + 1) * vocab];
                assert!(
                    same_bits(exact, &want[b * WIDTH + r]),
                    "{name}: exact verify row at {} differs from produce",
                    base + r
                );
                engaged |= !same_bits(exact, &got[b * WIDTH + r]);
            }
        }
        runs.push(Run {
            name,
            ids,
            stream,
            want,
            got,
        });
    }
    assert!(
        engaged,
        "the matrix-unit verify produced the exact verify's bits on every row: is it engaged?"
    );
    drop(runner);

    // Floor, in a child process with the barrier attention kernel.
    let dir = std::env::temp_dir().join(format!("qwen4-verify-kl-floor-{}", std::process::id()));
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
        .env("QWEN4_VERIFY_KL_FLOOR_DIR", &dir)
        .env("TURBOSPARK_ATTN_DECODE_KERNEL", "barrier")
        .env("TURBOSPARK_QWEN4EXP_INSTALL_DIR", &install)
        .status()
        .expect("spawn floor");
    assert!(status.success(), "floor child failed: {status}");

    let (mut cand, mut floor) = (Vec::new(), Vec::new());
    let (mut top1_c, mut top1_f, mut rows) = (0usize, 0usize, 0usize);
    for (i, r) in runs.iter().enumerate() {
        let fl = read_rows(&dir.join(format!("floor_{i}.bin")), vocab);
        assert_eq!(fl.len(), r.want.len(), "{}: floor rows", r.name);
        let n = r.got.len();
        let kc: Vec<f64> = r.want[..n]
            .iter()
            .zip(&r.got)
            .map(|(w, g)| kl(w, g))
            .collect();
        let kf: Vec<f64> = r.want[..n].iter().zip(&fl).map(|(w, f)| kl(w, f)).collect();
        let tc = r.want[..n]
            .iter()
            .zip(&r.got)
            .filter(|(w, g)| argmax(w) == argmax(g))
            .count();
        let tf = r.want[..n]
            .iter()
            .zip(&fl)
            .filter(|(w, f)| argmax(w) == argmax(f))
            .count();
        eprintln!(
            "{}: candidate median {:.3e} p90 {:.3e} max {:.3e} top-1 {tc}/{n}; floor median \
             {:.3e} p90 {:.3e} max {:.3e} top-1 {tf}/{n}",
            r.name,
            quantile(&kc, 0.5),
            quantile(&kc, 0.9),
            quantile(&kc, 1.0),
            quantile(&kf, 0.5),
            quantile(&kf, 0.9),
            quantile(&kf, 1.0),
        );
        top1_c += tc;
        top1_f += tf;
        rows += n;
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
}
