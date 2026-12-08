#![cfg(target_os = "macos")]
//! The qwen4_exp speculative verify and rollback
//! (`crates/runtime/src/families/qwen4/verify.rs`).
//!
//! The bar is byte-identity against SEQUENTIAL `produce`, because a verify
//! that differs from decode changes greedy output: every verify row must equal
//! the logits `produce` writes at that position, and a rollback followed by
//! more decode must equal decode that never speculated. The fixture's weights
//! are deterministic but not trained.

use half::f16;
use turbospark_runtime::{LogitProducer, RealForwardRunner};

/// Must exceed the fixture's n-gram EOS fill value (999), as in
/// `real_forward_qwen4.rs`.
const VOCAB: i64 = 2048;
const TEST_MAX_CONTEXT: usize = 512;
/// 4 blocks of `IDX_COMPRESS = 4`: block selection starts dropping blocks at
/// position 19, so the rows below run sparse attention over pooled blocks.
const TINY_INDEXER_BUDGET: i64 = 16;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-qwen4-verify-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_runner(tag: &str) -> RealForwardRunner {
    let dir = temp_dir(tag);
    let arch = turbospark_repack::build_synthetic_qwen4_exp_decode_install_with_indexer_budget(
        &dir,
        VOCAB,
        "qwen4-verify",
        TINY_INDEXER_BUDGET,
    )
    .expect("write install");
    let runner = RealForwardRunner::open_with_max_context(&dir, arch, TEST_MAX_CONTEXT)
        .expect("a qwen4_exp install opens");
    let _ = std::fs::remove_dir_all(&dir);
    runner
}

fn token_at(p: usize) -> i32 {
    ((p * 37 + 11) % VOCAB as usize) as i32
}

/// `produce` over `tokens` from position 0, returning every step's logits.
fn sequential(runner: &mut RealForwardRunner, tokens: &[i32]) -> Vec<Vec<f16>> {
    runner.reset();
    let vocab = VOCAB as usize;
    let mut out = Vec::with_capacity(tokens.len());
    for (position, &token) in tokens.iter().enumerate() {
        let mut logits = vec![f16::from_f32(0.0); vocab];
        runner
            .produce(token, position, &mut logits)
            .expect("sequential produce succeeds");
        out.push(logits);
    }
    out
}

fn prefill(runner: &mut RealForwardRunner, tokens: &[i32]) {
    runner.reset();
    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    for (position, &token) in tokens.iter().enumerate() {
        runner
            .produce(token, position, &mut logits)
            .expect("prompt produce succeeds");
    }
}

fn first_diff(a: &[f16], b: &[f16]) -> Option<usize> {
    a.iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
}

/// Every verify row equals `produce` at the same position, bit for bit, at
/// widths 1 to 6, from a base below and across the QSA budget crossing.
#[test]
fn verify_rows_equal_sequential_produce() {
    let vocab = VOCAB as usize;
    let total = 26usize;
    let tokens: Vec<i32> = (0..total).map(token_at).collect();
    let mut reference_runner = open_runner("verify-ref");
    let reference = sequential(&mut reference_runner, &tokens);

    let mut runner = open_runner("verify-rows");
    for base in [5usize, 17, 19] {
        for width in 1..=6usize {
            prefill(&mut runner, &tokens[..base]);
            let feed = &tokens[base..base + width];
            let mut logits = vec![f16::from_f32(0.0); width * vocab];
            runner
                .produce_batched(feed, base, &mut logits)
                .expect("verify succeeds");
            for r in 0..width {
                let row = &logits[r * vocab..(r + 1) * vocab];
                assert_eq!(
                    first_diff(row, &reference[base + r]),
                    None,
                    "base {base} width {width}: verify row {r} differs from produce at {}",
                    base + r
                );
            }
        }
    }
}

/// A rejected tail rolled back, then decode continued with DIFFERENT tokens,
/// equals decode that never verified. The verify runs from 17 to 22, so its
/// rows complete QSA block 4 (positions 16 to 19) and attend sparsely; the
/// rollback keeps 17 only. Without the pooled-block rewind, block 4 keeps
/// the rejected rows' keys and the later steps' sparse attention reads it.
#[test]
fn rollback_then_decode_equals_plain_decode() {
    let vocab = VOCAB as usize;
    let base = 17usize;
    let total = 28usize;
    let tokens: Vec<i32> = (0..total).map(token_at).collect();
    let mut reference_runner = open_runner("rollback-ref");
    let reference = sequential(&mut reference_runner, &tokens);

    let mut runner = open_runner("rollback");
    prefill(&mut runner, &tokens[..base]);
    let point = runner.checkpoint();
    // A wrong tail: proposals that are NOT the sequence decode continues with.
    let mut feed = vec![tokens[base]];
    feed.extend((1..6).map(|i| ((i * 101 + 7) % vocab) as i32));
    let mut logits = vec![f16::from_f32(0.0); feed.len() * vocab];
    runner
        .produce_batched(&feed, base, &mut logits)
        .expect("verify succeeds");
    runner.rollback(&point);

    // The loop's fallback: re-verify the kept row, then decode on.
    let mut kept = vec![f16::from_f32(0.0); vocab];
    runner
        .produce_batched(&feed[..1], base, &mut kept)
        .expect("re-verify succeeds");
    assert_eq!(
        first_diff(&kept, &reference[base]),
        None,
        "re-verified row {base}"
    );
    for (position, &token) in tokens.iter().enumerate().skip(base + 1) {
        let mut step = vec![f16::from_f32(0.0); vocab];
        runner
            .produce(token, position, &mut step)
            .expect("decode after rollback succeeds");
        assert_eq!(
            first_diff(&step, &reference[position]),
            None,
            "decode at {position} after a rollback differs from plain decode"
        );
    }
}

/// A full-acceptance round needs no rollback: the verify's state IS decode's.
#[test]
fn accepted_verify_then_decode_equals_plain_decode() {
    let vocab = VOCAB as usize;
    let base = 9usize;
    let width = 5usize;
    let total = 22usize;
    let tokens: Vec<i32> = (0..total).map(token_at).collect();
    let mut reference_runner = open_runner("accept-ref");
    let reference = sequential(&mut reference_runner, &tokens);

    let mut runner = open_runner("accept");
    prefill(&mut runner, &tokens[..base]);
    let mut logits = vec![f16::from_f32(0.0); width * vocab];
    runner
        .produce_batched(&tokens[base..base + width], base, &mut logits)
        .expect("verify succeeds");
    for (position, &token) in tokens.iter().enumerate().skip(base + width) {
        let mut step = vec![f16::from_f32(0.0); vocab];
        runner
            .produce(token, position, &mut step)
            .expect("decode after an accepted verify succeeds");
        assert_eq!(
            first_diff(&step, &reference[position]),
            None,
            "decode at {position} after an accepted verify differs"
        );
    }
}

/// The loop's retaining rollback: the verify's first `keep` rows are kept by
/// re-running them without the output head, then decode continues. Same bar
/// as the re-verify above: decode equals decode that never verified.
#[test]
fn retaining_rollback_then_decode_equals_plain_decode() {
    let vocab = VOCAB as usize;
    let base = 17usize;
    let keep = 3usize;
    let total = 28usize;
    let tokens: Vec<i32> = (0..total).map(token_at).collect();
    let mut reference_runner = open_runner("retain-ref");
    let reference = sequential(&mut reference_runner, &tokens);

    let mut runner = open_runner("retain");
    prefill(&mut runner, &tokens[..base]);
    let point = runner.checkpoint();
    // `keep` right rows, then a wrong tail.
    let mut feed = tokens[base..base + keep].to_vec();
    feed.extend((1..4).map(|i| ((i * 101 + 7) % vocab) as i32));
    let mut logits = vec![f16::from_f32(0.0); feed.len() * vocab];
    runner
        .produce_batched(&feed, base, &mut logits)
        .expect("verify succeeds");
    runner
        .rollback_retaining(&point, keep)
        .expect("retaining rollback succeeds");
    for (position, &token) in tokens.iter().enumerate().skip(base + keep) {
        let mut step = vec![f16::from_f32(0.0); vocab];
        runner
            .produce(token, position, &mut step)
            .expect("decode after a retaining rollback succeeds");
        assert_eq!(
            first_diff(&step, &reference[position]),
            None,
            "decode at {position} after a retaining rollback differs from plain decode"
        );
    }
}

/// A retaining rollback re-runs the last verify's tokens, so it refuses when
/// the last trunk pass was not that verify.
#[test]
fn retaining_rollback_refuses_without_a_verify() {
    let tokens: Vec<i32> = (0..12).map(token_at).collect();
    let mut runner = open_runner("retain-refuse");
    prefill(&mut runner, &tokens[..9]);
    let point = runner.checkpoint();
    let mut step = vec![f16::from_f32(0.0); VOCAB as usize];
    runner.produce(tokens[9], 9, &mut step).expect("produce");
    assert!(runner.rollback_retaining(&point, 1).is_err());
    // A verify followed by a produce is no longer the last pass either.
    let point = runner.checkpoint();
    let mut logits = vec![f16::from_f32(0.0); 2 * VOCAB as usize];
    runner
        .produce_batched(&tokens[10..12], 10, &mut logits)
        .expect("verify succeeds");
    runner.produce(tokens[0], 12, &mut step).expect("produce");
    assert!(runner.rollback_retaining(&point, 1).is_err());
}
