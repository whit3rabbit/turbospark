//! The qwen4_exp speculative verify (`crates/runtime/src/families/qwen4/verify.rs`)
//! on a real K-quant install: every verify row must equal sequential `produce`
//! at the same position BIT FOR BIT, and a rejected tail rolled back must leave
//! decode exactly where plain decode is. The synthetic fixture
//! (`crates/runtime/tests/real_forward_qwen4_verify.rs`) is INT4-affine, so the
//! K-quant grouped and batched arms the verify takes are only reachable here.
//!
//! The prompt is the protocol's `medium-review` (chat template applied). The
//! reference is a sequential walk over the prompt plus `DECODE` greedy tokens.
//! Each trial reaches the verify base through chunked prefill with the
//! KL-bounded matrix-unit pair off, which `qwen4exp_grouped_prefill_gate.rs`
//! holds bit-identical to the walk. `row_state_restore_is_bit_identical_on_the_real_install`
//! holds a partial round restored from the verify's per-row capture to the
//! walk's recurrent state, byte for byte.
//!
//!   TURBOSPARK_QWEN4EXP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
//!     cargo test --release -p turbospark-bench --test qwen4exp_verify_gate \
//!     -- --ignored --nocapture

#![cfg(target_os = "macos")]

use foundation::LogitValue;
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use tokenizer::{Message, Role};
use turbospark_bench::protocol::{PROTOCOL_CASES, PROTOCOL_EXPERT_CACHE_SLOTS};
use turbospark_bench::real_model::open_model_runner_with_context;

const MAX_CONTEXT: u32 = 4096;
const CHUNK: usize = 128;
/// Verify widths: 1 to 5, plus 9 (block 8, which the app can request) and
/// 16 (block 15, the widest `--speculative` accepts and `MAX_PREFILL_BATCH`).
const WIDTHS: [usize; 7] = [1, 2, 3, 4, 5, 9, 16];
/// Greedy tokens past the prompt: enough for the widest verify from base
/// `n + 3` plus decode after a rollback.
const DECODE: usize = 20;

fn install_dir() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("TURBOSPARK_QWEN4EXP_INSTALL_DIR") {
        return Some(dir.into());
    }
    let default = std::path::PathBuf::from(std::env::var_os("HOME")?)
        .join(".turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo");
    default.exists().then_some(default)
}

fn bits(logits: &[LogitValue]) -> Vec<u16> {
    logits.iter().map(|v| v.to_bits()).collect()
}

fn argmax(logits: &[LogitValue]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
        .map(|(i, _)| i as i32)
        .unwrap()
}

fn first_diff(a: &[u16], b: &[u16]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

/// The walk's tokens (prompt then greedy) and the logits bits `produce`
/// wrote at each position from `from` on.
fn sequential(
    runner: &mut RealForwardRunner,
    prompt: &[i32],
    from: usize,
) -> (Vec<i32>, Vec<Vec<u16>>) {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let mut tokens = prompt.to_vec();
    let mut rows = Vec::new();
    let mut position = 0;
    while position < prompt.len() + DECODE {
        runner
            .produce(tokens[position], position, &mut logits)
            .unwrap();
        if position >= from {
            rows.push(bits(&logits));
        }
        if position + 1 >= tokens.len() {
            tokens.push(argmax(&logits));
        }
        position += 1;
    }
    (tokens, rows)
}

fn prefill_to(runner: &mut RealForwardRunner, ids: &[i32]) {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let mut at = 0;
    while at < ids.len() {
        let end = (at + CHUNK).min(ids.len());
        runner
            .prefill_chunk(&ids[at..end], at, &mut logits)
            .unwrap();
        at = end;
    }
}

#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn verify_rows_and_rollback_are_bit_identical_on_the_real_install() {
    let Some(dir) = install_dir() else {
        eprintln!("qwen4exp_verify_gate: no install; skipping");
        return;
    };
    for slots in [PROTOCOL_EXPERT_CACHE_SLOTS, 64] {
        let (mut runner, tokenizer) =
            open_model_runner_with_context(&dir, slots, MAX_CONTEXT).expect("real install opens");
        // Chunked prefill must reach the base on the walk's exact state,
        // and the verify is the exact one (the matrix-unit verify is the
        // default since 2026-12-09; it already needs the prefill's pair).
        runner.set_qwen4_prefill_mma(false);
        runner.set_qwen4_verify_mma(false);
        let case = PROTOCOL_CASES
            .iter()
            .find(|c| c.id == "medium-review")
            .expect("protocol has the medium case");
        let rendered = tokenizer
            .apply_chat_template(&[Message::new(Role::User, case.content)])
            .expect("chat template renders");
        let prompt = tokenizer.encode(&rendered, false);
        let n = prompt.len();
        let vocab = runner.vocab_size();
        eprintln!("qwen4exp_verify_gate: {slots} slots, {n} prompt tokens");

        // rows[i] is produce's output at position (n - 1) + i.
        let from = n - 1;
        let (tokens, rows) = sequential(&mut runner, &prompt, from);
        let want = |position: usize| &rows[position - from];

        // Verify from the prompt's last token (the first speculative round)
        // and from inside decode, at every width in `WIDTHS`.
        for base in [n - 1, n + 3] {
            for width in WIDTHS {
                prefill_to(&mut runner, &tokens[..base]);
                let mut logits = vec![LogitValue::from_f32(0.0); width * vocab];
                runner
                    .produce_batched(&tokens[base..base + width], base, &mut logits)
                    .expect("verify succeeds");
                for r in 0..width {
                    let got = bits(&logits[r * vocab..(r + 1) * vocab]);
                    assert_eq!(
                        first_diff(&got, want(base + r)),
                        None,
                        "{slots} slots, base {base} width {width}: row {r} differs from produce"
                    );
                }
            }
        }
        eprintln!("  verify rows: bit-identical at widths {WIDTHS:?}");

        // A rejected tail: the confirmed token plus four wrong proposals,
        // rolled back, the kept row re-verified, then plain decode.
        let base = n;
        prefill_to(&mut runner, &tokens[..base]);
        let point = runner.checkpoint();
        let mut feed = vec![tokens[base]];
        feed.extend((1..5).map(|i| ((tokens[base + i] as usize + 7 * i) % vocab) as i32));
        let mut logits = vec![LogitValue::from_f32(0.0); feed.len() * vocab];
        runner
            .produce_batched(&feed, base, &mut logits)
            .expect("verify succeeds");
        runner.rollback(&point);
        let mut kept = vec![LogitValue::from_f32(0.0); vocab];
        runner
            .produce_batched(&feed[..1], base, &mut kept)
            .expect("re-verify succeeds");
        assert_eq!(
            first_diff(&bits(&kept), want(base)),
            None,
            "{slots} slots: re-verified row after rollback"
        );
        let mut step = vec![LogitValue::from_f32(0.0); vocab];
        for (position, &token) in tokens.iter().enumerate().take(n + DECODE).skip(base + 1) {
            runner.produce(token, position, &mut step).unwrap();
            assert_eq!(
                first_diff(&bits(&step), want(position)),
                None,
                "{slots} slots: decode at {position} after a rollback differs"
            );
        }
        eprintln!("  rollback then decode: bit-identical");

        // The loop's retaining rollback: two right rows, a wrong tail, the
        // two kept by a headless re-run, then plain decode.
        prefill_to(&mut runner, &tokens[..base]);
        let point = runner.checkpoint();
        let mut feed = tokens[base..base + 2].to_vec();
        feed.extend((2..5).map(|i| ((tokens[base + i] as usize + 7 * i) % vocab) as i32));
        let mut logits = vec![LogitValue::from_f32(0.0); feed.len() * vocab];
        runner
            .produce_batched(&feed, base, &mut logits)
            .expect("verify succeeds");
        runner
            .rollback_retaining(&point, 2)
            .expect("retaining rollback succeeds");
        for (position, &token) in tokens.iter().enumerate().take(n + DECODE).skip(base + 2) {
            runner.produce(token, position, &mut step).unwrap();
            assert_eq!(
                first_diff(&bits(&step), want(position)),
                None,
                "{slots} slots: decode at {position} after a retaining rollback differs"
            );
        }
        eprintln!("  retaining rollback then decode: bit-identical");
    }
}

/// The verify's per-row capture (`families/qwen4/verify.rs`,
/// `Qwen4RowStates`): a partial round's retaining rollback restores the
/// state after its last kept row instead of replaying. At several widths and
/// keep counts it must leave the recurrent state (every GDN layer's state and
/// conv tail, the PLE conv tail and n-gram context, QSA pooled blocks,
/// `wide_x` row 0, the KV position) byte-identical to sequential decode of
/// the kept prefix, and decode must continue as plain decode does. Keeps past
/// the capture cap (4 rows) take the replay, held to the same bytes.
#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn row_state_restore_is_bit_identical_on_the_real_install() {
    let Some(dir) = install_dir() else {
        eprintln!("qwen4exp_verify_gate: no install; skipping");
        return;
    };
    // (width, keep): every keep a block-1 to block-3 round can end on, a
    // block-4 round keeping four, deeper blocks inside and past the cap.
    const CASES: [(usize, usize); 10] = [
        (2, 1),
        (3, 2),
        (4, 1),
        (4, 2),
        (4, 3),
        (5, 4),
        (9, 3),
        (16, 4),
        (9, 5),
        (16, 8),
    ];
    const CAP: usize = 4;
    let slots = 64;
    let (mut runner, tokenizer) =
        open_model_runner_with_context(&dir, slots, MAX_CONTEXT).expect("real install opens");
    runner.set_qwen4_prefill_mma(false);
    runner.set_qwen4_verify_mma(false);
    let case = PROTOCOL_CASES
        .iter()
        .find(|c| c.id == "medium-review")
        .expect("protocol has the medium case");
    let rendered = tokenizer
        .apply_chat_template(&[Message::new(Role::User, case.content)])
        .expect("chat template renders");
    let prompt = tokenizer.encode(&rendered, false);
    let n = prompt.len();
    let vocab = runner.vocab_size();
    let base = n;
    let from = n - 1;
    let (tokens, rows) = sequential(&mut runner, &prompt, from);
    let want = |position: usize| &rows[position - from];

    // Sequential decode's state after `base + keep` tokens, per keep used.
    let mut keeps: Vec<usize> = CASES.iter().map(|&(_, k)| k).collect();
    keeps.sort_unstable();
    keeps.dedup();
    runner.reset();
    let mut step = vec![LogitValue::from_f32(0.0); vocab];
    let mut states = std::collections::HashMap::new();
    for (position, &token) in tokens
        .iter()
        .enumerate()
        .take(base + keeps[keeps.len() - 1])
    {
        runner.produce(token, position, &mut step).unwrap();
        let cursor = position + 1;
        if cursor > base && keeps.contains(&(cursor - base)) {
            let state = runner.qwen4_recurrent_state().expect("qwen4_exp");
            states.insert(cursor - base, state);
        }
    }
    let row_bytes = {
        let s = &states[&1];
        (s.gdn.len() + s.ple_tail.len()) as f64 / (1 << 20) as f64
    };
    eprintln!(
        "qwen4exp_verify_gate: {slots} slots, {n} prompt tokens; per-row capture {row_bytes:.1} \
         MiB, {:.1} MiB at the {CAP}-row cap, {:.1} MiB uncapped at width 16",
        row_bytes * CAP as f64,
        row_bytes * 15.0
    );

    for (width, keep) in CASES {
        prefill_to(&mut runner, &tokens[..base]);
        let point = runner.checkpoint();
        let mut feed = tokens[base..base + keep].to_vec();
        feed.extend((keep..width).map(|i| ((tokens[base + i] as usize + 7 * i) % vocab) as i32));
        let mut logits = vec![LogitValue::from_f32(0.0); width * vocab];
        runner
            .produce_batched(&feed, base, &mut logits)
            .expect("verify succeeds");
        let before = runner.qwen4_row_state_restores().unwrap();
        runner
            .rollback_retaining(&point, keep)
            .expect("retaining rollback succeeds");
        let restored = runner.qwen4_row_state_restores().unwrap() - before;
        assert_eq!(
            restored,
            u64::from(keep <= CAP),
            "width {width} keep {keep}: restored from the capture"
        );
        let got = runner.qwen4_recurrent_state().unwrap();
        let reference = &states[&keep];
        let label = format!("width {width} keep {keep}");
        assert_eq!(got.position, reference.position, "{label}: position");
        assert!(got.gdn == reference.gdn, "{label}: GDN state differs");
        assert!(
            got.ple_tail == reference.ple_tail,
            "{label}: PLE tail differs"
        );
        assert_eq!(got.ngram, reference.ngram, "{label}: n-gram context");
        assert!(
            got.qsa == reference.qsa,
            "{label}: QSA pooled blocks differ"
        );
        assert!(
            got.wide_row0 == reference.wide_row0,
            "{label}: wide_x row 0 differs"
        );
        for (position, &token) in tokens.iter().enumerate().skip(base + keep).take(3) {
            runner.produce(token, position, &mut step).unwrap();
            assert_eq!(
                first_diff(&bits(&step), want(position)),
                None,
                "{label}: decode at {position} after the rollback differs"
            );
        }
        eprintln!(
            "  width {width} keep {keep}: {} state bit-identical, decode bit-identical",
            if keep <= CAP { "restored" } else { "replayed" }
        );
    }
}
