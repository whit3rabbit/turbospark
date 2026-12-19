#![cfg(target_os = "macos")]
//! What a speculative verify of M tokens would cost on a real
//! `mistral_large5` install, in plain decode steps. No drafter is needed: the
//! chunked prefill driver already runs M consecutive tokens the way a verify
//! must (bit-identical to M decode steps, each expert read once), so it is
//! timed over the model's own greedy continuation.
//!
//! The price leaves out what a verify adds on top: M - 1 more output heads
//! (reported apart, from the GPU time of the final pass), the drafting steps,
//! and the recurrent-state snapshot. So it is a LOWER bound on a round.
//!
//! The expert reads are the reason to measure rather than assume. A pass over
//! M tokens reads the union of their experts, and on a streamed install that
//! union can grow nearly as fast as M.
//!
//! ```sh
//! TURBOSPARK_MISTRAL5_INSTALL_DIR=~/models/nemochonk-nano-oq4e \
//!   cargo test --release -p turbospark-bench --test mistral5_verify_price -- --ignored --nocapture
//! ```

use std::time::Instant;

use foundation::LogitValue;
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use tokenizer::{Message, Role};
use turbospark_bench::protocol::PROTOCOL_CASES;
use turbospark_bench::real_model::open_model_runner;

/// Override with `TURBOSPARK_MISTRAL5_PRICE_SLOTS`: a pass of M tokens wants up
/// to M times the experts, so its price depends on how many the cache holds.
const SLOTS: usize = 16;
/// Divisible by every width below, so no arm ends on a short pass.
const TOKENS: usize = 48;
/// `(width, through the chunk driver)`. The plain decode step runs at both
/// ends: the spread between its two readings is the drift every ratio has to
/// beat. One token through the chunk driver prices the driver itself: both
/// route before the mixer, unless `TURBOSPARK_MISTRAL5_DECODE_OVERLAP=0` puts
/// the decode step back to mixer first (how the recorded prices were taken).
const ARMS: [(usize, bool); 7] = [
    (1, false),
    (1, true),
    (2, true),
    (4, true),
    (3, true),
    (1, true),
    (1, false),
];

fn argmax(logits: &[LogitValue]) -> i32 {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()));
    best.expect("a non-empty vocabulary").0 as i32
}

fn prefill(runner: &mut RealForwardRunner, prompt: &[i32], logits: &mut [LogitValue]) {
    runner.reset();
    runner
        .prefill_chunk_with_status(prompt, 0, logits, true)
        .expect("prompt");
}

#[test]
#[ignore = "needs a mistral_large5 install"]
fn price_a_verify_in_decode_steps() {
    let Some(dir) = std::env::var_os("TURBOSPARK_MISTRAL5_INSTALL_DIR") else {
        eprintln!("mistral5_verify_price: TURBOSPARK_MISTRAL5_INSTALL_DIR unset; skipping");
        return;
    };
    let slots = std::env::var("TURBOSPARK_MISTRAL5_PRICE_SLOTS")
        .map_or(SLOTS, |v| v.parse().expect("a slot count"));
    let (mut runner, tokenizer) =
        open_model_runner(std::path::Path::new(&dir), slots).expect("install opens");
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];

    for case in &PROTOCOL_CASES[..2] {
        let rendered = tokenizer
            .apply_chat_template(&[Message::new(Role::User, case.content)])
            .expect("chat template renders");
        let prompt = tokenizer.encode(&rendered, false);

        prefill(&mut runner, &prompt, &mut logits);
        let mut tokens = vec![argmax(&logits)];
        while tokens.len() <= TOKENS {
            let position = prompt.len() + tokens.len() - 1;
            runner
                .produce(*tokens.last().unwrap(), position, &mut logits)
                .expect("decode");
            tokens.push(argmax(&logits));
        }

        println!(
            "\n{} ({} prompt tokens, {TOKENS} decoded, {slots} slots)",
            case.id,
            prompt.len()
        );
        println!("  M   ms/pass  cost  reads/pass  reads/token  read ms  gpu ms  head gpu ms");
        let mut step = None;
        for (width, chunked) in ARMS {
            prefill(&mut runner, &prompt, &mut logits);
            let before = runner.phase_counters();
            let started = Instant::now();
            for (i, pass) in tokens[..TOKENS].chunks_exact(width).enumerate() {
                let position = prompt.len() + i * width;
                if !chunked {
                    runner.produce(pass[0], position, &mut logits)
                } else {
                    runner.prefill_chunk_with_status(pass, position, &mut logits, true)
                }
                .expect("pass");
                // The arms are only comparable while they decode the same text.
                assert_eq!(argmax(&logits), tokens[(i + 1) * width], "width {width}");
            }
            let passes = (TOKENS / width) as f64;
            let ms = started.elapsed().as_secs_f64() * 1e3 / passes;
            let after = runner.phase_counters();
            let reads = (after.expert_requests - before.expert_requests) as f64
                - (after.expert_hits - before.expert_hits) as f64;
            let per_pass = |a: u64, b: u64| (a - b) as f64 / 1e6 / passes;
            let gpu = per_pass(
                after.cb1_gpu_nanos + after.routed_cb_gpu_nanos + after.final_cb_gpu_nanos,
                before.cb1_gpu_nanos + before.routed_cb_gpu_nanos + before.final_cb_gpu_nanos,
            );
            println!(
                "  {width}{} {ms:8.1}  {:4.2}  {:10.1}  {:11.1}  {:7.1}  {gpu:6.1}  {:11.2}",
                if chunked { "c" } else { " " },
                ms / *step.get_or_insert(ms),
                reads / passes,
                reads / TOKENS as f64,
                per_pass(after.expert_io_nanos, before.expert_io_nanos),
                per_pass(after.final_cb_gpu_nanos, before.final_cb_gpu_nanos),
            );
        }
    }
}
