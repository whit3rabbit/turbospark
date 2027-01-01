#![cfg(target_os = "macos")]
//! On a real `nemotron_h` install, chunked prefill must be the token walk bit
//! for bit, at either expert-cache size: same last logits, same logits while
//! decoding on from the state it left. The synthetic version is
//! `crates/runtime/tests/real_forward_nemotron_h.rs`; this one has the real
//! routing and the real weight range.
//!
//!   TURBOSPARK_NEMOTRON_H_INSTALL_DIR=~/.turbospark/models/text/nemotron-cascade3.gturbo \
//!     cargo test -p turbospark-bench --test nemotron_h_prefill_gate --release -- --ignored --nocapture
//!
//! `TURBOSPARK_LOGIT_DUMP_IDS=<file>` (`logit_dump.rs`'s format) replaces the
//! prompt.
mod quality_common;

use foundation::LogitValue;
use runtime::{ChunkedPrefillRunner, LogitProducer};
use turbospark_bench::real_model::open_model_runner_with_context;

const CONTEXT: u32 = 8192;
const DECODED: usize = 24;

fn prompt(tokenizer: &tokenizer::MfTokenizer) -> Vec<i32> {
    if let Some(path) = std::env::var_os("TURBOSPARK_LOGIT_DUMP_IDS") {
        let text = std::fs::read_to_string(path).expect("read the id file");
        let v: serde_json::Value = serde_json::from_str(&text).expect("parse the id file");
        return serde_json::from_value(v["prompt_ids"].clone()).expect("prompt_ids");
    }
    let mut ids = quality_common::user_turn_ids(tokenizer);
    ids.extend(tokenizer.encode(quality_common::REFERENCE_ANSWER, false));
    ids
}

#[test]
#[ignore = "needs a real nemotron_h install via TURBOSPARK_NEMOTRON_H_INSTALL_DIR"]
fn chunked_prefill_is_the_token_walk_on_the_real_model() {
    let Some(dir) = std::env::var_os("TURBOSPARK_NEMOTRON_H_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_NEMOTRON_H_INSTALL_DIR is not set");
        return;
    };
    let dir = std::path::Path::new(&dir);
    let mut want: Option<Vec<Vec<u16>>> = None;
    // (slots, chunk); a zero chunk is the walk.
    for (slots, chunk) in [(16, 0), (16, 1024), (16, 333), (8, 1024)] {
        let (mut runner, tokenizer) =
            open_model_runner_with_context(dir, slots, CONTEXT).expect("the install opens");
        let ids = prompt(&tokenizer);
        let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
        runner.reset();
        let start = std::time::Instant::now();
        if chunk == 0 {
            for (at, &id) in ids.iter().enumerate() {
                runner.produce(id, at, &mut logits).expect("walk");
            }
        } else {
            let mut at = 0;
            for part in ids.chunks(chunk) {
                runner.prefill_chunk(part, at, &mut logits).expect("chunk");
                at += part.len();
            }
        }
        let seconds = start.elapsed().as_secs_f64();
        let bits = |l: &[LogitValue]| l.iter().map(|v| v.to_bits()).collect::<Vec<u16>>();
        let mut rows = vec![bits(&logits)];
        for at in ids.len()..ids.len() + DECODED {
            let next = (0..logits.len())
                .max_by(|&a, &b| logits[a].to_f32().total_cmp(&logits[b].to_f32()))
                .unwrap();
            runner
                .produce(next as i32, at, &mut logits)
                .expect("decode");
            rows.push(bits(&logits));
        }
        eprintln!(
            "slots {slots} chunk {chunk}: {} tokens in {seconds:.2} s ({:.1} tok/s)",
            ids.len(),
            ids.len() as f64 / seconds
        );
        match &want {
            None => want = Some(rows),
            Some(want) => {
                for (row, (got, want)) in rows.iter().zip(want).enumerate() {
                    assert!(got == want, "slots {slots} chunk {chunk}: row {row} moved");
                }
            }
        }
    }
}
