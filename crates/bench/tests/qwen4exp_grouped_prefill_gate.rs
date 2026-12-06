//! The expert-grouped routed pair (`TURBOSPARK_QWEN4_GROUPED_MOE`) on a
//! real K-quant `qwen4_exp` install: chunked prefill must reproduce the
//! sequential decode walk BIT FOR BIT, as every chunked arm of this family
//! does (`crates/runtime/tests/real_forward_qwen4_chunked.rs`). The synthetic
//! qwen4 fixture is INT4-affine, so the K-quant pair is only reachable here.
//!
//! Arms, each against the sequential `produce` walk over the protocol's
//! `medium-review` prompt (chat template applied), comparing the last prompt
//! row's logits and the next decode row's:
//!
//! - per-token routed loop (the chunked default),
//! - per-route batched pair (`TURBOSPARK_ROUTED_BATCH`, 32-expert table),
//! - expert-grouped pair, at the protocol's 16 slots and at 64, where its
//!   sub-batches can hold the whole 16-row micro-batch.
//!
//! The grouped arms also assert that the grouped pair RAN
//! (`grouped_sub_batches`), so a silent fallback cannot pass.
//!
//!   TURBOSPARK_QWEN4EXP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
//!     cargo test --release -p turbospark-bench --test qwen4exp_grouped_prefill_gate \
//!     -- --ignored --nocapture

#![cfg(target_os = "macos")]

use foundation::LogitValue;
use runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use tokenizer::{Message, Role};
use turbospark_bench::protocol::{PROTOCOL_CASES, PROTOCOL_EXPERT_CACHE_SLOTS};
use turbospark_bench::real_model::open_model_runner_with_context;

const MAX_CONTEXT: u32 = 4096;
const CHUNK: usize = 128;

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

/// (last prompt row, next decode row) from the sequential walk.
fn sequential(runner: &mut RealForwardRunner, ids: &[i32]) -> (Vec<u16>, Vec<u16>) {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    for (position, &token) in ids.iter().enumerate() {
        runner.produce(token, position, &mut logits).unwrap();
    }
    let prompt = bits(&logits);
    let next = argmax(&logits);
    runner.produce(next, ids.len(), &mut logits).unwrap();
    (prompt, bits(&logits))
}

/// The same two rows from a chunked prefill.
fn chunked(runner: &mut RealForwardRunner, ids: &[i32]) -> (Vec<u16>, Vec<u16>) {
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
    let prompt = bits(&logits);
    let next = argmax(&logits);
    runner.produce(next, ids.len(), &mut logits).unwrap();
    (prompt, bits(&logits))
}

fn assert_same(arm: &str, got: &(Vec<u16>, Vec<u16>), want: &(Vec<u16>, Vec<u16>)) {
    let first = |a: &[u16], b: &[u16]| a.iter().zip(b).position(|(x, y)| x != y);
    assert!(
        got.0 == want.0,
        "{arm}: last prompt row differs from sequential (first at {:?})",
        first(&got.0, &want.0)
    );
    assert!(
        got.1 == want.1,
        "{arm}: next decode row differs from sequential (first at {:?})",
        first(&got.1, &want.1)
    );
    eprintln!("  {arm}: bit-identical");
}

#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn grouped_routed_prefill_is_bit_identical_on_the_real_install() {
    let Some(dir) = install_dir() else {
        eprintln!("qwen4exp_grouped_prefill_gate: no install; skipping");
        return;
    };
    for slots in [PROTOCOL_EXPERT_CACHE_SLOTS, 64] {
        let (mut runner, tokenizer) =
            open_model_runner_with_context(&dir, slots, MAX_CONTEXT).expect("real install opens");
        let case = PROTOCOL_CASES
            .iter()
            .find(|c| c.id == "medium-review")
            .expect("protocol has the medium case");
        let rendered = tokenizer
            .apply_chat_template(&[Message::new(Role::User, case.content)])
            .expect("chat template renders");
        let ids = tokenizer.encode(&rendered, false);
        eprintln!(
            "qwen4exp_grouped_prefill_gate: {} slots, {} prompt tokens",
            slots,
            ids.len()
        );
        assert!(ids.len() > CHUNK, "the prompt must span several chunks");

        let want = sequential(&mut runner, &ids);
        // The shipped default (2026-12-06): with the switches unset, this
        // K-quant install takes all three batched arms and the matrix-unit
        // grouped pair by itself. The MMA pair is KL-bounded
        // (`qwen4exp_prefill_mma_kl_gate.rs`), so the default is held to the
        // explicit arm's bits here, and the exact arms below pin it off.
        let unset = [
            "TURBOSPARK_ROUTED_BATCH",
            "TURBOSPARK_QWEN4_GROUPED_MOE",
            "TURBOSPARK_BATCHED_GEMV",
            "TURBOSPARK_QWEN4_PREFILL_MMA",
        ]
        .iter()
        .all(|name| std::env::var_os(name).is_none());
        if unset {
            assert_eq!(
                runner.qwen4_resolved_prefill_arms(),
                (true, true, true, true),
                "the K-quant install must default to every batched arm and the MMA pair"
            );
            let default = chunked(&mut runner, &ids);
            runner.set_routed_batch_prefill(true);
            runner.set_qwen4_grouped_moe(true);
            runner.set_batched_gemv_prefill(true);
            runner.set_qwen4_prefill_mma(true);
            let explicit = chunked(&mut runner, &ids);
            assert_same(&format!("default arms, {slots} slots"), &default, &explicit);
            assert!(
                default != want,
                "the default should carry the MMA pair's bits: is it engaged?"
            );
        }
        runner.set_qwen4_prefill_mma(false);
        if slots == PROTOCOL_EXPERT_CACHE_SLOTS {
            runner.set_routed_batch_prefill(false);
            runner.set_qwen4_grouped_moe(false);
            assert_same("per-token routed", &chunked(&mut runner, &ids), &want);

            runner.set_routed_batch_prefill(true);
            assert_same("per-route batch", &chunked(&mut runner, &ids), &want);
        }

        runner.set_routed_batch_prefill(true);
        runner.set_qwen4_grouped_moe(true);
        let before = runner.phase_counters().grouped_sub_batches;
        let got = chunked(&mut runner, &ids);
        let ran = runner.phase_counters().grouped_sub_batches - before;
        assert!(ran > 0, "the grouped pair never ran at {slots} slots");
        eprintln!("  grouped: {ran} grouped sub-batches");
        assert_same(&format!("grouped, {slots} slots"), &got, &want);

        // The batched cb1 (`TURBOSPARK_BATCHED_GEMV`): projections, both
        // hyper-connections and the shared expert as M-row GEMMs on the
        // real install's Q8_0 trunk, which the synthetic fixture does not
        // carry.
        runner.set_batched_gemv_prefill(true);
        let got = chunked(&mut runner, &ids);
        runner.set_batched_gemv_prefill(false);
        assert_same(
            &format!("grouped + batched GEMV, {slots} slots"),
            &got,
            &want,
        );
    }
}

#[test]
#[ignore = "needs a real K-quant qwen4_exp install (TURBOSPARK_QWEN4EXP_INSTALL_DIR)"]
fn grouped_without_the_routed_batch_is_refused() {
    let Some(dir) = install_dir() else {
        eprintln!("qwen4exp_grouped_prefill_gate: no install; skipping");
        return;
    };
    let (mut runner, _) =
        open_model_runner_with_context(&dir, PROTOCOL_EXPERT_CACHE_SLOTS, MAX_CONTEXT)
            .expect("real install opens");
    runner.set_routed_batch_prefill(false);
    runner.set_qwen4_grouped_moe(true);
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let ids: Vec<i32> = (0..32).map(|i| 1000 + i).collect();
    assert!(runner.prefill_chunk(&ids, 0, &mut logits).is_err());
}
