#![cfg(target_os = "macos")]
//! The qwen4_exp MTP head (`crates/runtime/src/families/qwen4/mtp.rs`) on a
//! real install with a grafted head.
//!
//! - `dump_head_steps_for_the_oracle` writes the head's exact inputs (`h`,
//!   the embedding row, positions) and its outputs for a prompt walk plus a
//!   chained tail, in the case-dir layout `scripts/qwen4_mtp_reference.py`
//!   reads. The comparison is run by hand against the oracle (see
//!   docs/QWEN4_EXP.md); this test only checks the dump is finite.
//! - `speculative_greedy_equals_plain_greedy` is the losslessness gate:
//!   speculative greedy at blocks 1 to 3 emits exactly plain greedy's tokens.
//!   `TURBOSPARK_SPEC_STATS=1` prints per-position acceptance. Both sides
//!   prefill in chunks (the speculative one priming the head per
//!   micro-batch), so both run the same KL-bounded matrix-unit prefill.
//! - `chunked_priming_matches_the_token_walk` holds the chunked speculative
//!   prefill's logits, head KV and QSA state, and first draft to the token
//!   walk on the exact arms, and to a plain chunked prefill plus the per-row
//!   prime on the default (matrix-unit) arms.
//! - `a_continued_turn_reprefills_with_the_head_open` holds prefix reuse off
//!   with the head open, and a second turn to plain greedy.
//! - `mma_verify_speculative_agreement_with_plain_greedy` reports how far
//!   speculative greedy with `TURBOSPARK_QWEN4_VERIFY_MMA=1` agrees with plain
//!   greedy; that arm is KL-bounded (`qwen4exp_verify_mma_kl_gate.rs`).
//! - `adaptive_greedy_equals_plain_greedy` is the losslessness gate for the
//!   adaptive depth (`EstimatedDepth`, depth 0 a plain round) on a code and
//!   a chat prompt, plus a matrix-unit adaptive run that must complete.
//! - `a_forced_depth_schedule_keeps_the_head_on_the_walk` drives the loop
//!   through 2, 0 (a stretch past 16 rows), 1, 2 and 3 on the exact arms,
//!   deferred and eager, and holds the tokens to plain greedy, the trunk to
//!   the token walk, and every head row written from a trunk residual to the
//!   walk's row.
//! - `a_sequential_turn_keeps_the_head_level_for_the_next_turn` decodes a
//!   turn through the sequential loops (chunked and token walk) with the head
//!   open, then holds the next turn's prefix reuse, the head state it heals
//!   to (against the token walk's priming), and the next speculative turn
//!   (against plain greedy). Also a rewind that drops deferred rows.
//! - `a_sampled_speculative_turn_reuses_the_prefix` does the same after a
//!   sampled (rejection sampling, fixed seed) speculative turn.
//!
//! ```sh
//! TURBOSPARK_QWEN4EXP_MTP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl-mtp.gturbo \
//!   cargo test --release -p turbospark-bench --test qwen4exp_mtp_gate -- --ignored --nocapture
//! ```

use foundation::LogitValue;
use runtime::{
    run_raw_completion, run_raw_completion_chunked, run_raw_completion_speculative,
    run_raw_completion_speculative_adaptive, run_raw_completion_speculative_with_depth,
    AdaptiveDepth, ChunkedPrefillRunner, DepthControl, GenerationConfig, LogitProducer,
    Qwen4MtpState, RateControl, RawDecodeProgress, SpeculativeProducer,
};
use selection::ShapingConfig;
use tokenizer::{Message, Role};
use turbospark_bench::protocol::PROTOCOL_CASES;
use turbospark_bench::real_model::open_model_runner_speculative;

const SLOTS: usize = 16;
const DEPTH: usize = 4;
const GENERATE: u32 = 96;
const CHAINED: usize = 3;
/// The speculative loop's and the shipped paths' prefill span.
const CHUNK: usize = foundation::DEFAULT_CHUNK_SIZE as usize;

fn install_dir() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("TURBOSPARK_QWEN4EXP_MTP_INSTALL_DIR") {
        return Some(dir.into());
    }
    let default = std::path::PathBuf::from(std::env::var_os("HOME")?)
        .join(".turbospark/models/text/qwen4-35b-a3b-q4kxl-mtp.gturbo");
    default.exists().then_some(default)
}

fn open() -> Option<(runtime::RealForwardRunner, tokenizer::MfTokenizer)> {
    let dir = install_dir()?;
    let (mut runner, tokenizer) = open_model_runner_speculative(
        &dir,
        SLOTS,
        runtime::DraftPolicies::mtp(runtime::MtpDraftPolicy::Fixed(DEPTH)),
    )
    .expect("install opens with its head");
    assert!(runner.mtp_draft_depth() > 0, "the head did not open");
    // These gates are losslessness gates: the exact verify, pinned, since
    // the matrix-unit verify became the default (docs/QWEN4_EXP.md,
    // 2026-12-09). A test that measures the matrix-unit verify sets it.
    runner.set_qwen4_verify_mma(false);
    Some((runner, tokenizer))
}

fn prompt(tokenizer: &tokenizer::MfTokenizer, text: &str) -> Vec<i32> {
    let rendered = tokenizer
        .apply_chat_template(&[Message::new(Role::User, text)])
        .expect("chat template renders");
    tokenizer.encode(&rendered, false)
}

fn argmax(logits: &[LogitValue]) -> i32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.to_f32().total_cmp(&b.1.to_f32()))
        .map(|(i, _)| i as i32)
        .unwrap()
}

fn top(logits: &[LogitValue], n: usize) -> Vec<(usize, f32)> {
    let mut all: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, v)| (i, v.to_f32()))
        .collect();
    all.sort_by(|a, b| b.1.total_cmp(&a.1));
    all.truncate(n);
    all
}

fn write_f32(path: &std::path::Path, rows: &[Vec<f32>]) {
    let bytes: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::write(path, bytes).unwrap();
}

#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn dump_head_steps_for_the_oracle() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    let out = std::env::var_os("TURBOSPARK_QWEN4_MTP_CASE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("qwen4-mtp-case"));
    std::fs::create_dir_all(&out).unwrap();
    let ids = prompt(
        &tokenizer,
        "Name three rivers in Europe and one fact about each.",
    );
    let vocab = runner.vocab_size();
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    let mut draft = vec![LogitValue::from_f32(0.0); vocab];

    let (mut positions, mut tokens) = (Vec::new(), Vec::new());
    let (mut h, mut e, mut res, mut mixed, mut tops) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut step = |runner: &mut runtime::RealForwardRunner, token: i32, position: usize| {
        h.push(runner.qwen4_wide_row(0).unwrap());
        runner.mtp_draft_step(token, position, &mut draft).unwrap();
        let probe = runner.qwen4_mtp_probe().unwrap();
        e.push(probe.embedding);
        res.push(probe.residual);
        mixed.push(probe.mixed);
        tops.push(top(&draft, 20));
        // The oracle's position is the embedded token's own (`mtp.rs`).
        positions.push(position + 1);
        tokens.push(token);
        argmax(&draft)
    };

    // The prompt: the trunk's h at i beside the token at i + 1.
    runner.reset();
    for i in 0..ids.len() {
        runner.produce(ids[i], i, &mut logits).unwrap();
        if i + 1 < ids.len() {
            step(&mut runner, ids[i + 1], i);
        }
    }
    // The chained tail: the trunk's next token, then the head's own.
    let base = ids.len();
    let mut chained = argmax(&logits);
    for d in 0..CHAINED {
        chained = step(&mut runner, chained, base - 1 + d);
    }

    let n = positions.len();
    std::fs::write(
        out.join("inputs.json"),
        format!(
            "{{\"positions\": {positions:?}, \"tokens\": {tokens:?}, \"chained_from\": {}}}",
            n - CHAINED
        ),
    )
    .unwrap();
    write_f32(&out.join("h.f32"), &h);
    write_f32(&out.join("e.f32"), &e);
    write_f32(&out.join("runtime_out_res.f32"), &res);
    write_f32(&out.join("runtime_out_norm.f32"), &mixed);
    let top_json: Vec<String> = tops
        .iter()
        .map(|t| {
            let pairs: Vec<String> = t.iter().map(|(i, v)| format!("[{i}, {v}]")).collect();
            format!("[{}]", pairs.join(", "))
        })
        .collect();
    std::fs::write(
        out.join("runtime_top.json"),
        format!("[{}]", top_json.join(",\n")),
    )
    .unwrap();
    assert!(
        res.iter().chain(&mixed).flatten().all(|v| v.is_finite()),
        "non-finite head output"
    );
    eprintln!(
        "qwen4exp_mtp_gate: {n} head steps dumped to {}",
        out.display()
    );
}

/// Attaching the head appends its Q8_0 expert layout to the runner's routed
/// layouts. The trunk's batched prefill arms must not see it: an earlier
/// build qualified the arms over every layout, so the head silently turned
/// off the routed batch, grouped pair and matrix-unit pair for the whole
/// trunk (prompt prefill and verify both slowed).
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn head_leaves_trunk_prefill_arms_unchanged() {
    let Some(dir) = install_dir() else {
        eprintln!("skip: no install with a grafted head");
        return;
    };
    let plain = {
        let (runner, _) = turbospark_bench::real_model::open_model_runner(&dir, SLOTS)
            .expect("install opens without its head");
        assert_eq!(runner.mtp_draft_depth(), 0, "no head without a policy");
        runner.qwen4_resolved_prefill_arms()
    };
    let (runner, _) = open().expect("install opens with its head");
    let with_head = runner.qwen4_resolved_prefill_arms();
    eprintln!("arms (routed, grouped, gemv, mma): plain {plain:?}, with head {with_head:?}");
    assert!(plain.0, "the routed batch should qualify on this install");
    assert_eq!(
        with_head, plain,
        "attaching the head changed the trunk's arms"
    );
}

#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn speculative_greedy_equals_plain_greedy() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    let vocab = runner.vocab_size();
    let config = GenerationConfig {
        shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
        max_new_tokens: GENERATE,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: RateControl::default(),
    };
    let ids = prompt(
        &tokenizer,
        "Write a Python function that merges two sorted lists, then explain its time and \
         space complexity.",
    );
    let tokens_of = |events: &[RawDecodeProgress]| -> Vec<i32> {
        events
            .iter()
            .filter_map(|e| match e {
                RawDecodeProgress::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect()
    };
    // The shipped plain path prefills in chunks, on the same KL-bounded
    // matrix-unit arm the speculative prefill now takes.
    let mut seq_events = Vec::new();
    let seq = run_raw_completion_chunked(
        &mut runner,
        &tokenizer,
        &ids,
        &config,
        4096,
        vocab,
        CHUNK,
        |e| seq_events.push(e),
    )
    .expect("plain chunked run");
    let want = tokens_of(&seq_events);
    eprintln!(
        "prompt {} tokens; plain greedy: {} tokens, {:.2} tok/s, prefill {:.1} tok/s",
        ids.len(),
        seq.new_tokens,
        seq.new_tokens as f64 / seq.decode_seconds,
        ids.len() as f64 / seq.prefill_seconds
    );
    for block in 1..=3usize {
        let mut events = Vec::new();
        let spec = run_raw_completion_speculative(
            &mut runner,
            &tokenizer,
            &ids,
            &config,
            4096,
            vocab,
            block,
            |e| events.push(e),
        )
        .expect("speculative run");
        eprintln!(
            "block {block}: {} tokens, {:.2} tok/s, prefill {:.1} tok/s (not a measurement: \
             no warmup or protocol)",
            spec.new_tokens,
            spec.new_tokens as f64 / spec.decode_seconds,
            ids.len() as f64 / spec.prefill_seconds
        );
        assert_eq!(
            tokens_of(&events),
            want,
            "block {block}: speculative greedy differs from plain greedy"
        );
        assert_eq!(spec.reason, seq.reason, "block {block}");
    }
}

/// A multi-turn caller (`set_prefix_reuse(true)`) continuing a speculative
/// turn. The head ends a run one row behind the trunk; `try_reuse_prefix`
/// heals that row with one priming step from `wide_x` row 0 and the prompt
/// token at the reuse point, instead of re-prefilling the conversation.
///
/// The head's rows from the first turn's decode cannot equal a fresh
/// prefill's: chained draft steps write them from the head's own residual,
/// not the trunk's, in every speculative run. So the gate checks what the
/// catch-up relies on and does instead: on the exact arms, row 0 holds the
/// token walk's residual for the last reused position; the catch-up leaves
/// the same state as an explicit prime of the next prompt token there; the
/// turn reuses the prefix; and its tokens equal plain greedy.
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn a_continued_turn_reuses_the_prefix_with_the_head_open() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    runner.set_prefix_reuse(true);
    // The exact arms, so every trunk row equals the token walk's.
    runner.set_qwen4_prefill_mma(false);
    let vocab = runner.vocab_size();
    let config = GenerationConfig {
        shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
        max_new_tokens: 16,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: RateControl::default(),
    };
    let tokens_of = |events: &[RawDecodeProgress]| -> Vec<i32> {
        events
            .iter()
            .filter_map(|e| match e {
                RawDecodeProgress::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect()
    };
    let spec_run = |runner: &mut runtime::RealForwardRunner, ids: &[i32]| -> Vec<i32> {
        let mut events = Vec::new();
        run_raw_completion_speculative(runner, &tokenizer, ids, &config, 4096, vocab, 2, |e| {
            events.push(e)
        })
        .expect("speculative turn");
        tokens_of(&events)
    };
    let first = prompt(&tokenizer, "List three prime numbers.");
    let mut next = first.clone();
    next.extend(spec_run(&mut runner, &first));
    next.extend(tokenizer.encode("\nThree more, please.", false));
    let tail_h = runner.qwen4_wide_row(0).expect("qwen4 install");
    let before = runner.qwen4_mtp_state().expect("head open").cursor;

    let keep = runner.try_reuse_prefix(&next);
    assert!(
        keep > first.len(),
        "the continued turn should reuse the first turn and its reply, got {keep}"
    );
    assert_eq!(before + 1, keep, "the head ends one row behind the trunk");
    let healed = runner.qwen4_mtp_state().expect("head open");
    assert_eq!(healed.cursor, keep, "head cursor after the catch-up");
    // The same row primed explicitly: the right token at the right position.
    runner.rewind_drafter(keep - 1).expect("rewind the head");
    runner
        .mtp_prime_step(next[keep], keep - 1)
        .expect("explicit prime");
    let explicit = runner.qwen4_mtp_state().expect("head open");
    assert!(
        healed == explicit,
        "the catch-up and an explicit prime of token {} at {} left different head state",
        next[keep],
        keep - 1
    );

    // The continued turn reuses again (the head is now level) and must be
    // lossless.
    let continued = spec_run(&mut runner, &next);
    let mut events = Vec::new();
    run_raw_completion_chunked(
        &mut runner,
        &tokenizer,
        &next,
        &config,
        4096,
        vocab,
        CHUNK,
        |e| events.push(e),
    )
    .expect("plain second turn");
    assert_eq!(
        continued,
        tokens_of(&events),
        "second turn: speculative differs from plain"
    );

    // The h the catch-up read is the token walk's residual at `keep - 1`.
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    for (i, &t) in next[..keep].iter().enumerate() {
        runner.produce(t, i, &mut logits).expect("walk");
    }
    let walk_h = runner.qwen4_wide_row(0).expect("qwen4 install");
    assert_eq!(
        first_diff(&tail_h, &walk_h),
        None,
        "wide_x row 0 after the first turn is not the walk's residual at {}",
        keep - 1
    );
    runner.set_qwen4_prefill_mma(true);
}

/// `TURBOSPARK_QWEN4_VERIFY_MMA=1` in place of the lossless gate: the
/// matrix-unit verify is KL-bounded (`qwen4exp_verify_mma_kl_gate.rs`), so
/// speculative greedy need not equal plain greedy. This reports how far they
/// agree (first divergence, matching positions) and checks the run completes;
/// it asserts no agreement threshold.
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn mma_verify_speculative_agreement_with_plain_greedy() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    let vocab = runner.vocab_size();
    let config = GenerationConfig {
        shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
        max_new_tokens: GENERATE,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: RateControl::default(),
    };
    let ids = prompt(
        &tokenizer,
        "Write a Python function that merges two sorted lists, then explain its time and \
         space complexity.",
    );
    let tokens_of = |events: &[RawDecodeProgress]| -> Vec<i32> {
        events
            .iter()
            .filter_map(|e| match e {
                RawDecodeProgress::Token { id, .. } => Some(*id),
                _ => None,
            })
            .collect()
    };
    let mut events = Vec::new();
    let plain = run_raw_completion_chunked(
        &mut runner,
        &tokenizer,
        &ids,
        &config,
        4096,
        vocab,
        CHUNK,
        |e| events.push(e),
    )
    .expect("plain chunked run");
    let want = tokens_of(&events);
    eprintln!(
        "plain greedy: {} tokens, {:.2} tok/s",
        plain.new_tokens,
        plain.new_tokens as f64 / plain.decode_seconds
    );
    runner.set_qwen4_verify_mma(true);
    for block in [1usize, 3] {
        let mut events = Vec::new();
        let spec = run_raw_completion_speculative(
            &mut runner,
            &tokenizer,
            &ids,
            &config,
            4096,
            vocab,
            block,
            |e| events.push(e),
        )
        .expect("speculative run with the matrix-unit verify");
        let got = tokens_of(&events);
        let first = got.iter().zip(&want).position(|(a, b)| a != b);
        let same = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        eprintln!(
            "block {block} (matrix-unit verify): {} tokens, {:.2} tok/s, first divergence {:?}, \
             {same}/{} positions equal (not a measurement: no warmup or protocol)",
            spec.new_tokens,
            spec.new_tokens as f64 / spec.decode_seconds,
            first,
            want.len()
        );
        assert!(!got.is_empty(), "block {block}: no tokens");
    }
    runner.set_qwen4_verify_mma(false);
}

fn bits(logits: &[LogitValue]) -> Vec<u16> {
    logits.iter().map(|v| v.to_bits()).collect()
}

/// What a speculative prompt prefill hands the decode loop: the last
/// prompt position's logits, the head's state, and the first draft step's
/// logits (which read the last row's `h` from `wide_x` row 0 and the KV).
struct Primed {
    logits: Vec<u16>,
    state: Qwen4MtpState,
    draft: Vec<u16>,
}

fn finish(runner: &mut runtime::RealForwardRunner, n: usize, logits: &[LogitValue]) -> Primed {
    let state = runner.qwen4_mtp_state().expect("the head is open");
    let mut draft = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    runner
        .mtp_draft_step(argmax(logits), n - 1, &mut draft)
        .expect("first draft step");
    Primed {
        logits: bits(logits),
        state,
        draft: bits(&draft),
    }
}

/// The token walk: `produce` per prompt token, then `prime_drafter` with
/// the next, as the speculative loop runs without a chunked prefill.
fn walk(runner: &mut runtime::RealForwardRunner, ids: &[i32]) -> Primed {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    for i in 0..ids.len() {
        runner.produce(ids[i], i, &mut logits).unwrap();
        if i + 1 < ids.len() {
            SpeculativeProducer::prime_drafter(runner, ids[i + 1], i).unwrap();
        }
    }
    finish(runner, ids.len(), &logits)
}

/// The chunked speculative prefill in the loop's spans.
fn chunked(runner: &mut runtime::RealForwardRunner, ids: &[i32]) -> (Primed, f64) {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let started = std::time::Instant::now();
    let mut at = 0;
    while at < ids.len() {
        let end = (at + CHUNK).min(ids.len());
        runner
            .prefill_chunk_priming_drafter(&ids[at..end], at, &mut logits, ids.get(end).copied())
            .unwrap();
        at = end;
    }
    let seconds = started.elapsed().as_secs_f64();
    (finish(runner, ids.len(), &logits), seconds)
}

/// A plain chunked prefill: the trunk's arms, no priming.
fn plain_chunked(runner: &mut runtime::RealForwardRunner, ids: &[i32]) -> (Vec<u16>, f64) {
    runner.reset();
    let mut logits = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let started = std::time::Instant::now();
    let mut at = 0;
    while at < ids.len() {
        let end = (at + CHUNK).min(ids.len());
        runner
            .prefill_chunk(&ids[at..end], at, &mut logits)
            .unwrap();
        at = end;
    }
    (bits(&logits), started.elapsed().as_secs_f64())
}

fn first_diff<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b).position(|(x, y)| x != y)
}

fn assert_same(what: &str, got: &Primed, want: &Primed) {
    // The state first: a wrong prime shows there before it moves a draft.
    assert_state_same(what, &got.state, &want.state);
    for (name, a, b) in [
        ("prefill logits", &got.logits, &want.logits),
        ("first draft logits", &got.draft, &want.draft),
    ] {
        assert_eq!(
            first_diff(a, b),
            None,
            "{what}: {name} differ at that index"
        );
    }
}

fn assert_state_same(what: &str, g: &Qwen4MtpState, w: &Qwen4MtpState) {
    assert_eq!(g.cursor, w.cursor, "{what}: head KV cursor");
    assert_eq!(
        g.pooled_blocks, w.pooled_blocks,
        "{what}: QSA pooled blocks"
    );
    for (name, a, b) in [
        ("head KV rows", &g.kv, &w.kv),
        ("head QSA raw keys", &g.raw_keys, &w.raw_keys),
        ("head QSA pooled blocks", &g.pooled, &w.pooled),
    ] {
        assert_eq!(first_diff(a, b), None, "{what}: {name} differ at that byte");
    }
}

/// The chunked speculative prefill (`prefill_chunk_priming_drafter`) runs
/// the trunk's default chunked arms and primes the head once per
/// micro-batch. On the exact arms it must leave exactly what the token walk
/// leaves. On the default arms the matrix-unit routed pair is KL-bounded
/// against the walk, so the logits are held to a plain chunked prefill on
/// the same arms and the batched prime to the per-row prime over the same
/// trunk rows. Prompt lengths end on a ragged micro-batch (the protocol
/// prompt), a lone row past a chunk edge, and a lone row past one
/// micro-batch.
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn chunked_priming_matches_the_token_walk() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    assert!(
        runner.supports_chunked_drafter_prefill(),
        "the head should take the chunked prefill"
    );
    let case = PROTOCOL_CASES
        .iter()
        .find(|c| c.id == "medium-review")
        .expect("protocol has the medium case");
    let full = prompt(&tokenizer, case.content);
    let lengths = [full.len(), CHUNK + 1, 17];
    assert!(full.len() > CHUNK + 1, "the protocol prompt spans chunks");

    // The default arms, matrix-unit pair included.
    let arms = runner.qwen4_resolved_prefill_arms();
    assert_eq!(arms, (true, true, true, true), "default prefill arms");
    for &n in &lengths {
        let ids = &full[..n];
        let (plain, _) = plain_chunked(&mut runner, ids);
        let (batched, _) = chunked(&mut runner, ids);
        runner.set_mtp_batched_prime(false);
        let (per_row, _) = chunked(&mut runner, ids);
        runner.set_mtp_batched_prime(true);
        assert_eq!(
            first_diff(&batched.logits, &plain),
            None,
            "matrix-unit arms, {n} tokens: priming moved the trunk's logits"
        );
        // Every prompt position but the last, which the first draft takes.
        assert_eq!(batched.state.cursor, n - 1, "head cursor after the prime");
        assert_same(
            &format!("matrix-unit arms, {n} tokens, batched vs per-row prime"),
            &batched,
            &per_row,
        );
    }

    // The exact arms: every chunked row is `produce`'s.
    runner.set_qwen4_prefill_mma(false);
    for &n in &lengths {
        let ids = &full[..n];
        let reference = walk(&mut runner, ids);
        let (batched, _) = chunked(&mut runner, ids);
        assert_same(
            &format!("exact arms, {n} tokens, chunked prefill vs token walk"),
            &batched,
            &reference,
        );
    }
    runner.set_qwen4_prefill_mma(true);

    // Gate timings on the full prompt, head off then on, after a warm pass
    // each: not measurements (no protocol, no null run, host not checked).
    let ids = &full[..];
    for _ in 0..2 {
        let (_, plain) = plain_chunked(&mut runner, ids);
        let (_, primed) = chunked(&mut runner, ids);
        eprintln!(
            "prefill {} tokens: plain chunked {:.1} tok/s, chunked + head prime {:.1} tok/s \
             (gate timing)",
            ids.len(),
            ids.len() as f64 / plain,
            ids.len() as f64 / primed
        );
    }
}

fn greedy(max_new_tokens: u32) -> GenerationConfig {
    GenerationConfig {
        shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
        max_new_tokens,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: RateControl::default(),
    }
}

fn tokens_of(events: &[RawDecodeProgress]) -> Vec<i32> {
    events
        .iter()
        .filter_map(|e| match e {
            RawDecodeProgress::Token { id, .. } => Some(*id),
            _ => None,
        })
        .collect()
}

const CODE_PROMPT: &str = "Write a Python function that merges two sorted lists, then explain \
                           its time and space complexity.";

fn chat_prompt() -> &'static str {
    PROTOCOL_CASES
        .iter()
        .find(|c| c.id == "short-explanation")
        .expect("protocol has the short case")
        .content
}

fn plain_greedy(
    runner: &mut runtime::RealForwardRunner,
    tokenizer: &tokenizer::MfTokenizer,
    ids: &[i32],
    config: &GenerationConfig,
) -> Vec<i32> {
    let vocab = runner.vocab_size();
    let mut events = Vec::new();
    run_raw_completion_chunked(runner, tokenizer, ids, config, 4096, vocab, CHUNK, |e| {
        events.push(e)
    })
    .expect("plain chunked run");
    tokens_of(&events)
}

/// The adaptive entry on an open head takes the priced controller, whose
/// floor is a plain round. Greedy on the default (exact) verify must equal
/// plain greedy token for token at caps 2 and 3, on a prompt it drafts
/// (code) and one it mostly decodes plain (chat), and the head must end
/// level with nothing deferred. `TURBOSPARK_SPEC_STATS=1` prints the rounds
/// per depth. The matrix-unit verify (`TURBOSPARK_QWEN4_VERIFY_MMA=1`)
/// composes: its own cost table, and a run that completes (KL-bounded, so
/// agreement is reported, not asserted).
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn adaptive_greedy_equals_plain_greedy() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    let vocab = runner.vocab_size();
    let config = greedy(GENERATE);
    let exact = SpeculativeProducer::depth_costs(&runner).expect("an open head prices its rounds");
    for (label, text) in [("code", CODE_PROMPT), ("chat", chat_prompt())] {
        let ids = prompt(&tokenizer, text);
        let want = plain_greedy(&mut runner, &tokenizer, &ids, &config);
        for cap in [2usize, 3] {
            let mut events = Vec::new();
            let spec = run_raw_completion_speculative_adaptive(
                &mut runner,
                &tokenizer,
                &ids,
                &config,
                4096,
                vocab,
                cap,
                AdaptiveDepth::DEFAULT_FLOOR.min(cap),
                |e| events.push(e),
            )
            .expect("adaptive run");
            eprintln!(
                "{label} adaptive:{cap}: {} tokens, {:.2} tok/s (not a measurement)",
                spec.new_tokens,
                spec.new_tokens as f64 / spec.decode_seconds
            );
            assert_eq!(
                tokens_of(&events),
                want,
                "{label} adaptive:{cap}: adaptive greedy differs from plain greedy"
            );
            assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(0), "{label}");
            assert_eq!(
                runner.qwen4_mtp_state().expect("head open").cursor + 1,
                spec.kv_position,
                "{label} adaptive:{cap}: the head does not end one row behind the trunk"
            );
        }
    }

    runner.set_qwen4_verify_mma(true);
    let mma = SpeculativeProducer::depth_costs(&runner).expect("priced");
    assert_ne!(
        mma, exact,
        "the matrix-unit verify keeps the exact cost table"
    );
    let ids = prompt(&tokenizer, chat_prompt());
    runner.set_qwen4_verify_mma(false);
    let want = plain_greedy(&mut runner, &tokenizer, &ids, &config);
    runner.set_qwen4_verify_mma(true);
    let mut events = Vec::new();
    run_raw_completion_speculative_adaptive(
        &mut runner,
        &tokenizer,
        &ids,
        &config,
        4096,
        vocab,
        3,
        AdaptiveDepth::DEFAULT_FLOOR,
        |e| events.push(e),
    )
    .expect("adaptive matrix-unit run");
    let got = tokens_of(&events);
    let same = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    eprintln!(
        "chat adaptive:3 matrix-unit verify: {same} of {} tokens agree with plain greedy \
         before the first difference (KL-bounded arm)",
        want.len()
    );
    assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(0));
    runner.set_qwen4_verify_mma(false);
}

/// A cycled depth schedule, logging what each round committed.
struct Forced {
    depths: &'static [usize],
    at: usize,
    /// `(offered, accepted)` per observed round; `(0, 0)` a plain round.
    log: Vec<(usize, usize)>,
}

impl DepthControl for Forced {
    fn depth(&self) -> usize {
        self.depths[self.at % self.depths.len()]
    }
    fn observe(&mut self, offered: usize, accepted: usize) {
        self.log.push((offered, accepted));
        self.at += 1;
    }
    fn observe_plain(&mut self) {
        self.log.push((0, 0));
        self.at += 1;
    }
}

/// Drafting at 2, a plain stretch past the 16 rows a deferring head holds
/// (so it flushes once on its own and once before the next draft), back to
/// depth 1, then 2, a short plain stretch, 3, and single plain rounds
/// between drafting ones: every switch between plain and depths 1 to 3 in
/// one cycle.
const SCHEDULE: [usize; 33] = [
    2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 3, 0, 2, 1, 1, 0, 3,
    0,
];

/// Head rows the run wrote from a trunk residual: the prompt's, and each
/// round's row at `base - 1` (its first draft step's, or a plain round's).
/// Accepted proposals' rows come from chained draft steps, which read the
/// head's own residual, so they are never the walk's. A round the loop did
/// not observe (cut by the budget) can only be the last; its base is the
/// last pushed and its chained rows lie past it.
fn trunk_rows(prompt: usize, log: &[(usize, usize)], cursor: usize) -> Vec<usize> {
    let mut base = prompt;
    let mut rows: Vec<usize> = (0..base).collect();
    for &(_, accepted) in log {
        base += 1 + accepted;
        rows.push(base - 1);
    }
    rows.retain(|&p| p < cursor);
    rows
}

/// The depth switches on the real head. Exact arms (prefill and verify), so
/// the verify's rows equal the token walk's (`qwen4exp_verify_gate.rs`)
/// and every head row written from a trunk residual must equal the row the
/// walk (`produce` then `prime_drafter` per token) writes. Deferred (the
/// default) and eager plain rounds are both held to the walk, so to each
/// other on those rows.
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn a_forced_depth_schedule_keeps_the_head_on_the_walk() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    runner.set_qwen4_prefill_mma(false);
    // Prefix reuse on, as the C ABI (the app) opens by default: the head also
    // follows sequential `produce` calls (`mtp.rs`, "Sequential turns"),
    // which must stay a no-op inside the loop (plain rounds record first).
    runner.set_prefix_reuse(true);
    let vocab = runner.vocab_size();
    let config = greedy(GENERATE);
    let ids = prompt(&tokenizer, CODE_PROMPT);
    let n = ids.len();
    let want = plain_greedy(&mut runner, &tokenizer, &ids, &config);

    for defer in [true, false] {
        let what = if defer { "deferred" } else { "eager" };
        runner
            .set_qwen4_mtp_defer(defer)
            .expect("set the plain-round mode");
        let mut forced = Forced {
            depths: &SCHEDULE,
            at: 0,
            log: Vec::new(),
        };
        let mut events = Vec::new();
        let result = run_raw_completion_speculative_with_depth(
            &mut runner,
            &tokenizer,
            &ids,
            &config,
            4096,
            vocab,
            3,
            &mut forced,
            |e| events.push(e),
        )
        .expect("scheduled run");
        assert_eq!(
            tokens_of(&events),
            want,
            "{what}: the scheduled run differs from plain greedy"
        );
        assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(0), "{what}");
        let plain = forced.log.iter().filter(|r| r.0 == 0).count();
        let mut per_depth = [0usize; 4];
        for &(offered, _) in &forced.log {
            per_depth[offered] += 1;
        }
        assert!(
            per_depth[1] > 0 && per_depth[2] > 0 && per_depth[3] > 0 && plain > 30,
            "{what}: the schedule did not run every depth: {per_depth:?}"
        );
        // Every switch the schedule names happened: plain to each depth
        // and each depth to plain.
        for d in 1..=3 {
            assert!(
                forced.log.windows(2).any(|w| w[0].0 == 0 && w[1].0 == d),
                "{what}: never climbed from plain to {d}"
            );
        }

        let run_head = runner.qwen4_mtp_state().expect("head open");
        let run_trunk = runner.qwen4_recurrent_state().expect("qwen4_exp");
        let kv_ids = result.kv_backed_token_ids.clone();
        assert_eq!(
            run_head.cursor + 1,
            kv_ids.len(),
            "{what}: the head does not end one row behind the trunk"
        );

        // The walk over the same committed stream.
        runner.reset();
        let mut logits = vec![LogitValue::from_f32(0.0); vocab];
        for i in 0..kv_ids.len() {
            runner.produce(kv_ids[i], i, &mut logits).expect("walk");
            if i + 1 < kv_ids.len() {
                SpeculativeProducer::prime_drafter(&mut runner, kv_ids[i + 1], i)
                    .expect("walk prime");
            }
        }
        let walk_head = runner.qwen4_mtp_state().expect("head open");
        assert_eq!(walk_head.cursor, run_head.cursor, "{what}: head cursor");
        // Field by field, so a failure names what moved. `wide_x` row 0 is
        // the residual the next draft (or a continued turn's heal) reads.
        let walk_trunk = runner.qwen4_recurrent_state().expect("qwen4_exp");
        for (name, same) in [
            ("position", walk_trunk.position == run_trunk.position),
            ("GDN state", walk_trunk.gdn == run_trunk.gdn),
            ("PLE tail", walk_trunk.ple_tail == run_trunk.ple_tail),
            ("n-gram context", walk_trunk.ngram == run_trunk.ngram),
            ("QSA pooled blocks", walk_trunk.qsa == run_trunk.qsa),
            ("wide_x row 0", walk_trunk.wide_row0 == run_trunk.wide_row0),
        ] {
            assert!(same, "{what}: the trunk's {name} is not the walk's");
        }
        let rows = trunk_rows(n, &forced.log, run_head.cursor);
        let kv_row = run_head.kv.len() / run_head.cursor;
        let key_row = run_head.raw_keys.len() / run_head.cursor;
        for &p in &rows {
            assert_eq!(
                first_diff(
                    &run_head.kv[p * kv_row..(p + 1) * kv_row],
                    &walk_head.kv[p * kv_row..(p + 1) * kv_row]
                ),
                None,
                "{what}: head KV row {p} is not the walk's"
            );
            assert_eq!(
                first_diff(
                    &run_head.raw_keys[p * key_row..(p + 1) * key_row],
                    &walk_head.raw_keys[p * key_row..(p + 1) * key_row]
                ),
                None,
                "{what}: head QSA raw key {p} is not the walk's"
            );
        }
        eprintln!(
            "{what}: {} rounds (plain {plain}, depth 1/2/3 {}/{}/{}), {} of {} head rows \
             checked against the walk",
            forced.log.len(),
            per_depth[1],
            per_depth[2],
            per_depth[3],
            rows.len(),
            run_head.cursor
        );
    }
    runner
        .set_qwen4_mtp_defer(true)
        .expect("restore the default");
    runner.set_qwen4_prefill_mma(true);
}

/// A turn decoded by the SEQUENTIAL loops with the head open (a
/// rate-controlled app turn, a caller that decodes plainly) must leave the
/// head level for the next turn: one row behind the trunk once its deferred
/// rows are written (`families/qwen4/mtp.rs`, "Sequential turns"). Before
/// that, the next turn found the head behind by the whole turn and
/// re-prefilled the conversation.
///
/// Exact arms (prefill and verify), so every head row of a sequential turn
/// comes from a trunk residual that equals the token walk's, and the healed
/// head must equal, byte for byte, the walk's priming of the same rows. The
/// protocol prompt spans a chunk edge (the row the next chunk owes) and the
/// decode passes the 16 rows a deferring head holds (catch-ups inside the
/// turn, rows still pending at its end). Then a rewind that drops deferred
/// rows leaves the head behind, and reuse must refuse rather than accept it.
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn a_sequential_turn_keeps_the_head_level_for_the_next_turn() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    runner.set_prefix_reuse(true);
    runner.set_qwen4_prefill_mma(false);
    let vocab = runner.vocab_size();
    let case = PROTOCOL_CASES
        .iter()
        .find(|c| c.id == "medium-review")
        .expect("protocol has the medium case");
    let first = prompt(&tokenizer, case.content);
    assert!(first.len() > CHUNK, "the protocol prompt spans chunks");
    let turn1 = greedy(40);
    let turn2 = greedy(24);

    for chunked in [true, false] {
        let what = if chunked {
            "chunked loop"
        } else {
            "token-walk loop"
        };
        let mut events = Vec::new();
        let seq = if chunked {
            run_raw_completion_chunked(
                &mut runner,
                &tokenizer,
                &first,
                &turn1,
                4096,
                vocab,
                CHUNK,
                |e| events.push(e),
            )
        } else {
            run_raw_completion(&mut runner, &tokenizer, &first, &turn1, 4096, vocab, |e| {
                events.push(e)
            })
        }
        .expect("sequential turn");
        let head = runner.qwen4_mtp_state().expect("head open").cursor;
        let deferred = runner.qwen4_mtp_deferred_rows().expect("head open");
        assert_eq!(
            head + deferred + 1,
            seq.kv_position,
            "{what}: the head (with {deferred} deferred rows) does not end one row behind the \
             trunk"
        );
        assert!(deferred > 0, "{what}: no rows left for the reuse to write");

        let mut next = first.clone();
        next.extend(tokens_of(&events));
        next.extend(tokenizer.encode("\nNow say that again in one sentence.", false));
        let keep = runner.try_reuse_prefix(&next);
        assert!(
            keep > first.len(),
            "{what}: the next turn should reuse the first turn and its reply, got {keep}"
        );
        assert_eq!(keep, seq.kv_position, "{what}: reuse point");
        assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(0), "{what}");
        let healed = runner.qwen4_mtp_state().expect("head open");
        assert_eq!(healed.cursor, keep, "{what}: head cursor after the heal");

        // The next turn speculates from the healed head (it is level, so the
        // loop's own reuse takes the whole prefix) and stays lossless.
        let mut spec_events = Vec::new();
        let spec = run_raw_completion_speculative(
            &mut runner,
            &tokenizer,
            &next,
            &turn2,
            4096,
            vocab,
            2,
            |e| spec_events.push(e),
        )
        .expect("speculative next turn");
        assert_eq!(spec.reused_prefix_tokens, keep, "{what}: speculative reuse");
        let want = plain_greedy(&mut runner, &tokenizer, &next, &turn2);
        assert_eq!(
            tokens_of(&spec_events),
            want,
            "{what}: the next turn differs from plain greedy"
        );

        // The reference: the token walk primes the same rows, row `keep - 1`
        // with the next turn's first new token.
        runner.reset();
        let mut logits = vec![LogitValue::from_f32(0.0); vocab];
        for i in 0..keep {
            runner.produce(next[i], i, &mut logits).expect("walk");
            SpeculativeProducer::prime_drafter(&mut runner, next[i + 1], i).expect("walk prime");
        }
        let walk = runner.qwen4_mtp_state().expect("head open");
        assert_state_same(
            &format!("{what}: healed head vs the token walk's priming"),
            &healed,
            &walk,
        );
        eprintln!(
            "{what}: turn 1 {} tokens, head level with {deferred} rows deferred, next turn \
             reused {keep} of {}",
            seq.new_tokens,
            next.len()
        );

        if chunked {
            // Plain steps past the level head defer rows again; a rewind
            // drops the deferred tail first, then written rows. The head is
            // then behind by two, which reuse must refuse.
            for (i, &token) in next.iter().enumerate().skip(keep).take(4) {
                runner.produce(token, i, &mut logits).expect("decode");
            }
            assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(3));
            runner
                .rewind_drafter(keep + 2)
                .expect("rewind into the deferred rows");
            assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(2));
            assert_eq!(runner.qwen4_mtp_state().expect("head").cursor, keep);
            runner
                .rewind_drafter(keep - 1)
                .expect("rewind past the deferred rows");
            assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(0));
            assert_eq!(runner.qwen4_mtp_state().expect("head").cursor, keep - 1);
            let mut later = next[..keep + 4].to_vec();
            later.extend(tokenizer.encode(" And once more.", false));
            assert_eq!(
                runner.try_reuse_prefix(&later),
                0,
                "a head two rows behind must not be reused"
            );
        }
    }
    runner.set_qwen4_prefill_mma(true);
}

/// A SAMPLED speculative turn (rejection sampling against the head's
/// distribution, the app's ordinary chat turn since the C ABI speculates
/// sampled turns on the step drafter) ends with the head one row behind the
/// trunk, and the next turn reuses the prefix. A fixed seed reproduces the
/// turn, and on the exact arms the reused trunk must decode the next turn as
/// plain greedy does.
#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn a_sampled_speculative_turn_reuses_the_prefix() {
    let Some((mut runner, tokenizer)) = open() else {
        eprintln!("qwen4exp_mtp_gate: no install; skipping");
        return;
    };
    runner.set_prefix_reuse(true);
    runner.set_qwen4_prefill_mma(false);
    let vocab = runner.vocab_size();
    let sampled = GenerationConfig {
        shaping: ShapingConfig::new(0.7, 0, None, 1.0, Some(7)).unwrap(),
        max_new_tokens: 32,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: RateControl::default(),
    };
    let first = prompt(&tokenizer, "List three prime numbers.");
    let spec_run = |runner: &mut runtime::RealForwardRunner, ids: &[i32], config| {
        let mut events = Vec::new();
        let result =
            run_raw_completion_speculative(runner, &tokenizer, ids, config, 4096, vocab, 2, |e| {
                events.push(e)
            })
            .expect("speculative turn");
        (tokens_of(&events), result)
    };
    let (again, _) = spec_run(&mut runner, &first, &sampled);
    let (turn, result) = spec_run(&mut runner, &first, &sampled);
    assert_eq!(result.reused_prefix_tokens, 0, "the repeat re-prefills");
    assert_eq!(turn, again, "a seeded sampled turn is reproducible");
    assert_eq!(runner.qwen4_mtp_deferred_rows(), Some(0));
    assert_eq!(
        runner.qwen4_mtp_state().expect("head open").cursor + 1,
        result.kv_position,
        "the head does not end one row behind the trunk"
    );

    let mut next = first.clone();
    next.extend(&turn);
    next.extend(tokenizer.encode("\nThree more, please.", false));
    let keep = runner.try_reuse_prefix(&next);
    assert!(
        keep > first.len(),
        "the next turn should reuse the sampled turn, got {keep}"
    );
    assert_eq!(keep, result.kv_position, "reuse point");
    assert_eq!(runner.qwen4_mtp_state().expect("head open").cursor, keep);

    let config = greedy(24);
    let (continued, result) = spec_run(&mut runner, &next, &config);
    assert_eq!(result.reused_prefix_tokens, keep, "speculative reuse");
    assert_eq!(
        continued,
        plain_greedy(&mut runner, &tokenizer, &next, &config),
        "the next turn differs from plain greedy"
    );
    eprintln!(
        "sampled turn: {} tokens; next turn reused {keep} of {}",
        turn.len(),
        next.len()
    );
    runner.set_qwen4_prefill_mma(true);
}
