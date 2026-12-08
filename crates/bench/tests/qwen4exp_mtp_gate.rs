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
//!
//! ```sh
//! TURBOSPARK_QWEN4EXP_MTP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl-mtp.gturbo \
//!   cargo test --release -p turbospark-bench --test qwen4exp_mtp_gate -- --ignored --nocapture
//! ```

use foundation::LogitValue;
use runtime::{
    run_raw_completion_chunked, run_raw_completion_speculative, ChunkedPrefillRunner,
    GenerationConfig, LogitProducer, Qwen4MtpState, RateControl, RawDecodeProgress,
    SpeculativeProducer,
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
    let (runner, tokenizer) = open_model_runner_speculative(
        &dir,
        SLOTS,
        runtime::DraftPolicies::mtp(runtime::MtpDraftPolicy::Fixed(DEPTH)),
    )
    .expect("install opens with its head");
    assert!(runner.mtp_draft_depth() > 0, "the head did not open");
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
    let (g, w) = (&got.state, &want.state);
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
