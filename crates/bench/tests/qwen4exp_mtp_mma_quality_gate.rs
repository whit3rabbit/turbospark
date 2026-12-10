#![cfg(target_os = "macos")]
//! Quality of the qwen4_exp speculative loop with the MTP head at depth 2
//! and the matrix-unit verify (the default since 2026-12-09 by user decision,
//! docs/QWEN4_EXP.md; `TURBOSPARK_QWEN4_VERIFY_MMA=0` is exact), on a real
//! install with a grafted head. Measured before that default decision.
//!
//! `qwen4exp_verify_mma_kl_gate.rs` holds the matrix-unit verify to the
//! family's bound on hand-built blocks over an exact prefill. This gate reads
//! what the shipped loop does with it: `run_raw_completion_speculative` at
//! block 2, its chunked priming prefill on the default (matrix-unit) arms,
//! its rollbacks and per-row restores, all on the loop's own history.
//!
//! - `spec_loop_mma_verify_rows_stay_within_the_kl_bound`: the verify row
//!   behind every committed token, read through a recording wrapper around
//!   the runner ([`Tap`]), against the token walk (`produce` from position
//!   0, the exact path) over the same history. Floor: the same walk with
//!   `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` in a child process, the floor
//!   both existing matrix-unit gates use (the shipped GQA-shared decode
//!   attention against the barrier kernel). Bounds: the family's, pooled
//!   median and p90 KL at most QUANTILE_HEADROOM x the floor's, pooled top-1
//!   at most TOP1_SLACK rows below it. Never widened. Reported beside it,
//!   not bounded: the shipped plain path (chunked matrix-unit prefill, then
//!   `produce`) against the walk, and the verify rows against that path.
//!   Controls: the wrapper leaves the tokens unchanged; an exact-verify run
//!   commits plain chunked greedy's tokens and its rows equal the plain
//!   loop's bit for bit; every candidate row was fed the committed history.
//!
//!   FAILS as of 2026-12-09 (Apple M4 Max, nine prompts, 1,143 rows) on
//!   top-1 alone: 1,111 against the floor's 1,119, slack 1; median 0.95x and
//!   p90 1.41x are within bounds. The shipped plain path (1,112) misses the
//!   same top-1 bound on these rows. Recorded in docs/QWEN4_EXP.md; the bound
//!   is not to be widened to pass it.
//! - `quality_gate_with_mtp_depth_2_on_and_off`: the 35B-A3B quality gate's
//!   corpus (`quality_common`) off (no head: token walk and chunked plain)
//!   and on (head at depth 2: exact and matrix-unit verify). Perplexity of
//!   the reference answer, greedy and sampled digests after a discarded
//!   warmup. Asserts determinism, the exact controls, and the matrix-unit
//!   perplexity within the gate's PERPLEXITY_REL_TOLERANCE of chunked plain.
//!
//! One model per process: run each test alone.
//!
//!   TURBOSPARK_QWEN4EXP_MTP_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl-mtp.gturbo \
//!     cargo test --release -p turbospark-bench --test qwen4exp_mtp_mma_quality_gate \
//!     -- --ignored --nocapture --test-threads=1 --exact <test>
//!
//! `QWEN4_MTP_KL_PROMPTS=N` runs the KL gate on the first N prompts only,
//! and `QWEN4_MTP_KL_PROMPTS=reasoning,code` on the named ones (mutation
//! checks); a verdict needs all of them.

mod quality_common;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use foundation::{LogitValue, TokenId};
use runtime::{
    run_raw_completion, run_raw_completion_chunked, run_raw_completion_speculative,
    ChunkedPrefillRunner, DepthCosts, DflashTreeNode, DraftPolicies, GenerationConfig,
    LogitProducer, MtpDraftPolicy, RawDecodeProgress, RealForwardRunner, SpeculativeProducer,
};
use selection::ShapingConfig;
use tokenizer::{Message, MfTokenizer, Role};
use turbospark_bench::protocol::{
    PROTOCOL_CASES, PROTOCOL_EXPERT_CACHE_SLOTS, PROTOCOL_TEMPERATURE, PROTOCOL_TOP_K,
    PROTOCOL_TOP_P,
};
use turbospark_bench::real_model::{open_model_runner_with_context, protocol_parameters};

/// The family's bound (`qwen4exp_prefill_mma_kl_gate.rs`,
/// `qwen4exp_verify_mma_kl_gate.rs`).
const QUANTILE_HEADROOM: f64 = 2.0;
const TOP1_SLACK: usize = 1;
/// `~mtp:2`, `--speculative 2`.
const DEPTH: usize = 2;
/// The sweeps' decode length.
const DECODE: u32 = 128;
/// The sweeps' `@64/streamed`.
const SLOTS: usize = 64;
/// long-synthesis ran at `--context 8192` in the sweeps.
const MAX_CONTEXT: u32 = 8192;
const CHUNK: usize = foundation::DEFAULT_CHUNK_SIZE as usize;
/// The raw fixture prompts' length, as in `qwen4exp_verify_mma_kl_gate.rs`.
const FIXTURE_LEN: usize = 512;
/// `quality_common`'s digest length.
const DIGEST_MAX_NEW: u32 = 256;

enum Source {
    /// A frozen protocol case through the chat template.
    Protocol(&'static str),
    /// A tslab `messages:` workload (`crates/lab/workloads`) through the chat
    /// template.
    Messages(&'static str),
    /// A KL fixture (`crates/runtime/tests/fixtures/inkling2_kl`), raw text,
    /// truncated to FIXTURE_LEN tokens.
    Fixture(&'static str),
}

/// The five sweep workloads first, then the earlier verify gate's four.
const SOURCES: &[(&str, Source)] = &[
    ("chat", Source::Protocol("short-explanation")),
    ("reasoning", Source::Messages("reasoning.messages.json")),
    ("long-synthesis", Source::Protocol("long-synthesis")),
    ("code", Source::Messages("code.messages.json")),
    ("medium-review", Source::Protocol("medium-review")),
    ("prose-notes", Source::Fixture("prose_inkling2_notes.txt")),
    ("prose-lamq", Source::Fixture("prose_lamq.txt")),
    (
        "code-rust",
        Source::Fixture("code_inkling2_reference.rs.txt"),
    ),
    ("code-metal", Source::Fixture("code_moe_shader.metal.txt")),
];

fn install_dir() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os("TURBOSPARK_QWEN4EXP_MTP_INSTALL_DIR") {
        return Some(dir.into());
    }
    let default = PathBuf::from(std::env::var_os("HOME")?)
        .join(".turbospark/models/text/qwen4-35b-a3b-q4kxl-mtp.gturbo");
    default.exists().then_some(default)
}

fn open_with_head(dir: &Path, slots: usize, max_context: u32) -> (RealForwardRunner, MfTokenizer) {
    let arch = repack::peek_manifest_arch(dir).expect("manifest");
    let tokenizer = MfTokenizer::load_from_dir(dir).expect("tokenizer");
    let mut runner = RealForwardRunner::open_with_options_and_speculation(
        dir,
        arch,
        max_context as usize,
        slots,
        DraftPolicies::mtp(MtpDraftPolicy::Fixed(DEPTH)),
    )
    .expect("install opens with its head");
    assert_eq!(runner.mtp_draft_depth(), DEPTH, "the head did not open");
    // Pinned, not inherited from the default: this gate measures the
    // matrix-unit verify, and each test flips to exact where it compares.
    runner.set_qwen4_verify_mma(true);
    (runner, tokenizer)
}

fn prompt_ids(tokenizer: &MfTokenizer, source: &Source) -> Vec<i32> {
    let templated = |messages: &[Message]| -> Vec<i32> {
        let rendered = tokenizer
            .apply_chat_template(messages)
            .expect("chat template renders");
        tokenizer.encode(&rendered, false)
    };
    match source {
        Source::Protocol(id) => {
            let case = PROTOCOL_CASES
                .iter()
                .find(|c| c.id == *id)
                .expect("protocol case");
            templated(&[Message::new(Role::User, case.content)])
        }
        Source::Messages(name) => {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../lab/workloads")
                .join(name);
            let text = std::fs::read_to_string(&path).expect("workload");
            let rows: Vec<serde_json::Value> = serde_json::from_str(&text).expect("messages");
            let messages: Vec<Message> = rows
                .iter()
                .map(|row| {
                    assert_eq!(row["role"], "user", "{name}: only user turns are expected");
                    Message::new(Role::User, row["content"].as_str().expect("content"))
                })
                .collect();
            templated(&messages)
        }
        Source::Fixture(name) => {
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../runtime/tests/fixtures/inkling2_kl")
                .join(name);
            let text = std::fs::read_to_string(path).expect("fixture");
            let mut ids = tokenizer.encode(&text, false);
            assert!(ids.len() >= FIXTURE_LEN, "{name}: {} tokens", ids.len());
            ids.truncate(FIXTURE_LEN);
            ids
        }
    }
}

fn greedy_config(max_new_tokens: u32) -> GenerationConfig {
    GenerationConfig {
        shaping: ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
        max_new_tokens,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: Default::default(),
    }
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

fn nll(row: &[LogitValue], target: i32) -> f64 {
    -log_softmax(row)[target as usize]
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

fn same_bits(a: &[LogitValue], b: &[LogitValue]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// One logits row a pass wrote, keyed (in [`Tap::rows`]) by the position of
/// its input token.
struct Row {
    /// The position of `feed[0]`.
    base: usize,
    /// What the pass fed from `base` through this row's own input.
    feed: Vec<i32>,
    logits: Vec<LogitValue>,
}

/// A recording wrapper around the runner. Every trait method delegates
/// (UFCS, so an inherent method of the same name is never picked up), and
/// every logits row a decode pass writes (verify, produce, plain round, the
/// last prefill chunk) is kept by input position. A later write replaces an
/// earlier one, so after a run the row at each committed position is the
/// last one the loop computed there: the one it committed from.
struct Tap<'a> {
    inner: &'a mut RealForwardRunner,
    vocab: usize,
    rows: HashMap<usize, Row>,
    verifies: usize,
}

impl<'a> Tap<'a> {
    fn new(inner: &'a mut RealForwardRunner) -> Self {
        let vocab = inner.vocab_size();
        Self {
            inner,
            vocab,
            rows: HashMap::new(),
            verifies: 0,
        }
    }

    /// One row per fed token.
    fn keep(&mut self, base: usize, feed: &[i32], logits: &[LogitValue]) {
        for i in 0..feed.len() {
            self.rows.insert(
                base + i,
                Row {
                    base,
                    feed: feed[..=i].to_vec(),
                    logits: logits[i * self.vocab..(i + 1) * self.vocab].to_vec(),
                },
            );
        }
    }

    /// A prefill chunk: one row, for its last token.
    fn keep_last(&mut self, base: usize, feed: &[i32], logits: &[LogitValue]) {
        self.rows.insert(
            base + feed.len() - 1,
            Row {
                base,
                feed: feed.to_vec(),
                logits: logits.to_vec(),
            },
        );
    }
}

impl LogitProducer for Tap<'_> {
    fn reset(&mut self) {
        <RealForwardRunner as LogitProducer>::reset(self.inner)
    }

    fn try_reuse_prefix(&mut self, prompt_ids: &[TokenId]) -> usize {
        <RealForwardRunner as LogitProducer>::try_reuse_prefix(self.inner, prompt_ids)
    }

    fn session_slot_evicted(&self) -> bool {
        <RealForwardRunner as LogitProducer>::session_slot_evicted(self.inner)
    }

    fn turn_snapshot_position(&self, prompt_ids: &[TokenId], reused: usize) -> Option<usize> {
        <RealForwardRunner as LogitProducer>::turn_snapshot_position(self.inner, prompt_ids, reused)
    }

    fn take_turn_snapshot(&mut self, position: usize) {
        <RealForwardRunner as LogitProducer>::take_turn_snapshot(self.inner, position)
    }

    fn produce(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        <RealForwardRunner as LogitProducer>::produce(self.inner, token, position, logits)?;
        self.keep(position, &[token], logits);
        Ok(())
    }

    fn produce_prefill(
        &mut self,
        token: i32,
        position: usize,
        scratch: &mut [LogitValue],
    ) -> Result<(), String> {
        <RealForwardRunner as LogitProducer>::produce_prefill(self.inner, token, position, scratch)
    }
}

impl ChunkedPrefillRunner for Tap<'_> {
    fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        <RealForwardRunner as ChunkedPrefillRunner>::prefill_chunk(
            self.inner,
            tokens,
            start_position,
            logits,
        )?;
        self.keep_last(start_position, tokens, logits);
        Ok(())
    }

    fn prefill_chunk_with_status(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        is_final_prompt_chunk: bool,
    ) -> Result<(), String> {
        <RealForwardRunner as ChunkedPrefillRunner>::prefill_chunk_with_status(
            self.inner,
            tokens,
            start_position,
            logits,
            is_final_prompt_chunk,
        )?;
        if is_final_prompt_chunk {
            self.keep_last(start_position, tokens, logits);
        }
        Ok(())
    }
}

type Spec = RealForwardRunner;

impl SpeculativeProducer for Tap<'_> {
    type Checkpoint = <Spec as SpeculativeProducer>::Checkpoint;

    fn expert_counters(&self) -> Option<(u64, u64)> {
        <Spec as SpeculativeProducer>::expert_counters(self.inner)
    }

    fn prime_drafter(&mut self, next: TokenId, position: usize) -> Result<(), String> {
        <Spec as SpeculativeProducer>::prime_drafter(self.inner, next, position)
    }

    fn depth_costs(&self) -> Option<DepthCosts> {
        <Spec as SpeculativeProducer>::depth_costs(self.inner)
    }

    fn plain_step(
        &mut self,
        token: TokenId,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::plain_step(self.inner, token, position, logits)?;
        self.keep(position, &[token], logits);
        Ok(())
    }

    fn sync_drafter(&mut self) -> Result<(), String> {
        <Spec as SpeculativeProducer>::sync_drafter(self.inner)
    }

    fn supports_chunked_drafter_prefill(&self) -> bool {
        <Spec as SpeculativeProducer>::supports_chunked_drafter_prefill(self.inner)
    }

    fn drafter_prefill_chunk(&self) -> usize {
        <Spec as SpeculativeProducer>::drafter_prefill_chunk(self.inner)
    }

    fn prefill_chunk_priming_drafter(
        &mut self,
        tokens: &[TokenId],
        start_position: usize,
        logits: &mut [LogitValue],
        next_token: Option<TokenId>,
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::prefill_chunk_priming_drafter(
            self.inner,
            tokens,
            start_position,
            logits,
            next_token,
        )?;
        if next_token.is_none() {
            self.keep_last(start_position, tokens, logits);
        }
        Ok(())
    }

    fn draft_step(
        &mut self,
        token: TokenId,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::draft_step(self.inner, token, position, logits)
    }

    fn drafts_block_passes(&self) -> bool {
        <Spec as SpeculativeProducer>::drafts_block_passes(self.inner)
    }

    fn draft_may_cut(&self) -> bool {
        <Spec as SpeculativeProducer>::draft_may_cut(self.inner)
    }

    fn copy_draft_max(&self) -> usize {
        <Spec as SpeculativeProducer>::copy_draft_max(self.inner)
    }

    fn skip_drafter_round(&mut self, base: usize) -> Result<(), String> {
        <Spec as SpeculativeProducer>::skip_drafter_round(self.inner, base)
    }

    fn draft_block(
        &mut self,
        anchor: TokenId,
        base: usize,
        block: usize,
        proposals: &mut Vec<TokenId>,
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::draft_block(self.inner, anchor, base, block, proposals)
    }

    fn tree_nodes(&self) -> Option<usize> {
        <Spec as SpeculativeProducer>::tree_nodes(self.inner)
    }

    fn draft_tree(
        &mut self,
        anchor: TokenId,
        base: usize,
        nodes: usize,
        tree: &mut Vec<DflashTreeNode>,
        tokens: &mut Vec<TokenId>,
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::draft_tree(self.inner, anchor, base, nodes, tree, tokens)
    }

    fn verify_tree(
        &mut self,
        feed: &[TokenId],
        parent: &[i32],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        // qwen4_exp verifies chains only (`tree_nodes` is None); a tree row
        // is not a chain row, so it is not kept.
        <Spec as SpeculativeProducer>::verify_tree(self.inner, feed, parent, base, logits)
    }

    fn compact_tree(&mut self, base: usize, path: &[u32]) -> Result<(), String> {
        <Spec as SpeculativeProducer>::compact_tree(self.inner, base, path)
    }

    fn rewind_drafter(&mut self, position: usize) -> Result<(), String> {
        <Spec as SpeculativeProducer>::rewind_drafter(self.inner, position)
    }

    fn checkpoint(&mut self) -> Self::Checkpoint {
        <Spec as SpeculativeProducer>::checkpoint(self.inner)
    }

    fn rollback(&mut self, point: &Self::Checkpoint) {
        <Spec as SpeculativeProducer>::rollback(self.inner, point)
    }

    fn supports_headless_prefill(&self) -> bool {
        <Spec as SpeculativeProducer>::supports_headless_prefill(self.inner)
    }

    fn record_committed(&mut self, tokens: &[TokenId], pos0: usize) {
        <Spec as SpeculativeProducer>::record_committed(self.inner, tokens, pos0)
    }

    fn commit_pending(&mut self, keep_rows: usize) -> Result<(), String> {
        <Spec as SpeculativeProducer>::commit_pending(self.inner, keep_rows)
    }

    fn discard_pending(&mut self) {
        <Spec as SpeculativeProducer>::discard_pending(self.inner)
    }

    fn supports_retaining_rollback(&self) -> bool {
        <Spec as SpeculativeProducer>::supports_retaining_rollback(self.inner)
    }

    fn rollback_retaining(
        &mut self,
        point: &Self::Checkpoint,
        keep_rows: usize,
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::rollback_retaining(self.inner, point, keep_rows)
    }

    fn verify(
        &mut self,
        feed: &[TokenId],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        <Spec as SpeculativeProducer>::verify(self.inner, feed, base, logits)?;
        self.verifies += 1;
        self.keep(base, feed, logits);
        Ok(())
    }
}

struct Run {
    stream: Vec<i32>,
    rows: HashMap<usize, Row>,
    verifies: usize,
    decode_tok_s: f64,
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

/// The shipped speculative loop at block DEPTH, greedy, recorded.
fn spec_run(runner: &mut RealForwardRunner, tokenizer: &MfTokenizer, ids: &[i32]) -> Run {
    let vocab = runner.vocab_size();
    let mut tap = Tap::new(runner);
    let mut events = Vec::new();
    let result = run_raw_completion_speculative(
        &mut tap,
        tokenizer,
        ids,
        &greedy_config(DECODE),
        MAX_CONTEXT,
        vocab,
        DEPTH,
        |e| events.push(e),
    )
    .expect("speculative run");
    Run {
        stream: tokens_of(&events),
        rows: tap.rows,
        verifies: tap.verifies,
        decode_tok_s: result.new_tokens as f64 / result.decode_seconds,
    }
}

/// The same loop with no wrapper: the wrapper must not move a token.
fn spec_run_untapped(
    runner: &mut RealForwardRunner,
    tokenizer: &MfTokenizer,
    ids: &[i32],
) -> Vec<i32> {
    let vocab = runner.vocab_size();
    let mut events = Vec::new();
    run_raw_completion_speculative(
        runner,
        tokenizer,
        ids,
        &greedy_config(DECODE),
        MAX_CONTEXT,
        vocab,
        DEPTH,
        |e| events.push(e),
    )
    .expect("speculative run");
    tokens_of(&events)
}

/// The shipped plain loop (`run_raw_completion_chunked`), greedy, recorded.
fn plain_run(runner: &mut RealForwardRunner, tokenizer: &MfTokenizer, ids: &[i32]) -> Run {
    let vocab = runner.vocab_size();
    let mut tap = Tap::new(runner);
    let mut events = Vec::new();
    let result = run_raw_completion_chunked(
        &mut tap,
        tokenizer,
        ids,
        &greedy_config(DECODE),
        MAX_CONTEXT,
        vocab,
        CHUNK,
        |e| events.push(e),
    )
    .expect("plain chunked run");
    Run {
        stream: tokens_of(&events),
        rows: tap.rows,
        verifies: tap.verifies,
        decode_tok_s: result.new_tokens as f64 / result.decode_seconds,
    }
}

/// The rows a run committed from, for input positions `from..to` of `seq`
/// (prompt plus committed stream). Each must exist, must have been fed
/// exactly `seq` from its base, and must choose `seq[p + 1]` (greedy).
fn committed_rows(
    rows: &HashMap<usize, Row>,
    seq: &[i32],
    from: usize,
    to: usize,
    label: &str,
) -> Vec<Vec<LogitValue>> {
    (from..to)
        .map(|p| {
            let row = rows
                .get(&p)
                .unwrap_or_else(|| panic!("{label}: no row at position {p}"));
            assert_eq!(row.base + row.feed.len() - 1, p, "{label}: row at {p}");
            assert_eq!(
                &seq[row.base..=p],
                &row.feed[..],
                "{label}: the row at {p} was fed another history"
            );
            let max = row
                .logits
                .iter()
                .map(|v| v.to_f32())
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(
                row.logits[seq[p + 1] as usize].to_f32(),
                max,
                "{label}: the row at {p} does not choose the committed token"
            );
            row.logits.clone()
        })
        .collect()
}

/// `ids` one token at a time, then `forced` teacher-forced: the last prompt
/// row and one row per forced token.
fn sequential(runner: &mut RealForwardRunner, ids: &[i32], forced: &[i32]) -> Vec<Vec<LogitValue>> {
    <RealForwardRunner as LogitProducer>::reset(runner);
    let mut row = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    for (pos, &id) in ids.iter().enumerate() {
        <RealForwardRunner as LogitProducer>::produce(runner, id, pos, &mut row).expect("produce");
    }
    let mut rows = vec![row.clone()];
    for (i, &t) in forced.iter().enumerate() {
        <RealForwardRunner as LogitProducer>::produce(runner, t, ids.len() + i, &mut row)
            .expect("decode");
        rows.push(row.clone());
    }
    rows
}

/// The shipped plain path: the prompt through the chunked prefill on the
/// default arms, then `forced` through `produce`. Same row layout as
/// [`sequential`].
fn chunked_then_forced(
    runner: &mut RealForwardRunner,
    ids: &[i32],
    forced: &[i32],
) -> Vec<Vec<LogitValue>> {
    <RealForwardRunner as LogitProducer>::reset(runner);
    let mut row = vec![LogitValue::from_f32(0.0); runner.vocab_size()];
    let mut at = 0;
    while at < ids.len() {
        let end = (at + CHUNK).min(ids.len());
        <RealForwardRunner as ChunkedPrefillRunner>::prefill_chunk_with_status(
            runner,
            &ids[at..end],
            at,
            &mut row,
            end == ids.len(),
        )
        .expect("prefill_chunk");
        at = end;
    }
    let mut rows = vec![row.clone()];
    for (i, &t) in forced.iter().enumerate() {
        <RealForwardRunner as LogitProducer>::produce(runner, t, ids.len() + i, &mut row)
            .expect("decode");
        rows.push(row.clone());
    }
    rows
}

/// The speculative loop's path with every proposal accepted: the prompt
/// through the priming prefill, then `forced` in verify rounds of DEPTH + 1
/// rows (the confirmed token and two proposals), each committed whole. Same
/// row layout as [`sequential`]. No draft steps: the head never feeds a
/// verify row.
fn verify_forced(
    runner: &mut RealForwardRunner,
    ids: &[i32],
    forced: &[i32],
) -> Vec<Vec<LogitValue>> {
    let vocab = runner.vocab_size();
    <RealForwardRunner as LogitProducer>::reset(runner);
    let mut row = vec![LogitValue::from_f32(0.0); vocab];
    let mut at = 0;
    while at < ids.len() {
        let end = (at + CHUNK).min(ids.len());
        <Spec as SpeculativeProducer>::prefill_chunk_priming_drafter(
            runner,
            &ids[at..end],
            at,
            &mut row,
            ids.get(end).copied(),
        )
        .expect("priming prefill");
        at = end;
    }
    let mut rows = vec![row];
    let mut block = vec![LogitValue::from_f32(0.0); (DEPTH + 1) * vocab];
    let mut i = 0;
    while i < forced.len() {
        let feed = &forced[i..(i + DEPTH + 1).min(forced.len())];
        let base = ids.len() + i;
        let _point = <Spec as SpeculativeProducer>::checkpoint(runner);
        <Spec as SpeculativeProducer>::verify(runner, feed, base, &mut block[..feed.len() * vocab])
            .expect("verify");
        <Spec as SpeculativeProducer>::commit_pending(runner, feed.len()).expect("commit");
        <Spec as SpeculativeProducer>::record_committed(runner, feed, base);
        for r in 0..feed.len() {
            rows.push(block[r * vocab..(r + 1) * vocab].to_vec());
        }
        i += feed.len();
    }
    rows
}

fn write_ids(path: &Path, prompts: &[(Vec<i32>, Vec<i32>)]) {
    let mut out = String::new();
    for (ids, forced) in prompts {
        let line = |v: &[i32]| v.iter().map(i32::to_string).collect::<Vec<_>>().join(",");
        out.push_str(&format!("{}\n{}\n", line(ids), line(forced)));
    }
    std::fs::write(path, out).expect("write ids");
}

fn read_ids(path: &Path) -> Vec<(Vec<i32>, Vec<i32>)> {
    let text = std::fs::read_to_string(path).expect("read ids");
    let parse = |l: &str| -> Vec<i32> {
        if l.is_empty() {
            return Vec::new();
        }
        l.split(',').map(|s| s.parse().unwrap()).collect()
    };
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
/// Runs only when the gate spawns it (`QWEN4_MTP_KL_FLOOR_DIR` set).
#[test]
#[ignore = "spawned by the KL gate"]
fn floor_rows() {
    let Some(dir) = std::env::var_os("QWEN4_MTP_KL_FLOOR_DIR").map(PathBuf::from) else {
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
    for (i, (ids, forced)) in read_ids(&dir.join("ids.txt")).iter().enumerate() {
        let rows = sequential(&mut runner, ids, forced);
        write_rows(&dir.join(format!("floor_{i}.bin")), &rows);
    }
}

/// Pooled statistics of one comparison over the decode rows.
#[derive(Default)]
struct Pool {
    kl: Vec<f64>,
    top1: usize,
}

impl Pool {
    fn add(&mut self, want: &[Vec<LogitValue>], got: &[Vec<LogitValue>]) -> (Vec<f64>, usize) {
        let k: Vec<f64> = want.iter().zip(got).map(|(w, g)| kl(w, g)).collect();
        let t = want
            .iter()
            .zip(got)
            .filter(|(w, g)| argmax(w) == argmax(g))
            .count();
        self.kl.extend(&k);
        self.top1 += t;
        (k, t)
    }

    fn line(&self) -> String {
        format!(
            "median {:.3e} p90 {:.3e} max {:.3e} top-1 {}/{}",
            quantile(&self.kl, 0.5),
            quantile(&self.kl, 0.9),
            quantile(&self.kl, 1.0),
            self.top1,
            self.kl.len()
        )
    }
}

fn describe(k: &[f64], t: usize) -> String {
    format!(
        "median {:.3e} p90 {:.3e} max {:.3e} top-1 {t}/{}",
        quantile(k, 0.5),
        quantile(k, 0.9),
        quantile(k, 1.0),
        k.len()
    )
}

#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn spec_loop_mma_verify_rows_stay_within_the_kl_bound() {
    let Some(install) = install_dir() else {
        eprintln!("qwen4exp_mtp_mma_quality_gate: no install; skipping");
        return;
    };
    for var in [
        "TURBOSPARK_ATTN_DECODE_KERNEL",
        "TURBOSPARK_QWEN4_VERIFY_MMA",
    ] {
        assert!(
            std::env::var_os(var).is_none(),
            "{var} is set: the reference runs the shipped defaults and the gate sets the verify \
             arm itself"
        );
    }
    // A count takes the first N prompts; anything else is a comma-separated
    // list of labels, so a mutation check can pick prompts that pass at HEAD.
    let selected: Vec<&(&str, Source)> = match std::env::var("QWEN4_MTP_KL_PROMPTS") {
        Err(_) => SOURCES.iter().collect(),
        Ok(v) => match v.parse::<usize>() {
            Ok(n) => SOURCES.iter().take(n).collect(),
            Err(_) => v
                .split(',')
                .map(|want| {
                    SOURCES
                        .iter()
                        .find(|(label, _)| *label == want.trim())
                        .unwrap_or_else(|| panic!("QWEN4_MTP_KL_PROMPTS: no prompt {want:?}"))
                })
                .collect(),
        },
    };
    assert!(!selected.is_empty(), "QWEN4_MTP_KL_PROMPTS selects nothing");
    if selected.len() < SOURCES.len() {
        let labels: Vec<&str> = selected.iter().map(|(label, _)| *label).collect();
        eprintln!("QWEN4_MTP_KL_PROMPTS: {labels:?}, a subset, not a verdict");
    }

    struct Case {
        label: &'static str,
        ids: Vec<i32>,
        /// The matrix-unit run's committed tokens.
        stream: Vec<i32>,
        /// Its rows at positions `ids.len() - 1 ..`: the prefill's, then one
        /// verify row per committed token after the first.
        cand: Vec<Vec<LogitValue>>,
    }

    // 1. The head open: the speculative loop as shipped, matrix-unit verify
    //    then exact verify, and the plain chunked loop.
    let (mut runner, tok) = open_with_head(&install, SLOTS, MAX_CONTEXT);
    assert!(
        runner.qwen4_resolved_prefill_arms().3,
        "the matrix-unit pair does not qualify on this install, so the verify cannot take it"
    );
    let mut cases = Vec::new();
    let mut engaged = false;
    for &(label, source) in &selected {
        let ids = prompt_ids(&tok, source);
        let l = ids.len();

        runner.set_qwen4_verify_mma(true);
        let mma = spec_run(&mut runner, &tok, &ids);
        let again = spec_run_untapped(&mut runner, &tok, &ids);
        assert_eq!(
            again, mma.stream,
            "{label}: the recorded and unrecorded matrix-unit runs committed different tokens"
        );

        runner.set_qwen4_verify_mma(false);
        let exact = spec_run(&mut runner, &tok, &ids);
        let plain = plain_run(&mut runner, &tok, &ids);
        assert_eq!(
            exact.stream, plain.stream,
            "{label}: exact-verify speculative greedy differs from plain chunked greedy"
        );
        let n_e = exact.stream.len();
        let seq_e: Vec<i32> = ids.iter().chain(&exact.stream).copied().collect();
        let rows_e = committed_rows(&exact.rows, &seq_e, l - 1, l + n_e - 1, label);
        let rows_p = committed_rows(&plain.rows, &seq_e, l - 1, l + n_e - 1, label);
        for (i, (e, p)) in rows_e.iter().zip(&rows_p).enumerate() {
            assert!(
                same_bits(e, p),
                "{label}: the exact verify's row at {} differs from the plain loop's",
                l - 1 + i
            );
        }

        let n = mma.stream.len();
        assert!(n >= 2, "{label}: {n} tokens");
        let seq: Vec<i32> = ids.iter().chain(&mma.stream).copied().collect();
        let cand = committed_rows(&mma.rows, &seq, l - 1, l + n - 1, label);
        assert!(
            same_bits(&cand[0], &rows_e[0]),
            "{label}: the two speculative prefills differ"
        );
        // Where the two streams still agree, the rows share a history, so the
        // exact verify's bits there are the candidate's unless it engaged.
        let agree = mma
            .stream
            .iter()
            .zip(&exact.stream)
            .take_while(|(a, b)| a == b)
            .count();
        for i in 1..=agree.min(n - 1).min(n_e - 1) {
            engaged |= !same_bits(&cand[i], &rows_e[i]);
        }
        eprintln!(
            "{label}: prompt {l}, mma {n} tokens in {} rounds ({:.2} committed per round, {:.1} \
             tok/s), exact {n_e} tokens in {} rounds ({:.2}, {:.1} tok/s), plain {:.1} tok/s; \
             first divergence from plain greedy {:?} (timings are not measurements)",
            mma.verifies,
            (n - 1) as f64 / mma.verifies as f64,
            mma.decode_tok_s,
            exact.verifies,
            (n_e - 1) as f64 / exact.verifies as f64,
            exact.decode_tok_s,
            plain.decode_tok_s,
            (agree < n.min(n_e)).then_some(agree),
        );
        cases.push(Case {
            label,
            ids,
            stream: mma.stream,
            cand,
        });
    }
    assert!(
        engaged,
        "the matrix-unit verify produced the exact verify's bits on every shared row: is it \
         engaged?"
    );
    drop(runner);

    // 2. No head: the token walk (reference) and the shipped plain path over
    //    each candidate history.
    let (mut runner, _) =
        open_model_runner_with_context(&install, SLOTS, MAX_CONTEXT).expect("open");
    assert!(
        runner.qwen4_resolved_prefill_arms().3,
        "the plain path must take the shipped matrix-unit prefill"
    );
    let vocab = runner.vocab_size();
    let mut walks = Vec::new();
    let mut plains = Vec::new();
    for case in &cases {
        let forced = &case.stream[..case.stream.len() - 1];
        walks.push(sequential(&mut runner, &case.ids, forced));
        plains.push(chunked_then_forced(&mut runner, &case.ids, forced));
    }
    drop(runner);

    // 3. The floor, in a child process with the barrier attention kernel.
    let dir = std::env::temp_dir().join(format!("qwen4-mtp-kl-floor-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("floor dir");
    let pairs: Vec<(Vec<i32>, Vec<i32>)> = cases
        .iter()
        .map(|c| (c.ids.clone(), c.stream[..c.stream.len() - 1].to_vec()))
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
        .env("QWEN4_MTP_KL_FLOOR_DIR", &dir)
        .env("TURBOSPARK_ATTN_DECODE_KERNEL", "barrier")
        .env("TURBOSPARK_QWEN4EXP_MTP_INSTALL_DIR", &install)
        .status()
        .expect("spawn floor");
    assert!(status.success(), "floor child failed: {status}");

    // 4. Statistics over the decode rows (row 0, the prefill's, apart).
    let (mut cand, mut floor, mut plain, mut over_plain) = (
        Pool::default(),
        Pool::default(),
        Pool::default(),
        Pool::default(),
    );
    let mut prefill_rows = Vec::new();
    let mut prefill_same = true;
    for (i, case) in cases.iter().enumerate() {
        let fl = read_rows(&dir.join(format!("floor_{i}.bin")), vocab);
        let (walk, pl) = (&walks[i], &plains[i]);
        assert_eq!(fl.len(), walk.len(), "{}: floor rows", case.label);
        assert_eq!(
            case.cand.len(),
            walk.len(),
            "{}: candidate rows",
            case.label
        );
        prefill_same &= same_bits(&case.cand[0], &pl[0]);
        prefill_rows.push((
            case.label,
            kl(&walk[0], &case.cand[0]),
            kl(&walk[0], &fl[0]),
        ));
        let (kc, tc) = cand.add(&walk[1..], &case.cand[1..]);
        let (kf, tf) = floor.add(&walk[1..], &fl[1..]);
        let (kp, tp) = plain.add(&walk[1..], &pl[1..]);
        let (ko, to) = over_plain.add(&pl[1..], &case.cand[1..]);
        eprintln!(
            "{}: {} rows\n  candidate (mma verify loop) vs walk: {}\n  floor (barrier) vs walk:   \
             {}\n  shipped plain vs walk:      {}\n  candidate vs shipped plain: {}",
            case.label,
            kc.len(),
            describe(&kc, tc),
            describe(&kf, tf),
            describe(&kp, tp),
            describe(&ko, to),
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
    for (label, k, f) in &prefill_rows {
        eprintln!(
            "{label}: last prompt row KL vs walk: shipped matrix-unit prefill {k:.3e}, floor \
             (barrier walk) {f:.3e}"
        );
    }
    let rows = cand.kl.len();
    let (cm, c9) = (quantile(&cand.kl, 0.5), quantile(&cand.kl, 0.9));
    let (fm, f9) = (quantile(&floor.kl, 0.5), quantile(&floor.kl, 0.9));
    let (pm, p9) = (quantile(&plain.kl, 0.5), quantile(&plain.kl, 0.9));
    eprintln!("pooled over {rows} decode rows:");
    eprintln!("  candidate (mma verify loop) vs walk: {}", cand.line());
    eprintln!("  floor (barrier) vs walk:             {}", floor.line());
    eprintln!("  shipped plain vs walk:               {}", plain.line());
    eprintln!(
        "  candidate vs shipped plain:          {}",
        over_plain.line()
    );
    eprintln!(
        "  bound: median and p90 at most {QUANTILE_HEADROOM}x the floor's, top-1 at most \
         {TOP1_SLACK} below it. candidate {:.2}x, {:.2}x, top-1 {} vs {}; shipped plain \
         {:.2}x, {:.2}x, top-1 {} vs {}",
        cm / fm,
        c9 / f9,
        cand.top1,
        floor.top1,
        pm / fm,
        p9 / f9,
        plain.top1,
        floor.top1,
    );
    assert!(
        prefill_same,
        "the speculative priming prefill and the plain chunked prefill gave different rows"
    );
    // Every bound is checked and every miss named, so a run shows which
    // of the three it fails.
    let mut misses = Vec::new();
    if cm > fm * QUANTILE_HEADROOM {
        misses.push(format!(
            "pooled median KL {cm:.3e} over {QUANTILE_HEADROOM}x the floor's {fm:.3e}"
        ));
    }
    if c9 > f9 * QUANTILE_HEADROOM {
        misses.push(format!(
            "pooled p90 KL {c9:.3e} over {QUANTILE_HEADROOM}x the floor's {f9:.3e}"
        ));
    }
    if cand.top1 + TOP1_SLACK < floor.top1 {
        misses.push(format!(
            "pooled top-1 {} more than {TOP1_SLACK} rows below the floor's {}",
            cand.top1, floor.top1
        ));
    }
    assert!(misses.is_empty(), "{}", misses.join("; "));
}

#[derive(Clone, Copy, Debug)]
enum Loop {
    /// `run_raw_completion`: the prompt walked token by token (the existing
    /// quality gate's loop).
    Walk,
    /// `run_raw_completion_chunked`: the shipped plain loop.
    Chunked,
    /// `run_raw_completion_speculative` at block DEPTH.
    Spec,
}

/// One generation: the digest of the visible text (as `quality_common`'s),
/// the token ids, and decode tok/s.
fn generate(
    runner: &mut RealForwardRunner,
    tokenizer: &MfTokenizer,
    ids: &[i32],
    shaping: &ShapingConfig,
    max_context: u32,
    which: Loop,
) -> (String, Vec<i32>, f64) {
    let config = GenerationConfig {
        shaping: *shaping,
        max_new_tokens: DIGEST_MAX_NEW,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: Default::default(),
    };
    let vocab = runner.vocab_size();
    let mut text = String::new();
    let mut tokens = Vec::new();
    let on = |event: RawDecodeProgress| match event {
        RawDecodeProgress::Token { id, delta, .. } => {
            text.push_str(&delta);
            tokens.push(id);
        }
        RawDecodeProgress::Tail(tail) => text.push_str(&tail),
        RawDecodeProgress::Prefill { .. } => {}
    };
    let result = match which {
        Loop::Walk => run_raw_completion(runner, tokenizer, ids, &config, max_context, vocab, on),
        Loop::Chunked => run_raw_completion_chunked(
            runner,
            tokenizer,
            ids,
            &config,
            max_context,
            vocab,
            CHUNK,
            on,
        ),
        Loop::Spec => run_raw_completion_speculative(
            runner,
            tokenizer,
            ids,
            &config,
            max_context,
            vocab,
            DEPTH,
            on,
        ),
    }
    .expect("generation runs");
    (
        model_io::hash_data(text.as_bytes()),
        tokens,
        result.new_tokens as f64 / result.decode_seconds,
    )
}

struct Digests {
    greedy: String,
    greedy_tokens: Vec<i32>,
    sampled: String,
    sampled_tokens: Vec<i32>,
    tok_s: f64,
}

/// `quality_common`'s discipline: a discarded warmup, greedy twice (must
/// agree), a discarded sampled warmup, then sampled.
fn digests(
    runner: &mut RealForwardRunner,
    tokenizer: &MfTokenizer,
    ids: &[i32],
    max_context: u32,
    which: Loop,
) -> Digests {
    let greedy = ShapingConfig::new(0.0, 1, None, 1.0, None).expect("greedy shaping");
    let sampled = ShapingConfig::new(
        PROTOCOL_TEMPERATURE,
        PROTOCOL_TOP_K,
        Some(PROTOCOL_TOP_P),
        1.0,
        Some(PROTOCOL_CASES[0].seed),
    )
    .expect("protocol shaping");
    generate(runner, tokenizer, ids, &greedy, max_context, which);
    let (g, gt, tok_s) = generate(runner, tokenizer, ids, &greedy, max_context, which);
    let (g2, _, _) = generate(runner, tokenizer, ids, &greedy, max_context, which);
    generate(runner, tokenizer, ids, &sampled, max_context, which);
    let (s, st, _) = generate(runner, tokenizer, ids, &sampled, max_context, which);
    eprintln!(
        "quality: {which:?}: greedy {g} ({} tokens), sampled {s} ({} tokens), {tok_s:.1} tok/s \
         (not a measurement)",
        gt.len(),
        st.len()
    );
    assert_eq!(g, g2, "{which:?}: two warm greedy runs differ");
    Digests {
        greedy: g,
        greedy_tokens: gt,
        sampled: s,
        sampled_tokens: st,
        tok_s,
    }
}

fn perplexity(rows: &[Vec<LogitValue>], answer: &[i32]) -> f64 {
    assert_eq!(rows.len(), answer.len(), "one row per answer token");
    let sum: f64 = rows.iter().zip(answer).map(|(r, &t)| nll(r, t)).sum();
    (sum / answer.len() as f64).exp()
}

fn first_difference(a: &[i32], b: &[i32]) -> Option<usize> {
    let shared = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    (shared < a.len().max(b.len())).then_some(shared)
}

#[test]
#[ignore = "needs a qwen4_exp install with a grafted MTP head"]
fn quality_gate_with_mtp_depth_2_on_and_off() {
    let Some(install) = install_dir() else {
        eprintln!("qwen4exp_mtp_mma_quality_gate: no install; skipping");
        return;
    };
    assert!(
        std::env::var_os("TURBOSPARK_QWEN4_VERIFY_MMA").is_none(),
        "the gate sets the verify arm itself"
    );
    let max_context = protocol_parameters(model_io::ModelFamily::Qwen4Exp).max_context;
    let slots = PROTOCOL_EXPERT_CACHE_SLOTS;
    eprintln!("quality: {max_context} context, {slots} expert slots, depth {DEPTH}");

    // Off: no head, as the quality gate opens.
    let (mut runner, tok) =
        open_model_runner_with_context(&install, slots, max_context).expect("open");
    let prompt = quality_common::user_turn_ids(&tok);
    let answer = tok.encode(quality_common::REFERENCE_ANSWER, false);
    let forced = &answer[..answer.len() - 1];
    let walk_rows = sequential(&mut runner, &prompt, forced);
    let chunked_off = chunked_then_forced(&mut runner, &prompt, forced);
    let ppl_walk = perplexity(&walk_rows, &answer);
    let ppl_chunked = perplexity(&chunked_off, &answer);
    eprintln!("quality: perplexity walk {ppl_walk:.4}, chunked plain {ppl_chunked:.4}");
    let walk = digests(&mut runner, &tok, &prompt, max_context, Loop::Walk);
    let chunked = digests(&mut runner, &tok, &prompt, max_context, Loop::Chunked);
    drop(runner);

    // On: the head at depth 2.
    let (mut runner, _) = open_with_head(&install, slots, max_context);
    let chunked_on = chunked_then_forced(&mut runner, &prompt, forced);
    runner.set_qwen4_verify_mma(false);
    let exact_rows = verify_forced(&mut runner, &prompt, forced);
    runner.set_qwen4_verify_mma(true);
    let mma_rows = verify_forced(&mut runner, &prompt, forced);
    runner.set_qwen4_verify_mma(false);
    let ppl_exact = perplexity(&exact_rows, &answer);
    let ppl_mma = perplexity(&mma_rows, &answer);
    let mma_kl: Vec<f64> = chunked_on
        .iter()
        .zip(&mma_rows)
        .map(|(a, b)| kl(a, b))
        .collect();
    let mma_top1 = chunked_on
        .iter()
        .zip(&mma_rows)
        .filter(|(a, b)| argmax(a) == argmax(b))
        .count();
    eprintln!(
        "quality: perplexity exact verify {ppl_exact:.4}, mma verify {ppl_mma:.4} ({:+.3}% vs \
         chunked plain); mma verify rows vs chunked plain: {}",
        (ppl_mma / ppl_chunked - 1.0) * 100.0,
        describe(&mma_kl, mma_top1)
    );
    let chunked_head = digests(&mut runner, &tok, &prompt, max_context, Loop::Chunked);
    let exact = digests(&mut runner, &tok, &prompt, max_context, Loop::Spec);
    runner.set_qwen4_verify_mma(true);
    let mma = digests(&mut runner, &tok, &prompt, max_context, Loop::Spec);
    runner.set_qwen4_verify_mma(false);
    drop(runner);

    let table = [
        ("off, walk (run_raw_completion)", &walk),
        ("off, chunked plain", &chunked),
        ("on, chunked plain (head open)", &chunked_head),
        ("on, depth 2 exact verify", &exact),
        ("on, depth 2 mma verify", &mma),
    ];
    for (name, d) in table {
        eprintln!(
            "quality: {name}: greedy {} (first difference from chunked plain {:?}), sampled {} \
             (first difference {:?}), {:.1} tok/s",
            d.greedy,
            first_difference(&d.greedy_tokens, &chunked.greedy_tokens),
            d.sampled,
            first_difference(&d.sampled_tokens, &chunked.sampled_tokens),
            d.tok_s
        );
    }

    for (i, (a, b)) in chunked_off.iter().zip(&chunked_on).enumerate() {
        assert!(
            same_bits(a, b),
            "chunked plain row {i} moved when the head opened"
        );
    }
    for (i, (a, b)) in chunked_on.iter().zip(&exact_rows).enumerate() {
        assert!(
            same_bits(a, b),
            "exact verify row {i} differs from the chunked plain row"
        );
    }
    assert_eq!(
        chunked_head.greedy, chunked.greedy,
        "plain greedy moved when the head opened"
    );
    assert_eq!(
        chunked_head.sampled, chunked.sampled,
        "plain sampled moved when the head opened"
    );
    assert_eq!(
        exact.greedy, chunked.greedy,
        "exact-verify speculative greedy differs from plain chunked greedy"
    );
    assert!(
        exact_rows
            .iter()
            .zip(&mma_rows)
            .any(|(a, b)| !same_bits(a, b)),
        "the matrix-unit verify produced the exact verify's bits on every row: is it engaged?"
    );
    let drift = (ppl_mma - ppl_chunked).abs() / ppl_chunked;
    assert!(
        drift <= quality_common::PERPLEXITY_REL_TOLERANCE,
        "mma verify perplexity {ppl_mma:.4} drifted {:.2}% from chunked plain {ppl_chunked:.4}",
        drift * 100.0
    );
}
