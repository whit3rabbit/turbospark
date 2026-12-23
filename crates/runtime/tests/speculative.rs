//! The speculative decode loop's control flow, against a scripted target and
//! a scripted drafter.
//!
//! **THE BAR IS BYTE-IDENTITY WITH THE SEQUENTIAL LOOP, and the reference
//! arm is `run_raw_completion` rather than a second speculative run.**
//! Comparing two speculative arms against each other passes whenever both
//! are wrong the same way, which is exactly what happened to the first draft
//! of `mtp_accept_length_probe`'s losslessness gate (`docs/MTP.md`).
//!
//! What a scripted producer can prove here is the half a real install cannot
//! cheaply prove: that the loop is lossless at EVERY drafter quality
//! including the degenerate ones, that it never leaves the engine's cursor
//! disagreeing with the tokens it reported, and that the stop ladder,
//! the budget and cancellation behave as they do sequentially even when the
//! stop lands in the middle of an accepted block. A real drafter accepts
//! some middling fraction and cannot be steered to those corners.

use std::cell::Cell;
use std::path::PathBuf;

use foundation::LogitValue;
use selection::ShapingConfig;
use tokenizer::MfTokenizer;
use turbospark_runtime::{
    run_raw_completion, run_raw_completion_speculative, run_raw_completion_speculative_adaptive,
    run_raw_completion_speculative_cancellable, run_raw_completion_speculative_with_depth,
    DepthControl, DepthCosts, GenerationConfig, LogitProducer, RawDecodeProgress, RawDecodeResult,
    RuntimeError, SpeculativeProducer, StopReason,
};

fn load_tokenizer() -> MfTokenizer {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
    MfTokenizer::load_from_dir(&dir).expect("fixture tokenizer should load")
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

fn sampled_config(max_new_tokens: u32) -> GenerationConfig {
    GenerationConfig {
        shaping: ShapingConfig::new(0.7, 64, Some(0.95), 1.0, Some(7)).unwrap(),
        max_new_tokens,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: Default::default(),
    }
}

/// How good the scripted drafter is, which is the axis the loop has to be
/// lossless across.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Drafter {
    /// Proposes exactly what the target will say. Every proposal is
    /// accepted, so no round ever rolls back -- the case that exercises the
    /// extra drafter step taken for its cache row alone.
    Perfect,
    /// Never proposes what the target will say. Every round rejects at
    /// position 0, so every round rolls back and the committed stream must
    /// still come out identical.
    Useless,
    /// Right on even positions and wrong on odd ones, so acceptance lands
    /// strictly inside the block and the rollback replays a non-empty
    /// prefix.
    Alternating,
}

/// A target model that is a pure function of POSITION, plus a drafter of
/// selectable quality.
///
/// Making the target ignore the token it is fed is what makes the reference
/// arm meaningful: the sequential and speculative runs then have to agree on
/// the stream for reasons of control flow alone, and any disagreement is the
/// loop's doing rather than a scripted script drifting between arms.
///
/// It also POLICES ITS OWN CURSOR. Every `produce` and `verify` asserts it
/// was called at the position the engine has actually absorbed, which is the
/// property no output comparison can see: a loop that rolls back too little
/// leaves the cursor ahead of the tokens it reported, so a caller continuing
/// from `kv_backed_token_ids` would resume against a cache holding rows for
/// tokens that were never committed.
struct ScriptedTarget {
    vocab: usize,
    truth: Vec<i32>,
    drafter: Drafter,
    /// Positions absorbed by the target.
    cursor: usize,
    /// Positions absorbed by the drafter.
    drafter_cursor: usize,
    /// Counts, so a test can assert the fast path was actually taken.
    verify_calls: Cell<usize>,
    verify_rows: Cell<usize>,
    /// The furthest position ever written. A speculative round feeds
    /// `block + 1` positions BEFORE knowing how many it will keep, so this
    /// is the only way to see a round that wrote KV rows past the window the
    /// caller sized for.
    high_water: Cell<usize>,
    is_block_drafter: bool,
    graded: bool,
    supports_retaining: bool,
    supports_headless: bool,
    retaining_rollback_calls: Cell<usize>,
    headless_prefill_calls: Cell<usize>,
    /// Steps that produced drafter logits (the head ran), as opposed to
    /// row-only `prime_drafter` steps.
    draft_step_calls: Cell<usize>,
    recorded_committed: Cell<Vec<(Vec<i32>, usize)>>,
    /// `turn_snapshot_position`'s answer, and every `take_turn_snapshot`
    /// as (position, target cursor, drafter cursor).
    turn_cut: Option<usize>,
    turn_snapshots: Cell<Vec<(usize, usize, usize)>>,
    /// Take the prompt through `prefill_chunk_priming_drafter`.
    chunked_prefill: bool,
    /// `depth_costs`' answer: `Some` makes the adaptive entry run the
    /// priced controller, whose floor is a plain round.
    costs: Option<DepthCosts>,
    /// Plain rounds defer their drafter row to `sync_drafter`, as
    /// qwen4_exp's head does, instead of priming it at once.
    defer_plain: bool,
    /// Drafter rows deferred and not yet written.
    deferred: Cell<usize>,
    plain_steps: Cell<usize>,
}

impl ScriptedTarget {
    fn new(vocab: usize, truth: Vec<i32>, drafter: Drafter) -> Self {
        Self {
            vocab,
            truth,
            drafter,
            cursor: 0,
            drafter_cursor: 0,
            verify_calls: Cell::new(0),
            verify_rows: Cell::new(0),
            high_water: Cell::new(0),
            is_block_drafter: false,
            graded: false,
            supports_retaining: false,
            supports_headless: false,
            retaining_rollback_calls: Cell::new(0),
            headless_prefill_calls: Cell::new(0),
            draft_step_calls: Cell::new(0),
            recorded_committed: Cell::new(Vec::new()),
            turn_cut: None,
            turn_snapshots: Cell::new(Vec::new()),
            chunked_prefill: false,
            costs: None,
            defer_plain: false,
            deferred: Cell::new(0),
            plain_steps: Cell::new(0),
        }
    }

    fn with_costs(mut self, costs: DepthCosts) -> Self {
        self.costs = Some(costs);
        self
    }

    fn with_deferred_plain_rounds(mut self) -> Self {
        self.defer_plain = true;
        self
    }

    fn with_turn_cut(mut self, cut: usize) -> Self {
        self.turn_cut = Some(cut);
        self
    }

    fn with_chunked_prefill(mut self) -> Self {
        self.chunked_prefill = true;
        self
    }

    fn with_block_drafter(mut self) -> Self {
        self.is_block_drafter = true;
        self
    }

    /// GRADED logits instead of one-hot: every position's target
    /// distribution becomes a three-way contest (truth at 4.0, truth+1 at
    /// 3.0, truth+2 at 2.0) and the drafter's distribution becomes either
    /// the same triple (Perfect), the REVERSED triple (Useless), or
    /// position-alternating (Alternating). One-hots make every shaped
    /// distribution a point mass, under which rejection sampling degenerates
    /// to argmax equality -- so the sampled-loop tests that measure
    /// DISTRIBUTIONS need this mode to have any distribution to measure.
    fn with_graded_logits(mut self) -> Self {
        self.graded = true;
        self
    }

    /// The target's graded triple at a position: (truth, decoy_a, decoy_b)
    /// with logits (4.0, 3.0, 2.0). The decoys sit at truth+1/+2, chosen
    /// over modular wraps so they stay real, non-stop tokens.
    fn graded_triple(&self, position: usize) -> (i32, i32, i32) {
        let truth = self.truth_at(position);
        let decoy_a = nonstop_neighbour(truth, 1, self.vocab);
        let decoy_b = nonstop_neighbour(truth, 2, self.vocab);
        (truth, decoy_a, decoy_b)
    }

    fn write_graded(&self, ids: (i32, i32, i32), out: &mut [LogitValue]) {
        // -20 rather than 0: at this vocab a 0.0 background's COMBINED
        // tail outweighs the decoys, and the analytic hand-computation the
        // exactness test checks against assumes a three-way contest.
        out.fill(LogitValue::from_f32(-20.0));
        out[ids.0 as usize] = LogitValue::from_f32(4.0);
        out[ids.1 as usize] = LogitValue::from_f32(3.0);
        out[ids.2 as usize] = LogitValue::from_f32(2.0);
    }

    /// The REVERSED triple a Useless graded drafter puts out: the lowest
    /// target grade first, so q's mode is p's tail.
    fn write_graded_reversed(&self, ids: (i32, i32, i32), out: &mut [LogitValue]) {
        out.fill(LogitValue::from_f32(-20.0));
        out[ids.0 as usize] = LogitValue::from_f32(2.0);
        out[ids.1 as usize] = LogitValue::from_f32(3.0);
        out[ids.2 as usize] = LogitValue::from_f32(4.0);
    }

    fn with_retaining_rollback(mut self) -> Self {
        self.supports_retaining = true;
        self
    }

    fn with_headless_prefill(mut self) -> Self {
        self.supports_headless = true;
        self
    }

    /// What the target says after the token at `position`.
    fn truth_at(&self, position: usize) -> i32 {
        self.truth[position % self.truth.len()]
    }

    fn write_one_hot(&self, id: i32, out: &mut [LogitValue]) {
        out.fill(LogitValue::from_f32(0.0));
        out[id as usize] = LogitValue::from_f32(1.0);
    }
}

impl LogitProducer for ScriptedTarget {
    fn reset(&mut self) {
        self.cursor = 0;
        self.drafter_cursor = 0;
    }

    fn produce(
        &mut self,
        _token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        assert_eq!(
            position, self.cursor,
            "target fed out of order: the engine has absorbed {} positions",
            self.cursor
        );
        if self.graded {
            self.write_graded(self.graded_triple(position), logits);
        } else {
            let id = self.truth_at(position);
            self.write_one_hot(id, logits);
        }
        self.cursor += 1;
        self.high_water.set(self.high_water.get().max(self.cursor));
        Ok(())
    }

    fn produce_prefill(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        self.headless_prefill_calls
            .set(self.headless_prefill_calls.get() + 1);
        self.produce(token, position, logits)
    }

    fn turn_snapshot_position(&self, _prompt_ids: &[i32], _reused: usize) -> Option<usize> {
        self.turn_cut
    }

    fn take_turn_snapshot(&mut self, position: usize) {
        let mut taken = self.turn_snapshots.take();
        taken.push((position, self.cursor, self.drafter_cursor));
        self.turn_snapshots.set(taken);
    }
}

impl SpeculativeProducer for ScriptedTarget {
    /// The scripted engine's whole restorable state.
    type Checkpoint = (usize, usize);

    fn prime_drafter(&mut self, _next: i32, position: usize) -> Result<(), String> {
        assert_eq!(position, self.drafter_cursor, "drafter primed out of order");
        self.drafter_cursor += 1;
        Ok(())
    }

    fn draft_step(
        &mut self,
        _token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        assert_eq!(
            position, self.drafter_cursor,
            "drafter stepped off its cursor"
        );
        self.draft_step_calls.set(self.draft_step_calls.get() + 1);
        // A proposal produced at `position` is checked against what the
        // target says after the token at `position + 1`.
        let id = match self.drafter {
            Drafter::Perfect => self.truth_at(position + 1),
            Drafter::Useless => {
                let wrong = (self.truth_at(position + 1) + 1) % self.vocab as i32;
                // Must stay a real, non-stop token or the test would be
                // measuring the stop ladder instead of acceptance.
                if wrong == 0 {
                    1
                } else {
                    wrong
                }
            }
            Drafter::Alternating => {
                if position % 2 == 0 {
                    self.truth_at(position + 1)
                } else {
                    let wrong = (self.truth_at(position + 1) + 1) % self.vocab as i32;
                    if wrong == 0 {
                        1
                    } else {
                        wrong
                    }
                }
            }
        };
        if self.graded {
            // The proposal distribution the drafter samples from, per
            // quality: Perfect puts out the same triple as the target,
            // Useless the reversed one, Alternating switches by position.
            let triple = self.graded_triple(position + 1);
            match self.drafter {
                Drafter::Perfect => self.write_graded(triple, logits),
                Drafter::Useless => self.write_graded_reversed(triple, logits),
                Drafter::Alternating => {
                    if position % 2 == 0 {
                        self.write_graded(triple, logits);
                    } else {
                        self.write_graded_reversed(triple, logits);
                    }
                }
            }
        } else {
            self.write_one_hot(id, logits);
        }
        self.drafter_cursor += 1;
        Ok(())
    }

    fn rewind_drafter(&mut self, position: usize) -> Result<(), String> {
        assert!(
            position <= self.drafter_cursor,
            "drafter rewind target {position} is ahead of its cursor {}",
            self.drafter_cursor
        );
        self.drafter_cursor = position;
        Ok(())
    }

    fn checkpoint(&mut self) -> (usize, usize) {
        (self.cursor, self.drafter_cursor)
    }

    fn rollback(&mut self, point: &(usize, usize)) {
        assert!(
            point.0 <= self.cursor,
            "rollback target is ahead of the cursor"
        );
        self.cursor = point.0;
    }

    fn verify(
        &mut self,
        feed: &[i32],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        assert_eq!(
            base, self.cursor,
            "batched verify fed out of order: the engine has absorbed {} positions",
            self.cursor
        );
        assert_eq!(
            logits.len(),
            feed.len() * self.vocab,
            "verify was given the wrong number of rows"
        );
        self.verify_calls.set(self.verify_calls.get() + 1);
        self.verify_rows.set(self.verify_rows.get() + feed.len());
        for (i, _) in feed.iter().enumerate() {
            if self.graded {
                self.write_graded(
                    self.graded_triple(base + i),
                    &mut logits[i * self.vocab..(i + 1) * self.vocab],
                );
            } else {
                let id = self.truth_at(base + i);
                self.write_one_hot(id, &mut logits[i * self.vocab..(i + 1) * self.vocab]);
            }
        }
        self.cursor += feed.len();
        self.high_water.set(self.high_water.get().max(self.cursor));
        Ok(())
    }

    fn drafts_block_passes(&self) -> bool {
        self.is_block_drafter
    }

    fn draft_block(
        &mut self,
        _anchor: i32,
        base: usize,
        round_block: usize,
        proposals: &mut Vec<i32>,
    ) -> Result<(), String> {
        assert!(
            self.is_block_drafter,
            "draft_block called on step-wise drafter"
        );
        proposals.clear();
        for i in 0..round_block {
            let pos = base + i;
            let id = match self.drafter {
                Drafter::Perfect => self.truth_at(pos + 1),
                Drafter::Useless => {
                    let wrong = (self.truth_at(pos + 1) + 1) % self.vocab as i32;
                    if wrong == 0 {
                        1
                    } else {
                        wrong
                    }
                }
                Drafter::Alternating => {
                    if pos % 2 == 0 {
                        self.truth_at(pos + 1)
                    } else {
                        let wrong = (self.truth_at(pos + 1) + 1) % self.vocab as i32;
                        if wrong == 0 {
                            1
                        } else {
                            wrong
                        }
                    }
                }
            };
            proposals.push(id);
        }
        self.drafter_cursor = base + round_block;
        Ok(())
    }

    fn supports_retaining_rollback(&self) -> bool {
        self.supports_retaining
    }

    fn supports_chunked_drafter_prefill(&self) -> bool {
        self.chunked_prefill
    }

    /// The chunk's positions through the target, and the drafter primed
    /// over every one whose next token is known: all of them, or all but
    /// the last when the chunk ends the prompt.
    fn prefill_chunk_priming_drafter(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        next_token: Option<i32>,
    ) -> Result<(), String> {
        assert_eq!(start_position, self.cursor, "chunk fed out of order");
        assert_eq!(
            start_position, self.drafter_cursor,
            "drafter not primed up to the chunk"
        );
        self.cursor += tokens.len();
        self.drafter_cursor += tokens.len() - usize::from(next_token.is_none());
        self.high_water.set(self.high_water.get().max(self.cursor));
        let id = self.truth_at(self.cursor - 1);
        self.write_one_hot(id, logits);
        Ok(())
    }

    fn rollback_retaining(
        &mut self,
        point: &Self::Checkpoint,
        keep_rows: usize,
    ) -> Result<(), String> {
        assert!(
            self.supports_retaining,
            "rollback_retaining called on un-retaining target"
        );
        assert!(point.0 <= self.cursor, "point is ahead of cursor");
        assert!(
            point.0 + keep_rows <= self.cursor,
            "keep_rows exceeds verified count"
        );
        self.retaining_rollback_calls
            .set(self.retaining_rollback_calls.get() + 1);
        self.cursor = point.0 + keep_rows;
        Ok(())
    }

    fn supports_headless_prefill(&self) -> bool {
        self.supports_headless
    }

    fn record_committed(&mut self, tokens: &[i32], pos0: usize) {
        let mut rec = self.recorded_committed.take();
        rec.push((tokens.to_vec(), pos0));
        self.recorded_committed.set(rec);
    }

    fn depth_costs(&self) -> Option<DepthCosts> {
        self.costs.clone()
    }

    /// The trait's contract, policed: at a round start the drafter is one
    /// row behind the target, and that row is written now (the default's
    /// eager prime) or counted as deferred until `sync_drafter`.
    fn plain_step(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        self.plain_steps.set(self.plain_steps.get() + 1);
        assert_eq!(position, self.cursor, "plain round off the target's cursor");
        if self.defer_plain {
            assert_eq!(
                self.drafter_cursor + self.deferred.get() + 1,
                position,
                "a plain round's drafter row is not the next one"
            );
            self.deferred.set(self.deferred.get() + 1);
        } else {
            self.prime_drafter(token, position - 1)?;
        }
        self.produce(token, position, logits)
    }

    fn sync_drafter(&mut self) -> Result<(), String> {
        self.drafter_cursor += self.deferred.take();
        Ok(())
    }
}

/// A continuation with no stop token in it, so a run ends on the budget.
/// `truth + offset`, skipping id 0 (and the vocab edge) so a decoy stays a
/// real, non-stop token -- the same discipline the Useless one-hot drafter
/// follows, or the test would measure the stop ladder instead of
/// acceptance.
fn nonstop_neighbour(truth: i32, offset: i32, vocab: usize) -> i32 {
    let candidate = (truth + offset) % (vocab as i32 - 1);
    if candidate == 0 || candidate == truth {
        truth + offset + 1
    } else {
        candidate
    }
}

fn plain_truth(tokenizer: &MfTokenizer) -> Vec<i32> {
    ["h", "e", "l", "o", "w", "r", "d"]
        .iter()
        .map(|t| {
            tokenizer
                .token_to_id(t)
                .unwrap_or_else(|| panic!("{t} is in the base vocab"))
        })
        .collect()
}

fn collect_tokens(events: &[RawDecodeProgress]) -> Vec<i32> {
    events
        .iter()
        .filter_map(|e| match e {
            RawDecodeProgress::Token { id, .. } => Some(*id),
            _ => None,
        })
        .collect()
}

fn run_sequential(
    tokenizer: &MfTokenizer,
    truth: &[i32],
    prompt: &[i32],
    config: &GenerationConfig,
    vocab: usize,
) -> (RawDecodeResult, Vec<i32>) {
    let mut producer = ScriptedTarget::new(vocab, truth.to_vec(), Drafter::Perfect);
    let mut events = Vec::new();
    let result = run_raw_completion(&mut producer, tokenizer, prompt, config, 4096, vocab, |e| {
        events.push(e)
    })
    .expect("sequential run");
    (result, collect_tokens(&events))
}

fn run_speculative(
    tokenizer: &MfTokenizer,
    truth: &[i32],
    prompt: &[i32],
    config: &GenerationConfig,
    vocab: usize,
    drafter: Drafter,
    block: usize,
) -> (RawDecodeResult, Vec<i32>, usize) {
    let mut producer = ScriptedTarget::new(vocab, truth.to_vec(), drafter);
    let mut events = Vec::new();
    let result = run_raw_completion_speculative(
        &mut producer,
        tokenizer,
        prompt,
        config,
        4096,
        vocab,
        block,
        |e| events.push(e),
    )
    .expect("speculative run");
    let calls = producer.verify_calls.get();
    // The cursor the engine really holds must be the one reported.
    assert_eq!(
        producer.cursor, result.kv_position,
        "reported kv_position disagrees with the engine's cursor"
    );
    assert_eq!(
        result.kv_backed_token_ids.len(),
        result.kv_position,
        "kv_backed_token_ids and kv_position describe different caches"
    );
    (result, collect_tokens(&events), calls)
}

#[test]
fn every_drafter_quality_reproduces_the_sequential_stream() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(12);

    let (seq, seq_tokens) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);
    assert_eq!(seq.reason, StopReason::MaxTokens);
    assert_eq!(seq_tokens.len(), 12);

    for drafter in [Drafter::Perfect, Drafter::Useless, Drafter::Alternating] {
        for block in [1usize, 2, 4, 7] {
            let (spec, spec_tokens, _) =
                run_speculative(&tokenizer, &truth, &prompt, &config, vocab, drafter, block);
            assert_eq!(
                spec_tokens, seq_tokens,
                "{drafter:?} at block {block} changed the token stream"
            );
            assert_eq!(spec.new_tokens, seq.new_tokens, "{drafter:?} block {block}");
            assert_eq!(spec.reason, seq.reason, "{drafter:?} block {block}");
            assert_eq!(
                spec.kv_backed_token_ids, seq.kv_backed_token_ids,
                "{drafter:?} block {block} left a different cache"
            );
        }
    }
}

/// A step-wise round takes `round_block + 1` drafter steps, but only the
/// first `round_block` offer a proposal; the last is for its cache row.
/// That last step must not run the drafter's head (on the real MTP drafter,
/// a full-vocab GEMV and logits readback whose result nobody reads), so
/// the head-producing steps are exactly one per offered proposal, which is
/// the verified rows minus the one confirmed row each verify carries. The
/// target keeps rows on rollback, so the budget-capped last round never
/// re-verifies and every verified row past the first was a proposal.
#[test]
fn the_row_only_draft_step_skips_the_drafter_head() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(12);
    for block in [1usize, 2, 4] {
        let mut producer =
            ScriptedTarget::new(vocab, truth.to_vec(), Drafter::Perfect).with_retaining_rollback();
        run_raw_completion_speculative(
            &mut producer,
            &tokenizer,
            &prompt,
            &config,
            4096,
            vocab,
            block,
            |_| {},
        )
        .expect("speculative run");
        let offered = producer.verify_rows.get() - producer.verify_calls.get();
        assert!(offered > 0, "block {block}: no proposal was offered");
        assert_eq!(
            producer.draft_step_calls.get(),
            offered,
            "block {block}: head-producing drafter steps should equal offered proposals"
        );
    }
}

#[test]
fn a_perfect_drafter_needs_fewer_verify_passes_than_tokens() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(12);

    // The point of the whole feature: at block 4 a perfect drafter commits
    // 5 tokens per round, so 12 tokens cost far fewer target passes than 12.
    // Without this the losslessness tests above would still pass against a
    // loop that quietly verified one token at a time.
    let (_, tokens, calls) = run_speculative(
        &tokenizer,
        &truth,
        &prompt,
        &config,
        vocab,
        Drafter::Perfect,
        4,
    );
    assert_eq!(tokens.len(), 12);
    assert!(
        calls <= 4,
        "a perfect drafter at block 4 should need at most 4 verify passes for 12 tokens, took {calls}"
    );

    // And a useless drafter must not do BETTER than one round per token,
    // which would mean acceptance was not really being checked.
    let (_, _, useless_calls) = run_speculative(
        &tokenizer,
        &truth,
        &prompt,
        &config,
        vocab,
        Drafter::Useless,
        4,
    );
    assert!(
        useless_calls >= 12,
        "a useless drafter accepts nothing, so it cannot beat one verify per token, took {useless_calls}"
    );
}

#[test]
fn a_stop_token_inside_an_accepted_block_stops_where_the_sequential_run_does() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let h = tokenizer.token_to_id("h").expect("'h'");
    let e = tokenizer.token_to_id("e").expect("'e'");
    // The stop lands third, i.e. strictly inside a block of 4, which is the
    // case that has to roll the engine back to the committed prefix rather
    // than to the start of the round.
    let truth = vec![h, e, tokenizer.end_of_turn_id, h, e];
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(50);

    let (seq, seq_tokens) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);
    assert_eq!(seq.reason, StopReason::EndOfTurn);

    for block in [2usize, 4, 8] {
        let (spec, spec_tokens, _) = run_speculative(
            &tokenizer,
            &truth,
            &prompt,
            &config,
            vocab,
            Drafter::Perfect,
            block,
        );
        assert_eq!(spec.reason, StopReason::EndOfTurn, "block {block}");
        assert_eq!(spec_tokens, seq_tokens, "block {block}");
        // The stopping token is never fed, so it must not be in the cache.
        assert_eq!(
            spec.kv_backed_token_ids, seq.kv_backed_token_ids,
            "block {block} left the stop token in the cache"
        );
    }
}

#[test]
fn the_budget_is_exact_even_when_a_block_would_overshoot_it() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);

    // 5 is not a multiple of any block size here, so a loop that committed
    // whole blocks would overshoot.
    for max_new in [1u32, 2, 5, 9] {
        let config = greedy_config(max_new);
        for block in [1usize, 2, 4, 8] {
            let (spec, tokens, _) = run_speculative(
                &tokenizer,
                &truth,
                &prompt,
                &config,
                vocab,
                Drafter::Perfect,
                block,
            );
            assert_eq!(
                tokens.len(),
                max_new as usize,
                "block {block} generated the wrong count for a budget of {max_new}"
            );
            assert_eq!(spec.new_tokens, max_new as usize);
            assert_eq!(spec.reason, StopReason::MaxTokens);
        }
    }
}

#[test]
fn a_round_never_feeds_past_the_context_window_it_was_admitted_under() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let max_new = 6u32;
    // The window `check_admission` accepts is exactly the COMMITTED stream,
    // with nothing spare. A speculative round feeds `block + 1` positions
    // before it knows how many it will keep, so an uncapped block writes KV
    // rows the caller never sized for -- and gives them back on the rollback,
    // so no output comparison can see it. On a real engine those rows are
    // past the end of the allocated cache.
    let max_context = (prompt.len() + max_new as usize) as u32;
    let config = greedy_config(max_new);

    for block in [2usize, 4, 8, 16] {
        let mut producer = ScriptedTarget::new(vocab, truth.clone(), Drafter::Perfect);
        let result = run_raw_completion_speculative(
            &mut producer,
            &tokenizer,
            &prompt,
            &config,
            max_context,
            vocab,
            block,
            |_| {},
        )
        .expect("run fits the window it was admitted under");
        assert_eq!(result.new_tokens, max_new as usize, "block {block}");
        assert!(
            producer.high_water.get() <= max_context as usize,
            "block {block} wrote position {} past a {max_context}-token window",
            producer.high_water.get()
        );
    }
}
/// The ONE refusal the sampling gate keeps: a BLOCK drafter has no
/// distribution to ratio against, so a sampled run naming one is refused
/// with the reason spelled out, at admission, before any state moved.
#[test]
fn a_sampled_block_drafter_is_refused_by_name() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = sampled_config(10);

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect).with_block_drafter();
    let err = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        2,
        |_| {},
    )
    .expect_err("a sampled run must not be served by a drafter with no distribution");

    match err {
        RuntimeError::SpeculationUnavailable(detail) => {
            assert!(
                detail.contains("block drafter"),
                "the refusal must name the drafter kind, got: {detail}"
            );
            assert!(
                detail.contains("not a distribution"),
                "the refusal must say WHY there is no rejection sampling for it, got: {detail}"
            );
        }
        other => panic!("expected SpeculationUnavailable, got {other:?}"),
    }
    // Nothing was generated and nothing was absorbed: the refusal is at
    // admission, before any state moved.
    assert_eq!(producer.cursor, 0);
}

/// THE EXACTNESS PROOF for the step drafter at a positive temperature:
/// across many seeds, the DISTRIBUTION of the speculative run's second
/// token matches the sequential run's, and both match the analytic shaped
/// two-way distribution the graded fixture defines.
///
/// This is the property rejection sampling buys (Leviathan/Chen): the
/// committed stream matches a sequential sampled decode IN LAW, at every
/// drafter quality -- a perfect drafter accepts nearly everything, a
/// reversed one rejects nearly everything and corrects from the residual,
/// and both land on the same distribution. Byte-identity is NOT the
/// contract at T>0 and is NOT asserted: the two arms consume randomness
/// differently by construction.
#[test]
fn a_sampled_step_drafter_matches_the_sequential_distribution() {
    let tokenizer = load_tokenizer();
    // NOT `tokenizer.vocab_size`: the ChatML dialect pads that to ~248k
    // (AGENTS.md Gotcha 37), and a sampled run RANKS the whole domain per
    // distribution -- 9000 runs x ~8 sorts of 248k elements is hours.
    // The loop only needs a width that covers every id this fixture can
    // emit (base-vocab truths and their +1/+2 decoys, all < 260), and the
    // renumbered special ids start at 258, so 1024 keeps the decoys clear
    // of the stop ladder too.
    let vocab = 1024usize;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    const SEEDS: u64 = 1500;
    const BAR: f64 = 0.05;
    let temperature = 0.7f64;

    // The analytic shape, replicated from the pipeline's own order of
    // operations: top-p walks the FULL-distribution softmax probabilities
    // (pushing each candidate before re-checking the threshold), so at
    // 0.665 / 0.245 / 0.090 the walk needs all three candidates to reach
    // 0.95 and NOTHING is cut; the temperature reweight then applies over
    // the three survivors. (A first draft asserted a two-way support after
    // "top-p cuts the tail" -- that was this comment's own mistake, caught
    // by the support assertion below reddening with three real ids.)
    let graded_logits = [4.0f64, 3.0, 2.0];
    let exps: Vec<f64> = graded_logits.iter().map(|l| l.exp()).collect();
    let z: f64 = exps.iter().sum();
    let base: Vec<f64> = exps.iter().map(|e| e / z).collect();
    let w: Vec<f64> = base.iter().map(|p| p.powf(1.0 / temperature)).collect();
    let wz: f64 = w.iter().sum();
    let analytic_truth_mass = w[0] / wz;

    for drafter in [Drafter::Perfect, Drafter::Useless, Drafter::Alternating] {
        let mut seq: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        let mut spec: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        for seed in 0..SEEDS {
            let config = GenerationConfig {
                shaping: ShapingConfig::new(temperature, 64, Some(0.95), 1.0, Some(seed)).unwrap(),
                max_new_tokens: 2,
                stop_strings: Vec::new(),
                extra_stop_tokens: Vec::new(),
                rate: Default::default(),
            };
            // Both arms' second token comes from the PROGRESS EVENTS, not
            // `kv_backed_token_ids`: the budget-stopped final token is
            // counted and reported but never pushed to history
            // (`TokenSink::commit` returns before the push on every stop
            // path), so the history's last id is the FIRST generated token
            // -- identical in both arms by construction, which is exactly
            // how an earlier draft of this test compared the wrong token
            // and passed against mutations that broke acceptance outright.
            let mut generated_ids: Vec<i32> = Vec::new();
            let mut seq_producer =
                ScriptedTarget::new(vocab, truth.clone(), drafter).with_graded_logits();
            let seq_result = run_raw_completion(
                &mut seq_producer,
                &tokenizer,
                &prompt,
                &config,
                4096,
                vocab,
                |e| {
                    if let RawDecodeProgress::Token { id, .. } = e {
                        generated_ids.push(id);
                    }
                },
            )
            .expect("sequential run completes");
            assert_eq!(seq_result.new_tokens, 2, "the budget stops at two tokens");
            assert_eq!(generated_ids.len(), 2, "two tokens were reported");
            *seq.entry(generated_ids[1]).or_insert(0) += 1;

            // Speculative arm, block 2, fresh producer.
            let mut generated_ids: Vec<i32> = Vec::new();
            let mut spec_producer =
                ScriptedTarget::new(vocab, truth.clone(), drafter).with_graded_logits();
            let spec_result = run_raw_completion_speculative(
                &mut spec_producer,
                &tokenizer,
                &prompt,
                &config,
                4096,
                vocab,
                2,
                |e| {
                    if let RawDecodeProgress::Token { id, .. } = e {
                        generated_ids.push(id);
                    }
                },
            )
            .expect("speculative run completes");
            assert_eq!(spec_result.new_tokens, 2, "the budget stops at two tokens");
            assert_eq!(generated_ids.len(), 2, "two tokens were reported");
            *spec.entry(generated_ids[1]).or_insert(0) += 1;
        }

        // Exactly the three-way support in both arms.
        for (label, arm) in [("sequential", &seq), ("speculative", &spec)] {
            assert_eq!(
                arm.len(),
                3,
                "{label} arm under {drafter:?}: expected the three-way support, got {:?}",
                arm.keys().collect::<Vec<_>>()
            );
        }
        // TV distance between the arms.
        let mut tv = 0.0f64;
        for id in seq
            .keys()
            .chain(spec.keys())
            .copied()
            .collect::<std::collections::HashSet<_>>()
        {
            let p = *seq.get(&id).unwrap_or(&0) as f64 / SEEDS as f64;
            let q = *spec.get(&id).unwrap_or(&0) as f64 / SEEDS as f64;
            tv += (p - q).abs();
        }
        tv *= 0.5;
        assert!(
            tv < BAR,
            "{drafter:?}: speculative and sequential second-token distributions differ by              TV {tv:.4} (bar {BAR})"
        );
        // And the heavier arm entry carries the analytic truth mass.
        let (_top, top_count) = spec.iter().max_by_key(|(_, c)| **c).unwrap();
        let top_mass = *top_count as f64 / SEEDS as f64;
        assert!(
            (top_mass - analytic_truth_mass).abs() < BAR,
            "{drafter:?}: heavier speculative entry has mass {top_mass:.4}, analytic truth              mass is {analytic_truth_mass:.4}"
        );
    }
}

/// Token 2 must be INDEPENDENT of token 1 on this fixture, whose graded
/// distribution depends on the position alone. The marginal test above cannot
/// see a uniform shared by the two draws: reusing token 1's leaves token 2's
/// marginal right and makes the pair move together. Held to the analytic mass,
/// because a perfect drafter's first proposal draws the uniform the
/// sequential loop draws token 2 from.
#[test]
fn the_second_sampled_token_does_not_reuse_the_first_ones_uniform() {
    let tokenizer = load_tokenizer();
    let vocab = 1024usize;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    const SEEDS: u64 = 1500;
    const BAR: f64 = 0.05;
    let temperature = 0.7f64;
    let w: Vec<f64> = [4.0f64, 3.0, 2.0]
        .iter()
        .map(|l| (l / temperature).exp())
        .collect();
    let top_mass = w[0] / w.iter().sum::<f64>();

    // Depth 0 is a plain round: token 2 is then drawn from the target alone.
    for (drafter, depth) in [
        (Drafter::Perfect, 2usize),
        (Drafter::Useless, 2),
        (Drafter::Perfect, 0),
    ] {
        let (mut first_top, mut both_top) = (0usize, 0usize);
        for seed in 0..SEEDS {
            let config = GenerationConfig {
                shaping: ShapingConfig::new(temperature, 64, Some(0.95), 1.0, Some(seed)).unwrap(),
                max_new_tokens: 2,
                stop_strings: Vec::new(),
                extra_stop_tokens: Vec::new(),
                rate: Default::default(),
            };
            let mut ids: Vec<i32> = Vec::new();
            let mut producer =
                ScriptedTarget::new(vocab, truth.clone(), drafter).with_graded_logits();
            let tops = [
                producer.truth_at(prompt.len() - 1),
                producer.truth_at(prompt.len()),
            ];
            run_raw_completion_speculative_with_depth(
                &mut producer,
                &tokenizer,
                &prompt,
                &config,
                4096,
                vocab,
                2,
                &mut Schedule::new(&[depth]),
                |e| {
                    if let RawDecodeProgress::Token { id, .. } = e {
                        ids.push(id);
                    }
                },
            )
            .expect("speculative run completes");
            assert_eq!(ids.len(), 2);
            if ids[0] == tops[0] {
                first_top += 1;
                both_top += usize::from(ids[1] == tops[1]);
            }
        }
        assert!(
            first_top > 1000,
            "{first_top} runs drew the top token first"
        );
        let given = both_top as f64 / first_top as f64;
        assert!(
            (given - top_mass).abs() < BAR,
            "{drafter:?} at depth {depth}: P(token 2 top | token 1 top) is {given:.4}, and token \
             2 alone is top with mass {top_mass:.4}"
        );
    }
}

#[test]
fn a_zero_block_is_refused_rather_than_silently_decoding_sequentially() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(4);

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect);
    let err = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        0,
        |_| {},
    )
    .expect_err("block 0 proposes nothing");
    assert!(matches!(err, RuntimeError::SpeculationUnavailable(_)));
}

#[test]
fn cancelling_mid_block_reports_cancelled_and_leaves_an_honest_cache() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(50);

    // Cancel after the third committed token, which at block 4 lands inside
    // an accepted block rather than on a round boundary.
    let seen = Cell::new(0usize);
    let cancel = || seen.get() >= 3;

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect);
    let mut events = Vec::new();
    let result = run_raw_completion_speculative_cancellable(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        4,
        &cancel,
        |e| {
            if matches!(e, RawDecodeProgress::Token { .. }) {
                seen.set(seen.get() + 1);
            }
            events.push(e);
        },
    )
    .expect("cancelled run is not an error");

    assert_eq!(result.reason, StopReason::Cancelled);
    assert_eq!(collect_tokens(&events).len(), 3);
    assert_eq!(
        producer.cursor, result.kv_position,
        "a cancelled speculative run must not leave the engine ahead of what it reported"
    );
    assert_eq!(result.kv_backed_token_ids.len(), result.kv_position);
}

#[test]
fn a_zero_budget_is_refused_before_any_token_is_emitted() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(0);

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect);
    let mut events = Vec::new();
    let err = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        2,
        |e| events.push(e),
    )
    .expect_err("zero budget must be refused");

    assert_eq!(err, turbospark_runtime::RuntimeError::ZeroBudget);
    assert!(events.is_empty());
    assert_eq!(producer.cursor, 0);
}

struct BadBlockDrafterTarget {
    target: ScriptedTarget,
}

impl LogitProducer for BadBlockDrafterTarget {
    fn reset(&mut self) {
        self.target.reset()
    }
    fn produce(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        self.target.produce(token, position, logits)
    }
}

impl SpeculativeProducer for BadBlockDrafterTarget {
    type Checkpoint = (usize, usize);
    fn prime_drafter(&mut self, next: i32, position: usize) -> Result<(), String> {
        self.target.prime_drafter(next, position)
    }
    fn draft_step(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        self.target.draft_step(token, position, logits)
    }
    fn drafts_block_passes(&self) -> bool {
        true
    }
    fn draft_block(
        &mut self,
        _anchor: i32,
        _base: usize,
        round_block: usize,
        proposals: &mut Vec<i32>,
    ) -> Result<(), String> {
        proposals.extend(std::iter::repeat_n(1, round_block.saturating_sub(1)));
        Ok(())
    }
    fn rewind_drafter(&mut self, pos: usize) -> Result<(), String> {
        self.target.rewind_drafter(pos)
    }
    fn checkpoint(&mut self) -> Self::Checkpoint {
        self.target.checkpoint()
    }
    fn rollback(&mut self, point: &Self::Checkpoint) {
        self.target.rollback(point)
    }
    fn verify(
        &mut self,
        feed: &[i32],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        self.target.verify(feed, base, logits)
    }
}

#[test]
#[should_panic(expected = "draft_block must populate 4 to 4 proposals (3 produced)")]
fn bad_block_drafter_length_panics() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(10);
    let target = ScriptedTarget::new(vocab, truth, Drafter::Perfect);
    let mut producer = BadBlockDrafterTarget { target };
    let _ = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        4,
        |_| {},
    );
}

#[test]
fn block_drafter_reproduces_sequential_stream_across_qualities() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(12);

    let (seq, seq_tokens) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);
    assert_eq!(seq.reason, StopReason::MaxTokens);

    for drafter in [Drafter::Perfect, Drafter::Useless, Drafter::Alternating] {
        for block in [1usize, 2, 4] {
            let mut producer =
                ScriptedTarget::new(vocab, truth.clone(), drafter).with_block_drafter();
            let mut events = Vec::new();
            let result = run_raw_completion_speculative(
                &mut producer,
                &tokenizer,
                &prompt,
                &config,
                4096,
                vocab,
                block,
                |e| events.push(e),
            )
            .expect("block drafter speculative run");

            let spec_tokens = collect_tokens(&events);
            assert_eq!(
                spec_tokens, seq_tokens,
                "block drafter with {drafter:?} at block {block} drifted from sequential"
            );
            assert_eq!(result.new_tokens, seq.new_tokens);
            assert_eq!(result.reason, seq.reason);
            assert_eq!(producer.cursor, result.kv_position);
        }
    }
}

#[test]
fn retaining_rollback_is_invoked_on_rejection_and_reproduces_sequential_stream() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(12);

    let (_seq, seq_tokens) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);

    // Alternating drafter forces partial acceptance and rollbacks.
    let mut producer =
        ScriptedTarget::new(vocab, truth, Drafter::Alternating).with_retaining_rollback();
    let mut events = Vec::new();
    let result = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        4,
        |e| events.push(e),
    )
    .expect("retaining rollback run");

    assert!(
        producer.retaining_rollback_calls.get() > 0,
        "alternating drafter must exercise rollback_retaining"
    );
    assert_eq!(collect_tokens(&events), seq_tokens);
    assert_eq!(producer.cursor, result.kv_position);
}

#[test]
fn headless_prefill_is_driven_when_supported_and_reproduces_sequential_stream() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi there friend", false);
    let config = greedy_config(8);

    let (_seq, seq_tokens) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect).with_headless_prefill();
    let mut events = Vec::new();
    let result = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        2,
        |e| events.push(e),
    )
    .expect("headless prefill run");

    // All prompt tokens except the last should have called produce_prefill
    assert_eq!(
        producer.headless_prefill_calls.get(),
        prompt.len() - 1,
        "headless prefill must be called for all prompt tokens except the last"
    );
    assert_eq!(collect_tokens(&events), seq_tokens);
    assert_eq!(producer.cursor, result.kv_position);
}

#[test]
fn record_committed_captures_accepted_feed_prefixes() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(10);

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Alternating);
    let _ = run_raw_completion_speculative(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        4,
        |_| {},
    )
    .expect("speculative run");

    let committed = producer.recorded_committed.into_inner();
    assert!(
        !committed.is_empty(),
        "speculative rounds must record committed tokens"
    );
    for (tokens, pos0) in &committed {
        assert!(
            !tokens.is_empty(),
            "each round must commit at least the anchor token"
        );
        assert!(
            *pos0 >= prompt.len(),
            "committed tokens start at or after prompt"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_adaptive(
    tokenizer: &MfTokenizer,
    truth: &[i32],
    prompt: &[i32],
    config: &GenerationConfig,
    vocab: usize,
    drafter: Drafter,
    cap: usize,
    floor: usize,
) -> (RawDecodeResult, Vec<i32>, ScriptedTarget) {
    let mut producer = ScriptedTarget::new(vocab, truth.to_vec(), drafter);
    let mut events = Vec::new();
    let result = run_raw_completion_speculative_adaptive(
        &mut producer,
        tokenizer,
        prompt,
        config,
        4096,
        vocab,
        cap,
        floor,
        |e| events.push(e),
    )
    .expect("adaptive run");
    // The same cursor police the fixed loop is held to: a controller that
    // changes the round size must not leave the engine ahead of the stream.
    assert_eq!(producer.cursor, result.kv_position);
    assert_eq!(result.kv_backed_token_ids.len(), result.kv_position);
    (result, collect_tokens(&events), producer)
}

/// The controller moves the round size and nothing else, so the committed
/// stream must equal the sequential one for every drafter quality.
#[test]
fn adaptive_depth_is_lossless_against_sequential() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(120);
    let (_, reference) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);

    for drafter in [Drafter::Perfect, Drafter::Useless, Drafter::Alternating] {
        let (result, tokens, _) =
            run_adaptive(&tokenizer, &truth, &prompt, &config, vocab, drafter, 8, 2);
        assert_eq!(tokens, reference, "{drafter:?}: stream diverged");
        assert_eq!(result.new_tokens, 120, "{drafter:?}");
    }
}

/// A perfect drafter must be allowed to climb: the same 120 tokens take
/// fewer verify passes than fixed block 2, which is the entire point.
#[test]
fn adaptive_depth_climbs_on_a_perfect_drafter() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(120);

    let (_, _, fixed_calls) = run_speculative(
        &tokenizer,
        &truth,
        &prompt,
        &config,
        vocab,
        Drafter::Perfect,
        2,
    );
    let (_, _, adaptive) = run_adaptive(
        &tokenizer,
        &truth,
        &prompt,
        &config,
        vocab,
        Drafter::Perfect,
        8,
        2,
    );
    assert!(
        adaptive.verify_calls.get() < fixed_calls,
        "adaptive took {} verifies against fixed block 2's {fixed_calls}",
        adaptive.verify_calls.get()
    );
}

/// A drafter that is always wrong must pin the controller at the floor, so
/// the run costs exactly what fixed block 2 costs and no deep round is paid
/// for.
#[test]
fn adaptive_depth_stays_at_the_floor_on_a_useless_drafter() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(120);

    let mut fixed = ScriptedTarget::new(vocab, truth.clone(), Drafter::Useless);
    run_raw_completion_speculative(
        &mut fixed,
        &tokenizer,
        &prompt,
        &config,
        4096,
        vocab,
        2,
        |_| {},
    )
    .expect("fixed run");
    let (_, _, adaptive) = run_adaptive(
        &tokenizer,
        &truth,
        &prompt,
        &config,
        vocab,
        Drafter::Useless,
        8,
        2,
    );
    // Rows, not just calls: a controller that climbed and fell back would
    // match the call count and still have paid for deeper verifies.
    assert_eq!(adaptive.verify_calls.get(), fixed.verify_calls.get());
    assert_eq!(adaptive.verify_rows.get(), fixed.verify_rows.get());
}

/// Rounds shortened by the budget must not feed the controller and must
/// still never write past the admitted window.
#[test]
fn adaptive_depth_respects_the_window_it_was_admitted_under() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let max_new = 40u32;
    let max_context = (prompt.len() + max_new as usize) as u32;
    let config = greedy_config(max_new);

    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect);
    let result = run_raw_completion_speculative_adaptive(
        &mut producer,
        &tokenizer,
        &prompt,
        &config,
        max_context,
        vocab,
        8,
        2,
        |_| {},
    )
    .expect("fits the admitted window");
    assert_eq!(result.new_tokens, max_new as usize);
    assert!(producer.high_water.get() <= max_context as usize);
}

/// The GDN turn snapshot (`crate::turn_snapshot`) as the speculative loop
/// drives it: the prefill stops at the cut once, with the target AND the
/// drafter both covering exactly the cut (the drafter's row `cut - 1` holds
/// the token at `cut`, which is what makes the point restorable), and the
/// stream is the one the same run without a cut produces.
#[test]
fn the_turn_snapshot_cut_sees_both_cursors_at_the_cut_in_both_walks() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt: Vec<i32> = (0..12).map(|i| truth[i % truth.len()]).collect();
    let config = greedy_config(16);
    for chunked in [false, true] {
        let run = |cut: Option<usize>| {
            let mut producer = ScriptedTarget::new(vocab, truth.clone(), Drafter::Alternating);
            if let Some(cut) = cut {
                producer = producer.with_turn_cut(cut);
            }
            if chunked {
                producer = producer.with_chunked_prefill();
            }
            let mut events = Vec::new();
            run_raw_completion_speculative(
                &mut producer,
                &tokenizer,
                &prompt,
                &config,
                4096,
                vocab,
                2,
                |e| events.push(e),
            )
            .expect("speculative run");
            (collect_tokens(&events), producer.turn_snapshots.take())
        };
        let (plain, none) = run(None);
        let (cut, taken) = run(Some(9));
        assert!(none.is_empty(), "chunked={chunked}");
        assert_eq!(taken, vec![(9, 9, 9)], "chunked={chunked}");
        assert_eq!(cut, plain, "chunked={chunked}: the cut changed the stream");
    }
}

/// The lab's probe (`runtime::spec_probe`): recording changes nothing, and
/// synthetic acceptance commits the drafter's proposals with the loop's state
/// still consistent (`run_speculative` checks the cursor).
#[test]
fn the_probe_records_without_changing_output_and_synthetic_acceptance_is_obeyed() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(12);
    let run = |drafter| run_speculative(&tokenizer, &truth, &prompt, &config, vocab, drafter, 3);

    let (_, plain, _) = run(Drafter::Alternating);
    turbospark_runtime::spec_probe::install(None);
    let (_, probed, _) = run(Drafter::Alternating);
    let record = turbospark_runtime::spec_probe::take().expect("record");
    assert_eq!(probed, plain, "recording changed the stream");
    // One margin per committed token, all from one-hot rows here.
    assert_eq!(record.margins.len(), plain.len());
    assert!(
        record.margins.iter().all(|m| *m == Some(1.0)),
        "{:?}",
        record.margins
    );
    assert!(!record.rounds.is_empty() && !record.synthetic);
    assert!(record.rounds.iter().all(|r| r.accepted <= r.width));

    // A drafter that is always wrong, accepted anyway: rounds accept all, the
    // output is no longer the model's, and no state check fires.
    turbospark_runtime::spec_probe::install(Some(1.0));
    let (result, forced, _) = run(Drafter::Useless);
    let record = turbospark_runtime::spec_probe::take().expect("record");
    assert!(record.synthetic);
    assert_eq!(result.new_tokens, 12);
    assert!(
        record.rounds.iter().all(|r| r.accepted == r.width),
        "{:?}",
        record.rounds
    );
    assert_ne!(forced, plain, "synthetic acceptance was not applied");
    assert!(
        record.margins.contains(&None),
        "a forced token has no margin"
    );

    // And rate zero accepts nothing even from a perfect drafter.
    turbospark_runtime::spec_probe::install(Some(0.0));
    let (_, none, _) = run(Drafter::Perfect);
    let record = turbospark_runtime::spec_probe::take().expect("record");
    assert!(record.rounds.iter().all(|r| r.accepted == 0));
    assert_eq!(none, plain);
}

/// A forced, cycled depth schedule: the gates' instrument for depth
/// switches, independent of any controller's judgment.
struct Schedule {
    depths: Vec<usize>,
    next: usize,
}

impl Schedule {
    fn new(depths: &[usize]) -> Self {
        Self {
            depths: depths.to_vec(),
            next: 0,
        }
    }
}

impl DepthControl for Schedule {
    fn depth(&self) -> usize {
        self.depths[self.next % self.depths.len()]
    }
    fn observe(&mut self, _offered: usize, _accepted: usize) {
        self.next += 1;
    }
    fn observe_plain(&mut self) {
        self.next += 1;
    }
}

/// Every switch the adaptive loop can make: drafting to plain, a long plain
/// stretch (past 16 rows, where a deferring head flushes on its own), plain
/// back to each depth, and depth to depth.
const SWITCHES: [usize; 31] = [
    2, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 2, 1, 0, 3, 3, 0,
];

#[test]
fn a_forced_depth_schedule_is_lossless_and_keeps_the_drafter_level() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(150);
    let (seq, reference) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);

    for drafter in [Drafter::Perfect, Drafter::Useless, Drafter::Alternating] {
        for defer in [false, true] {
            for retaining in [false, true] {
                let what = format!("{drafter:?}, defer {defer}, retaining {retaining}");
                let mut producer = ScriptedTarget::new(vocab, truth.clone(), drafter);
                if defer {
                    producer = producer.with_deferred_plain_rounds();
                }
                if retaining {
                    producer = producer.with_retaining_rollback();
                }
                let mut schedule = Schedule::new(&SWITCHES);
                let mut events = Vec::new();
                let result = run_raw_completion_speculative_with_depth(
                    &mut producer,
                    &tokenizer,
                    &prompt,
                    &config,
                    4096,
                    vocab,
                    3,
                    &mut schedule,
                    |e| events.push(e),
                )
                .expect("scheduled run");
                assert_eq!(collect_tokens(&events), reference, "{what}");
                assert_eq!(result.reason, seq.reason, "{what}");
                assert_eq!(
                    result.kv_backed_token_ids, seq.kv_backed_token_ids,
                    "{what}"
                );
                assert_eq!(producer.cursor, result.kv_position, "{what}");
                assert!(
                    producer.plain_steps.get() > 60,
                    "{what}: too few plain rounds"
                );
                assert!(
                    schedule.next > SWITCHES.len(),
                    "{what}: schedule not cycled"
                );
                // The run ends level: nothing deferred, drafter one row behind.
                assert_eq!(producer.deferred.get(), 0, "{what}: rows left deferred");
                assert_eq!(producer.drafter_cursor + 1, producer.cursor, "{what}");
            }
        }
    }
}

#[test]
fn a_plain_round_on_a_block_drafter_is_refused_by_name() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let mut producer = ScriptedTarget::new(vocab, truth, Drafter::Perfect).with_block_drafter();
    let err = run_raw_completion_speculative_with_depth(
        &mut producer,
        &tokenizer,
        &prompt,
        &greedy_config(8),
        4096,
        vocab,
        2,
        &mut Schedule::new(&[0]),
        |_| {},
    )
    .expect_err("a block drafter has no plain-round sync");
    assert!(
        matches!(err, RuntimeError::SpeculationUnavailable(ref m) if m.contains("plain round"))
    );
}

/// A producer that prices its rounds gets the priced controller from the
/// ordinary adaptive entry: a useless drafter falls to plain rounds (a few
/// probes aside) and a perfect one never leaves drafting, both lossless.
#[test]
fn a_priced_producer_falls_to_plain_rounds_only_when_drafting_does_not_pay() {
    let tokenizer = load_tokenizer();
    let vocab = tokenizer.vocab_size;
    let truth = plain_truth(&tokenizer);
    let prompt = tokenizer.encode("hi", false);
    let config = greedy_config(120);
    let (_, reference) = run_sequential(&tokenizer, &truth, &prompt, &config, vocab);
    let costs = DepthCosts::new(1.0, vec![2.1, 2.3, 3.2]).unwrap();

    let run = |drafter| {
        let mut producer = ScriptedTarget::new(vocab, truth.clone(), drafter)
            .with_costs(costs.clone())
            .with_deferred_plain_rounds()
            .with_retaining_rollback();
        let mut events = Vec::new();
        run_raw_completion_speculative_adaptive(
            &mut producer,
            &tokenizer,
            &prompt,
            &config,
            4096,
            vocab,
            3,
            // The hysteresis floor; a priced producer does not take it.
            2,
            |e| events.push(e),
        )
        .expect("adaptive run");
        assert_eq!(collect_tokens(&events), reference, "{drafter:?}");
        assert_eq!(producer.drafter_cursor + 1, producer.cursor, "{drafter:?}");
        producer
    };
    let useless = run(Drafter::Useless);
    assert!(
        useless.plain_steps.get() > 100,
        "a useless drafter kept drafting: {} plain rounds",
        useless.plain_steps.get()
    );
    assert!(
        useless.verify_calls.get() < 12,
        "{} probes",
        useless.verify_calls.get()
    );
    let perfect = run(Drafter::Perfect);
    assert_eq!(
        perfect.plain_steps.get(),
        0,
        "a perfect drafter fell to plain"
    );
}
