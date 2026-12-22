//! Produces next-token logits for [`crate::run_raw_completion`]. Ported
//! from the `LogitProducer` protocol in
//! `Runtime/Generation/LogitProducer.swift`.
//!
//! The production implementation (`RealForwardRunner`, wiring the GPU
//! kernel stack in `turbospark_gpu` to real model weights) is out of scope
//! for this port: no trained `.gturbo` weights or full kernel set are
//! available to validate one against. [`ScriptedLogitProducer`] plays the
//! same role Swift's `ScriptedLogitProducer` test fixture does — it lets
//! the loop's control flow (stop handling, detokenizer/stop-matcher
//! ordering, history bookkeeping) be exercised and tested independently of
//! the kernel stack, exactly as the upstream design intends.

use foundation::{LogitValue, TokenId};

/// Produces next-token logits for the generation loop.
pub trait LogitProducer {
    /// Clear any per-generation state (e.g. a KV cache).
    fn reset(&mut self);

    /// COMMIT to continuing from this producer's current state for the
    /// leading `N` tokens of `prompt_ids`, returning that `N`. `0` means no
    /// reuse, which is what every producer without a real KV cache returns
    /// and is why this defaults to it.
    ///
    /// Takes `&mut self` because it is not a query: a producer whose state
    /// runs PAST the agreed prefix has to move its cursor back to it before
    /// returning, and it must answer 0 when it cannot. That case is the
    /// normal one rather than the exception -- the state covers the previous
    /// reply, and the next prompt carries that reply back re-tokenized from
    /// text, which is where the two diverge.
    ///
    /// **A producer answering this MUST key on the token ids it actually
    /// FED**, never on a count it derives from its own bookkeeping. Whether
    /// the last sampled token was fed back, whether a chunked prefill ran to
    /// completion, and whether generation stopped early all differ per
    /// caller, and getting the arithmetic wrong does not crash: it answers
    /// the next turn from a state belonging to a different conversation.
    ///
    /// It must also return 0 for a state that consumed anything the ids do
    /// not DESCRIBE. Injected image embeddings are the case that exists here
    /// (`RealForwardRunner::set_prompt_vision`): a placeholder span has the
    /// same ids whatever picture filled it, so an id comparison would call
    /// two different images equal.
    fn try_reuse_prefix(&mut self, _prompt_ids: &[TokenId]) -> usize {
        0
    }

    /// Did serving the generation just started (the `reset()` that preceded
    /// it) discard a DIFFERENT session's still-nonempty state to make room?
    ///
    /// `false` for every producer without a session pool, which is every one
    /// but `RealForwardRunner` under `--session-slots > 1`
    /// (`crate::session_pool`). This answers a narrower question than "is a
    /// pool configured": a caller sizing `--session-slots` needs to know
    /// whether it is actually being CHURNED under, not merely whether the
    /// feature is on.
    fn session_slot_evicted(&self) -> bool {
        false
    }

    /// Where this prompt's prefill should stop for one pass so the producer
    /// can keep its state there for the next turn ([`Self::take_turn_snapshot`]),
    /// given that `reused` leading tokens are already in the state. `None`,
    /// the default, leaves the prefill's passes exactly as they were. Only a
    /// producer that cannot rewind on its own needs this: the real runner on
    /// a gated-DeltaNet model under `TURBOSPARK_GDN_TURN_SNAPSHOT`
    /// (`crate::turn_snapshot`). An answer is always strictly between
    /// `reused` and the prompt's length.
    fn turn_snapshot_position(&self, _prompt_ids: &[TokenId], _reused: usize) -> Option<usize> {
        None
    }

    /// Called by the generation loops when the prefill has fed exactly
    /// `position` tokens, at the position [`Self::turn_snapshot_position`]
    /// named and before anything past it. A producer that finds its state
    /// not covering exactly `position` keeps nothing. Default no-op.
    fn take_turn_snapshot(&mut self, _position: usize) {}

    /// Run one token at `position`, writing FP16 logits into `logits`
    /// (length == vocab size).
    fn produce(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String>;

    /// Run one token whose logits the caller will discard: every prompt
    /// token but the last. `scratch` is the caller's logits buffer and its
    /// contents after the call are unspecified. A producer with an output
    /// head may skip that head here, but must still advance every other
    /// per-token side effect (KV cache, position) exactly as [`Self::produce`]
    /// does. Unrelated to [`ChunkedPrefillRunner::prefill_chunk`], which
    /// runs a whole chunk and does produce usable logits.
    fn produce_prefill(
        &mut self,
        token: i32,
        position: usize,
        scratch: &mut [LogitValue],
    ) -> Result<(), String> {
        self.produce(token, position, scratch)
    }
}

/// A [`LogitProducer`] that can also process a whole prefill chunk in one
/// call, writing the logits state for the position immediately after the
/// chunk. Ported from the `ChunkedPrefillRunner` protocol in
/// `Runtime/Generation/LogitProducer.swift`; only the logits-output mode is
/// ported (the fused-greedy-head shortcut needs a real forward pass to be
/// meaningful — see `DEVIATIONS.md`).
///
/// **The bar an implementor is held to is byte-identity with the sequential
/// path, not coherence.** A chunk must leave the same logits and the same
/// engine state (KV rows, position cursor) that `produce_prefill` over the
/// same tokens would; `crates/runtime/tests/real_forward_gemma4_chunked.rs`
/// asserts that against a NON-chunked reference, never against a second
/// chunked run, which agrees with the first whenever both are wrong the
/// same way. Two implementors today: [`ScriptedLogitProducer`] below and
/// `RealForwardRunner` on the real Gemma 4 flow (`docs/BATCHED_PREFILL.md`
/// step 1), which refuses every other family by name.
pub trait ChunkedPrefillRunner: LogitProducer {
    /// Runs `tokens` (a prefill chunk) starting at `start_position`,
    /// writing the resulting logits into `logits`.
    fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String>;

    /// Runs one outer chunk and identifies whether it contains the final
    /// prompt token. Implementors that do not distinguish headless chunks
    /// retain the original [`Self::prefill_chunk`] behavior.
    fn prefill_chunk_with_status(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        is_final_prompt_chunk: bool,
    ) -> Result<(), String> {
        let _ = is_final_prompt_chunk;
        self.prefill_chunk(tokens, start_position, logits)
    }
}

/// A [`LogitProducer`] that can also DRAFT tokens ahead of itself and VERIFY
/// a block of them in one pass, which is what [`crate::run_raw_completion_speculative`]
/// drives (`docs/MTP.md`; measured 1.44x at block 2 on the `qwen3_5` MTP head).
///
/// Deliberately NOT object-safe: `Checkpoint` is an associated type because
/// what a rollback has to restore is the producer's business. On the one real
/// implementor it is a whole gated-DeltaNet snapshot, which is also why
/// [`Self::rollback`] is the expensive call in the round and why the block
/// size that pays is small.
///
/// **Every method here is about the DRAFTER except [`Self::verify`], which is
/// the target model.** Conflating the two is the mistake the shape guards
/// against: the drafter and the target keep separate caches at separate
/// cursors, and a round advances them to DIFFERENT positions -- the target
/// goes back to where the block started and replays, while the drafter goes
/// to where the accepted prefix ended and continues, because it cannot
/// recompute rows whose hidden states the replay has overwritten.
pub trait SpeculativeProducer: LogitProducer {
    /// What [`Self::rollback`] restores.
    type Checkpoint;

    /// Expert reads requested so far, count and bytes, when the producer
    /// routes experts. Read around a verify by the lab's probe only.
    fn expert_counters(&self) -> Option<(u64, u64)> {
        None
    }

    /// Called with `true` before a speculative run's first forward and with
    /// `false` after its last, on every exit. A producer that serves rounds
    /// on different kernels from plain decode switches here, so that the
    /// run's one-row steps and its verifies share one arithmetic. No-op by
    /// default.
    fn set_speculating(&mut self, _on: bool) {}

    /// Advance the drafter over a known pair without producing logits: the
    /// prompt walk. `next` is the token at `position + 1`, which during a
    /// prompt is known rather than guessed.
    ///
    /// **Skipping this is not a soft failure.** A drafter whose cache was
    /// never primed attends over rows nobody wrote: no error, finite logits,
    /// plausible tokens, and a depressed accept length that reads as a
    /// verdict about speculation rather than as a bug.
    fn prime_drafter(&mut self, next: TokenId, position: usize) -> Result<(), String>;

    /// Round costs, in plain decode steps, when this producer prices its
    /// rounds. An adaptive run then takes [`crate::EstimatedDepth`], whose
    /// floor is depth 0 (a plain round, [`Self::plain_step`]), instead of
    /// [`crate::AdaptiveDepth`]. `None` by default.
    fn depth_costs(&self) -> Option<crate::DepthCosts> {
        None
    }

    /// A plain round (adaptive depth 0): `token` through the target at
    /// `position`, writing its logits, with the drafter kept level.
    ///
    /// At a round start the target covers `[0, position)` and the drafter
    /// `[0, position - 1)`: its row at `position - 1` pairs the target's
    /// state there with `token`, and the round's first draft step writes
    /// it. A plain round has no draft step, so it writes that row itself,
    /// or defers it to [`Self::sync_drafter`]; skipping it leaves the next
    /// drafting round stepping off the drafter's cursor. The default primes
    /// it now with [`Self::prime_drafter`], BEFORE the target step: on an
    /// MTP head that step overwrites the hidden state the row reads.
    fn plain_step(
        &mut self,
        token: TokenId,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        let row = position
            .checked_sub(1)
            .ok_or("a plain round at position 0 has no drafter row to write")?;
        self.prime_drafter(token, row)?;
        self.produce(token, position, logits)
    }

    /// Writes the drafter rows plain rounds deferred, so the drafter covers
    /// one row less than the target again. The loop calls it before every
    /// drafting round and once when a run ends. A no-op by default.
    fn sync_drafter(&mut self) -> Result<(), String> {
        Ok(())
    }

    /// Whether [`Self::prefill_chunk_priming_drafter`] can take the prompt in
    /// chunks with the drafter open, priming it as it goes. The default is
    /// no, and the speculative loop then prefills one token at a time.
    fn supports_chunked_drafter_prefill(&self) -> bool {
        false
    }

    /// The span the speculative loop hands [`Self::prefill_chunk_priming_drafter`]
    /// at a time. The default is the runtime's default chunk; a producer
    /// whose prefill only takes a faster path at wider micro-batches (the
    /// ANE prefill split needs 512 rows or more) asks for more.
    fn drafter_prefill_chunk(&self) -> usize {
        foundation::DEFAULT_CHUNK_SIZE as usize
    }

    /// One prompt chunk through the target's chunked prefill, priming the
    /// drafter over every position whose next token is known, the same
    /// pairs the token-at-a-time walk primes with [`Self::prime_drafter`].
    /// `next_token` is the prompt token after this chunk, `None` when the
    /// chunk ends the prompt; that last position is left for the first
    /// draft step, as in the token-at-a-time walk. Writes the logits for the
    /// position after the chunk's last token. Called only when
    /// [`Self::supports_chunked_drafter_prefill`] is true.
    fn prefill_chunk_priming_drafter(
        &mut self,
        tokens: &[TokenId],
        start_position: usize,
        logits: &mut [LogitValue],
        next_token: Option<TokenId>,
    ) -> Result<(), String> {
        let _ = (tokens, start_position, logits, next_token);
        Err("this producer has no chunked drafter prefill".to_string())
    }

    /// One drafting step. Writes the DRAFTER's logits, so the caller samples
    /// with the same shaping the target is sampled with and, once rejection
    /// sampling lands, still has the proposal distribution it needs.
    fn draft_step(
        &mut self,
        token: TokenId,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String>;

    /// Whether this producer drafts a whole block in ONE pass, driving
    /// [`Self::draft_block`] instead of [`Self::draft_step`]. The loop asks
    /// once per round and branches on the answer, so a step-wise drafter
    /// never sees `draft_block` and a block drafter never sees `draft_step`.
    ///
    /// A method rather than data on the request because it is a property of
    /// the PRODUCER (which drafter is open), not of the caller's shaping.
    fn drafts_block_passes(&self) -> bool {
        false
    }

    /// Whether [`Self::draft_block`] may return fewer proposals than asked,
    /// at least one, because the drafter doubts the rest. The loop verifies
    /// what it got.
    fn draft_may_cut(&self) -> bool {
        false
    }

    /// The most proposals a prompt-copy round may verify
    /// (`crate::prompt_copy`), 0 when this producer takes none. A copy round
    /// feeds up to this many proposals plus the confirmed token in one
    /// verify, so a producer returns at most its verify width minus one.
    fn copy_draft_max(&self) -> usize {
        0
    }

    /// Called on a round the loop drafts by prompt copy instead of through
    /// the drafter, before that round's verify: a drafter whose context is
    /// filled from the PREVIOUS verify's captures takes them now, because
    /// this round's verify overwrites them.
    fn skip_drafter_round(&mut self, base: usize) -> Result<(), String> {
        let _ = base;
        Ok(())
    }

    /// One whole-block draft: `block` proposals for positions `base + 1 ..=
    /// base + block`, written in order into `proposals` (cleared first).
    ///
    /// `anchor` is the token occupying `base` -- the last committed token,
    /// whose embedding is a block drafter's bonus row and whose id seeds
    /// its selector. Step-wise drafters never reach here; the default
    /// errors rather than silently drafting one token, which would pass
    /// every losslessness gate while proposing a block of one.
    fn draft_block(
        &mut self,
        anchor: TokenId,
        base: usize,
        block: usize,
        proposals: &mut Vec<TokenId>,
    ) -> Result<(), String> {
        let _ = (anchor, base, block, proposals);
        Err("this drafter is step-wise; drive it with draft_step".to_string())
    }

    /// Nodes per TREE round (`TURBOSPARK_DFLASH_TREE`), or `None` when this
    /// producer verifies chains only. A tree round replaces the chain's
    /// draft and verify with [`Self::draft_tree`] / [`Self::verify_tree`]
    /// and compacts the accepted path with [`Self::compact_tree`] before
    /// the round-end helpers, which then run as for a chain.
    fn tree_nodes(&self) -> Option<usize> {
        None
    }

    /// A tree draft anchored at `anchor` (the token at `base`): `tree` gets
    /// the nodes, parents before children, `tokens` each node's token.
    fn draft_tree(
        &mut self,
        anchor: TokenId,
        base: usize,
        nodes: usize,
        tree: &mut Vec<crate::DflashTreeNode>,
        tokens: &mut Vec<TokenId>,
    ) -> Result<(), String> {
        let _ = (anchor, base, nodes, tree, tokens);
        Err("this producer verifies chains only".to_string())
    }

    /// The tree verify: `feed[s]` at slot `s`, whose row continues from
    /// `parent[s]`'s (`-1` at the anchor's slot 0). Row `s` of `logits` is
    /// the chain verify's over slot `s`'s root path.
    fn verify_tree(
        &mut self,
        feed: &[TokenId],
        parent: &[i32],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        let _ = (feed, parent, base, logits);
        Err("this producer verifies chains only".to_string())
    }

    /// Moves the accepted path's slots (`path[0] == 0`, increasing) to rows
    /// `0..path.len()`, where the chain's round-end helpers read them.
    fn compact_tree(&mut self, base: usize, path: &[u32]) -> Result<(), String> {
        let _ = (base, path);
        Err("this producer verifies chains only".to_string())
    }

    /// Move the drafter's cursor to `position`, where the accepted prefix
    /// ended.
    fn rewind_drafter(&mut self, position: usize) -> Result<(), String>;

    /// Capture enough target state to undo an over-long verify.
    fn checkpoint(&mut self) -> Self::Checkpoint;

    /// Restore the target to `point`. The drafter is NOT rewound by this;
    /// see the trait note.
    fn rollback(&mut self, point: &Self::Checkpoint);

    /// Whether [`LogitProducer::produce_prefill`] is safe to drive this
    /// producer's drafter with during a speculative prefill. `false` by
    /// default.
    ///
    /// The question is WHERE the drafter reads the trunk, and the two
    /// drafters answer it differently (`docs/DFLASH2.md` section 2): the
    /// DFlash2 taps are RAW layer outputs, captured per layer ahead of the
    /// head-skip early return, so skipping the head changes nothing they
    /// see. The MTP head's input is the trunk's POST-FINAL-NORM state --
    /// exactly what `produce_prefill` skips -- so a headless prefill would
    /// prime it from the PREVIOUS token's normed hidden: no error, plausible
    /// proposals, a depressed accept length that reads as a verdict about
    /// the head.
    fn supports_headless_prefill(&self) -> bool {
        false
    }

    /// Record the tokens a round COMMITTED and the verify FED, at `pos0`,
    /// so a later turn can reuse the KV they built (`crate::kv_prefix`).
    /// The batched half of what [`LogitProducer::produce`] records for the
    /// sequential path: a verify feeds a block and only the caller knows
    /// how much of it survived, so the loop reports it here after the round.
    /// Default no-op, for every producer without a real KV cache.
    fn record_committed(&mut self, _tokens: &[TokenId], _pos0: usize) {}

    /// Fold the first `keep_rows` rows of the last verify into the target's
    /// recurrent state. The round-end half of the LAZY verify tape
    /// (`TURBOSPARK_GDN_LAZY_TAPE`): a verify that records lazily leaves the
    /// state at the block start, and EVERY round -- full acceptance
    /// included -- ends by folding exactly its committed rows. `keep_rows`
    /// is the confirmed token plus every committed proposal, the same count
    /// [`Self::rollback_retaining`] takes. A no-op by default and whenever
    /// there is nothing pending (the eager path never defers; a partial
    /// round's retaining rollback already folded its kept rows), so the
    /// caller can invoke it unconditionally after the accept decision.
    fn commit_pending(&mut self, _keep_rows: usize) -> Result<(), String> {
        Ok(())
    }

    /// Discard any pending verify tape and rewind any speculative uncommitted
    /// state to where the verify started. Default no-op for producers that do
    /// not record a lazy tape. Called when an error occurs during a round
    /// between `verify` and `commit_pending`.
    fn discard_pending(&mut self) {}

    /// Whether [`Self::rollback_retaining`] can run: the producer records
    /// what each verify consumed and can replay an accepted prefix's
    /// recurrent state over it. `false` by default; a caller that gets
    /// `false` falls back to [`Self::rollback`] plus a shortened re-verify.
    fn supports_retaining_rollback(&self) -> bool {
        false
    }

    /// Restore the target to `point` while KEEPING the first `keep_rows`
    /// rows the last verify fed: their KV rows stay in place and any
    /// recurrent state is replayed across them, so the verify's own logits
    /// for row `keep_rows - 1` remain valid and the caller does not
    /// re-verify. `keep_rows` counts the confirmed token plus the accepted
    /// proposals; the bonus is not fed yet and is not part of the count.
    ///
    /// Errors rather than degrading when there is no tape for this
    /// checkpoint: the caller's alternative is the expensive path, and
    /// silently doing the expensive thing is how a broken fast path hides.
    fn rollback_retaining(
        &mut self,
        _point: &Self::Checkpoint,
        _keep_rows: usize,
    ) -> Result<(), String> {
        Err("this producer does not record a verify tape".to_string())
    }

    /// Run `feed.len()` positions through the TARGET starting at `base`,
    /// writing one full-vocab row per fed token. Row `i` predicts the token
    /// after `feed[i]`.
    fn verify(
        &mut self,
        feed: &[TokenId],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String>;
}

/// A fixed sequence of pre-scripted logit vectors, replayed in order. Errors
/// once exhausted. Mirrors the Swift validation suite's
/// `ScriptedLogitProducer` fixture: it decouples decode-loop control flow
/// from the kernel stack.
pub struct ScriptedLogitProducer {
    steps: Vec<Vec<LogitValue>>,
    cursor: usize,
}

impl ScriptedLogitProducer {
    pub fn new(steps: Vec<Vec<LogitValue>>) -> Self {
        Self { steps, cursor: 0 }
    }
}

impl LogitProducer for ScriptedLogitProducer {
    fn reset(&mut self) {
        self.cursor = 0;
    }

    fn produce(
        &mut self,
        _token: i32,
        _position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        let step = self
            .steps
            .get(self.cursor)
            .ok_or_else(|| "ScriptedLogitProducer exhausted its scripted steps".to_string())?;
        if step.len() != logits.len() {
            return Err(format!(
                "scripted step {} has {} logits, expected {}",
                self.cursor,
                step.len(),
                logits.len()
            ));
        }
        logits.copy_from_slice(step);
        self.cursor += 1;
        Ok(())
    }
}

impl ChunkedPrefillRunner for ScriptedLogitProducer {
    /// Consumes exactly one scripted step per call, regardless of
    /// `tokens.len()` — a real chunked kernel processes the whole chunk in
    /// one dispatch and writes one logits state, so one script step per
    /// `prefill_chunk` call is the scripted analog.
    fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        _start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("prefill_chunk called with an empty chunk".to_string());
        }
        self.produce(*tokens.last().unwrap(), 0, logits)
    }
}
