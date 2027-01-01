use foundation::{LogitValue, TokenId};

use super::real_forward::{RealForwardRunner, RollbackPoint};
use crate::producer::{ChunkedPrefillRunner, LogitProducer, SpeculativeProducer};

impl LogitProducer for RealForwardRunner {
    fn reset(&mut self) {
        if let Some(hist) = &mut self.router_hist {
            hist.reset_request();
        }
        // PARK the live session rather than clobbering it, whenever there is
        // a pool to park it IN and something worth parking. This is the path
        // that actually fixes multi-conversation stomping
        // (`crates/server/CLAUDE.md`'s `--session-slots` Gotcha): every
        // caller that finds no match on the live session -- including the
        // speculative loop, which never calls `try_reuse_prefix` at all --
        // reaches `reset()`, and it used to destroy whatever conversation
        // was live with no chance to continue it later. Guarded on
        // `session_pool.capacity() > 0`, which is false at the default
        // `--session-slots 1`, so this is a true no-op there.
        self.session_slot_evicted = false;
        // Taints a state a late buffer spoiled, before it can be parked.
        self.live_state_is_sound();
        if self.session_pool.capacity() > 0 && self.kv.position() > 0 {
            let promoted = self.session_pool.take_lru();
            // The slot about to be overwritten (`kv.reset()` below) is an
            // EVICTION, reportable via `session_slot_evicted`, only if it
            // held a real conversation. A freshly-allocated slot that has
            // never served a request (`position() == 0`, every parked slot
            // at open) costs nothing to overwrite.
            self.session_slot_evicted = promoted.kv.position() > 0;
            let outgoing = self.swap_live_session(promoted);
            self.session_pool.park(outgoing);
        }
        // Cleared HERE, beside the cache it describes, so the two can never
        // disagree about what the state holds.
        self.kv_prefix.clear();
        // `prompt_vision` deliberately survives this generation-start reset.
        // Keep the fresh prefix tainted while that map is active: the state
        // about to be produced depends on pixels that placeholder ids do not
        // identify, and may later be parked in the session pool. Clearing
        // the map after the turn must not make those image-derived rows
        // eligible for token-prefix reuse.
        if self.prompt_vision.is_some() {
            self.kv_prefix.taint();
        }
        self.batched_tape = None;
        self.batched_tape_row0 = None;
        // Zeroed state IS the committed boundary of an empty context.
        self.gdn_state_clean = true;
        self.unsnapshotted_checkpoint_alive = false;
        self.unsnapshotted_checkpoint_tainted = false;
        self.deferred_gdn_snapshot = None;
        self.turn_snapshot = None;
        self.kv.reset();
        if let Some(qwen) = self.real_qwen.as_mut() {
            qwen.reset();
        }
        if let Some(qwen4) = self.real_qwen4.as_mut() {
            qwen4.reset();
        }
        if let Some(lfm3) = self.real_lfm3.as_mut() {
            lfm3.reset();
        }
        if let Some(mistral5) = self.real_mistral5.as_mut() {
            mistral5.reset();
        }
        if let Some(nemotron_h) = self.real_nemotron_h.as_mut() {
            nemotron_h.reset();
        }
        // Inkling 2's 48 slots each carry four conv tails, which a new
        // generation must not inherit.
        if let Some(ink) = self.real_inkling2.as_mut() {
            ink.reset();
        }
        // The router's block summaries are per-generation context, and an
        // image row's key is not a function of its token id, so nothing this
        // family produces is eligible for token-prefix reuse.
        if let Some(uocr2) = self.real_unlimited_ocr2.as_mut() {
            uocr2.reset();
            self.kv_prefix.taint();
        }
        // The head keeps its OWN KV, so the trunk's reset leaves it holding
        // the previous generation's context -- the same shape of leak
        // Gotcha 4 records for the GDN recurrent state, one cache over.
        if let Some(mtp) = self.real_mtp.as_mut() {
            mtp.reset();
        }
        // And the drafter its own, one cache over again.
        if let Some(dflash) = self.real_dflash.as_mut() {
            dflash.reset();
        }
        // Re-arm the residual capture for the next generation, so a caller
        // that opens once and walks a corpus gets one snapshot per prompt
        // rather than one per process.
        if let Some(capture) = self.resid_capture.as_mut() {
            capture.note_generation_start();
        }
        // **`prompt_vision` IS DELIBERATELY NOT CLEARED HERE, and M-V5 had it
        // the other way round.** `reset` is called at the START of a
        // generation by `run_raw_completion` itself, and a caller sets the
        // injection map just BEFORE that call -- so clearing here destroyed
        // the map for the very prompt it belonged to, and every `--image` run
        // prefilled placeholder embeddings and hallucinated. Measured on the
        // real install: the model described a page it had not been shown, with
        // the right prompt length and no error anywhere.
        //
        // Nothing caught it because every test that existed drove `produce`
        // directly. `an_injected_map_survives_the_generation_loops_own_reset`
        // is the guard, and it goes through `run_raw_completion`.
        //
        // What this field's lifetime rests on instead is the CALLER consuming
        // it: `clear_prompt_vision` after each turn, which is what the CLI's
        // page loop does. A caller who forgets gets NO injection on the next
        // turn rather than the previous page's -- the safe direction, since a
        // model handed placeholder embeddings answers vaguely instead of
        // describing the wrong picture confidently.

        // Last, because the resets above wait on passes they own: every state
        // a failed buffer could have touched is empty now.
        self.context.clear_fault();
    }

    fn produce(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        // A per-token pass overwrites the scratch the tape's row inputs sit
        // in and advances the state they describe, so whatever a previous
        // verify recorded describes nothing after it. Under the LAZY tape a
        // surviving record also means the state never got its commit: the
        // eager path could silently discard the tape because the state was
        // already advanced, but discarding a lazy tape would leave the state
        // at the block start while the KV moves on -- fluent wrong output on
        // every later token. Refuse by name instead.
        self.refuse_uncommitted_lazy_tape()?;
        // qwen4_exp's MTP head follows a sequential decode: the row it owes
        // at `position - 1` reads `wide_x` row 0, which this pass
        // overwrites, so it is taken first. A no-op when the speculative
        // loop already primed it, and without a following head.
        if self.qwen4_mtp_open() {
            gpu::autorelease_pool(|| self.qwen4_mtp_follow(token, position))
                .map_err(|e| e.to_string())?;
        }
        // An eager advance: any outstanding snapshot-less round checkpoint
        // gets its deferred snapshot, and the state is no longer a committed
        // boundary a later round checkpoint could skip snapshotting.
        self.note_eager_advance();
        self.batched_tape = None;
        self.batched_tape_row0 = None;
        if let Some(hist) = &mut self.router_hist {
            hist.begin_batch(
                if self.skip_head { "prefill" } else { "decode" },
                position,
                1,
            );
        }
        let result = gpu::autorelease_pool(|| self.produce_inner(token, position, logits))
            .map_err(|e| e.to_string());
        let result = self.unless_gpu_fault(result);
        if let Some(hist) = &mut self.router_hist {
            hist.end_batch(result.is_ok());
        }
        // Recorded only on SUCCESS, and after the call: a failed forward may
        // have left the KV half-written, and a record naming a position the
        // pass did not complete is the one lie this whole mechanism exists to
        // avoid. `produce_prefill` routes through here, so this is the single
        // recording point for both.
        if result.is_ok() {
            self.kv_prefix.record(&[token], position);
        } else {
            self.kv_prefix.taint();
        }
        result
    }

    /// See `crate::kv_prefix`. Answers 0 unless the host opted in with
    /// [`RealForwardRunner::set_prefix_reuse`], so every existing caller
    /// keeps resetting and prefilling from position 0.
    ///
    /// COMMITS by moving the KV cursor back to the agreed prefix, and the
    /// two refusals around that are the whole safety argument:
    ///
    /// - a family with RECURRENT state (the gated-DeltaNet layers on the
    ///   qwen flows) folds history into a fixed-size accumulator through a
    ///   non-invertible update, so there is no going back without the ~60 MiB
    ///   snapshot `RollbackPoint` carries -- and nobody took one last turn.
    ///   `rewind_by` would leave that state describing tokens the KV no
    ///   longer holds, which is fluent wrong output rather than an error.
    /// - a SLIDING-WINDOW ring can only go back as far as its slack
    ///   (`max_safe_rewind`); past that the rows were overwritten by this
    ///   generation and attending over them is the same silent failure.
    ///
    /// Both refuse by returning 0, which costs a full prefill and nothing
    /// else.
    fn try_reuse_prefix(&mut self, prompt_ids: &[TokenId]) -> usize {
        // An image prompt's placeholder ids do not identify its pixels. In
        // particular, do not let `select_session` replace the tainted live
        // slot with an apparently matching parked slot from another request.
        if !self.prefix_reuse_enabled || self.prompt_vision.is_some() {
            return 0;
        }
        if !self.live_state_is_sound() {
            return 0;
        }
        // Swap in whichever PARKED session best continues this prompt,
        // before scoring the live one. A no-op at `session_pool.capacity()
        // == 0` (the default), which is the whole byte-identity guarantee
        // for that case. See `Self::select_session`.
        let swapped = self.select_session(prompt_ids);
        let keep = self.kv_prefix.common_prefix(prompt_ids);
        if keep == 0 {
            return 0;
        }
        let cursor = self.kv.position();
        if keep > cursor {
            return 0;
        }
        let back = cursor - keep;
        // qwen4_exp's MTP head ends a turn one row behind the trunk: a
        // speculative run rewinds it to the last accepted proposal, and a
        // sequential one keeps it there (`families/qwen4/mtp.rs`, "Sequential
        // turns"), possibly with rows still deferred, which are written
        // first. The lagging row pairs the turn's last trunk residual, still
        // in `wide_x` row 0 (the catch-up restores it), with the prompt
        // token at `keep`, so a pure continuation heals it with one priming
        // step before the new prompt's first micro-batch overwrites row 0.
        // Anything else (a rewind, a swap, a head further behind, a failed
        // catch-up) refuses and the turn re-prefills; its `reset` drops
        // whatever the head held.
        if self.qwen4_mtp_open() {
            if back != 0 || swapped {
                return 0;
            }
            if let Err(e) = gpu::autorelease_pool(|| self.qwen4_mtp_catch_up()) {
                eprintln!("[qwen4-mtp] prefix reuse refused: deferred head rows failed: {e}");
                return 0;
            }
            let head_at = self.qwen4_mtp_kv_position();
            if head_at == keep {
                return keep;
            }
            if head_at + 1 != keep {
                return 0;
            }
            return match self.qwen4_mtp_step(prompt_ids[keep], keep - 1, 0, None) {
                Ok(()) => keep,
                Err(e) => {
                    eprintln!("[qwen4-mtp] prefix reuse refused: head catch-up failed: {e}");
                    0
                }
            };
        }
        // THE DRAFTER'S CONTINUITY GUARD. A drafter's context KV is
        // target-derived rows for exactly the span its own cursor covers,
        // and it is NOT part of a session slot, so neither a rewind nor a
        // swap leaves it describing this prompt: a rewind opens a hole
        // BEHIND its cursor (the skipped prefix's rows were never written
        // in this open), and a swap hands it the previous conversation's
        // rows. Both draft over rows nobody or nobody-here wrote -- wrong
        // proposals with no error anywhere, which reads as an acceptance
        // verdict rather than as a bug. So a drafter install reuses only
        // the PURE-CONTINUATION case: nothing rewound, nothing swapped,
        // and the drafter's cursor within ONE row of the reuse point. The
        // one row is the BONUS LAG: the loop rewinds the drafter to the
        // last accepted proposal and leaves the bonus row for the next
        // round to write. A continued turn prefills first, so the row is
        // written before that (`write_pending_drafter_row`). A bigger lag
        // (a run that ended on plain steps, whose produce-captures cover
        // one row) refuses: the hole would draft over rows nobody wrote.
        // A GDN model cannot rewind on its own, but a turn snapshot at or
        // below the match can stand in for the state there
        // (`crate::turn_snapshot`, off by default). Never after a swap: the
        // swap dropped this session's point, and the incoming slot has none.
        // The session-pool guard below still applies first, in its own terms.
        if back > 0
            && !swapped
            && self.real_qwen.is_some()
            && !(self.session_pool.capacity() > 0 && back > keep)
        {
            if let Some(at) = self.try_restore_turn_snapshot(keep) {
                return at;
            }
        }
        // Inkling 2's conv tails advance in place and have no snapshot at an
        // earlier position, so only a pure continuation keeps them right.
        if self.real_inkling2.is_some() && (back != 0 || swapped) {
            return 0;
        }
        if self.real_dflash.is_some() || self.real_mtp.is_some() || self.inkling2_dspark_open() {
            if back != 0 || swapped {
                return 0;
            }
            // Written HERE, not left for the next pass: the prefill about to
            // run overwrites the residual or capture this row is made from.
            if let Err(e) =
                gpu::autorelease_pool(|| self.write_pending_drafter_row(prompt_ids, keep))
            {
                eprintln!("[drafter] prefix reuse refused: {e}");
                return 0;
            }
        }
        // mistral_large5's next pass caches the row its head is behind by.
        if self.mistral5_mtp().is_some()
            && (back != 0 || swapped || !self.mistral5_mtp_continues_at(keep))
        {
            return 0;
        }
        if back > 0 {
            if !self.supports_prefix_rewind() {
                return 0;
            }
            if back > self.kv.max_safe_rewind() {
                return 0;
            }
            // A session pool changes what a small `keep` MEANS, but only for
            // the session that `select_session` did NOT already vet.
            //
            // When it found nothing better than what was already live
            // (`swapped == false`), a shallow `keep` is exactly as
            // suspicious as it always was pre-pooling, and now more
            // dangerous: without a pool, a shallow match against an
            // unrelated prompt is harmless (the discarded tail was never
            // going to be read again). WITH a pool, that same shallow match
            // is DESTRUCTIVE -- it silently overwrites the live session's
            // real content in place instead of PARKING it, because parking
            // only happens inside `reset()`, which this rewind path exists
            // specifically to avoid calling. Measured on a real install:
            // two conversations sharing nothing but a chat template's
            // opening tokens (`<bos><start_of_turn>user\n`, 6 tokens on
            // Gemma 4) still score a nonzero `keep` against each other, and
            // a session live on that shared prefix gets its real content
            // clobbered by the unrelated turn before the pool ever gets a
            // chance to preserve it.
            //
            // When `select_session` DID swap, the pool has already done the
            // vetting: this candidate beat every other live-or-parked
            // option FOR THIS PROMPT, so a small `keep` here is not a
            // coincidence to distrust, it is this codebase's own
            // established norm for what real reuse looks like (the CLI's
            // real chat REPL measures 13/33 and 29/49 -- 39% and 59% --
            // as WORKING reuse, both of which a `back > keep` bar would
            // refuse). Refusing the swap's own verdict here would not save
            // this session; it would force ANOTHER reset() that re-parks
            // the very session `select_session` just picked, evicts
            // whatever else was parked to make room for a THIRD, and ends
            // up reusing nothing at all -- measured: exactly this cascade,
            // needlessly evicting an unrelated third conversation's session
            // to serve a request that already had its own real match in
            // hand.
            if self.session_pool.capacity() > 0 && !swapped && back > keep {
                return 0;
            }
            self.kv.rewind_by(back);
            self.kv_prefix.rewind_to(keep);
        }
        keep
    }

    fn produce_prefill(
        &mut self,
        token: i32,
        position: usize,
        scratch: &mut [LogitValue],
    ) -> Result<(), String> {
        self.skip_head = true;
        let result = self.produce(token, position, scratch);
        self.skip_head = false;
        result
    }

    fn session_slot_evicted(&self) -> bool {
        self.session_slot_evicted
    }

    fn turn_snapshot_position(&self, prompt_ids: &[TokenId], reused: usize) -> Option<usize> {
        self.turn_snapshot_cut(prompt_ids, reused)
    }

    fn take_turn_snapshot(&mut self, position: usize) {
        foundation::engaged!("gdn_turn_snapshot");
        self.take_turn_snapshot_at(position);
    }
}

/// The MTP head as a drafter and the M-row pass as the verify
/// (`docs/MTP.md`). Every method here is a thin forward to an inherent one
/// that already existed and was reachable only from
/// `crates/bench/tests/mtp_accept_length_probe.rs`; the trait is what lets
/// `run_raw_completion_speculative` drive them.
///
/// The three refusals the pieces carry are NOT re-stated here, deliberately.
/// `mtp_draft_step` errors on an install with no head or a step off the
/// drafter's cursor, and `produce_batched` refuses a non-dense, non-INT4 or
/// KV-wrapping block by name. Restating them would be a second copy of a
/// condition that has to agree with the first, and the failure mode of
/// disagreeing is a refusal message that names the wrong cause.
impl SpeculativeProducer for RealForwardRunner {
    fn expert_counters(&self) -> Option<(u64, u64)> {
        let c = self.phase_counters();
        Some((c.expert_requests, c.expert_io_bytes_requested))
    }

    type Checkpoint = RollbackPoint;

    fn set_speculating(&mut self, on: bool) {
        use crate::real_forward_dispatch::{dflash_tile_mode, int4_mma8_setting};
        let setting = int4_mma8_setting();
        let mode = match self.real_dflash.as_ref().filter(|_| on) {
            Some(d) => dflash_tile_mode(setting, self.arch.num_experts == 0, d.block),
            None => setting.plain(),
        };
        self.context.set_int4_mma8(mode);
    }

    // WHICH DRAFTER answers is a property of the open state, and at most
    // one is ever open in practice: the CLI refuses a request that names
    // both. If both somehow are, the BLOCK drafter wins here, which keeps
    // `drafts_block_passes` and the priming/rewind pair in one branch.
    // Exactly one drafter open, on the dense qwen flow: the MTP head primes
    // per row, the DFlash2 drafter from the per-layer aux captures the driver
    // encodes beside the trunk. qwen4_exp's MTP head primes once per
    // micro-batch of its own driver. An image prompt already keeps the
    // speculative loop off (the verify is vision-blind).
    // `TURBOSPARK_MTP_CHUNKED_PREFILL=0` / `TURBOSPARK_DFLASH_CHUNKED_PREFILL=0`
    // keep the token-at-a-time walk, for A/B runs and as kill switches.
    fn supports_chunked_drafter_prefill(&self) -> bool {
        // Inkling 2's block drafters read taps the multi-row pass already
        // records for every row.
        if self.real_inkling2.is_some() {
            return crate::families::qwen::dflash_chunked_prefill()
                && self.inkling2_chunked_drafter_prefill();
        }
        let mtp_chunked = std::env::var("TURBOSPARK_MTP_CHUNKED_PREFILL").as_deref() != Ok("0");
        // qwen4_exp's head primes from its own chunked driver
        // (`families/qwen4/prefill.rs`).
        if self.real_qwen4.is_some() {
            return mtp_chunked && self.qwen4_chunked_drafter_prefill();
        }
        // Its chunk driver keeps an open head level by itself.
        if let Some(state) = &self.real_mistral5 {
            return mtp_chunked && state.chunked_prefill() && self.mistral5_mtp().is_some();
        }
        let mtp = mtp_chunked && self.real_mtp.is_some() && self.real_dflash.is_none();
        let dflash = crate::families::qwen::dflash_chunked_prefill()
            && self.real_dflash.is_some()
            && self.real_mtp.is_none();
        if self.real_muse.is_some() {
            return dflash && self.prompt_vision.is_none();
        }
        (mtp || dflash)
            && self.real_qwen.as_ref().is_some_and(|q| q.dense)
            && self.prompt_vision.is_none()
    }

    // The ANE prefill split engages only on micro-batches of 512 rows or
    // more, and the default 128-token span would keep a DFlash2 prompt on
    // Steel. Its width while the split is on and can take the drafter (no
    // MTP head; `ane_prefill_steel_rows`), the default otherwise.
    fn drafter_prefill_chunk(&self) -> usize {
        #[cfg(feature = "ane-prefill")]
        if let Some(width) = self.ane_prefill_drafter_chunk() {
            return width;
        }
        if self.real_mistral5.is_some() {
            return self.default_prefill_chunk();
        }
        foundation::DEFAULT_CHUNK_SIZE as usize
    }

    fn prefill_chunk_priming_drafter(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        next_token: Option<i32>,
    ) -> Result<(), String> {
        // As `prefill_chunk`: a chunk pass overwrites the scratch the verify
        // tape lives in, advances the state eagerly, and the KV it writes is
        // a reusable prefix.
        self.refuse_uncommitted_lazy_tape()?;
        self.note_eager_advance();
        self.batched_tape = None;
        self.batched_tape_row0 = None;
        let result = gpu::autorelease_pool(|| {
            if self.real_inkling2.is_some() {
                self.prefill_chunk_real_inkling2_priming_drafter(
                    tokens,
                    start_position,
                    logits,
                    next_token.is_none(),
                )
            } else if self.real_qwen4.is_some() {
                self.prefill_chunk_real_qwen4_priming_mtp(
                    tokens,
                    start_position,
                    logits,
                    next_token,
                )
            } else if self.real_mistral5.is_some() {
                self.prefill_chunk_is_final = next_token.is_none();
                let result = self.prefill_chunk_real_mistral5(tokens, start_position, logits);
                self.prefill_chunk_is_final = true;
                result
            } else if self.real_muse.is_some() {
                self.prefill_chunk_real_muse_priming_dflash(
                    tokens,
                    start_position,
                    logits,
                    next_token.is_none(),
                )
            } else if self.real_dflash.is_some() {
                self.prefill_chunk_real_qwen_dense_priming_dflash(
                    tokens,
                    start_position,
                    logits,
                    next_token.is_none(),
                )
            } else {
                self.prefill_chunk_real_qwen_dense_priming_mtp(
                    tokens,
                    start_position,
                    logits,
                    next_token,
                )
            }
            .map_err(|e| e.to_string())
        });
        let result = self.unless_gpu_fault(result);
        if result.is_ok() {
            self.kv_prefix.record(tokens, start_position);
        } else {
            self.kv_prefix.taint();
        }
        result
    }

    fn prime_drafter(&mut self, next: i32, position: usize) -> Result<(), String> {
        let result = gpu::autorelease_pool(|| {
            if self.inkling2_dspark_open() {
                // The context row needs only the taps of `position`.
                self.inkling2_dspark_prime(position)
                    .map_err(|e| e.to_string())
            } else if self.real_dflash.is_some() {
                // The DFlash2 context write needs only the captured states for
                // `position`; `next` is an MTP-head input it has no use for.
                self.dflash_prime_from_capture(position)
                    .map_err(|e| e.to_string())
            } else {
                self.mtp_prime_step(next, position)
                    .map_err(|e| e.to_string())
            }
        });
        self.unless_gpu_fault(result)
    }

    // Only the heads that price their rounds reach a plain round through the
    // runtime's adaptive entry.
    fn depth_costs(&self) -> Option<crate::DepthCosts> {
        self.qwen4_depth_costs()
            .or_else(|| self.mistral5_depth_costs())
    }

    fn plain_step(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        let row = position
            .checked_sub(1)
            .ok_or("a plain round at position 0 has no drafter row to write")?;
        // The head row reads `wide_x` row 0 / `scratch.x`, which the
        // `produce` below overwrites: before it, deferred or not.
        if self.qwen4_mtp_open() {
            gpu::autorelease_pool(|| {
                self.qwen4_mtp_plain_row(token, row)
                    .map_err(|e| e.to_string())
            })?;
        } else {
            SpeculativeProducer::prime_drafter(self, token, row)?;
        }
        self.produce(token, position, logits)
    }

    fn sync_drafter(&mut self) -> Result<(), String> {
        if !self.qwen4_mtp_open() {
            return Ok(());
        }
        let result = gpu::autorelease_pool(|| self.qwen4_mtp_catch_up().map_err(|e| e.to_string()));
        self.unless_gpu_fault(result)
    }

    fn draft_step(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        let result = gpu::autorelease_pool(|| {
            self.mtp_draft_step(token, position, logits)
                .map_err(|e| e.to_string())
        });
        self.unless_gpu_fault(result)
    }

    fn drafts_block_passes(&self) -> bool {
        self.real_dflash.is_some() || self.inkling2_dspark_open()
    }

    fn draft_may_cut(&self) -> bool {
        self.inkling2_draft_may_cut()
    }

    fn copy_draft_max(&self) -> usize {
        if self.inkling2_dspark_open() {
            self.inkling2_copy_draft_max()
        } else {
            0
        }
    }

    fn skip_drafter_round(&mut self, base: usize) -> Result<(), String> {
        if self.inkling2_dspark_open() {
            let result = gpu::autorelease_pool(|| {
                self.inkling2_dspark_sync(base).map_err(|e| e.to_string())
            });
            self.unless_gpu_fault(result)
        } else {
            Ok(())
        }
    }

    fn draft_block(
        &mut self,
        anchor: i32,
        base: usize,
        block: usize,
        proposals: &mut Vec<i32>,
    ) -> Result<(), String> {
        if self.inkling2_dspark_open() {
            let want = self.inkling2_dspark_block();
            if block == 0 || block > want {
                return Err(format!(
                    "the DSpark drafter proposes at most {want} tokens, and the loop asked for \
                     {block}"
                ));
            }
            let drafted = gpu::autorelease_pool(|| {
                self.inkling2_dspark_draft(anchor, base)
                    .map_err(|e| e.to_string())
            });
            let drafted = self.unless_gpu_fault(drafted)?;
            proposals.clear();
            proposals.extend_from_slice(&drafted[..block.min(drafted.len())]);
            return Ok(());
        }
        let want = self.real_dflash.as_ref().map_or(0, |d| d.block);
        // A SHORTER round is the normal end of a run, not a caller error:
        // `run_raw_completion_speculative` shrinks `round_block` against
        // the generation budget and the context window, so every capped
        // run passes through 1..want-1 on its way to 0. The drafter always
        // runs its own `want + 1` rows; the loop reads the first `block`
        // proposals and the rows above them are rewritten before anything
        // reads them again (`families/qwen/dflash.rs`'s cursor rules). A
        // LONGER one really is a caller error -- there is no forward to
        // take those proposals from.
        if block == 0 || block > want {
            return Err(format!(
                "the open DFlash2 drafter proposes at most {want} tokens, and the loop asked for \
                 {block}; open it at or above the block the loop is running"
            ));
        }
        let result = gpu::autorelease_pool(|| {
            self.dflash_draft_block(anchor, base, proposals)
                .map_err(|e| e.to_string())
        });
        self.unless_gpu_fault(result)?;
        proposals.truncate(block);
        Ok(())
    }

    fn tree_nodes(&self) -> Option<usize> {
        self.dflash_tree_nodes()
    }

    fn draft_tree(
        &mut self,
        anchor: i32,
        base: usize,
        nodes: usize,
        tree: &mut Vec<crate::DflashTreeNode>,
        tokens: &mut Vec<i32>,
    ) -> Result<(), String> {
        let drafted = gpu::autorelease_pool(|| {
            self.dflash_draft_tree(anchor, base, nodes)
                .map_err(|e| e.to_string())
        });
        let (t, k) = self.unless_gpu_fault(drafted)?;
        *tree = t;
        *tokens = k;
        Ok(())
    }

    fn verify_tree(
        &mut self,
        feed: &[i32],
        parent: &[i32],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        let result = gpu::autorelease_pool(|| {
            self.dflash_verify_tree(feed, base, parent, logits)
                .map_err(|e| e.to_string())
        });
        self.unless_gpu_fault(result)
    }

    fn compact_tree(&mut self, base: usize, path: &[u32]) -> Result<(), String> {
        let result = gpu::autorelease_pool(|| {
            self.dflash_tree_compact(base, path)
                .map_err(|e| e.to_string())
        });
        self.unless_gpu_fault(result)
    }

    fn rewind_drafter(&mut self, position: usize) -> Result<(), String> {
        if self.inkling2_dspark_open() {
            self.inkling2_dspark_rewind(position)
        } else if self.real_dflash.is_some() {
            self.dflash_rewind_to(position).map_err(|e| e.to_string())
        } else {
            self.mtp_rewind_to(position).map_err(|e| e.to_string())
        }
    }

    // The speculative loop's checkpoint is the ROUND checkpoint: it may skip
    // the GDN snapshot (see `RealForwardRunner::checkpoint_round`). The
    // inherent `checkpoint` stays always-snapshotting for every other caller.
    fn checkpoint(&mut self) -> RollbackPoint {
        RealForwardRunner::checkpoint_round(self)
    }

    fn rollback(&mut self, point: &RollbackPoint) {
        RealForwardRunner::rollback(self, point)
    }

    fn supports_retaining_rollback(&self) -> bool {
        // The tape replays LINEAR-layer state, so it is meaningful only on
        // the GDN flow; `produce_batched` refuses everything else anyway,
        // so a verify -- the only thing that records a tape -- cannot have
        // run without it. Inkling 2 keeps per-row conv-tail snapshots
        // instead (`families/inkling2/verify.rs`), and qwen4_exp re-runs the
        // kept rows without the output head (`families/qwen4/verify.rs`).
        // mistral_large5 keeps per-row states (`families/mistral5/mtp.rs`),
        // and Muse has only a KV cache to rewind.
        self.real_muse.is_some()
            || self.real_qwen.is_some()
            || self.real_inkling2.is_some()
            || self.real_mistral5.is_some()
            || self.qwen4_retains_on_rollback()
    }

    fn rollback_retaining(
        &mut self,
        point: &RollbackPoint,
        keep_rows: usize,
    ) -> Result<(), String> {
        let result = RealForwardRunner::rollback_retaining(self, point, keep_rows);
        self.unless_gpu_fault(result)
    }

    fn verify(
        &mut self,
        feed: &[i32],
        base: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        // Router diagnostics only: scope the rows so a route capture can tell
        // a verify from decode and count the distinct experts one reads.
        if let Some(hist) = &mut self.router_hist {
            hist.begin_batch("verify", base, feed.len());
        }
        let result = gpu::autorelease_pool(|| {
            self.produce_batched(feed, base, logits)
                .map_err(|e| e.to_string())
        });
        let result = self.unless_gpu_fault(result);
        if let Some(hist) = &mut self.router_hist {
            hist.end_batch(result.is_ok());
        }
        // NOT recorded here, and no longer TAINTED either. This used to
        // taint, on the reasoning that the record would have to track an
        // accept count this method is never told -- which left the
        // speculative loop unable to reuse a prefix even when the caller
        // opted in, because every round re-tainted. The loop now reports
        // the surviving prefix through
        // [`SpeculativeProducer::record_committed`] once per round, which
        // is the one place the accept count is known. A caller that
        // verifies and records nothing leaves the record describing LESS
        // than the KV holds -- the safe direction: reuse then rewinds to a
        // position whose rows are genuinely valid, and only loses reuse.
        result
    }

    fn record_committed(&mut self, tokens: &[i32], pos0: usize) {
        self.kv_prefix.record(tokens, pos0);
    }

    fn commit_pending(&mut self, keep_rows: usize) -> Result<(), String> {
        let result = RealForwardRunner::commit_pending(self, keep_rows);
        self.unless_gpu_fault(result)
    }

    fn discard_pending(&mut self) {
        RealForwardRunner::discard_pending(self);
    }

    fn supports_headless_prefill(&self) -> bool {
        // DFlash2 only: its aux taps are raw layer outputs, which the
        // head-skip early return never touches. The MTP head reads the
        // post-final-norm hidden and must keep the headful walk -- see the
        // trait method's note. mistral_large5 runs that norm whenever its
        // head is open.
        self.real_dflash.is_some() || self.real_mistral5.is_some()
    }
}

impl ChunkedPrefillRunner for RealForwardRunner {
    /// Gemma 4, BOTH halves of `llama` (Mistral, Llama 2/3.x, Mixtral,
    /// `qwen3moe`), `muse_glimmer` and `gpt-oss` today, and the refusal is
    /// BY NAME rather than a silent fallback to the sequential path. A
    /// caller that asked for chunked prefill and quietly got the
    /// token-at-a-time loop would measure the old engine and report it as
    /// the new one, which is the failure mode this whole phase exists to
    /// avoid. [`Self::supports_chunked_prefill`] is the SAME predicate this
    /// refusal uses, so a caller deciding whether to route here at all and
    /// this method's own hard refusal can never disagree.
    fn prefill_chunk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        // Same invalidation as `produce`: a chunk pass overwrites the
        // scratch the tape lives in, advances the state eagerly, and settles
        // any outstanding snapshot-less round checkpoint.
        self.refuse_uncommitted_lazy_tape()?;
        self.note_eager_advance();
        self.batched_tape = None;
        self.batched_tape_row0 = None;
        if let Some(hist) = &mut self.router_hist {
            hist.begin_chunk(start_position, tokens.len());
        }
        let result = self.prefill_chunk_inner(tokens, start_position, logits);
        if let Some(hist) = &mut self.router_hist {
            hist.end_chunk();
        }
        // The server routes long prompts through here rather than through
        // `produce`, so without this the case prefix reuse exists for would
        // record nothing and never fire.
        let result = self.unless_gpu_fault(result);
        if result.is_ok() {
            self.kv_prefix.record(tokens, start_position);
        } else {
            self.kv_prefix.taint();
        }
        result
    }

    fn prefill_chunk_with_status(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        is_final_prompt_chunk: bool,
    ) -> Result<(), String> {
        self.prefill_chunk_is_final = is_final_prompt_chunk;
        let result = self.prefill_chunk(tokens, start_position, logits);
        self.prefill_chunk_is_final = true;
        result
    }
}

impl RealForwardRunner {
    /// Brings an open drafter level with a trunk that covers `keep` tokens,
    /// before the reused turn's first pass. A drafter ends a turn at most one
    /// row behind, and what that row is made from is overwritten by the next
    /// trunk pass: the MTP head's by any pass (row 0 of `scratch.x`, where
    /// the last verify, rollback or prefill left the residual of `keep - 1`),
    /// a block drafter's by the pass's own captures. `Err` means the drafter
    /// cannot be made to cover `keep`, and the caller re-prefills.
    fn write_pending_drafter_row(
        &mut self,
        prompt_ids: &[TokenId],
        keep: usize,
    ) -> Result<(), String> {
        let behind = |at: usize| match keep.checked_sub(at) {
            Some(lag) if lag <= 1 => Ok(lag == 1),
            _ => Err(format!(
                "the drafter covers {at} tokens and the prefix {keep}"
            )),
        };
        if let Some(d) = self.real_inkling2.as_ref().and_then(|i| i.dspark.as_ref()) {
            if behind(d.ctx_rows)? {
                self.inkling2_dspark_sync(keep).map_err(|e| e.to_string())?;
            }
        }
        if let Some(d) = &self.real_dflash {
            if behind(d.kv.position())? {
                let row = (keep - 1)
                    .checked_sub(d.capture_base)
                    .filter(|row| *row < d.capture_rows)
                    .ok_or_else(|| format!("no captured state for position {}", keep - 1))?;
                self.dflash_context_write(row, 1)
                    .map_err(|e| e.to_string())?;
            }
        }
        if let Some(m) = &self.real_mtp {
            if behind(m.kv_position())? {
                self.mtp_prime_step(prompt_ids[keep], keep - 1)
                    .map_err(|e| e.to_string())?;
            }
        }
        self.unless_gpu_fault(Ok(()))
    }

    /// Swap in whichever PARKED session best continues `prompt_ids`, if any
    /// beats the LIVE session's own match. See `crate::session_pool`.
    ///
    /// Only ever SWAPS toward a genuine match (`SessionPool::best_match`
    /// already filters out an all-zero pool); it never manufactures a fresh
    /// session for an unmatched prompt; that is `reset()`'s job below, which
    /// is reached next when this leaves `keep == 0`.
    ///
    /// Returns whether it swapped. The caller (`try_reuse_prefix`) needs
    /// this: a swap means the pool has already vetted this candidate as the
    /// best available match FOR THIS PROMPT, which licenses trusting even a
    /// partial (well under 50%) reuse of it -- exactly this codebase's own
    /// established norm for what real reuse looks like (the CLI's real chat
    /// REPL measures 13/33 and 29/49, i.e. 39% and 59%, as working reuse).
    /// No swap means the live session was never compared favorably against
    /// anything else, so a shallow match against it gets no such benefit of
    /// the doubt.
    fn select_session(&mut self, prompt_ids: &[TokenId]) -> bool {
        if self.session_pool.capacity() == 0 {
            return false;
        }
        let live_score = self.kv_prefix.common_prefix(prompt_ids);
        let Some((idx, parked_score)) = self.session_pool.best_match(prompt_ids) else {
            return false;
        };
        // A tie favors the LIVE session: swapping to an equally-good parked
        // one would pay the swap for no benefit, and would needlessly evict
        // whatever slot lands in the outgoing live session's place.
        if parked_score <= live_score {
            return false;
        }
        let incoming = self.session_pool.take(idx);
        let outgoing = self.swap_live_session(incoming);
        self.session_pool.park(outgoing);
        true
    }

    /// Moves `incoming`'s `kv`/`gdn`/`kv_prefix` onto the live fields via
    /// `std::mem::replace` (an O(1) struct move, never a memcpy) and returns
    /// what was there, for the caller to park.
    ///
    /// A live `GdnStateManager` swap rather than the `GdnSnapshot`/
    /// `snapshot()`/`restore()` pair `RollbackPoint` uses for speculative
    /// rollback: that pair is a real copy (GPU blits of tens to ~150 MiB
    /// depending on family, `crates/gpu/src/gdn_state.rs`'s own doc), which
    /// would reintroduce for GDN state exactly the per-switch cost a
    /// swap-based pool exists to avoid paying for KV. A second LIVE
    /// `GdnStateManager` costs one extra allocation at open and zero cost
    /// per switch.
    fn swap_live_session(
        &mut self,
        mut incoming: crate::session_pool::SessionSlot,
    ) -> crate::session_pool::SessionSlot {
        // The tape describes THIS session's last verify; after the swap its
        // rows belong to a conversation that is being parked. Never fold a
        // pending tape across a swap (the updates would land in the incoming
        // session's state), and do not carry the record either -- the same
        // bookkeeping rule every trunk pass's clear site follows. Production
        // never gets here with a pending tape (the speculative loop commits
        // at every round end); this is the same defensive clear the eager
        // mode has always done.
        self.batched_tape = None;
        self.batched_tape_row0 = None;
        self.gdn_state_clean = true;
        self.unsnapshotted_checkpoint_alive = false;
        self.unsnapshotted_checkpoint_tainted = false;
        self.deferred_gdn_snapshot = None;
        // The point describes the outgoing conversation's state, and the
        // incoming one carries none: v1 does not park snapshots.
        self.turn_snapshot = None;
        let kv = std::mem::replace(&mut self.kv, incoming.kv);
        let gdn = self.real_qwen.as_mut().and_then(|qwen| {
            incoming
                .gdn
                .take()
                .map(|fresh| std::mem::replace(&mut qwen.gdn, fresh))
        });
        let kv_prefix = std::mem::replace(&mut self.kv_prefix, incoming.kv_prefix);
        crate::session_pool::SessionSlot {
            kv,
            gdn,
            kv_prefix,
            // Restamped by `SessionPool::park`, which every caller of this
            // method calls immediately with the returned slot.
            last_used: 0,
        }
    }

    /// The family dispatch, split out so [`ChunkedPrefillRunner::prefill_chunk`]
    /// above is just "run it, then record what was fed".
    fn prefill_chunk_inner(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), String> {
        if self.real.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_gemma4(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_llama.as_ref().is_some_and(|s| s.dense) {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_llama_dense(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_llama.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_llama_moe(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_muse.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_muse(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_spark.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_spark(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_gpt_oss.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_gpt_oss(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_qwen.as_ref().is_some_and(|s| s.dense) {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_qwen_dense(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_qwen.is_some() {
            // The MoE half. The driver refuses by name what it cannot serve.
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_qwen_moe(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_qwen4.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_qwen4(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_lfm3.is_some() {
            // INT4 installs only; the driver refuses any other by name.
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_lfm3(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_unlimited_ocr2.is_some() {
            return Err(
                "unlimited_ocr2 does not support chunked prefill; the sequential path serves it"
                    .to_string(),
            );
        }
        if self.real_deepseek2.is_some() {
            return Err(
                "deepseek2 does not support chunked prefill; the sequential path serves it"
                    .to_string(),
            );
        }
        if self.real_mistral5.is_some() {
            // `TURBOSPARK_MISTRAL5_CHUNKED_PREFILL=0` makes it a token walk.
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_mistral5(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_nemotron_h.is_some() {
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_nemotron_h(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_inkling2.is_some() {
            // Resident, native-expert installs only; the driver refuses any
            // other by name (`families/inkling2/prefill.rs`).
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_inkling2(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        if self.real_flint.is_some() {
            // Always a chunk driver; the layer-batched one is the default and
            // `TURBOSPARK_FLINT_CHUNKED_PREFILL=0` restores the per-token loop.
            return gpu::autorelease_pool(|| {
                self.prefill_chunk_real_flint(tokens, start_position, logits)
            })
            .map_err(|e| e.to_string());
        }
        Err(format!(
            "chunked prefill is wired for the real Gemma 4 flow, both halves of the \
             llama flow (Mistral, Llama 2/3.x, Mixtral, qwen3moe), muse_glimmer, \
             gpt-oss, both halves of the qwen flow, and qwen4_exp only; this install is \
             {:?}",
            self.arch.family
        ))
    }
}
