//! Chunked prefill for `qwen4_exp`: the same "Step 1" shape as
//! `families/gemma4/prefill.rs` -- loop the EXISTING per-token kernels
//! inside a micro-batch of at most [`MAX_PREFILL_BATCH`] tokens, one command
//! buffer per layer for the attention-and-router half, then a per-token
//! routed-MoE loop pipelined the same way gemma4's is. QSA uses the GPU
//! selector in the same command stream as indexed attention.
//!
//! **Five buffers had to widen to `MAX_PREFILL_BATCH` rows for this to be
//! correct, not just fast.** Four are documented at their declaration in
//! `state.rs`: `wide_x` (the residual crosses layers, so every token needs
//! its own row at once, matching `DecodeScratch::x`'s reason exactly),
//! `router_logits_f32` (the host reads back every token's router logits in
//! one go after the layer's single commit), and `hc_inject` plus the new
//! `moe_x` (both bridge the `cb1`/`"routed cb"` split for `mlp_hc`: its
//! mixed output and inject gate are read one commit later than they are
//! written, so a chunked driver that encodes a whole micro-batch's `cb1`
//! before committing once would have every earlier token's value overwritten
//! by the last token's, were either single-row). The fifth, PLE's
//! `ngram_emb`, is a different and sharper case entirely -- see below.
//!
//! **QSA selection stays on the GPU.** `encode_full_attention_block` writes
//! each layer's positions and count into per-layer buffers, then indexed
//! attention reads them from the same command stream. There is no score
//! readback or QSA-specific mid-layer wait.
//!
//! **GDN needs no change.** `encode_linear_block`'s kernels take no position
//! argument and advance `qwen4.gdn`'s recurrent state in place; calling it
//! once per token, strictly in increasing order, within one layer's inner
//! loop before the next layer starts, reproduces sequential decode's math
//! exactly (`families/qwen/prefill.rs`'s identical argument, one family
//! over).
//!
//! **PLE needed a FIFTH widened buffer, and it is the sharpest instance of
//! this whole pattern.** `ple.rs`'s `ngram_emb` upload
//! (`gpu::write_buffer_bytes`) is a HOST write, executed the instant
//! `encode_ple_layer` runs -- not a GPU dispatch queued for later, so it does
//! not respect command-buffer commit order AT ALL, unlike every other
//! per-token buffer in this family. A single-row `ngram_emb` left every
//! token's `key_proj`/`value_proj` GEMV reading whichever token's embedding
//! was written LAST, since none of those GEMVs execute until the whole pass
//! commits, by which point every token's host write in the micro-batch has
//! already landed -- every token but the last silently computed PLE from the
//! WRONG token's n-gram embedding. This shipped broken on the first cut of
//! this driver and was caught by `real_forward_qwen4_chunked.rs`'s
//! `the_chunk_boundary_does_not_move_the_logits`, at chunk span 2, the first
//! multi-token micro-batch the test tried. Fixed the same way as `moe_x`:
//! widen to `MAX_PREFILL_BATCH` rows, thread a row offset into
//! `encode_ple_layer` for both the write and its two subsequent reads. PLE's
//! two pieces of TRUE recurrent state (`ple_conv_tail`, `ngram_context`) are
//! unaffected and need no change: both advance once per token in host or GPU
//! program order, with no cross-token aliasing.
//!
//! Matches `produce.rs`'s current feature set rather than gemma4's: no
//! steering, no residual capture (this family's sequential decode calls
//! neither). The one drafter, the MTP head, primes after each micro-batch
//! from the rows it leaves in `wide_x`
//! (`prefill_chunk_real_qwen4_priming_mtp`, `mtp.rs`). An image prompt
//! carries its own copy of `produce.rs`'s two vision halves,
//! the tower-row blit and the mRoPE angle, and
//! `tests/qwen4exp_vision_synthetic.rs` holds the two drivers together.
//!
//! Two opt-in seams batch across the micro-batch's rows, each bit-identical
//! to the per-token loop it replaces. `TURBOSPARK_ROUTED_BATCH` runs the
//! routed half as one route-list dispatch pair per union-bounded sub-batch
//! (`moe_batch.rs`). `TURBOSPARK_BATCHED_GEMV` runs each layer's input and
//! output projections as M-row GEMMs around the per-token recurrent middle
//! (`batched.rs`); the hyper-connection GEMVs, PLE, the router and the
//! shared expert stay per token.

use std::collections::HashSet;
use std::time::Instant;

use foundation::LogitValue;

use super::attn::{encode_full_attention_block, encode_linear_block};
use super::hc::encode_hyper_connection;
use super::ple::encode_ple_layer;
use super::{batched, moe, moe_batch, prefill_bank};
use super::{layer_tensor, TRUNK_PREFIX};
use crate::moe_prefill_pipeline::routed_pipeline_banks;
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemm_any, encode_gemv_any};
use crate::real_forward_layout::{
    RoutedBlobLayout, DTYPE_GGUF_Q4_K, DTYPE_GGUF_Q5_K, DTYPE_GGUF_Q6_K, DTYPE_GGUF_Q8_0,
    DTYPE_RAW_BF16,
};
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_BATCH};
use crate::vision::RopePosition;

/// The chunked arms one qwen4_exp prefill runs, resolved once per chunk by
/// [`RealForwardRunner::qwen4_prefill_arms`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qwen4PrefillArms {
    /// The batched routed half (`TURBOSPARK_ROUTED_BATCH`).
    pub(crate) routed: bool,
    /// The expert-grouped pair (`TURBOSPARK_QWEN4_GROUPED_MOE`).
    pub(crate) grouped: bool,
    /// The batched cb1 (`TURBOSPARK_BATCHED_GEMV`).
    pub(crate) gemv: bool,
    /// The grouped pair on matrix units (`TURBOSPARK_QWEN4_PREFILL_MMA`),
    /// KL-bounded.
    pub(crate) mma: bool,
}

/// What a chunk primes beside the trunk, after each micro-batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Priming {
    None,
    /// The MTP head over the micro-batch's rows; the prompt token after
    /// this chunk, `None` when the chunk ends the prompt.
    Mtp(Option<i32>),
}

/// Which rows of a micro-batch run the output head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Qwen4Head {
    /// A prompt micro-batch that does not end the chunk.
    None,
    /// The last row only, into `scratch.logits`: the chunk's final token.
    Last,
    /// Every row, into `RealQwen4State::verify_logits`: the speculative
    /// verify (`verify.rs`).
    AllRows,
}

impl RealForwardRunner {
    /// Runs a whole prefill chunk through the qwen4_exp flow, writing the
    /// logits for the position after its last token. The chunk is walked in
    /// micro-batches of at most [`MAX_PREFILL_BATCH`]; only the final token
    /// of the final micro-batch runs the output head, exactly as
    /// `produce_prefill` skips it for every prompt token but the last.
    ///
    /// With an MTP head open and following (`mtp.rs`, "Sequential turns"),
    /// the chunk primes it as the speculative prefill does, ending with the
    /// last row's residual in `wide_x` row 0 for the row the next pass owes.
    /// The trunk runs the same arms either way.
    pub(crate) fn prefill_chunk_real_qwen4(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let priming = match tokens.first() {
            Some(&first) if self.qwen4_mtp_follow_chunk(first, start_position)? => {
                Priming::Mtp(None)
            }
            _ => Priming::None,
        };
        self.prefill_chunk_real_qwen4_inner(tokens, start_position, logits, priming)
    }

    /// Whether a speculative prompt can take [`Self::prefill_chunk_real_qwen4_priming_mtp`]:
    /// an open MTP head, a text prompt, and the default driver (a tapped run
    /// walks `produce`; the bank and wide experiments are measuring arms).
    pub(crate) fn qwen4_chunked_drafter_prefill(&self) -> bool {
        self.prompt_vision.is_none()
            && self.real_qwen4.as_ref().is_some_and(|q| {
                q.mtp.is_some() && q.tap_capture.is_none() && q.prefill_experiment.is_none()
            })
    }

    /// [`Self::prefill_chunk_real_qwen4`] with the MTP head open, priming it
    /// after each micro-batch over every position whose next token is known,
    /// the pairs the token walk primes with `prime_drafter`. `next_token` is
    /// the prompt token after this chunk, `None` when the chunk ends the
    /// prompt. The trunk runs exactly the arms a plain chunk runs.
    pub(crate) fn prefill_chunk_real_qwen4_priming_mtp(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        next_token: Option<i32>,
    ) -> Result<(), RealForwardError> {
        if !self.qwen4_mtp_open() {
            return Err(RealForwardError::Unsupported(
                "MTP-priming chunked prefill needs an open MTP head".to_string(),
            ));
        }
        if !self.qwen4_chunked_drafter_prefill() {
            return Err(RealForwardError::Unsupported(
                "the qwen4_exp MTP head primes from the default chunked prefill only: not an \
                 image prompt, a tapped run or a prefill experiment"
                    .to_string(),
            ));
        }
        foundation::engaged!("qwen4_mtp_chunked_prefill");
        self.prefill_chunk_real_qwen4_inner(
            tokens,
            start_position,
            logits,
            Priming::Mtp(next_token),
        )
    }

    fn prefill_chunk_real_qwen4_inner(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        priming: Priming,
    ) -> Result<(), RealForwardError> {
        if tokens.is_empty() {
            return Err(RealForwardError::Unsupported(
                "prefill_chunk called with an empty chunk".to_string(),
            ));
        }
        let arms = self.qwen4_prefill_arms();
        // The grouped pair is a mode of the batched routed half. Refused
        // rather than ignored, so a measuring arm cannot run without it.
        if arms.grouped && !arms.routed {
            return Err(RealForwardError::Unsupported(
                "TURBOSPARK_QWEN4_GROUPED_MOE=1 needs TURBOSPARK_ROUTED_BATCH=1".to_string(),
            ));
        }
        if arms.mma && !arms.grouped {
            return Err(RealForwardError::Unsupported(
                "TURBOSPARK_QWEN4_PREFILL_MMA=1 needs TURBOSPARK_QWEN4_GROUPED_MOE=1".to_string(),
            ));
        }
        if self.qwen4_prefill_q8_mma && !arms.gemv {
            return Err(RealForwardError::Unsupported(
                "TURBOSPARK_QWEN4_PREFILL_Q8_MMA=1 needs TURBOSPARK_BATCHED_GEMV=1".to_string(),
            ));
        }
        // The DFlash2 tap capture records from `produce` only, so a tapped
        // run walks the prompt through it, one token at a time.
        if self
            .real_qwen4
            .as_ref()
            .is_some_and(|qwen4| qwen4.tap_capture.is_some())
        {
            let last = tokens.len() - 1;
            for (i, &token) in tokens.iter().enumerate() {
                self.skip_head = i != last;
                let result = self.produce_real_qwen4(token, start_position + i, logits);
                self.skip_head = false;
                result?;
            }
            return Ok(());
        }
        if let Some(mode) = self.real_qwen4.as_mut().and_then(|state| {
            state.prefill_footprint = None;
            state.prefill_experiment
        }) {
            let rows = tokens.len().min(prefill_bank::WIDE_ROWS);
            match mode.allocate(self, rows) {
                Ok(mut resources) => {
                    foundation::engaged!("qwen4_prefill_wide");
                    if resources.bank.is_some() {
                        foundation::engaged!("qwen4_prefill_bank");
                    }
                    self.swap_qwen4_prefill_rows(&mut resources.buffers);
                    // Autoreleased Metal commands may still retain the no-copy
                    // view after waiting. Drain the pool before freeing its pages.
                    let result = gpu::autorelease_pool(|| {
                        self.walk_qwen4_prefill(
                            tokens,
                            start_position,
                            logits,
                            rows,
                            resources.bank.as_mut(),
                            arms,
                            priming,
                        )
                    });
                    let footprint = gpu::process_footprint();
                    self.real_qwen4
                        .as_mut()
                        .expect("Qwen4 prefill")
                        .prefill_footprint = footprint;
                    self.swap_qwen4_prefill_rows(&mut resources.buffers);
                    return result;
                }
                Err(reason) => {
                    foundation::engaged!("qwen4_prefill_fallback");
                    eprintln!("[qwen4-prefill] fallback: {reason}");
                }
            }
        }
        self.walk_qwen4_prefill(
            tokens,
            start_position,
            logits,
            qwen4_prefill_rows(),
            None,
            arms,
            priming,
        )
    }

    /// The chunked arms this prefill runs. An env var or setter decides its
    /// own switch. An UNSET switch defaults ON wherever the install and
    /// prompt qualify (2026-12-06, user decision on `docs/QWEN4_EXP.md`'s
    /// readings). The routed batch, grouped pair and batched cb1 are
    /// bit-identical to the per-token walk; the matrix-unit grouped pair is
    /// KL-bounded. Where a switch does not qualify, the
    /// default falls back to the per-token arm instead of refusing, which is
    /// what an explicit `=1` still does.
    pub(crate) fn qwen4_prefill_arms(&self) -> Qwen4PrefillArms {
        let state = self.real_qwen4.as_ref();
        // The bank and wide experiments refuse the batched arms, and a
        // tapped run walks `produce`, so neither gets a default.
        let plain =
            state.is_some_and(|s| s.prefill_experiment.is_none() && s.tap_capture.is_none());
        // Trunk layers only: an attached MTP head appends its own (Q8_0)
        // layout at index `num_layers`, and the head runs its own per-token
        // path, so it must not disqualify the trunk's arms.
        let trunk = (self.arch.num_layers as usize).min(self.routed_layouts.len());
        let layouts = &self.routed_layouts[..trunk];
        let routed_ok = plain
            && !layouts.is_empty()
            && layouts.iter().all(|&l| {
                moe_batch::kquant_pair(l).is_some()
                    || (l.phase1 == RoutedBlobLayout::Affine
                        && l.phase2 == RoutedBlobLayout::Affine)
            })
            && self.arch.top_k_experts as usize <= gpu::MAX_STREAMED_EXPERTS
            && !self.mapped.buffers.iter().any(Option::is_some)
            && !self
                .router_hist
                .as_ref()
                .is_some_and(crate::router_hist::RouterHistogram::pilot_enabled);
        let routed = self.routed_batch_prefill || (self.routed_batch_prefill_auto && routed_ok);
        let grouped = self.qwen4_grouped_moe
            || (self.qwen4_grouped_moe_auto
                && routed
                && !layouts.is_empty()
                && layouts.iter().all(|&l| moe_batch::kquant_pair(l).is_some()));
        // The batched cb1 takes no per-row mRoPE, so an image prompt keeps
        // the per-token cb1.
        let gemv = self.batched_gemv_prefill
            || (self.batched_gemv_prefill_auto && plain && self.prompt_vision.is_none());
        // The matrix-unit grouped pair defaults on with the grouped pair
        // (2026-12-06, user decision): KL-bounded, not bit-identical, so the
        // exact arms above are what `=0` restores.
        let mma = self.qwen4_prefill_mma || (self.qwen4_prefill_mma_auto && grouped);
        Qwen4PrefillArms {
            routed,
            grouped,
            gemv,
            mma,
        }
    }

    fn swap_qwen4_prefill_rows(&mut self, buffers: &mut [gpu::MetalBuffer; 5]) {
        let state = self.real_qwen4.as_mut().expect("Qwen4 prefill");
        for (old, new) in prefill_bank::row_buffers(state).into_iter().zip(buffers) {
            std::mem::swap(old, new);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_qwen4_prefill(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        rows: usize,
        mut bank: Option<&mut prefill_bank::PrefillBank>,
        arms: Qwen4PrefillArms,
        priming: Priming,
    ) -> Result<(), RealForwardError> {
        let mut offset = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(rows);
            let last = offset + take == tokens.len();
            self.prefill_micro_batch_qwen4(
                &tokens[offset..offset + take],
                start_position + offset,
                if last {
                    Qwen4Head::Last
                } else {
                    Qwen4Head::None
                },
                logits,
                bank.as_deref_mut(),
                arms,
            )?;
            if let Priming::Mtp(chunk_next) = priming {
                // The micro-batch has completed and left one pre-mixer row
                // per token in `wide_x`; the token after its last row is the
                // next micro-batch's first, or the chunk's `next`.
                let after = if last {
                    chunk_next
                } else {
                    Some(tokens[offset + take])
                };
                self.qwen4_mtp_prime_micro_batch(
                    &tokens[offset..offset + take],
                    start_position + offset,
                    after,
                )?;
            }
            offset += take;
        }
        Ok(())
    }

    pub(super) fn prefill_micro_batch_qwen4(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        head: Qwen4Head,
        logits: &mut [LogitValue],
        bank: Option<&mut prefill_bank::PrefillBank>,
        arms: Qwen4PrefillArms,
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let result =
            self.prefill_micro_batch_qwen4_inner(tokens, start_position, head, logits, bank, arms);
        // One forward pass per TOKEN, not per micro-batch, matching every
        // other chunked driver's phase divisor (`crates/runtime/CLAUDE.md`
        // Gotcha 6).
        self.phases.calls += tokens.len() as u64;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        result
    }

    fn prefill_micro_batch_qwen4_inner(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        head: Qwen4Head,
        logits: &mut [LogitValue],
        mut bank: Option<&mut prefill_bank::PrefillBank>,
        arms: Qwen4PrefillArms,
    ) -> Result<(), RealForwardError> {
        let arch = self.arch.clone();
        let hidden = arch.hidden_size as usize;
        let inter = arch.intermediate_size as usize;
        let moe_inter = arch.moe_intermediate_size as u32;
        let vocab = arch.vocab_size as usize;
        let num_experts = arch.num_experts as usize;
        let top_k = arch.top_k_experts as usize;
        let heads_per_ngram = arch.ple.heads_per_ngram as usize;
        let use_silu = arch.hidden_activation.contains("silu");
        let gpu_err = RealForwardError::Gpu;
        let m = tokens.len();
        // Any trunk pass ends what a retaining rollback could re-run or
        // restore.
        if let Some(qwen4) = self.real_qwen4.as_mut() {
            qwen4.last_verify = None;
            qwen4.row_states.captured = None;
        }

        if start_position != self.kv.position() {
            return Err(RealForwardError::Unsupported(format!(
                "non-sequential chunk start {start_position}; KV cache is at {}",
                self.kv.position()
            )));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| (t as usize) >= vocab) {
            return Err(RealForwardError::Unsupported(format!(
                "token id {bad} outside vocab {vocab}"
            )));
        }
        self.refuse_qwen4_vision_past_qsa_budget()?;
        // The batched-GEMV seam takes no per-row rope, so an image prompt is
        // refused there rather than rotated at its token index, matching
        // `families/qwen/batched.rs`.
        if arms.gemv && self.prompt_vision.is_some() {
            return Err(RealForwardError::Unsupported(
                "TURBOSPARK_BATCHED_GEMV prefill does not carry mRoPE positions; run an \
                 image prompt without it"
                    .to_string(),
            ));
        }

        // `banks == 1` does not make every slot count safe here: see
        // `routed_pipeline_banks`'s doc and AGENTS.md Gotcha 64.
        let banks = if self.routed_pipeline {
            routed_pipeline_banks(self.expert_cache_slots, top_k)
        } else {
            1
        };

        let embed_name = "language_model.model.embed_tokens.weight";
        let hc_count = self
            .real_qwen4
            .as_ref()
            .expect("real qwen4 state present")
            .hc_count;
        self.real_qwen4
            .as_ref()
            .expect("real qwen4 state present")
            .qsa
            .clear_selection_errors();
        let wide_dim = hidden * hc_count;

        let mut pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");

        // Embed and TILE every token of the micro-batch into its own row of
        // `wide_x`: `embed_tokens(ids).repeat(1, 1, C)` per token, matching
        // the sequential flow's per-`c` tiling at that token's row offset.
        //
        // An image row is a HOST write and lands now, not in commit order.
        // Sound for two reasons that are properties of this driver: every
        // `(t, c)` targets a disjoint byte range of `wide_x`, and the previous
        // micro-batch ended in `commit_and_wait`, so no GPU work of this or an
        // earlier batch is reading `wide_x` yet. The lookup stays one dispatch
        // per row; an M-row lookup would execute after commit and overwrite
        // every image row (the PLE `ngram_emb` failure in the module header).
        for (t, &token) in tokens.iter().enumerate() {
            let qwen4 = self.real_qwen4.as_ref().expect("checked above");
            let row_off = t * wide_dim * 2;
            let vision_row = self
                .prompt_vision
                .as_ref()
                .and_then(|pv| pv.row_for(start_position + t));
            for c in 0..hc_count {
                match vision_row {
                    Some(row) => {
                        gpu::write_buffer_bytes(&qwen4.wide_x, row_off + c * hidden * 2, row)
                    }
                    None => encode_embed_any_qwen4(
                        &mut self.context,
                        &pass,
                        &self.weights,
                        &self.index,
                        embed_name,
                        (&qwen4.wide_x, (row_off + c * hidden * 2) as u64),
                        token as u32,
                        hidden as u32,
                        vocab,
                    )?,
                }
            }
        }
        // The mRoPE angle per row, resolved once per micro-batch before the
        // per-layer borrow split. `Sequential` on every row of a text prompt.
        let rope: Vec<RopePosition> = (0..m)
            .map(|t| match self.prompt_vision.as_ref() {
                Some(pv) => {
                    let (rt, rh, rw) = pv.rope_position(start_position + t);
                    RopePosition::Triple(rt, rh, rw)
                }
                None => RopePosition::Sequential,
            })
            .collect();

        let mut pending_routed: Option<gpu::CommittedPass> = None;
        let batched_gemv = arms.gemv;
        let q8_mma = self.qwen4_prefill_q8_mma;
        for layer in 0..arch.num_layers as usize {
            {
                // The attention-and-router half: every token of the
                // micro-batch, in order, into ONE evolving pass. GPU QSA
                // selection and indexed attention stay in this pass.
                let (context, weights, index, scratch, kv, qwen4) = (
                    &mut self.context,
                    &self.weights,
                    &self.index,
                    &self.scratch,
                    &mut self.kv,
                    self.real_qwen4.as_mut().expect("checked above"),
                );

                if Some(layer) == qwen4.ple_layer {
                    // Cheap Metal buffer handle retain, not a copy of the
                    // GPU contents (`crates/runtime/CLAUDE.md` Gotcha 5's
                    // shape) -- breaks the aliasing `encode_ple_layer`'s
                    // `qwen4: &mut` would otherwise create against `wide`.
                    let wide_buf = qwen4.wide_x.clone();
                    for (t, &token) in tokens.iter().enumerate() {
                        let x_off = (t * wide_dim * 2) as u64;
                        let emb_off = (t * hidden * 2) as u64;
                        encode_ple_layer(
                            context,
                            &pass,
                            weights,
                            index,
                            qwen4,
                            (&wide_buf, x_off),
                            hidden,
                            heads_per_ngram,
                            token,
                            emb_off,
                            None,
                        )?;
                        super::verify::capture_ple_row(context, &pass, qwen4, start_position + t)?;
                    }
                }

                if batched_gemv {
                    foundation::engaged!("batched_gemv");
                    batched::encode_layer_cb1_batched(
                        context,
                        &pass,
                        weights,
                        index,
                        &arch,
                        qwen4,
                        scratch,
                        kv,
                        layer,
                        start_position,
                        m,
                        q8_mma,
                    )?;
                } else {
                    for (t, &rope_t) in rope.iter().enumerate() {
                        let x_off = (t * wide_dim * 2) as u64;
                        let hc_row = (t * hc_count * 2) as u64;
                        let position = start_position + t;

                        // attn_hc: mixed, raw (= wide_x's row t), inject_w (row t)
                        encode_hyper_connection(
                            context,
                            &pass,
                            weights,
                            index,
                            qwen4,
                            (&qwen4.wide_x, x_off),
                            &layer_tensor(layer, "attn_hyper_connection"),
                            hidden,
                            (&scratch.normed, 0),
                            true,
                            hc_row,
                        )?;

                        if arch.layer_is_linear(layer) {
                            encode_linear_block(
                                context,
                                &pass,
                                weights,
                                index,
                                &arch,
                                qwen4,
                                (&scratch.normed, 0),
                                scratch,
                                layer,
                                position,
                                false,
                                None,
                            )?;
                        } else {
                            encode_full_attention_block(
                                context,
                                &pass,
                                weights,
                                index,
                                &arch,
                                qwen4,
                                (&scratch.normed, 0),
                                scratch,
                                kv,
                                layer,
                                position,
                                rope_t,
                                None,
                            )?;
                        }

                        gpu::encode_hc_inject_add(
                            context,
                            &pass,
                            (&qwen4.wide_x, x_off),
                            (&scratch.o, 0),
                            (&qwen4.hc_inject, hc_row),
                            hc_count as u32,
                            hidden as u32,
                        )
                        .map_err(gpu_err)?;

                        // mlp_hc: mixed -> qwen4.moe_x's row t (NOT
                        // scratch.normed -- see moe_x's own doc), raw (= updated
                        // wide_x's row t), inject_w -> hc_inject's row t.
                        let moe_x_off = (t * hidden * 2) as u64;
                        encode_hyper_connection(
                            context,
                            &pass,
                            weights,
                            index,
                            qwen4,
                            (&qwen4.wide_x, x_off),
                            &layer_tensor(layer, "mlp_hyper_connection"),
                            hidden,
                            (&qwen4.moe_x, moe_x_off),
                            true,
                            hc_row,
                        )?;

                        let logits_row_offset = (t * num_experts * 4) as u64;
                        moe::encode_moe_router(
                            context,
                            &pass,
                            weights,
                            index,
                            qwen4,
                            (&qwen4.moe_x, moe_x_off),
                            layer,
                            hidden,
                            num_experts,
                            logits_row_offset,
                        )?;
                    }
                }
            }

            let cb1 = pass.commit_checked().map_err(RealForwardError::Gpu)?;
            let t_wait = Instant::now();
            self.phases.cb1_gpu_nanos += (cb1.wait_with_gpu_time() * 1e9) as u64;
            self.phases.gpu_wait_nanos += t_wait.elapsed().as_nanos() as u64;

            // Nothing routed may still be in flight when the token loop
            // starts: token 0 protects no slots, so a survivor from the
            // previous layer could have its slots evicted under it.
            self.retire_routed(&mut pending_routed);

            if arms.routed {
                foundation::engaged!("routed_batch");
                let qwen4 = self.real_qwen4.as_mut().expect("checked above");
                let stale = qwen4
                    .routed_batch
                    .as_ref()
                    .is_some_and(|s| s.lacks_grouped(arms.grouped));
                if qwen4.routed_batch.is_none() || stale {
                    qwen4.routed_batch = Some(
                        moe_batch::RoutedBatchScratch::new(
                            &mut self.context,
                            hidden,
                            inter,
                            moe_inter as usize,
                            top_k,
                            use_silu,
                            self.routed_layouts
                                .iter()
                                .any(|&l| moe_batch::kquant_pair(l).is_some()),
                            arms.grouped,
                        )
                        .map_err(gpu_err)?,
                    );
                }
                let qwen4 = self.real_qwen4.as_ref().expect("checked above");
                pending_routed = Some(moe_batch::encode_qwen4_layer_routed_prefill(
                    &mut self.context,
                    &self.weights,
                    &self.index,
                    qwen4,
                    qwen4.routed_batch.as_ref().expect("allocated above"),
                    &mut self.streamers,
                    &self.slot_buffers,
                    &self.mapped,
                    &self.moe_offsets,
                    &self.routed_layouts,
                    &mut self.router_hist,
                    &mut self.phases,
                    self.expert_cache_slots,
                    self.routed_batch_overlap,
                    arms.grouped,
                    arms.mma,
                    self.qwen4_prefill_q8_mma,
                    layer,
                    hidden,
                    inter,
                    moe_inter,
                    num_experts,
                    top_k,
                    use_silu,
                    m,
                )?);
                pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");
                continue;
            }

            let loaded_bank = if let Some(bank) = bank.as_deref_mut() {
                let streamer = self.streamers[layer].as_mut().ok_or_else(|| {
                    RealForwardError::Unsupported(format!(
                        "prefill bank layer {layer} has no streamer"
                    ))
                })?;
                Some(bank.load_layer(
                    self.real_qwen4.as_ref().expect("Qwen4 prefill"),
                    streamer,
                    &mut self.phases,
                    m,
                    top_k,
                )?)
            } else {
                None
            };
            let mut previous_slots: HashSet<usize> = HashSet::new();
            for t in 0..m {
                if banks == 1 {
                    self.retire_routed(&mut pending_routed);
                }
                let slot = moe::RoutedSlot {
                    token: t,
                    bank: t % banks,
                    // EMPTY when the pipeline degraded to one bank, and that
                    // is a correctness requirement here rather than a tidy-up
                    // (AGENTS.md Gotcha 64). `protect` names slots a command
                    // buffer STILL IN FLIGHT is reading; the `banks == 1`
                    // branch above has already called `retire_routed`, so the
                    // previous buffer is provably retired by the time this is
                    // consulted and the reservation is stale conservatism.
                    //
                    // Reserving anyway is not merely wasteful, it PANICS. At
                    // `banks == 1` the cache has `slots` places and the
                    // previous token holds `top_k` of them, leaving
                    // `slots - top_k` for a token that can miss on all
                    // `top_k`. This family routes top-10 and the bench pins
                    // 16 slots, so 6 places had to hold 10 misses and
                    // `ExpertCache::plan` asserted -- on the DEFAULT
                    // configuration, not an exotic one. Gemma 4 hides the
                    // same shape because top-8 of 16 leaves exactly 8.
                    protect: if banks == 1 {
                        HashSet::new()
                    } else {
                        previous_slots.clone()
                    },
                };
                let routed_pass = self.context.begin_pass_labeled("routed cb");
                let used = {
                    let (
                        context,
                        weights,
                        index,
                        scratch,
                        qwen4,
                        streamers,
                        slot_buffers,
                        mapped,
                        routed_blobs,
                        routed_blobs_banks,
                        moe_offsets,
                        routed_layouts,
                        router_hist,
                        phases,
                    ) = (
                        &mut self.context,
                        &self.weights,
                        &self.index,
                        &self.scratch,
                        self.real_qwen4.as_mut().expect("checked above"),
                        &mut self.streamers,
                        &self.slot_buffers,
                        &self.mapped,
                        &self.routed_blobs,
                        &self.routed_blobs_banks,
                        &self.moe_offsets,
                        &self.routed_layouts,
                        &mut self.router_hist,
                        &mut self.phases,
                    );
                    let moe_x_off = (t * hidden * 2) as u64;
                    let used = moe::encode_moe_layer(
                        context,
                        &routed_pass,
                        weights,
                        index,
                        scratch,
                        qwen4,
                        (&qwen4.moe_x, moe_x_off),
                        streamers,
                        slot_buffers,
                        mapped,
                        routed_blobs.as_ref(),
                        routed_blobs_banks,
                        moe_offsets,
                        routed_layouts,
                        router_hist,
                        phases,
                        layer,
                        hidden,
                        inter,
                        moe_inter,
                        num_experts,
                        top_k,
                        use_silu,
                        &slot,
                        loaded_bank.as_ref(),
                        false,
                    )?;

                    let x_off = (t * wide_dim * 2) as u64;
                    let hc_row = (t * hc_count * 2) as u64;
                    gpu::encode_hc_inject_add(
                        context,
                        &routed_pass,
                        (&qwen4.wide_x, x_off),
                        (&qwen4.h2, 0),
                        (&qwen4.hc_inject, hc_row),
                        hc_count as u32,
                        hidden as u32,
                    )
                    .map_err(gpu_err)?;
                    used
                };

                if banks > 1 {
                    self.retire_routed(&mut pending_routed);
                }
                debug_assert!(pending_routed.is_none(), "routed pipeline depth is 1");
                // Waits on drop, so that an error cannot free the expert
                // slots while this pass still reads them.
                pending_routed = Some(
                    routed_pass
                        .commit_checked()
                        .map_err(RealForwardError::Gpu)?
                        .waiting_on_drop(),
                );
                previous_slots = used.into_iter().collect();
            }

            pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");
        }
        self.retire_routed(&mut pending_routed);

        let head_name = "language_model.lm_head.weight";
        // A verify streams the lm_head once for all its rows (one GEMM per
        // `gpu::MAX_BATCH_ROWS` rows) instead of once per row.
        let batched_lm_head = head == Qwen4Head::AllRows
            && m > 1
            && verify_batched_lm_head()
            && lm_head_batches(&self.index, head_name);
        if head == Qwen4Head::AllRows {
            let qwen4 = self.real_qwen4.as_mut().expect("checked above");
            if qwen4.verify_logits.is_none() {
                qwen4.verify_logits = Some(
                    self.context
                        .new_output_buffer((MAX_PREFILL_BATCH * vocab * 2) as u64),
                );
            }
            if batched_lm_head && qwen4.verify_normed.is_none() {
                qwen4.verify_normed = Some(
                    self.context
                        .new_output_buffer((MAX_PREFILL_BATCH * hidden * 2) as u64),
                );
            }
        }
        let head_rows = match head {
            Qwen4Head::None => 0..0,
            Qwen4Head::Last => m - 1..m,
            Qwen4Head::AllRows => 0..m,
        };
        if head == Qwen4Head::None {
            pass.relabel("final cb (chunk, no head)");
        } else {
            pass.relabel("final cb (head)");
            let (context, weights, index, scratch, qwen4) = (
                &mut self.context,
                &self.weights,
                &self.index,
                &self.scratch,
                self.real_qwen4.as_ref().expect("checked above"),
            );
            for t in head_rows {
                let row_off = (t * wide_dim * 2) as u64;
                // Exit: hyper_connection_mixer collapses the row's wide
                // stream to `hidden`, INCLUDING its own hc_norm. No softcap
                // (`RealQwen4State::build` refuses an install that declares
                // one, matching the sequential flow). Rows reuse
                // `scratch.normed` in dispatch order, as the layers do,
                // unless the lm_head is batched: then each row keeps its own.
                let normed = if batched_lm_head {
                    (
                        qwen4.verify_normed.as_ref().expect("allocated above"),
                        (t * hidden * 2) as u64,
                    )
                } else {
                    (&scratch.normed, 0)
                };
                encode_hyper_connection(
                    context,
                    &pass,
                    weights,
                    index,
                    qwen4,
                    (&qwen4.wide_x, row_off),
                    &format!("{TRUNK_PREFIX}.hyper_connection_mixer"),
                    hidden,
                    normed,
                    false,
                    0,
                )?;
                if batched_lm_head {
                    continue;
                }
                let out = match head {
                    Qwen4Head::AllRows => (
                        qwen4.verify_logits.as_ref().expect("allocated above"),
                        (t * vocab * 2) as u64,
                    ),
                    _ => (&scratch.logits, 0),
                };
                encode_gemv_any(
                    context,
                    &pass,
                    weights,
                    index,
                    head_name,
                    vocab,
                    hidden,
                    (&scratch.normed, 0),
                    out,
                )?;
            }
            if batched_lm_head {
                foundation::engaged!("qwen4_verify_batched_lm_head");
                let normed = qwen4.verify_normed.as_ref().expect("allocated above");
                let out = qwen4.verify_logits.as_ref().expect("allocated above");
                let mut s = 0;
                while s < m {
                    let rows = (m - s).min(gpu::MAX_BATCH_ROWS);
                    encode_gemm_any(
                        context,
                        &pass,
                        weights,
                        index,
                        head_name,
                        vocab,
                        hidden,
                        (normed, (s * hidden * 2) as u64),
                        (out, (s * vocab * 2) as u64),
                        rows,
                    )?;
                    s += rows;
                }
            }
        }
        let t_wait = Instant::now();
        self.phases.final_cb_gpu_nanos += (pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time()
            * 1e9) as u64;
        self.phases.final_wait_nanos += t_wait.elapsed().as_nanos() as u64;
        let qwen4 = self.real_qwen4.as_ref().expect("checked above");
        if let Some(layer) = qwen4.qsa.first_nan_score_layer() {
            return Err(RealForwardError::Unsupported(format!(
                "layer {layer}: QSA indexer produced a NaN block score"
            )));
        }
        self.kv.advance_by(m);

        match head {
            Qwen4Head::None => Ok(()),
            Qwen4Head::Last => {
                if vocab != logits.len() {
                    return Err(RealForwardError::Unsupported(format!(
                        "vocab mismatch: model has {}, caller expected {}",
                        vocab,
                        logits.len()
                    )));
                }
                gpu::read_buffer_f16_into(&self.scratch.logits, 0, logits);
                Ok(())
            }
            Qwen4Head::AllRows => {
                if m * vocab != logits.len() {
                    return Err(RealForwardError::Unsupported(format!(
                        "verify logits hold {}, expected {m} rows of {vocab}",
                        logits.len()
                    )));
                }
                let buf = qwen4.verify_logits.as_ref().expect("allocated above");
                gpu::read_buffer_f16_into(buf, 0, logits);
                Ok(())
            }
        }
    }
}

/// `TURBOSPARK_QWEN4_VERIFY_BATCHED_HEAD=0` runs a verify's lm_head one
/// GEMV per row, the path before the batched head, for A/B runs.
fn verify_batched_lm_head() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TURBOSPARK_QWEN4_VERIFY_BATCHED_HEAD").as_deref() != Ok("0"))
}

/// Whether `encode_gemm_any` serves the lm_head bit-exactly against the
/// GEMV `produce` runs: the K-quant and BF16 arms, each held to its GEMV
/// by a parity test (`dequant_kquant_gemm_parity.rs`,
/// `gemv_bf16_gemm_parity.rs`). Other dtypes keep the per-row GEMV.
fn lm_head_batches(index: &model_io::ResidentIndex, name: &str) -> bool {
    crate::real_forward_utils::entry(index, name).is_ok_and(|e| {
        matches!(
            e.dtype,
            DTYPE_GGUF_Q4_K | DTYPE_GGUF_Q5_K | DTYPE_GGUF_Q6_K | DTYPE_GGUF_Q8_0 | DTYPE_RAW_BF16
        )
    })
}

/// A thin wrapper matching `encode_embed_any`'s shape at a fixed scale of
/// 1.0, matching `produce.rs`'s identical helper: `embedding_scaled_by_sqrt_hidden`
/// is refused true at `RealQwen4State::build`, so the constant is named here
/// rather than repeated at every `(t, c)` call site.
#[allow(clippy::too_many_arguments)]
fn encode_embed_any_qwen4(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &model_io::ResidentIndex,
    name: &str,
    out: (&gpu::MetalBuffer, u64),
    token: u32,
    hidden: u32,
    vocab: usize,
) -> Result<(), RealForwardError> {
    encode_embed_any(
        context, pass, weights, index, name, out, token, hidden, vocab, 1.0,
    )
}

/// Rows per default-path micro-batch. `TURBOSPARK_QWEN4_PREFILL_ROWS=N`
/// (1..=16) narrows it, a diagnostic for pricing a speculative verify of N
/// rows on the prefill path (docs/QWEN4_EXP.md, MTP). Unset or out of range
/// keeps `MAX_PREFILL_BATCH`. Unquotable: not a default candidate.
fn qwen4_prefill_rows() -> usize {
    std::env::var("TURBOSPARK_QWEN4_PREFILL_ROWS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|rows| (1..=MAX_PREFILL_BATCH).contains(rows))
        .unwrap_or(MAX_PREFILL_BATCH)
}
