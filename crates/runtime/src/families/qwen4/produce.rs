//! Forward pass token decode for `qwen4_exp`. The layer loop is
//! `mod.rs`'s "## decoder layer" pseudocode, encoded directly: PLE at its
//! one layer, two hyper-connection calls per layer (each read/inject
//! replacing a plain residual add), a mid-layer commit ONLY for the MoE
//! router readback (matching `families/qwen/produce.rs`'s shape). QSA block
//! selection stays in the GPU command buffer, including above the indexer
//! budget.

use std::time::Instant;

use foundation::LogitValue;

use super::attn::{encode_full_attention_block, encode_linear_block};
use super::cb1_trace::PassTrace;
use super::hc::encode_hyper_connection;
use super::moe;
use super::ple::encode_ple_layer;
use super::state::{AttentionIntermediateStage, LayerBoundaryStage};
use super::{layer_tensor, TRUNK_PREFIX};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::encode_gemv_any;
use crate::real_forward_types::RealForwardError;
use crate::vision::RopePosition;

impl RealForwardRunner {
    pub(crate) fn produce_real_qwen4(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let result = self.produce_real_qwen4_inner(token, position, logits);
        self.phases.calls += 1;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        result
    }

    fn produce_real_qwen4_inner(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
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

        if position != self.kv.position() {
            return Err(RealForwardError::Unsupported(format!(
                "non-sequential position {position}; KV cache is at {}",
                self.kv.position()
            )));
        }
        if (token as usize) >= vocab {
            return Err(RealForwardError::Unsupported(format!(
                "token id {token} outside vocab {vocab}"
            )));
        }
        self.refuse_qwen4_vision_past_qsa_budget()?;
        let capture_layer_boundaries = self
            .real_qwen4
            .as_ref()
            .and_then(|qwen4| qwen4.layer_boundary_capture.as_ref())
            .is_some_and(|capture| capture.claim_position(position));
        let capture_attention_intermediates = self
            .real_qwen4
            .as_ref()
            .and_then(|qwen4| qwen4.attention_intermediate_capture.as_ref())
            .is_some_and(|capture| capture.claim_position(position));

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

        let mut pass = self.context.begin_pass_labeled("cb1 (attn+router)");

        // Embed and TILE: `embed_tokens(ids).repeat(1, 1, C)` -- replicated,
        // not padded. `arch.embedding_scaled_by_sqrt_hidden` is refused
        // true at `RealQwen4State::build`, so the scale is always 1.0.
        //
        // THE IMAGE BLIT. The reference splices the tower row into
        // `inputs_embeds` BEFORE the repeat, so at an image position the row
        // replaces the lookup in every one of the C copies. It is a host write
        // into shared storage, sound because `pass` is not committed until the
        // first router wait below (`families/qwen/produce.rs`'s argument).
        // `token` still reaches PLE unchanged: both references hash the raw
        // placeholder id there (`docs/QWEN4EXP_VISION_PHASE0.md` item 4).
        let vision_row = self
            .prompt_vision
            .as_ref()
            .and_then(|pv| pv.row_for(position));
        for c in 0..hc_count {
            let qwen4 = self.real_qwen4.as_ref().expect("checked above");
            match vision_row {
                Some(row) => gpu::write_buffer_bytes(&qwen4.wide_x, c * hidden * 2, row),
                None => encode_embed_any_qwen4(
                    &mut self.context,
                    &pass,
                    &self.weights,
                    &self.index,
                    embed_name,
                    (&qwen4.wide_x, (c * hidden * 2) as u64),
                    token as u32,
                    hidden as u32,
                    vocab,
                )?,
            }
        }
        // Resolved once per token, before the borrow split below.
        let rope_position = match self.prompt_vision.as_ref() {
            Some(pv) => {
                let (t, h, w) = pv.rope_position(position);
                RopePosition::Triple(t, h, w)
            }
            None => RopePosition::Sequential,
        };

        let (
            context,
            weights,
            index,
            scratch,
            kv,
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
            &mut self.kv,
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
        // `phases.calls` is bumped after this returns, so it is the 0-based
        // index of this pass.
        let mut trace = PassTrace::start(phases.calls, position, phases.expert_io_nanos);

        // The PLE rows depend only on this token and the n-gram history, so
        // with the prefetch on they are built on a worker while the layers
        // before the PLE layer run. The trace's PLE time then covers only
        // the join and the GPU half.
        // An install without a PLE layer spawns nothing and never engages.
        let mut ple_prefetch = if qwen4.ple_prefetch {
            let handle = super::ple::spawn_ple_prefetch(qwen4, token, heads_per_ngram, hidden);
            if handle.is_some() {
                foundation::engaged!("qwen4_ple_prefetch");
            }
            handle
        } else {
            None
        };

        for layer in 0..arch.num_layers as usize {
            if Some(layer) == qwen4.ple_layer {
                // `encode_ple_layer` takes `qwen4: &mut` (it advances
                // `ngram_context`) alongside a `wide` buffer reference
                // derived from `qwen4.wide_x` -- an owned clone (a cheap
                // Metal buffer handle retain, not a copy of the GPU
                // contents) breaks the aliasing rather than reordering
                // around it (`crates/runtime/CLAUDE.md` Gotcha 5's shape).
                let wide_buf = qwen4.wide_x.clone();
                let t_ple = trace.ple_timer();
                let prefetched = match ple_prefetch.take() {
                    Some(handle) => Some(super::ple::join_ple_prefetch(handle)?),
                    None => None,
                };
                encode_ple_layer(
                    context,
                    &pass,
                    weights,
                    index,
                    qwen4,
                    (&wide_buf, 0),
                    hidden,
                    heads_per_ngram,
                    token,
                    0,
                    prefetched,
                )?;
                trace.note_ple(t_ple);
            }

            if capture_layer_boundaries {
                qwen4
                    .layer_boundary_capture
                    .as_ref()
                    .expect("capture was claimed above")
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        LayerBoundaryStage::InputAfterPle,
                        (&qwen4.wide_x, 0),
                    )
                    .map_err(gpu_err)?;
            }

            // attn_hc: mixed, raw (= wide_x itself), inject_w
            encode_hyper_connection(
                context,
                &pass,
                weights,
                index,
                qwen4,
                (&qwen4.wide_x, 0),
                &layer_tensor(layer, "attn_hyper_connection"),
                hidden,
                (&scratch.normed, 0),
                true,
                0,
            )?;
            if capture_attention_intermediates {
                let capture = qwen4
                    .attention_intermediate_capture
                    .as_ref()
                    .expect("attention capture was claimed above");
                for (stage, source) in [
                    (AttentionIntermediateStage::HcNormed, &qwen4.hc_normed),
                    (AttentionIntermediateStage::HcGate, &qwen4.hc_up),
                ] {
                    capture
                        .encode_stage(context, &pass, layer, stage, (source, 0))
                        .map_err(gpu_err)?;
                }
                capture
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        AttentionIntermediateStage::HcMixed,
                        (&scratch.normed, 0),
                    )
                    .map_err(gpu_err)?;
            }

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
                    true,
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
                    rope_position,
                    None,
                )?;
            }
            if capture_attention_intermediates {
                qwen4
                    .attention_intermediate_capture
                    .as_ref()
                    .expect("attention capture was claimed above")
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        AttentionIntermediateStage::BranchOutput,
                        (&scratch.o, 0),
                    )
                    .map_err(gpu_err)?;
            }

            gpu::encode_hc_inject_add(
                context,
                &pass,
                (&qwen4.wide_x, 0),
                (&scratch.o, 0),
                (&qwen4.hc_inject, 0),
                hc_count as u32,
                hidden as u32,
            )
            .map_err(gpu_err)?;
            if capture_attention_intermediates {
                let capture = qwen4
                    .attention_intermediate_capture
                    .as_ref()
                    .expect("attention capture was claimed above");
                capture
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        AttentionIntermediateStage::InjectGate,
                        (&qwen4.hc_inject, 0),
                    )
                    .map_err(gpu_err)?;
                capture
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        AttentionIntermediateStage::WideAfterJoin,
                        (&qwen4.wide_x, 0),
                    )
                    .map_err(gpu_err)?;
            }
            if capture_layer_boundaries {
                qwen4
                    .layer_boundary_capture
                    .as_ref()
                    .expect("capture was claimed above")
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        LayerBoundaryStage::AfterAttentionJoin,
                        (&qwen4.wide_x, 0),
                    )
                    .map_err(gpu_err)?;
            }

            // mlp_hc: mixed, raw (= updated wide_x), inject_w
            encode_hyper_connection(
                context,
                &pass,
                weights,
                index,
                qwen4,
                (&qwen4.wide_x, 0),
                &layer_tensor(layer, "mlp_hyper_connection"),
                hidden,
                (&scratch.normed, 0),
                true,
                0,
            )?;

            moe::encode_moe_router(
                context,
                &pass,
                weights,
                index,
                qwen4,
                (&scratch.normed, 0),
                layer,
                hidden,
                num_experts,
                0,
            )?;

            // `gpu_wait_nanos` has always covered `commit()` and the wait
            // together. The three clocks split them for `TURBOSPARK_CB1_TRACE`
            // without changing what either counter reports.
            let t_wait = Instant::now();
            let committed = pass
                .commit_checked()
                .map_err(RealForwardError::Gpu)?
                .waiting_on_drop();
            let t_committed = Instant::now();
            // The shared expert reads only `mixed` (`scratch.normed`, final
            // once cb1 is committed), so it can go on its own command buffer
            // here and run while the host reads back the router and streams
            // the misses. Queue order puts it after cb1 and before the routed
            // pass that reads `h1`; the next cb1, which rewrites `normed`, is
            // committed after both. Held until the end of the layer, so an
            // error return still waits for it.
            let shared_pass = if qwen4.shared_cb {
                foundation::engaged!("qwen4_shared_cb");
                let shared = context.begin_pass_labeled("shared cb");
                moe::encode_shared_expert(
                    context,
                    &shared,
                    weights,
                    index,
                    scratch,
                    qwen4,
                    (&scratch.normed, 0),
                    layer,
                    hidden,
                    inter,
                    use_silu,
                )?;
                Some(
                    shared
                        .commit_checked()
                        .map_err(RealForwardError::Gpu)?
                        .waiting_on_drop(),
                )
            } else {
                None
            };
            let gpu_secs = committed.wait_with_gpu_time();
            let t_end = Instant::now();
            phases.cb1_gpu_nanos += (gpu_secs * 1e9) as u64;
            phases.gpu_wait_nanos += t_end.duration_since(t_wait).as_nanos() as u64;
            trace.record_layer(
                layer,
                t_wait,
                t_committed,
                t_end,
                gpu_secs,
                phases.expert_io_nanos,
            );

            pass = context.begin_pass_labeled("routed cb");
            moe::encode_moe_layer(
                context,
                &pass,
                weights,
                index,
                scratch,
                qwen4,
                (&scratch.normed, 0),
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
                &moe::RoutedSlot::sequential(),
                None,
                shared_pass.is_some(),
            )?;

            gpu::encode_hc_inject_add(
                context,
                &pass,
                (&qwen4.wide_x, 0),
                (&qwen4.h2, 0),
                (&qwen4.hc_inject, 0),
                hc_count as u32,
                hidden as u32,
            )
            .map_err(gpu_err)?;
            if capture_layer_boundaries {
                qwen4
                    .layer_boundary_capture
                    .as_ref()
                    .expect("capture was claimed above")
                    .encode_stage(
                        context,
                        &pass,
                        layer,
                        LayerBoundaryStage::AfterMoeJoin,
                        (&qwen4.wide_x, 0),
                    )
                    .map_err(gpu_err)?;
            }
            if let Some(tap) = qwen4.tap_capture.as_ref() {
                tap.encode_layer(context, &pass, layer, (&qwen4.wide_x, 0))
                    .map_err(gpu_err)?;
            }

            // The "routed cb" pass carries over as the NEXT layer's
            // "cb1" implicitly -- no commit and no new pass here. It is
            // only committed again at the next router GEMV's readback
            // point (or, on the last layer, at the final head below).
            // Reassigning `pass` to a fresh `PassEncoder` here without
            // committing this one first would DROP it uncommitted: a
            // `PassEncoder` that is dropped rather than `.commit()`'d
            // ends its Metal encoder but never submits the command
            // buffer, silently discarding every dispatch encoded onto
            // it (`crates/gpu/CLAUDE.md` Gotcha 6).
        }

        // Exit: hyper_connection_mixer collapses the wide stream to
        // `hidden`, INCLUDING its own hc_norm (no separate final norm
        // tensor exists). No softcap.
        if !self.skip_head {
            pass.relabel("final cb (head)");
            encode_hyper_connection(
                context,
                &pass,
                weights,
                index,
                qwen4,
                (&qwen4.wide_x, 0),
                &format!("{TRUNK_PREFIX}.hyper_connection_mixer"),
                hidden,
                (&scratch.normed, 0),
                false,
                0,
            )?;
            let head_name = "language_model.lm_head.weight";
            encode_gemv_any(
                context,
                &pass,
                weights,
                index,
                head_name,
                vocab,
                hidden,
                (&scratch.normed, 0),
                (&scratch.logits, 0),
            )?;
        } else {
            pass.relabel("final cb (prefill, no head)");
        }
        let t_wait = Instant::now();
        phases.final_cb_gpu_nanos += (pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time()
            * 1e9) as u64;
        phases.final_wait_nanos += t_wait.elapsed().as_nanos() as u64;
        if let Some(layer) = qwen4.qsa.first_nan_score_layer() {
            return Err(RealForwardError::Unsupported(format!(
                "layer {layer}: QSA indexer produced a NaN block score"
            )));
        }
        qwen4.record_qsa_lookahead_step(position);
        qwen4.flush_gdn_norm_capture();
        qwen4.flush_layer_boundary_capture();
        qwen4.flush_attention_intermediate_capture();
        if let Some(tap) = qwen4.tap_capture.as_ref() {
            tap.append(position, token);
        }
        self.kv.advance();

        if self.skip_head {
            return Ok(());
        }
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
}

impl RealForwardRunner {
    /// Refuses an image prompt on a runner whose QSA selection could run, see
    /// `RealQwen4State::qsa_can_select`. Checked at every Qwen4Exp entry and at
    /// `set_prompt_vision`, because `set_qsa_force_dense` can change the answer
    /// after the map is set.
    pub(crate) fn refuse_qwen4_vision_past_qsa_budget(&self) -> Result<(), RealForwardError> {
        let Some(qwen4) = self.real_qwen4.as_ref() else {
            return Ok(());
        };
        if self.prompt_vision.is_some() && qwen4.qsa_can_select() {
            return Err(RealForwardError::Unsupported(format!(
                "qwen4_exp image prompts need a context at or below the QSA budget \
                 ({} blocks of {}); this runner was opened at {} tokens, and above the budget \
                 the indexer rotates pooled keys by token index rather than by mRoPE position \
                 (docs/QWEN4EXP_VISION_PHASE0.md item 3)",
                qwen4.idx_block_topk, qwen4.idx_compress, qwen4.max_context
            )));
        }
        Ok(())
    }
}

/// A thin wrapper matching `encode_embed_any`'s shape at a fixed scale of
/// 1.0 -- every other family's callers pass a scale they compute; this one
/// never does (`embedding_scaled_by_sqrt_hidden` is refused true at
/// `RealQwen4State::build`), so the constant is named here rather than
/// repeated at all `hc_count` call sites.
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
    crate::real_forward_dispatch::encode_embed_any(
        context, pass, weights, index, name, out, token, hidden, vocab, 1.0,
    )
}
