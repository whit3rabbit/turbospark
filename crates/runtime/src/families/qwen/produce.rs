//! Forward pass token decode implementations for Qwen models.

use std::time::Instant;

use foundation::LogitValue;

use super::attn::{
    encode_full_attention_block, encode_linear_block, QkNormConvention, RopePosition,
};
use super::dense;
use super::moe;
use super::{layer_tensor, RMS_EPS, TRUNK_PREFIX};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemv_any};
use crate::real_forward_types::RealForwardError;
use crate::real_forward_utils::norm_view;
use crate::resid_capture::encode_resid_capture;
use crate::steering::encode_steering;

impl RealForwardRunner {
    pub(crate) fn produce_real_qwen(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let result = self.produce_real_qwen_inner(token, position, logits);
        self.phases.calls += 1;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        result
    }

    fn produce_real_qwen_inner(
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
        // A headless trunk has no head to run, so a logits pass on one is a
        // caller error rather than a missing-tensor failure halfway through.
        if self.headless && !self.hidden_out {
            return Err(RealForwardError::Unsupported(
                "a headless trunk produces hidden states, not logits".to_string(),
            ));
        }
        if self.host_embed.is_some() && self.prompt_vision.is_some() {
            return Err(RealForwardError::Unsupported(
                "a host input row and an image injection map cannot drive one pass".to_string(),
            ));
        }

        let embed_name = "language_model.model.embed_tokens.weight";

        // Retain submitted shared passes through the final wait, including
        // early errors, without adding a host wait before routed submission.
        let mut shared_submissions = Vec::new();
        let mut pass = self.context.begin_pass_labeled("cb1 (attn+router)");
        // THE IMAGE INJECTION (ROADMAP M-V5). At an image-pad position the
        // vision tower's row IS this token's embedding, so the table lookup is
        // replaced rather than added to -- the placeholder id carries no
        // meaning and blending the two would mix a text embedding into every
        // patch.
        //
        // **A HOST WRITE INTO `scratch.x`, and the first one in this repo from
        // outside the decode flow.** It is sound because of WHEN it happens,
        // not because of any barrier: `pass` is not committed until the first
        // router wait far below, the buffer is shared storage, and a host write
        // that lands before commit is visible to every dispatch in that buffer.
        // Move this after any `pass.commit()` and it becomes a race the GPU
        // wins silently, with the previous token's residual reaching the first
        // layer.
        //
        // **THE FAMILY HAS TWO EMBEDDING CALL SITES SINCE 2026-09-06**, and
        // this comment used to say it had one. `produce_prefill` is still
        // this same function under `skip_head`, but the chunked driver
        // (`prefill.rs`) is a genuine second site and carries its own copy of
        // both halves -- the blit and the mRoPE angle. Change either here and
        // the driver diverges silently; `vision_chunked_synthetic.rs` is what
        // holds the two together, by requiring byte-identity between them.
        // THE HOST INPUT ROW (`HiddenTrunk`), the same host write as the image
        // blit below and sound for the same reason: it lands in shared
        // storage before `pass` is committed.
        match self.host_embed.as_deref().or_else(|| {
            self.prompt_vision
                .as_ref()
                .and_then(|pv| pv.row_for(position))
        }) {
            Some(row) => gpu::write_buffer_bytes(&self.scratch.x, 0, row),
            None => {
                // A folded embedding stores its rows in the rotated basis
                // (`docs/BONSAI2.md`): dequantize into the plan's landing row,
                // then run the INVERSE transform into the stream. The vision
                // blit arm above is deliberately untouched -- a tower row is
                // an original-basis activation, and the stream stays in the
                // original basis everywhere by construction.
                let plan_embed = self
                    .real_qwen
                    .as_ref()
                    .and_then(|q| q.hadamard.as_ref())
                    .filter(|h| h.is_inverse("language_model.model.embed_tokens.weight"));
                match plan_embed {
                    Some(h) => {
                        encode_embed_any(
                            &mut self.context,
                            &pass,
                            &self.weights,
                            &self.index,
                            embed_name,
                            (&h.embed_row, 0),
                            token as u32,
                            hidden as u32,
                            vocab,
                            1.0,
                        )?;
                        h.transform(
                            &mut self.context,
                            &pass,
                            (&h.embed_row, 0),
                            (&self.scratch.x, 0),
                            1,
                            hidden as u32,
                            false,
                        )?;
                    }
                    None => encode_embed_any(
                        &mut self.context,
                        &pass,
                        &self.weights,
                        &self.index,
                        embed_name,
                        (&self.scratch.x, 0),
                        token as u32,
                        hidden as u32,
                        vocab,
                        1.0,
                    )?,
                }
            }
        }
        // Resolved ONCE per token, before the borrow split below hands
        // `self`'s fields out piecewise. `Sequential` with no image prompt set,
        // which is every text-only run and every install that carries no tower.
        let rope_position = match self.prompt_vision.as_ref() {
            Some(pv) => {
                let (t, h, w) = pv.rope_position(position);
                RopePosition::Triple(t, h, w)
            }
            None => RopePosition::Sequential,
        };

        let qwen = self.real_qwen.as_ref().expect("real Qwen state present");
        let qwen_rotary_dim = qwen.rotary_dim;
        let qwen_shape = qwen.shape;
        let _ = (qwen_rotary_dim, qwen_shape);

        let (
            context,
            weights,
            index,
            arch,
            scratch,
            kv,
            qwen,
            dflash,
            resid_capture,
            steering,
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
            &self.arch,
            &self.scratch,
            &mut self.kv,
            self.real_qwen.as_ref().expect("checked above"),
            self.real_dflash.as_ref(),
            self.resid_capture.as_ref(),
            self.steering.as_ref(),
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

        // An error return mid-token can leave a streamer with the worker.
        if let Some(prefetch) = qwen.prefetch.as_ref() {
            prefetch.join(streamers);
        }
        if let Some(looped) = qwen.looped.as_ref() {
            looped.load_positions(position, 1)?;
        }
        for layer in 0..arch.num_layers as usize {
            if let Some(looped) = qwen.looped.as_ref() {
                looped.encode(context, &pass, weights, index, &scratch.x, layer, 1)?;
            }
            let input_norm = norm_view(
                weights,
                index,
                &layer_tensor(layer, "input_layernorm.weight"),
                hidden,
            )?;
            gpu::encode_rms_norm_bf16w(
                context,
                &pass,
                (&scratch.x, 0),
                input_norm,
                (&scratch.normed, 0),
                hidden as u32,
                RMS_EPS,
            )
            .map_err(gpu_err)?;
            // The folded entries reading this norm share one input width and
            // one sign vector, so ONE forward transform serves them all; the
            // unquantized `in_proj_a`/`in_proj_b` keep reading `scratch.normed`
            // raw (their weights are original-basis F32).
            if let Some(h) = qwen.hadamard.as_ref() {
                h.transform(
                    context,
                    &pass,
                    (&scratch.normed, 0),
                    (&h.normed_h, 0),
                    1,
                    hidden as u32,
                    true,
                )?;
            }

            // `TURBOSPARK_STANDIN` (lab_hooks): a skipped block leaves the
            // stream as it was, so neither the block nor its residual add runs.
            let skip_mixer = crate::lab_hooks::standin(if arch.layer_is_linear(layer) {
                crate::lab_hooks::Block::Gdn
            } else {
                crate::lab_hooks::Block::Attn
            });
            if skip_mixer {
            } else if arch.layer_is_linear(layer) {
                encode_linear_block(context, &pass, weights, index, arch, qwen, scratch, layer)?;
            } else {
                encode_full_attention_block(
                    context,
                    &pass,
                    weights,
                    index,
                    arch,
                    qwen,
                    scratch,
                    kv,
                    TRUNK_PREFIX,
                    layer,
                    position,
                    // The TRUNK's q/k norms are plain. Its MTP head's, which
                    // carry the same names through the same call, are not.
                    QkNormConvention::Plain,
                    // Mask-1 layers only, which is where this call already is:
                    // a mask-2 GDN layer keeps its history in a recurrent
                    // accumulator and has no rope at all.
                    rope_position,
                )?;
            }

            // The RAW attention output joins the residual stream. Qwen has
            // no sandwich norms (`ffn_sandwich_norms: false` in
            // `qwen_gdn_moe_35b_a3b()`), so normalizing `scratch.o` before this
            // add is a Gemma habit, not a Qwen one -- and it applies
            // `post_attention_layernorm`, a tensor that belongs to the
            // stream below, to the attention output as well. Doing both
            // took the reference-answer perplexity from 6.25 to 255,409.
            if !skip_mixer {
                gpu::encode_residual_add(
                    context,
                    &pass,
                    (&scratch.x, 0),
                    (&scratch.o, 0),
                    hidden as u32,
                )
                .map_err(gpu_err)?;
            }

            // ONE post-attention norm feeds the router, the shared expert,
            // and the routed experts. Gemma splits this three ways; Qwen
            // does not, and adding the split would change every number.
            let post_attn = norm_view(
                weights,
                index,
                &layer_tensor(layer, "post_attention_layernorm.weight"),
                hidden,
            )?;
            gpu::encode_rms_norm_bf16w(
                context,
                &pass,
                (&scratch.x, 0),
                post_attn,
                (&qwen.moe_x, 0),
                hidden as u32,
                RMS_EPS,
            )
            .map_err(gpu_err)?;
            if let Some(h) = qwen.hadamard.as_ref() {
                h.transform(
                    context,
                    &pass,
                    (&qwen.moe_x, 0),
                    (&h.moe_x_h, 0),
                    1,
                    hidden as u32,
                    true,
                )?;
            }

            // THE DENSE HALF DIVERGES HERE AND NOWHERE ELSE. Everything above
            // -- embedding, both norms, both attention blocks, the raw
            // residual -- is the same code for a `qwen3_5` as for a Qwen 3.6,
            // and so is the head below. A dense layer also needs no mid-layer
            // commit, because nothing in it is data-dependent on a host
            // readback the way the router's top-k is, so the pass stays open
            // across the whole token.
            if qwen.dense {
                // `TURBOSPARK_STANDIN=mlp` (lab_hooks) skips the FFN and its
                // residual add only: steering, the captures and the
                // `continue` past the MoE half below still run.
                if !crate::lab_hooks::standin(crate::lab_hooks::Block::Mlp) {
                    dense::encode_qwen_layer_dense(
                        context,
                        &pass,
                        weights,
                        index,
                        scratch,
                        qwen,
                        &scratch.x,
                        0,
                        TRUNK_PREFIX,
                        layer,
                        hidden,
                        inter,
                        use_silu,
                    )?;
                }
                // THE DFLASH2 AUX CAPTURE, at the one point where this
                // layer's OUTPUT exists: the residual stream after the FFN
                // join. `docs/DFLASH2.md` pins which boundary "layer 5"
                // means (the OUTPUT of layer 5), and the capture lands in
                // the fc input's own layout. Zero dispatches when no
                // drafter is open; five small strided copies per token when
                // one is.
                // STEERING FIRST, THEN THE DRAFTER'S CAPTURE. The drafter's
                // job is to predict what the TARGET emits, and once an edit is
                // on, the target is the steered model -- so a capture taken
                // ahead of the edit hands the drafter a residual no committed
                // token was drawn from. Speculation stays LOSSLESS either way
                // (a verify rejects what it does not agree with), so the cost
                // would be acceptance alone, which is exactly the shape that
                // reads as a verdict about the drafter rather than as a bug.
                // The order is unobservable on every configuration that
                // shipped before this: the two features were mutually
                // exclusive at open, and with steering off the call encodes
                // nothing.
                encode_steering(context, &pass, scratch, steering, layer, hidden, 1, 0)?;
                if let Some(d) = dflash {
                    if let Some(aux) = d.aux_slot(layer) {
                        gpu::encode_dflash_copy_rows(
                            context,
                            &pass,
                            (&scratch.x, 0),
                            (&d.capture, (aux * hidden) as u64 * 2),
                            1,
                            hidden as u32,
                            (d.shape.aux_count * hidden) as u32,
                        )
                        .map_err(gpu_err)?;
                    }
                }
                encode_resid_capture(context, &pass, scratch, resid_capture, layer, hidden, 0)?;
                continue;
            }

            moe::encode_qwen_router(
                context,
                &pass,
                weights,
                index,
                qwen,
                layer,
                hidden,
                num_experts,
                0,
                0,
            )?;

            // RESIDENT EXPERTS ROUTE ON THE GPU: top-k, weights and blob
            // pointers come from the logits already in this pass, so there is
            // no commit and wait here and the next layer encodes straight on.
            // The router histogram (and the pilot probe it drives) reads
            // logits on the host, so an open that asked for it keeps the
            // host-routed arm below.
            let gpu_routed = match (qwen.gpu_routing.as_ref(), routed_blobs.as_ref()) {
                (Some(routing), Some(blobs)) if router_hist.is_none() => {
                    foundation::engaged!("qwen_gpu_routing");
                    phases.expert_requests += top_k as u64;
                    phases.expert_hits += top_k as u64;
                    moe::encode_qwen_layer_moe_gpu_routed(
                        context,
                        &pass,
                        weights,
                        index,
                        scratch,
                        qwen,
                        routing,
                        mapped,
                        blobs,
                        moe_offsets,
                        routed_layouts,
                        layer,
                        hidden,
                        inter,
                        moe_inter,
                        top_k,
                        use_silu,
                    )?;
                    true
                }
                _ => false,
            };
            if !gpu_routed {
                // Env-gated and absent from a normal run: `pilot_target` is `None`
                // unless `TURBOSPARK_PILOT_PROBE` built a histogram with storage.
                let pilot_target = router_hist.as_ref().and_then(|h| h.pilot_target(layer));
                // The prefetch experiment wants layer+1's guess, and only when a
                // streamer holds that layer's slots (mapped residency has none).
                let next = layer + 1;
                let prefetch_target = (qwen.prefetch.is_some()
                    && next < arch.num_layers as usize
                    && streamers.get(next).is_some_and(Option::is_some)
                    && !mapped.buffers.get(next).is_some_and(Option::is_some))
                .then_some(next);
                let probe_target = pilot_target.or(prefetch_target);
                if let Some(target) = probe_target {
                    moe::encode_qwen_pilot_probe(
                        context,
                        &pass,
                        weights,
                        index,
                        qwen,
                        (&scratch.x, 0),
                        target,
                        hidden,
                        num_experts,
                    )?;
                }

                let t_wait = Instant::now();
                phases.cb1_gpu_nanos += (pass
                    .commit_checked()
                    .map_err(RealForwardError::Gpu)?
                    .wait_with_gpu_time()
                    * 1e9) as u64;
                phases.gpu_wait_nanos += t_wait.elapsed().as_nanos() as u64;
                if pilot_target.is_some() {
                    if let Some(hist) = router_hist.as_mut() {
                        moe::record_qwen_pilot(qwen, hist, layer, num_experts, top_k);
                    }
                }
                // The worker may still hold THIS layer's streamer from the
                // previous layer's lookahead. It must be back before this layer
                // plans, and before the next job goes out (one in flight).
                if let Some(prefetch) = qwen.prefetch.as_ref() {
                    prefetch.join(streamers);
                }
                // Self-test aims the probe at this layer, so its buffer is not
                // layer+1's guess and must not feed the prefetch.
                if let (Some(prefetch), Some(target)) = (qwen.prefetch.as_ref(), prefetch_target) {
                    if probe_target == Some(target) {
                        if let Some(logits) = moe::read_qwen_pilot_logits(qwen, num_experts) {
                            foundation::engaged!("qwen_prefetch");
                            prefetch.submit(target, streamers, logits);
                        }
                    }
                }

                pass = context.begin_pass_labeled("routed cb");
                // Token 0, bank 0, nothing protected: the sequential decode path,
                // whose bytes this signature must not move.
                let (shared, _bound_slots) = moe::encode_qwen_layer_moe(
                    context,
                    &pass,
                    weights,
                    index,
                    scratch,
                    qwen,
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
                    &moe::MoeRowSources::per_token(qwen),
                )?;
                if let Some(shared) = shared {
                    shared_submissions.push(shared);
                }
            }
            // The MoE half's post-FFN residual add happens INSIDE
            // `encode_qwen_layer_moe`, so this layer's output exists only
            // once that call returns -- the same boundary the dense branch
            // captures at, reached by a different route.
            encode_steering(context, &pass, scratch, steering, layer, hidden, 1, 0)?;
            // THE DFLASH2 AUX CAPTURE on the MoE half, same point and same
            // order (after steering) as the dense branch above. It was
            // missing while no MoE drafter could open; without it a
            // drafter on a Qwen 3.6 trunk conditions on an all-zero
            // capture, which verification keeps lossless and which shows
            // up only as acceptance collapsing.
            if let Some(d) = dflash {
                if let Some(aux) = d.aux_slot(layer) {
                    gpu::encode_dflash_copy_rows(
                        context,
                        &pass,
                        (&scratch.x, 0),
                        (&d.capture, (aux * hidden) as u64 * 2),
                        1,
                        hidden as u32,
                        (d.shape.aux_count * hidden) as u32,
                    )
                    .map_err(gpu_err)?;
                }
            }
            encode_resid_capture(context, &pass, scratch, resid_capture, layer, hidden, 0)?;
        }

        // Final norm + head. No softcap: Qwen has none, and the head must
        // hand `selection::select` raw logits either way.
        // A `hidden_out` pass runs the final norm and stops: the caller reads
        // `scratch.normed`, and the head GEMV is skipped (a headless trunk
        // has none).
        if self.hidden_out {
            pass.relabel("final cb (hidden out)");
            let final_norm = norm_view(weights, index, "language_model.model.norm.weight", hidden)?;
            gpu::encode_rms_norm_bf16w(
                context,
                &pass,
                (&scratch.x, 0),
                final_norm,
                (&scratch.normed, 0),
                hidden as u32,
                RMS_EPS,
            )
            .map_err(gpu_err)?;
        } else if !self.skip_head {
            pass.relabel("final cb (head)");
            let final_norm = norm_view(weights, index, "language_model.model.norm.weight", hidden)?;
            gpu::encode_rms_norm_bf16w(
                context,
                &pass,
                (&scratch.x, 0),
                final_norm,
                (&scratch.normed, 0),
                hidden as u32,
                RMS_EPS,
            )
            .map_err(gpu_err)?;
            let head_name = if arch.tie_word_embeddings {
                embed_name.to_string()
            } else {
                "language_model.lm_head.weight".to_string()
            };
            // A folded head reads the transformed final norm. The tied-head
            // case resolves through the same folded/inverse manifest lists as
            // the untied one, by its own name.
            let head_input = match qwen.hadamard.as_ref() {
                Some(h) if h.is_folded(&head_name) => {
                    h.transform(
                        context,
                        &pass,
                        (&scratch.normed, 0),
                        (&h.normed_h, 0),
                        1,
                        hidden as u32,
                        true,
                    )?;
                    (&h.normed_h, 0)
                }
                _ => (&scratch.normed, 0),
            };
            encode_gemv_any(
                context,
                &pass,
                weights,
                index,
                &head_name,
                vocab,
                hidden,
                head_input,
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
        self.kv.advance();
        // The capture's bookkeeping, after the pass that filled it: one row
        // at this position, ready for a prime or a context write.
        if let Some(d) = self.real_dflash.as_mut() {
            d.note_capture(position, 1);
        }
        // The command buffer has been waited on, so every layer's capture
        // region is final. `record_pass` keeps at most one snapshot per
        // generation and decides which by `skip_head`, so this is called on
        // every pass rather than guarded here -- see `resid_capture.rs` on
        // why the LAST PROMPT token is the pass worth keeping and why
        // "whatever ran last" is the wrong rule.
        let skip_head = self.skip_head;
        if let Some(capture) = self.resid_capture.as_mut() {
            capture.record_pass(position, skip_head);
        }

        if self.skip_head || self.hidden_out {
            return Ok(());
        }
        if vocab != logits.len() {
            return Err(RealForwardError::Unsupported(format!(
                "vocab mismatch: model has {}, caller expected {}",
                vocab,
                logits.len()
            )));
        }
        gpu::read_buffer_f16_into(&scratch.logits, 0, logits);
        Ok(())
    }
}
