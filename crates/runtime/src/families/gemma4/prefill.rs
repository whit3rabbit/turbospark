use std::time::Instant;

use foundation::LogitValue;

use super::moe;
use crate::layer_split::LayerSplit;
use crate::moe_prefill_pipeline::routed_pipeline_banks;
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemv_any};
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_BATCH};
use crate::real_forward_utils::norm_view;
use crate::resid_capture::encode_resid_capture;
use crate::steering::encode_steering;

const RMS_EPS: f32 = 1e-6;

impl RealForwardRunner {
    /// Why a Gemma 3 install cannot take the chunked prefill driver, or
    /// `None` when it can (and always `None` for another family).
    ///
    /// The dense driver's FFN runs M-row GEMMs, and those exist only for the
    /// affine dtypes (INT4 4, INT8 5, 1-bit 15, 2-bit 16). A Gemma 3 GGUF
    /// carries block-quantized matrices (Q8_0, Q4_K, Q6_K) and BF16 ones (the
    /// Q5_0 transcode), which only the per-token GEMVs serve. One predicate
    /// answers both `supports_chunked_prefill` and the driver's own refusal,
    /// so a caller routed to the sequential path and a hard refusal cannot
    /// disagree, and a run never measures the wrong engine under a chunked
    /// label.
    pub(crate) fn gemma3_chunked_refusal(&self) -> Option<String> {
        if !matches!(
            self.arch.family,
            model_io::ModelFamily::Gemma3 | model_io::ModelFamily::Gemma2
        ) {
            return None;
        }
        for layer in 0..self.arch.num_layers as usize {
            for tail in [
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                let name = crate::real_forward_utils::layer_tensor(layer, tail);
                match self.index.entries.get(&name) {
                    Some(e) if matches!(e.dtype, 4 | 5 | 15 | 16) => {}
                    Some(e) => {
                        return Some(format!(
                            "{name} is dtype {}, and the dense chunk driver's M-row FFN GEMMs \
                             exist only for the affine dtypes (4, 5, 15, 16); the install \
                             decodes through the per-token path",
                            e.dtype
                        ))
                    }
                    None => return Some(format!("{name} is missing from the resident index")),
                }
            }
        }
        None
    }

    /// Runs a whole prefill chunk, writing the logits for the position
    /// after its last token. The chunk is walked in micro-batches of at
    /// most [`MAX_PREFILL_BATCH`]; only the final token of the final
    /// micro-batch runs the output head, exactly as `produce_prefill`
    /// skips it for every prompt token but the last.
    pub(crate) fn prefill_chunk_real_gemma4(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        if tokens.is_empty() {
            return Err(RealForwardError::Unsupported(
                "prefill_chunk called with an empty chunk".to_string(),
            ));
        }
        if let Some(reason) = self.gemma3_chunked_refusal() {
            return Err(RealForwardError::Unsupported(reason));
        }
        // The batched scratch the dense FFN's M-row GEMMs write into is
        // allocated HERE for both arms, exactly once per chunk and never at
        // open (`BatchedPrefillScratch`).
        let arch = self.arch.clone();
        let context = &mut self.context;
        self.real
            .as_mut()
            .expect("real state present")
            .ensure_batched(context, &arch)?;
        // An image map takes its own driver: each span runs whole, with the
        // bidirectional sliding mask (`vision_prefill.rs`).
        if self.prompt_vision.is_some() {
            return self.prefill_chunk_gemma4_with_images(tokens, start_position, logits);
        }

        // THE DENSE TRUNK: one micro-batch pass with no host readback
        // between the halves -- embed, batched attention, batched INT8 FFN,
        // steering and capture, head -- because nothing in a dense layer is
        // read back until the logits themselves. The MoE driver below
        // commits per layer for its router readbacks; dense has nothing to
        // wait on.
        if self.real.as_ref().expect("real state present").dense {
            let mut offset = 0usize;
            while offset < tokens.len() {
                let take = (tokens.len() - offset).min(MAX_PREFILL_BATCH);
                let last = offset + take == tokens.len();
                self.prefill_micro_batch_gemma4_dense(
                    &tokens[offset..offset + take],
                    start_position + offset,
                    last,
                    logits,
                )?;
                offset += take;
            }
            return Ok(());
        }
        let mut offset = 0usize;
        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(MAX_PREFILL_BATCH);
            let last = offset + take == tokens.len();
            self.prefill_micro_batch_gemma4(
                &tokens[offset..offset + take],
                start_position + offset,
                last,
                logits,
            )?;
            offset += take;
        }
        Ok(())
    }

    /// One DENSE micro-batch, in ONE command buffer: the embed lookups, per
    /// layer the attention half (batched or per-token, the same seam the MoE
    /// driver honors), the FFN half as M-row INT8 GEMMs, steering and
    /// residual capture at every token's row, then the head on the last
    /// token. Nothing is read back until the head's logits, which is what
    /// lets a whole layer live in one pass -- the MoE driver commits per
    /// layer because its router logits come back to the host, and dense has
    /// no such readback.
    ///
    /// Bit-exactness is the chunk-equals-N-steps contract: this must land on
    /// the same logits as the sequential produce walk, and
    /// `dense_chunked_prefill_matches_all_produce` is the assertion.
    pub(crate) fn prefill_micro_batch_gemma4_dense(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        want_head: bool,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let result =
            self.prefill_micro_batch_gemma4_dense_inner(tokens, start_position, want_head, logits);
        // One forward pass per TOKEN, matching the MoE driver's accounting.
        self.phases.calls += tokens.len() as u64;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        result
    }

    fn prefill_micro_batch_gemma4_dense_inner(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        want_head: bool,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let arch = self.arch.clone();
        let hidden = arch.hidden_size as usize;
        let inter = arch.intermediate_size as usize;
        let vocab = arch.vocab_size as usize;
        let use_silu = arch.hidden_activation.contains("silu");
        let embed_scale = if arch.embedding_scaled_by_sqrt_hidden {
            (hidden as f32).sqrt()
        } else {
            1.0
        };
        let gpu_err = RealForwardError::Gpu;
        let m = tokens.len();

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

        let embed_name = "language_model.model.embed_tokens.weight";
        let base = self.index.header.index_size;

        let mut pass = self.context.begin_pass_labeled("chunk cb (dense)");
        let mut split = LayerSplit::new("chunk cb (dense)", arch.num_layers as usize);
        for (t, &token) in tokens.iter().enumerate() {
            encode_embed_any(
                &mut self.context,
                &pass,
                &self.weights,
                &self.index,
                embed_name,
                (&self.scratch.x, (t * hidden * 2) as u64),
                token as u32,
                hidden as u32,
                vocab,
                embed_scale,
            )?;
        }

        for layer in 0..arch.num_layers as usize {
            if self.batched_gemv_prefill {
                foundation::engaged!("batched_gemv");
                // The four attention projections as M-row GEMMs; everything
                // else in the half stays per token (`TURBOSPARK_BATCHED_GEMV`).
                self.encode_gemma4_layer_attn_and_router_batched(
                    &pass,
                    layer,
                    start_position,
                    base,
                    m,
                )?;
            } else {
                for t in 0..m {
                    let position = start_position + t;
                    self.encode_gemma4_layer_attn_and_router(
                        &pass,
                        layer,
                        position,
                        (position + 1) as u32,
                        base,
                        t,
                    )?;
                }
            }
            // THE FFN HALF AS M-ROW GEMMs: gate/up on the attention tail's
            // `dense_x` rows, activation and the sandwich tail per row. The
            // weight bytes move once for the whole micro-batch, which is the
            // entire reason this driver exists.
            self.encode_gemma4_dense_ffn_batched(&pass, layer, hidden, inter, use_silu, m)?;
            for t in 0..m {
                let x_off = (t * hidden * 2) as u64;
                encode_steering(
                    &mut self.context,
                    &pass,
                    &self.scratch,
                    self.steering.as_ref(),
                    layer,
                    hidden,
                    1,
                    x_off,
                )?;
                encode_resid_capture(
                    &mut self.context,
                    &pass,
                    &self.scratch,
                    self.resid_capture.as_ref(),
                    layer,
                    hidden,
                    x_off,
                )?;
            }
            split.after_layer(&self.context, &mut pass, layer)?;
        }

        if want_head {
            pass.relabel("final cb (dense head)");
            let last_off = ((m - 1) * hidden * 2) as u64;
            let final_norm = norm_view(
                &self.weights,
                &self.index,
                "language_model.model.norm.weight",
                hidden,
            )?;
            super::norm::encode_norm(
                &arch,
                &mut self.context,
                &pass,
                (&self.scratch.x, last_off),
                final_norm,
                (&self.scratch.normed, 0),
                hidden as u32,
                RMS_EPS,
            )
            .map_err(gpu_err)?;
            let head_name = if arch.tie_word_embeddings {
                embed_name.to_string()
            } else {
                "language_model.lm_head.weight".to_string()
            };
            encode_gemv_any(
                &mut self.context,
                &pass,
                &self.weights,
                &self.index,
                &head_name,
                vocab,
                hidden,
                (&self.scratch.normed, 0),
                (&self.scratch.logits, 0),
            )?;
            if arch.final_logit_softcap > 0.0 {
                gpu::encode_logit_softcap(
                    &mut self.context,
                    &pass,
                    (&self.scratch.logits, 0),
                    arch.final_logit_softcap as f32,
                    vocab as u32,
                )
                .map_err(gpu_err)?;
            }
        } else {
            pass.relabel("final cb (dense chunk, no head)");
        }
        let t_wait = Instant::now();
        self.phases.final_cb_gpu_nanos += (split.finish(pass)? * 1e9) as u64;
        self.phases.final_wait_nanos += t_wait.elapsed().as_nanos() as u64;
        self.kv.advance_by(m);
        let skip_head = !want_head || !self.prefill_chunk_is_final;
        let last_position = start_position + m - 1;
        if let Some(capture) = self.resid_capture.as_mut() {
            capture.record_pass(last_position, skip_head);
        }

        if !want_head {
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

    /// One micro-batch: every layer runs its attention-and-router half for
    /// ALL `tokens` into ONE command buffer, so the per-layer blocking wait
    /// is paid once per micro-batch instead of once per token, and then its
    /// routed half -- per token by default, or as one route-list dispatch
    /// pair per union-bounded sub-batch when `TURBOSPARK_ROUTED_BATCH=1`
    /// (`docs/BATCHED_PREFILL.md` steps 2 and 3, `moe_batch.rs`).
    ///
    /// The default keeps the routed half per token because the two things
    /// it needs from the host -- the routing weights and the argument
    /// buffer naming this token's eight expert slots -- are written
    /// outside the command queue, and because the batched pair is what
    /// the route-list kernels were built for.
    pub(crate) fn prefill_micro_batch_gemma4(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        want_head: bool,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let result =
            self.prefill_micro_batch_gemma4_inner(tokens, start_position, want_head, logits);
        // One forward pass per TOKEN, not per micro-batch: every
        // `TURBOSPARK_PHASES` bucket divides by this, and the whole point of
        // the comparison is cost per prompt token.
        self.phases.calls += tokens.len() as u64;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        result
    }

    fn prefill_micro_batch_gemma4_inner(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        want_head: bool,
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
        let embed_scale = if arch.embedding_scaled_by_sqrt_hidden {
            (hidden as f32).sqrt()
        } else {
            1.0
        };
        let gpu_err = RealForwardError::Gpu;
        let m = tokens.len();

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

        // `banks == 1` does not make every slot count safe here: see
        // `routed_pipeline_banks`'s doc and AGENTS.md Gotcha 64.
        // `--expert-cache-slots 8` panics on this model's top_k of 8.
        let banks = if self.routed_pipeline {
            routed_pipeline_banks(self.expert_cache_slots, top_k)
        } else {
            1
        };

        let embed_name = "language_model.model.embed_tokens.weight";
        let base = self.index.header.index_size;

        let mut pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");
        for (t, &token) in tokens.iter().enumerate() {
            encode_embed_any(
                &mut self.context,
                &pass,
                &self.weights,
                &self.index,
                embed_name,
                (&self.scratch.x, (t * hidden * 2) as u64),
                token as u32,
                hidden as u32,
                vocab,
                embed_scale,
            )?;
        }

        let mut pending_routed: Option<gpu::CommittedPass> = None;
        for layer in 0..arch.num_layers as usize {
            if self.batched_gemv_prefill {
                foundation::engaged!("batched_gemv");
                // The four attention projections as M-row GEMMs; everything
                // else in the half stays per token (`TURBOSPARK_BATCHED_GEMV`).
                self.encode_gemma4_layer_attn_and_router_batched(
                    &pass,
                    layer,
                    start_position,
                    base,
                    m,
                )?;
            } else {
                for t in 0..m {
                    let position = start_position + t;
                    self.encode_gemma4_layer_attn_and_router(
                        &pass,
                        layer,
                        position,
                        (position + 1) as u32,
                        base,
                        t,
                    )?;
                }
            }

            let cb1 = pass
                .commit_checked()
                .map_err(RealForwardError::Gpu)?
                .waiting_on_drop();
            let t_wait = Instant::now();
            self.phases.cb1_gpu_nanos += (cb1.wait_with_gpu_time() * 1e9) as u64;
            self.phases.gpu_wait_nanos += t_wait.elapsed().as_nanos() as u64;

            // Nothing routed may still be in flight when the token loop
            // starts: token 0 protects no slots, so a survivor from the
            // previous layer could have its slots evicted under it.
            self.retire_routed(&mut pending_routed);

            if self.routed_batch_prefill {
                foundation::engaged!("routed_batch");
                // Steps 2 and 3: the whole layer's routed half as one
                // route-list dispatch pair per union-bounded sub-batch
                // (`docs/BATCHED_PREFILL.md`). Same retire discipline as
                // the per-token path: committed here, retired after the
                // NEXT layer's router wait.
                pending_routed = Some(self.encode_gemma4_layer_routed_moe_batched(
                    layer,
                    hidden,
                    inter,
                    moe_inter,
                    num_experts,
                    top_k,
                    use_silu,
                    m,
                )?);
            } else {
                self.encode_gemma4_routed_half_per_token(layer, m, banks, &mut pending_routed)?;
            }

            pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");
        }
        self.retire_routed(&mut pending_routed);

        if want_head {
            pass.relabel("final cb (head)");
            let last_off = ((m - 1) * hidden * 2) as u64;
            let final_norm = norm_view(
                &self.weights,
                &self.index,
                "language_model.model.norm.weight",
                hidden,
            )?;
            super::norm::encode_norm(
                &arch,
                &mut self.context,
                &pass,
                (&self.scratch.x, last_off),
                final_norm,
                (&self.scratch.normed, 0),
                hidden as u32,
                RMS_EPS,
            )
            .map_err(gpu_err)?;
            let head_name = if arch.tie_word_embeddings {
                embed_name.to_string()
            } else {
                "language_model.lm_head.weight".to_string()
            };
            encode_gemv_any(
                &mut self.context,
                &pass,
                &self.weights,
                &self.index,
                &head_name,
                vocab,
                hidden,
                (&self.scratch.normed, 0),
                (&self.scratch.logits, 0),
            )?;
            if arch.final_logit_softcap > 0.0 {
                gpu::encode_logit_softcap(
                    &mut self.context,
                    &pass,
                    (&self.scratch.logits, 0),
                    arch.final_logit_softcap as f32,
                    vocab as u32,
                )
                .map_err(gpu_err)?;
            }
        } else {
            pass.relabel("final cb (chunk, no head)");
        }
        let t_wait = Instant::now();
        self.phases.final_cb_gpu_nanos += (pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time()
            * 1e9) as u64;
        self.phases.final_wait_nanos += t_wait.elapsed().as_nanos() as u64;
        self.kv.advance_by(m);
        // The command buffer has been waited on, so every layer's capture
        // region is final. `!want_head` is this micro-batch's `skip_head`:
        // `record_pass` no-ops on it exactly as it does for every OTHER
        // prompt token in the per-token flows, so calling it on every
        // micro-batch (not only the one carrying real logits) matches
        // their discipline rather than special-casing the chunk driver.
        // Position is the LAST token of the micro-batch, `t == m - 1` --
        // the row the per-token loop above left the capture buffer holding
        // (`crates/runtime/CLAUDE.md` Gotcha 20).
        // `want_head` is local to this `prefill_chunk` call. A long prompt
        // has several outer calls, so only the final outer chunk may consume
        // the generation's one-shot last-prompt-token capture.
        let skip_head = !want_head || !self.prefill_chunk_is_final;
        let last_position = start_position + m - 1;
        if let Some(capture) = self.resid_capture.as_mut() {
            capture.record_pass(last_position, skip_head);
        }

        if !want_head {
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

    /// The MoE layer's routed half, one token at a time over rows `0..m` of
    /// `scratch.x`: the default routed path of
    /// [`Self::prefill_micro_batch_gemma4`], shared with the image-span
    /// driver (`vision_prefill.rs`), which runs it on 16-row groups of a
    /// span. Expects the attention-and-router half for the same rows to
    /// have been committed and waited, because the routing reads the router
    /// logits back on the host.
    pub(crate) fn encode_gemma4_routed_half_per_token(
        &mut self,
        layer: usize,
        m: usize,
        banks: usize,
        pending_routed: &mut Option<gpu::CommittedPass>,
    ) -> Result<(), RealForwardError> {
        let arch = self.arch.clone();
        let hidden = arch.hidden_size as usize;
        let inter = arch.intermediate_size as usize;
        let moe_inter = arch.moe_intermediate_size as u32;
        let num_experts = arch.num_experts as usize;
        let top_k = arch.top_k_experts as usize;
        let use_silu = arch.hidden_activation.contains("silu");
        let mut previous_slots: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let h1 = self.real.as_ref().expect("real state present").h1.clone();
        for t in 0..m {
            if banks == 1 {
                self.retire_routed(pending_routed);
            }
            let slot = moe::RoutedSlot {
                token: t,
                bank: t % banks,
                protect: if banks == 1 {
                    std::collections::HashSet::new()
                } else {
                    previous_slots.clone()
                },
            };
            let _shared_pass = if self.shared_cb_overlap {
                foundation::engaged!("shared_cb");
                Some(self.encode_shared_expert_branch(
                    layer,
                    hidden,
                    inter,
                    use_silu,
                    &slot,
                    (&h1, 0),
                )?)
            } else {
                None
            };
            let routed_pass = self.context.begin_pass_labeled("routed cb");
            let used = self.encode_gemma4_layer_routed_moe(
                &routed_pass,
                layer,
                hidden,
                inter,
                moe_inter,
                num_experts,
                top_k,
                use_silu,
                &slot,
            )?;
            // This token's OWN row, not row 0: `scratch.x` holds
            // every token of the micro-batch at its own slot
            // offset, so steering token `t` must edit that row and
            // capture must copy FROM it (`steering::encode_steering`'s
            // doc). Dispatched for every `t` including ones that
            // are not the micro-batch's last -- steering because
            // every prompt token is steered, and capture because
            // the destination is one fixed region per layer that
            // later calls simply overwrite, so the token processed
            // last (`t == m - 1`) is what survives to be read back
            // by `record_pass` below.
            let x_off = (t * hidden * 2) as u64;
            encode_steering(
                &mut self.context,
                &routed_pass,
                &self.scratch,
                self.steering.as_ref(),
                layer,
                hidden,
                1,
                x_off,
            )?;
            encode_resid_capture(
                &mut self.context,
                &routed_pass,
                &self.scratch,
                self.resid_capture.as_ref(),
                layer,
                hidden,
                x_off,
            )?;
            if banks > 1 {
                self.retire_routed(pending_routed);
            }
            debug_assert!(pending_routed.is_none(), "routed pipeline depth is 1");
            *pending_routed = Some(
                routed_pass
                    .commit_checked()
                    .map_err(RealForwardError::Gpu)?
                    .waiting_on_drop(),
            );
            previous_slots = used.into_iter().collect();
        }
        Ok(())
    }
}
