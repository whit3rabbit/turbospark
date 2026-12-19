//! The `mistral_large5` decode flow for [`RealForwardRunner`] (Mistral 5 Nano,
//! NemoChonk-Nano-95B-A7B). The layer graph, with shapes, is on
//! `model_io::mistral5_nano_95b_a7b`; the reference is jundot/omlx#6567.
//!
//! Its own flow rather than a switch on another: the residual is three
//! streams mixed by sigmoid gates, 32 of 40 layers are gated DeltaProduct,
//! attention is NoPE with a learned key selection past 2048 tokens, and the
//! experts are ungated and run in a 768-wide latent. One layer, in order:
//!
//! ```text
//! xa = rms(read(attention_wide_residual)) * input_layernorm
//! xs = rms(read(mlp.shortcut_wide_residual)) * mlp.shortcut_norm    # MoE layers
//! streams <- attention_wide_residual.write(mixer(xa))               # mixer.rs
//! f  = rms(read(ffn_wide_residual)) * post_attention_layernorm      # unless no FFN
//! streams <- ffn_wide_residual.write(dense(f) | moe(f, xs))         # ffn.rs
//! ```
//!
//! **`xs` is read before the mixer writes.** Read after, it routes on a
//! stream the reference never routes on, and nothing errors.
//!
//! Not wired, each refused by name or reported unsupported: chunked prefill
//! (the sequential path serves it), mapped and resident experts, `--kv-bits`,
//! `--session-slots` above 1, steering, speculation, and rewinding: the GDP
//! state has no snapshot, so only a pure continuation reuses a prefix.

mod ffn;
mod mixer;
mod state;

pub(crate) use state::{expert_offsets, RealMistral5State};

use std::time::Instant;

use foundation::LogitValue;
use model_io::{ArchConfig, ResidentIndex, ML5_FFN_DENSE, ML5_FFN_NONE};

use crate::real_forward::{RealForwardError, RealForwardRunner};
use crate::real_forward_dispatch::{encode_embed_any, encode_gemv_any};
use crate::real_forward_utils::norm_view;

const READOUT_LOGIT: &str = "language_model.model.wide_residual_readout.read_logit";

fn layer_tensor(layer: usize, suffix: &str) -> String {
    format!("language_model.model.layers.{layer}.{suffix}")
}

/// The argument buffer every MoE layer binds its routed blobs through.
pub(crate) fn routed_blobs(
    context: &mut gpu::MetalContext,
) -> Result<gpu::RoutedBlobsBuffer, RealForwardError> {
    let (source, function) = ffn::BLOB_ENCODER;
    gpu::RoutedBlobsBuffer::new_for(context, source(), function, false)
        .map_err(RealForwardError::Gpu)
}

/// What every encoder below needs, for one layer of one pass.
struct LayerEncoder<'a> {
    context: &'a mut gpu::MetalContext,
    pass: &'a gpu::PassEncoder,
    weights: &'a gpu::ResidentGpuWeights,
    index: &'a ResidentIndex,
    arch: &'a ArchConfig,
    state: &'a RealMistral5State,
    layer: usize,
    hidden: usize,
}

impl<'a> LayerEncoder<'a> {
    fn bf16(
        &self,
        name: &str,
        len: usize,
    ) -> Result<(&'a gpu::MetalBuffer, u64), RealForwardError> {
        norm_view(self.weights, self.index, name, len)
    }

    fn fp32(
        &self,
        name: &str,
        len: usize,
    ) -> Result<(&'a gpu::MetalBuffer, u64), RealForwardError> {
        state::fp32_view(self.weights, self.index, name, len)
    }

    fn gemv(
        &mut self,
        name: &str,
        shape: (usize, usize),
        x: &gpu::MetalBuffer,
        out: &gpu::MetalBuffer,
    ) -> Result<(), RealForwardError> {
        self.gemv_at(name, shape, (x, 0), (out, 0))
    }

    fn gemv_at(
        &mut self,
        name: &str,
        (rows, cols): (usize, usize),
        x: (&gpu::MetalBuffer, u64),
        out: (&gpu::MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        encode_gemv_any(
            self.context,
            self.pass,
            self.weights,
            self.index,
            name,
            rows,
            cols,
            x,
            out,
        )
    }

    /// LayerNorm with the bias `<prefix>.bias`, in place when `x` is `out`.
    fn layer_norm(
        &mut self,
        prefix: &str,
        x: (&gpu::MetalBuffer, u64),
        out: (&gpu::MetalBuffer, u64),
        width: usize,
        eps: f32,
    ) -> Result<(), RealForwardError> {
        let weight = self.bf16(&format!("{prefix}.weight"), width)?;
        let bias = self.bf16(&format!("{prefix}.bias"), width)?;
        gpu::encode_layer_norm_bf16w(
            self.context,
            self.pass,
            x,
            weight,
            bias,
            out,
            1,
            width as u32,
            eps,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// The read logits of a wide-residual site and the norm weight applied
    /// after it.
    fn read_site(
        &self,
        logit: &str,
        norm: &str,
    ) -> Result<[(&'a gpu::MetalBuffer, u64); 2], RealForwardError> {
        let streams = self.state.wide.num_streams as usize;
        Ok([self.fp32(logit, streams)?, self.bf16(norm, self.hidden)?])
    }

    fn read(
        &mut self,
        logit: &str,
        norm: &str,
        out: &gpu::MetalBuffer,
    ) -> Result<(), RealForwardError> {
        let [logit, weight] = self.read_site(logit, norm)?;
        gpu::encode_wide_read_rms(
            self.context,
            self.pass,
            self.state.wide,
            (&self.state.streams, 0),
            logit,
            weight,
            (out, 0),
            self.state.rms_eps,
            1,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// `mixer_x`, and on a MoE layer `shortcut_x` from the same streams.
    fn read_mixer_inputs(&mut self, moe: bool) -> Result<(), RealForwardError> {
        let state = self.state;
        let name = |suffix: &str| layer_tensor(self.layer, suffix);
        let (logit, norm) = (
            name("attention_wide_residual.read_logit"),
            name("input_layernorm.weight"),
        );
        if !moe {
            return self.read(&logit, &norm, &state.mixer_x);
        }
        let [l1, w1] = self.read_site(&logit, &norm)?;
        let [l2, w2] = self.read_site(
            &name("mlp.shortcut_wide_residual.read_logit"),
            &name("mlp.shortcut_norm.weight"),
        )?;
        gpu::encode_wide_read2_rms(
            self.context,
            self.pass,
            state.wide,
            (&state.streams, 0),
            l1,
            w1,
            (&state.mixer_x, 0),
            l2,
            w2,
            (&state.shortcut_x, 0),
            state.rms_eps,
            1,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// Folds `state.update` into the streams through `site`.
    fn write(&mut self, site: &str) -> Result<(), RealForwardError> {
        let state = self.state;
        let streams = state.wide.num_streams as usize;
        let name = |logit: &str| layer_tensor(self.layer, &format!("{site}.{logit}"));
        let write = self.fp32(&name("write_logit"), streams)?;
        let retention = self.fp32(&name("retention_logit"), streams)?;
        gpu::encode_wide_write(
            self.context,
            self.pass,
            state.wide,
            (&state.streams, 0),
            (&state.update, 0),
            write,
            retention,
            self.arch.mistral5.wide_residual_max_forget as f32,
            1,
        )
        .map_err(RealForwardError::Gpu)
    }
}

impl RealForwardRunner {
    pub(crate) fn produce_real_mistral5(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let vocab = self.arch.vocab_size as usize;
        // Every refusal that needs no GPU work runs before the first one: past
        // it, a failure leaves the recurrent state between two tokens.
        let refusal = if position != self.kv.position() {
            Some(format!(
                "non-sequential position {position}; KV cache is at {}",
                self.kv.position()
            ))
        } else if usize::try_from(token).map_or(true, |t| t >= vocab) {
            Some(format!("token id {token} outside vocab {vocab}"))
        } else if !self.skip_head && logits.len() != vocab {
            Some(format!(
                "vocab mismatch: model has {vocab}, caller expected {}",
                logits.len()
            ))
        } else if self.real_mistral5.as_ref().is_some_and(|s| s.mid_token) {
            Some(
                "an earlier token failed part way and left the recurrent state between two \
                 tokens; reset before decoding again"
                    .to_string(),
            )
        } else {
            None
        };
        if let Some(refusal) = refusal {
            return Err(RealForwardError::Unsupported(refusal));
        }

        let mut state = self.real_mistral5.take().expect("mistral5 state present");
        state.mid_token = true;
        let result = self.produce_real_mistral5_inner(&state, token, position);
        state.mid_token = result.is_err();
        self.real_mistral5 = Some(state);
        result?;
        self.kv.advance();
        if !self.skip_head {
            // Raw logits, never probabilities; no softcap.
            gpu::read_buffer_f16_into(&self.scratch.logits, 0, logits);
        }
        self.phases.calls += 1;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn produce_real_mistral5_inner(
        &mut self,
        state: &RealMistral5State,
        token: i32,
        position: usize,
    ) -> Result<(), RealForwardError> {
        let arch = &self.arch;
        let hidden = arch.hidden_size as usize;
        let vocab = arch.vocab_size as usize;
        let mut pass = self.context.begin_pass_labeled("cb1 (attn+router)");
        // Every stream starts as the embedding, with no sqrt(hidden) scale.
        encode_embed_any(
            &mut self.context,
            &pass,
            &self.weights,
            &self.index,
            "language_model.model.embed_tokens.weight",
            (&self.scratch.x, 0),
            token as u32,
            hidden as u32,
            vocab,
            1.0,
        )?;
        gpu::encode_wide_init(
            &mut self.context,
            &pass,
            state.wide,
            (&self.scratch.x, 0),
            (&state.streams, 0),
            1,
        )
        .map_err(RealForwardError::Gpu)?;

        let mut blob_layer = 0;
        for layer in 0..arch.num_layers as usize {
            let kind = arch.mistral5.ffn_layer_kinds[layer];
            let moe = kind == model_io::ML5_FFN_MOE;
            let mut enc = LayerEncoder {
                context: &mut self.context,
                pass: &pass,
                weights: &self.weights,
                index: &self.index,
                arch,
                state,
                layer,
                hidden,
            };
            enc.read_mixer_inputs(moe)?;
            if arch.layer_is_gdp(layer) {
                mixer::encode_gdp(&mut enc)?;
            } else {
                mixer::encode_mqa(&mut enc, &self.kv, &self.scratch, position)?;
            }
            enc.write("attention_wide_residual")?;
            if kind == ML5_FFN_NONE {
                continue;
            }
            enc.read(
                &layer_tensor(layer, "ffn_wide_residual.read_logit"),
                &layer_tensor(layer, "post_attention_layernorm.weight"),
                &state.ffn_x,
            )?;
            if kind == ML5_FFN_DENSE {
                let inter = arch.mistral5.dense_intermediate_size as usize;
                ffn::encode_crelu2_mlp(&mut enc, "mlp", inter)?;
                enc.write("ffn_wide_residual")?;
                continue;
            }

            ffn::encode_router(&mut enc)?;
            let waited = Instant::now();
            let gpu_seconds = pass
                .commit_checked()
                .map_err(RealForwardError::Gpu)?
                .wait_with_gpu_time();
            self.phases.cb1_gpu_nanos += (gpu_seconds * 1e9) as u64;
            self.phases.gpu_wait_nanos += waited.elapsed().as_nanos() as u64;

            let streamer = self.streamers[layer].as_mut().ok_or_else(|| {
                RealForwardError::Unsupported(format!(
                    "mistral_large5 layer {layer} has no packed-expert streamer"
                ))
            })?;
            let slots = ffn::select_experts(
                state,
                arch,
                streamer,
                &mut self.router_hist,
                &mut self.phases,
                &self.scratch,
                blob_layer,
            )?;
            let blobs: Vec<(&gpu::MetalBuffer, u64)> = slots
                .iter()
                .map(|&slot| (&self.slot_buffers[layer][slot], 0))
                .collect();
            let routed = self.routed_blobs.as_ref().ok_or_else(|| {
                RealForwardError::Unsupported("install has no routed-blob buffer".to_string())
            })?;

            pass = self.context.begin_pass_labeled("routed cb");
            let mut enc = LayerEncoder {
                context: &mut self.context,
                pass: &pass,
                weights: &self.weights,
                index: &self.index,
                arch,
                state,
                layer,
                hidden,
            };
            ffn::encode_moe(
                &mut enc,
                &self.scratch,
                routed,
                &self.moe_offsets[blob_layer],
                &blobs,
            )?;
            enc.write("ffn_wide_residual")?;
            blob_layer += 1;
        }

        if self.skip_head {
            pass.relabel("final cb (prefill, no head)");
        } else {
            pass.relabel("final cb (head)");
            let mut enc = LayerEncoder {
                context: &mut self.context,
                pass: &pass,
                weights: &self.weights,
                index: &self.index,
                arch,
                state,
                layer: 0,
                hidden,
            };
            enc.read(
                READOUT_LOGIT,
                "language_model.model.norm.weight",
                &self.scratch.normed,
            )?;
            // UNTIED. The reference computes these logits in FP32; the
            // producer contract is FP16, and rounding the FP32 head gives
            // this kernel's bits (`mistral5_moe_indexer_parity.rs`).
            enc.gemv(
                "language_model.lm_head.weight",
                (vocab, hidden),
                &self.scratch.normed,
                &self.scratch.logits,
            )?;
        }
        let waited = Instant::now();
        let gpu_seconds = pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time();
        self.phases.final_cb_gpu_nanos += (gpu_seconds * 1e9) as u64;
        self.phases.final_wait_nanos += waited.elapsed().as_nanos() as u64;

        // Any nonzero bit, so the float read cannot hide a status word.
        if gpu::read_f32_buffer_at(&state.index_status, 0, 1)[0].to_bits() != 0 {
            return Err(RealForwardError::Unsupported(format!(
                "the sparse-attention indexer scored a key as NaN at position {position}"
            )));
        }
        Ok(())
    }
}
