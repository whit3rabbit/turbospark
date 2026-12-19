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
//! So a layer's experts are known before its mixer runs, and the host reads
//! them while the GPU mixes ([`RealForwardRunner::produce_real_mistral5`]).
//!
//! Prompts run the same graph a chunk at a time (`prefill.rs`), bit for bit,
//! and so does the verify of drafted tokens (`mtp.rs`).
//!
//! Not wired, each refused by name or reported unsupported: mapped and
//! resident experts, `--kv-bits`, `--session-slots` above 1, steering, and
//! rewinding. The GDP state is copied only across a verify, so only a pure
//! continuation reuses a prefix.

mod ffn;
mod mixer;
mod mtp;
mod prefill;
mod state;

pub(crate) use mtp::{closed_head_blocker, install_has_mistral5_mtp_head};
pub(crate) use prefill::DEFAULT_CHUNK_TOKENS;
pub(crate) use state::{expert_offsets, RealMistral5State};

use std::time::Instant;

use foundation::LogitValue;
use model_io::{ArchConfig, ResidentIndex, ML5_FFN_DENSE, ML5_FFN_MOE, ML5_FFN_NONE};

use crate::real_forward::{RealForwardError, RealForwardRunner};
use crate::real_forward_dispatch::{encode_embed_any, encode_gemm_any, encode_gemv_any};
use crate::real_forward_types::DecodeScratch;
use crate::real_forward_utils::norm_view;

const EMBED: &str = "language_model.model.embed_tokens.weight";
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

/// What every encoder below needs, for one layer of one pass and up to
/// [`state::BLOCK_ROWS`] consecutive tokens. Scratch is read and written from
/// its first row, `carry` from row `first`. Every dispatch over several rows
/// is bit-identical to one per row, so a chunk and a token walk agree.
struct LayerEncoder<'a> {
    context: &'a mut gpu::MetalContext,
    pass: &'a gpu::PassEncoder,
    weights: &'a gpu::ResidentGpuWeights,
    index: &'a ResidentIndex,
    arch: &'a ArchConfig,
    kv: &'a gpu::KvCacheManager,
    scratch: &'a DecodeScratch,
    state: &'a RealMistral5State,
    carry: &'a state::Carry,
    first: usize,
    rows: usize,
    layer: usize,
    hidden: usize,
}

impl<'a> LayerEncoder<'a> {
    /// This block's rows of `carry.streams`.
    fn streams(&self) -> (&'a gpu::MetalBuffer, u64) {
        let row = self.state.wide.num_streams as usize * self.hidden * 4;
        (&self.carry.streams, (self.first * row) as u64)
    }

    /// This block's rows of `carry.update`.
    fn update(&self) -> (&'a gpu::MetalBuffer, u64) {
        (&self.carry.update, (self.first * self.hidden * 2) as u64)
    }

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
        if self.rows == 1 {
            return encode_gemv_any(
                self.context,
                self.pass,
                self.weights,
                self.index,
                name,
                rows,
                cols,
                x,
                out,
            );
        }
        encode_gemm_any(
            self.context,
            self.pass,
            self.weights,
            self.index,
            name,
            rows,
            cols,
            x,
            out,
            self.rows,
        )
    }

    /// [`Self::gemv_at`] over rows `first..first + count` of an INT8 matrix.
    fn gemv_slice(
        &mut self,
        name: &str,
        shape: (usize, usize),
        slice: (usize, usize),
        x: (&gpu::MetalBuffer, u64),
        out: (&gpu::MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        let w = state::int8_rows(self.weights, self.index, name, shape, slice)?;
        if self.rows == 1 {
            gpu::encode_dequant_int8_gemv_resident(self.context, self.pass, &w, x, out)
        } else {
            gpu::encode_dequant_int8_gemm_resident(self.context, self.pass, &w, x, out, self.rows)
        }
        .map_err(RealForwardError::Gpu)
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
            self.rows as u32,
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
        out: (&gpu::MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        let [logit, weight] = self.read_site(logit, norm)?;
        let streams = self.streams();
        gpu::encode_wide_read_rms(
            self.context,
            self.pass,
            self.state.wide,
            streams,
            logit,
            weight,
            out,
            self.state.rms_eps,
            self.rows as u32,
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
            return self.read(&logit, &norm, (&state.mixer_x, 0));
        }
        let [l1, w1] = self.read_site(&logit, &norm)?;
        let streams = self.streams();
        let [l2, w2] = self.read_site(
            &name("mlp.shortcut_wide_residual.read_logit"),
            &name("mlp.shortcut_norm.weight"),
        )?;
        gpu::encode_wide_read2_rms(
            self.context,
            self.pass,
            state.wide,
            streams,
            l1,
            w1,
            (&state.mixer_x, 0),
            l2,
            w2,
            (&state.shortcut_x, 0),
            state.rms_eps,
            self.rows as u32,
        )
        .map_err(RealForwardError::Gpu)
    }

    fn read_ffn_input(&mut self) -> Result<(), RealForwardError> {
        let name = |suffix: &str| layer_tensor(self.layer, suffix);
        let (logit, norm) = (
            name("ffn_wide_residual.read_logit"),
            name("post_attention_layernorm.weight"),
        );
        let out = &self.state.ffn_x;
        self.read(&logit, &norm, (out, 0))
    }

    /// The layer up to the point the host routes: the mixer and its write,
    /// then the dense FFN (the whole of the layer) or the router. `start` is
    /// the position of `carry`'s first row.
    fn until_router(&mut self, start: usize) -> Result<(), RealForwardError> {
        let kind = self.arch.mistral5.ffn_layer_kinds[self.layer];
        self.read_mixer_inputs(kind == ML5_FFN_MOE)?;
        self.mix(start)?;
        match kind {
            ML5_FFN_NONE => Ok(()),
            ML5_FFN_DENSE => {
                self.read_ffn_input()?;
                let inter = self.arch.mistral5.dense_intermediate_size as usize;
                ffn::encode_crelu2_mlp(self, "mlp", inter)?;
                self.write("ffn_wide_residual")
            }
            _ => ffn::encode_router(self),
        }
    }

    fn mix(&mut self, start: usize) -> Result<(), RealForwardError> {
        if self.arch.layer_is_gdp(self.layer) {
            mixer::encode_gdp(self)?;
        } else {
            mixer::encode_mqa(self, start + self.first)?;
        }
        self.write("attention_wide_residual")
    }

    /// A MoE layer's router, ahead of its mixer. These rows' streams must
    /// still be the ones the layer began with.
    fn router_first(&mut self) -> Result<(), RealForwardError> {
        let state = self.state;
        self.read(
            &layer_tensor(self.layer, "mlp.shortcut_wide_residual.read_logit"),
            &layer_tensor(self.layer, "mlp.shortcut_norm.weight"),
            (&state.shortcut_x, 0),
        )?;
        ffn::encode_router(self)
    }

    /// What [`Self::router_first`] left of the layer, up to the routed
    /// experts: the mixer, its write, and the shared expert into `update`.
    /// Blocks must run in row order, which the recurrent state follows.
    fn after_router_first(&mut self, start: usize) -> Result<(), RealForwardError> {
        self.read_mixer_inputs(false)?;
        self.mix(start)?;
        self.read_ffn_input()?;
        ffn::encode_shared_expert(self)
    }

    /// The trunk's last hidden rows, after the final norm.
    fn readout(&mut self, out: (&gpu::MetalBuffer, u64)) -> Result<(), RealForwardError> {
        self.read(READOUT_LOGIT, "language_model.model.norm.weight", out)
    }

    /// Logits of these rows of [`Self::readout`] (or the MTP head's output).
    fn lm_head(
        &mut self,
        normed: (&gpu::MetalBuffer, u64),
        logits: (&gpu::MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        // UNTIED. The reference computes these logits in FP32; the producer
        // contract is FP16, and rounding the FP32 head gives this kernel's
        // bits (`mistral5_moe_indexer_parity.rs`).
        self.gemv_at(
            "language_model.lm_head.weight",
            (self.arch.vocab_size as usize, self.hidden),
            normed,
            logits,
        )
    }

    /// Folds `carry.update` into the streams through `site`.
    fn write(&mut self, site: &str) -> Result<(), RealForwardError> {
        let state = self.state;
        let streams = state.wide.num_streams as usize;
        let name = |logit: &str| layer_tensor(self.layer, &format!("{site}.{logit}"));
        let write = self.fp32(&name("write_logit"), streams)?;
        let retention = self.fp32(&name("retention_logit"), streams)?;
        let (streams, update) = (self.streams(), self.update());
        gpu::encode_wide_write(
            self.context,
            self.pass,
            state.wide,
            streams,
            update,
            write,
            retention,
            self.arch.mistral5.wide_residual_max_forget as f32,
            self.rows as u32,
        )
        .map_err(RealForwardError::Gpu)
    }
}

impl RealForwardRunner {
    fn mistral5_encoder<'a>(
        &'a mut self,
        state: &'a RealMistral5State,
        carry: &'a state::Carry,
        pass: &'a gpu::PassEncoder,
        layer: usize,
        first: usize,
        rows: usize,
    ) -> LayerEncoder<'a> {
        LayerEncoder {
            context: &mut self.context,
            pass,
            weights: &self.weights,
            index: &self.index,
            arch: &self.arch,
            kv: &self.kv,
            scratch: &self.scratch,
            state,
            carry,
            first,
            rows,
            layer,
            hidden: self.arch.hidden_size as usize,
        }
    }

    /// Every refusal that needs no GPU work, run before the first: past it, a
    /// failure leaves the recurrent state between two tokens.
    fn refuse_mistral5_call(
        &self,
        tokens: &[i32],
        position: usize,
        logits_len: usize,
        logit_rows: usize,
    ) -> Result<(), RealForwardError> {
        let vocab = self.arch.vocab_size as usize;
        let bad = |&&t: &&i32| usize::try_from(t).map_or(true, |t| t >= vocab);
        let refusal = if position != self.kv.position() {
            format!(
                "non-sequential position {position}; KV cache is at {}",
                self.kv.position()
            )
        } else if let Some(token) = tokens.iter().find(bad) {
            format!("token id {token} outside vocab {vocab}")
        } else if !self.skip_head && logits_len != logit_rows * vocab {
            format!("{logits_len} logits; {logit_rows} rows of a vocabulary of {vocab} are written")
        } else if self.mistral5_verify_base().is_some() {
            "the last verify has not said which of its rows to keep".to_string()
        } else if self.real_mistral5.as_ref().is_some_and(|s| s.mid_token) {
            "an earlier token failed part way and left the recurrent state between two tokens; \
             reset before decoding again"
                .to_string()
        } else {
            return Ok(());
        };
        Err(RealForwardError::Unsupported(refusal))
    }

    pub(crate) fn produce_real_mistral5(
        &mut self,
        token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        self.refuse_mistral5_call(&[token], position, logits.len(), 1)?;

        let mut state = self.real_mistral5.take().expect("mistral5 state present");
        state.mid_token = true;
        let owed = state
            .mtp
            .as_ref()
            .and_then(|m| m.owed_before(token, position));
        let result = self.produce_real_mistral5_inner(&state, token, position, owed.as_ref());
        state.mid_token = result.is_err();
        if let Some(mtp) = state.mtp.as_mut().filter(|_| result.is_ok()) {
            mtp.trunk_ran(owed, 0, position, Vec::new());
        }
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
        owed: Option<&mtp::Owed>,
    ) -> Result<(), RealForwardError> {
        let mut pass = self.context.begin_pass_labeled("cb1 (attn+router)");
        self.encode_mistral5_owed(state, &pass, owed)?;
        // Every stream starts as the embedding, with no sqrt(hidden) scale.
        encode_embed_any(
            &mut self.context,
            &pass,
            &self.weights,
            &self.index,
            EMBED,
            (&self.scratch.x, 0),
            token as u32,
            self.arch.hidden_size as u32,
            self.arch.vocab_size as usize,
            1.0,
        )?;
        gpu::encode_wide_init(
            &mut self.context,
            &pass,
            state.wide,
            (&self.scratch.x, 0),
            (&state.carry.streams, 0),
            1,
        )
        .map_err(RealForwardError::Gpu)?;

        if state.decode_overlap {
            foundation::engaged!("mistral5_decode_overlap");
        }
        // The current layer's mixer, when it runs beside the expert reads. It
        // waits when dropped: after an error the caller may reset the
        // recurrent state it is still writing.
        let mut mixer: Option<gpu::CommittedPass> = None;
        let mut blob_layer = 0;
        for layer in 0..self.arch.num_layers as usize {
            let moe = self.arch.mistral5.ffn_layer_kinds[layer] == ML5_FFN_MOE;
            let mut enc = self.mistral5_encoder(state, &state.carry, &pass, layer, 0, 1);
            if moe && state.decode_overlap {
                enc.router_first()?;
            } else {
                enc.until_router(position)?;
            }
            if !moe {
                continue;
            }
            let waited = Instant::now();
            let gpu_seconds = pass
                .commit_checked()
                .map_err(RealForwardError::Gpu)?
                .wait_with_gpu_time();
            self.phases.cb1_gpu_nanos += (gpu_seconds * 1e9) as u64;
            self.phases.gpu_wait_nanos += waited.elapsed().as_nanos() as u64;
            self.retire_mistral5_mixer(&mut mixer);

            if state.decode_overlap {
                let pass = self.context.begin_pass_labeled("decode mixer");
                self.mistral5_encoder(state, &state.carry, &pass, layer, 0, 1)
                    .after_router_first(position)?;
                let committed = pass.commit_checked().map_err(RealForwardError::Gpu)?;
                mixer = Some(committed.waiting_on_drop());
                self.phases.routed_read_aheads += 1;
            }
            let streamer = self.streamers[layer].as_mut().ok_or_else(|| {
                RealForwardError::Unsupported(format!(
                    "mistral_large5 layer {layer} has no packed-expert streamer"
                ))
            })?;
            let slots = ffn::select_experts(
                state,
                &state.carry.router_logits,
                &self.arch,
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
            // Field by field: the blobs above borrow `self.slot_buffers`.
            let mut enc = LayerEncoder {
                context: &mut self.context,
                pass: &pass,
                weights: &self.weights,
                index: &self.index,
                arch: &self.arch,
                kv: &self.kv,
                scratch: &self.scratch,
                state,
                carry: &state.carry,
                first: 0,
                rows: 1,
                layer,
                hidden: self.arch.hidden_size as usize,
            };
            if !state.decode_overlap {
                enc.read_ffn_input()?;
                ffn::encode_shared_expert(&mut enc)?;
            }
            ffn::encode_routed_pair(&mut enc, routed, &self.moe_offsets[blob_layer], &blobs)?;
            ffn::encode_routed_tail(&mut enc)?;
            blob_layer += 1;
        }

        self.encode_mistral5_last_row(state, &state.carry, &mut pass, 0)?;
        let waited = Instant::now();
        let gpu_seconds = pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time();
        self.phases.final_cb_gpu_nanos += (gpu_seconds * 1e9) as u64;
        self.phases.final_wait_nanos += waited.elapsed().as_nanos() as u64;
        self.retire_mistral5_mixer(&mut mixer);

        state.refuse_nan_index_score(position)
    }

    /// The pass's end for one row: its hidden, which an open MTP head keeps
    /// even when nobody wants logits, and its logits unless skipped.
    fn encode_mistral5_last_row(
        &mut self,
        state: &RealMistral5State,
        carry: &state::Carry,
        pass: &mut gpu::PassEncoder,
        row: usize,
    ) -> Result<(), RealForwardError> {
        let logits = !self.skip_head;
        pass.relabel(if logits {
            "final cb (head)"
        } else {
            "final cb (prefill, no head)"
        });
        let mut enc = self.mistral5_encoder(state, carry, pass, 0, row, 1);
        let scratch = enc.scratch;
        let normed = match state.mtp.as_deref() {
            Some(mtp) => &mtp.h,
            None if logits => &scratch.normed,
            None => return Ok(()),
        };
        enc.readout((normed, 0))?;
        if logits {
            enc.lm_head((normed, 0), (&scratch.logits, 0))?;
        }
        Ok(())
    }

    /// Books a mixer's GPU time. A pass committed after it has finished, so
    /// this does not wait.
    fn retire_mistral5_mixer(&mut self, mixer: &mut Option<gpu::CommittedPass>) {
        if let Some(mixer) = mixer.take() {
            self.phases.cb1_gpu_nanos += (mixer.wait_with_gpu_time() * 1e9) as u64;
        }
    }
}
