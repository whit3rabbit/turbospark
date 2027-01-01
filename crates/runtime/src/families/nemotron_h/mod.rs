//! The `nemotron_h` decode flow for [`RealForwardRunner`] (Nemotron Labs
//! Cascade 3 30B-A3B, Nemotron 3 Nano). The layer graph, with shapes, is on
//! `model_io::nemotron_h_30b_a3b`; the facts behind it are in
//! `docs/NEMOTRON_H_PHASE0.md`.
//!
//! Every layer is `x += mixer(rms_norm(x))` with ONE mixer, named by the
//! layer mask: Mamba-2 (8), attention with no positional encoding (1), or the
//! MoE (9). No other family's flow has any two of those three.
//!
//! **One driver serves decode and prefill** ([`RealForwardRunner::run_nemotron_h`]).
//! A token is a chunk of one row, and every multi-row dispatch gives each row
//! the bits it gets alone, so a chunked prompt and a token walk agree exactly.
//!
//! Not wired, each refused by name or reported unsupported: mapped and
//! resident experts, `--kv-bits`, `--session-slots` above 1, steering,
//! speculation, and rewinding. The Mamba-2 state has no snapshot, so only a
//! pure continuation reuses a prefix.

mod ffn;
mod mixer;
mod state;

pub(crate) use state::RealNemotronHState;

use std::time::Instant;

use foundation::LogitValue;
use model_io::{ArchConfig, ResidentIndex};

use crate::real_forward::{RealForwardError, RealForwardRunner};
use crate::real_forward_dispatch::{encode_embed_any, encode_gemm_any, encode_gemv_any};
use crate::real_forward_types::DecodeScratch;
use crate::real_forward_utils::norm_view;
use state::{Carry, BLOCK_ROWS};

/// Rows per prefill chunk when the caller does not choose. Each routed expert
/// is read once per chunk, so a longer chunk reads the disk less.
pub(crate) const DEFAULT_CHUNK_TOKENS: usize = 1024;

const EMBED: &str = "language_model.model.embed_tokens.weight";
const FINAL_NORM: &str = "language_model.model.norm.weight";
const LM_HEAD: &str = "language_model.lm_head.weight";

fn layer_tensor(layer: usize, suffix: &str) -> String {
    format!("language_model.model.layers.{layer}.{suffix}")
}

/// `(first row, rows)` of each block. A short tail is cut into powers of two:
/// the batched GEMM compiles one pipeline per row count.
fn blocks(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut first = 0;
    std::iter::from_fn(move || {
        let left = rows - first;
        if left == 0 {
            return None;
        }
        let take = 1 << left.min(BLOCK_ROWS).ilog2();
        first += take;
        Some((first - take, take))
    })
}

/// What every encoder below needs, for one layer of one pass and up to
/// [`BLOCK_ROWS`] consecutive tokens. The state's scratch is read and written
/// from its first row, `carry` from row `first`.
struct LayerEncoder<'a> {
    context: &'a mut gpu::MetalContext,
    pass: &'a gpu::PassEncoder,
    weights: &'a gpu::ResidentGpuWeights,
    index: &'a ResidentIndex,
    arch: &'a ArchConfig,
    kv: &'a gpu::KvCacheManager,
    scratch: &'a DecodeScratch,
    state: &'a RealNemotronHState,
    carry: &'a Carry,
    first: usize,
    rows: usize,
    layer: usize,
    hidden: usize,
}

impl<'a> LayerEncoder<'a> {
    /// This block's rows of a `[rows, hidden]` half buffer of the carry.
    fn at(&self, buffer: &'a gpu::MetalBuffer) -> (&'a gpu::MetalBuffer, u64) {
        (buffer, (self.first * self.hidden * 2) as u64)
    }

    fn bf16(
        &self,
        suffix: &str,
        len: usize,
    ) -> Result<(&'a gpu::MetalBuffer, u64), RealForwardError> {
        let name = layer_tensor(self.layer, suffix);
        norm_view(self.weights, self.index, &name, len)
    }

    fn fp32(
        &self,
        suffix: &str,
        len: usize,
    ) -> Result<(&'a gpu::MetalBuffer, u64), RealForwardError> {
        let name = layer_tensor(self.layer, suffix);
        state::fp32_view(self.weights, self.index, &name, len)
    }

    /// `out[r] = W x[r]` for a matrix of this layer.
    fn project(
        &mut self,
        suffix: &str,
        shape: (usize, usize),
        x: (&gpu::MetalBuffer, u64),
        out: (&gpu::MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        self.project_named(&layer_tensor(self.layer, suffix), shape, x, out)
    }

    fn project_named(
        &mut self,
        name: &str,
        (rows, cols): (usize, usize),
        x: (&gpu::MetalBuffer, u64),
        out: (&gpu::MetalBuffer, u64),
    ) -> Result<(), RealForwardError> {
        let (context, pass, weights, index) =
            (&mut *self.context, self.pass, self.weights, self.index);
        if self.rows == 1 {
            encode_gemv_any(context, pass, weights, index, name, rows, cols, x, out)
        } else {
            encode_gemm_any(
                context, pass, weights, index, name, rows, cols, x, out, self.rows,
            )
        }
    }

    /// `normed = rms_norm(x) * weight`, one norm per row.
    fn norm(&mut self, weight: (&gpu::MetalBuffer, u64)) -> Result<(), RealForwardError> {
        let (x, normed) = (self.at(&self.carry.x), self.at(&self.carry.normed));
        gpu::encode_rms_norm_bf16w_perhead(
            self.context,
            self.pass,
            x,
            weight,
            normed,
            self.rows as u32,
            self.hidden as u32,
            state::RMS_EPS,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// The whole of a Mamba-2 or attention layer, or a MoE layer up to the
    /// point the host routes. `start` is the position of `carry`'s first row.
    fn layer(&mut self, start: usize) -> Result<(), RealForwardError> {
        let weight = self.bf16("input_layernorm.weight", self.hidden)?;
        self.norm(weight)?;
        if self.arch.layer_is_ffn_only(self.layer) {
            return ffn::encode_router(self);
        }
        if self.arch.layer_is_mamba2(self.layer) {
            mixer::encode_mamba2(self)?;
        } else {
            mixer::encode_attention(self, start + self.first)?;
        }
        let x = self.at(&self.carry.x);
        gpu::encode_residual_add(
            self.context,
            self.pass,
            x,
            (&self.state.delta, 0),
            (self.rows * self.hidden) as u32,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// The final norm and the untied head, for one row.
    fn head(&mut self) -> Result<(), RealForwardError> {
        let weight = norm_view(self.weights, self.index, FINAL_NORM, self.hidden)?;
        self.norm(weight)?;
        let normed = self.at(&self.carry.normed);
        let shape = (self.arch.vocab_size as usize, self.hidden);
        self.project_named(LM_HEAD, shape, normed, (&self.scratch.logits, 0))
    }
}

impl RealForwardRunner {
    fn nemotron_h_encoder<'a>(
        &'a mut self,
        state: &'a RealNemotronHState,
        carry: &'a Carry,
        pass: &'a gpu::PassEncoder,
        layer: usize,
        (first, rows): (usize, usize),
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
    fn refuse_nemotron_h_call(
        &self,
        tokens: &[i32],
        position: usize,
        logits_len: usize,
    ) -> Result<(), RealForwardError> {
        let vocab = self.arch.vocab_size as usize;
        let bad = |&&t: &&i32| usize::try_from(t).map_or(true, |t| t >= vocab);
        let refusal = if tokens.is_empty() {
            "prefill_chunk called with an empty chunk".to_string()
        } else if position != self.kv.position() {
            format!(
                "non-sequential position {position}; KV cache is at {}",
                self.kv.position()
            )
        } else if let Some(token) = tokens.iter().find(bad) {
            format!("token id {token} outside vocab {vocab}")
        } else if !self.skip_head && logits_len != vocab {
            format!("{logits_len} logits; a vocabulary of {vocab} is written")
        } else if self.real_nemotron_h.as_ref().is_some_and(|s| s.mid_token) {
            "an earlier token failed part way and left the recurrent state between two tokens; \
             reset before decoding again"
                .to_string()
        } else {
            return Ok(());
        };
        Err(RealForwardError::Unsupported(refusal))
    }

    /// Runs a whole prefill chunk, writing the logits for the position after
    /// its last token when this is the prompt's last chunk.
    pub(crate) fn prefill_chunk_real_nemotron_h(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        for (on, switch) in [
            (self.batched_gemv_prefill, "TURBOSPARK_BATCHED_GEMV"),
            (self.routed_batch_prefill, "TURBOSPARK_ROUTED_BATCH"),
        ] {
            if on {
                return Err(RealForwardError::Unsupported(format!(
                    "{switch} is not wired for nemotron_h: its prefill is always batched"
                )));
            }
        }
        let outer_skip = self.skip_head;
        self.skip_head |= !self.prefill_chunk_is_final;
        let result = self.run_nemotron_h(tokens, start_position, logits);
        self.skip_head = outer_skip;
        result
    }

    /// One pass over `tokens`, decode's one or a prompt chunk. Writes the last
    /// row's logits unless the head is skipped.
    pub(crate) fn run_nemotron_h(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let rows = tokens.len();
        self.refuse_nemotron_h_call(tokens, start_position, logits.len())?;

        let mut state = self
            .real_nemotron_h
            .take()
            .expect("nemotron_h state present");
        state.mid_token = true;
        // Decode reuses the buffers made at open.
        let chunk = (rows > 1).then(|| Carry::new(&self.context, &self.arch, rows));
        let carry = chunk.as_ref().unwrap_or(&state.carry);
        let result = self.run_nemotron_h_inner(&state, carry, tokens, start_position);
        state.mid_token = result.is_err();
        self.real_nemotron_h = Some(state);
        result?;
        self.kv.advance_by(rows);
        if !self.skip_head {
            // Raw logits, never probabilities; no softcap.
            gpu::read_buffer_f16_into(&self.scratch.logits, 0, logits);
        }
        self.phases.calls += rows as u64;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn run_nemotron_h_inner(
        &mut self,
        state: &RealNemotronHState,
        carry: &Carry,
        tokens: &[i32],
        start_position: usize,
    ) -> Result<(), RealForwardError> {
        let rows = tokens.len();
        let hidden = self.arch.hidden_size as usize;
        // Passes still on the GPU. Each waits when dropped: after an error the
        // caller may load experts over the ones a pass is reading.
        let mut running: Vec<gpu::CommittedPass> = Vec::new();

        let mut pass = self.context.begin_pass_labeled("cb1 (mixers+router)");
        for (row, &token) in tokens.iter().enumerate() {
            encode_embed_any(
                &mut self.context,
                &pass,
                &self.weights,
                &self.index,
                EMBED,
                (&carry.x, (row * hidden * 2) as u64),
                token as u32,
                hidden as u32,
                self.arch.vocab_size as usize,
                1.0,
            )?;
        }

        let mut blob_layer = 0;
        for layer in 0..self.arch.num_layers as usize {
            // In row order, which the recurrent state follows.
            for block in blocks(rows) {
                self.nemotron_h_encoder(state, carry, &pass, layer, block)
                    .layer(start_position)?;
            }
            if !self.arch.layer_is_ffn_only(layer) {
                continue;
            }
            let waited = Instant::now();
            let seconds = pass
                .commit_checked()
                .map_err(RealForwardError::Gpu)?
                .wait_with_gpu_time();
            self.phases.cb1_gpu_nanos += (seconds * 1e9) as u64;
            self.phases.gpu_wait_nanos += waited.elapsed().as_nanos() as u64;
            self.retire_nemotron_h(&mut running);

            pass =
                self.encode_nemotron_h_moe(state, carry, (layer, blob_layer), rows, &mut running)?;
            blob_layer += 1;
        }

        pass.relabel(if self.skip_head {
            "final cb (prefill, no head)"
        } else {
            "final cb (head)"
        });
        if !self.skip_head {
            self.nemotron_h_encoder(state, carry, &pass, 0, (rows - 1, 1))
                .head()?;
        }
        let waited = Instant::now();
        let seconds = pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time();
        self.phases.final_cb_gpu_nanos += (seconds * 1e9) as u64;
        self.phases.final_wait_nanos += waited.elapsed().as_nanos() as u64;
        self.retire_nemotron_h(&mut running);
        Ok(())
    }

    /// Waits for these passes and books their GPU time.
    fn retire_nemotron_h(&mut self, running: &mut Vec<gpu::CommittedPass>) {
        for pass in running.drain(..) {
            self.phases.routed_cb_gpu_nanos += (pass.wait_with_gpu_time() * 1e9) as u64;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_cover_every_row_once_in_powers_of_two() {
        for rows in 1..=70 {
            let mut next = 0;
            for (first, count) in blocks(rows) {
                assert_eq!(first, next);
                assert!(count.is_power_of_two() && count <= BLOCK_ROWS);
                next += count;
            }
            assert_eq!(next, rows);
        }
    }
}
