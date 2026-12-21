//! The batched arm of `muse_glimmer` prefill: every projection runs once
//! over the micro-batch's M rows instead of once per token, so the weights
//! are read once per M tokens. Per token they are the whole cost: the
//! per-token loop prefills at decode speed.
//!
//! This is the EXACT arm only ([`MAX_PREFILL_BATCH`] rows), and it has to
//! stay bit-identical to the per-token loop:
//!
//! - the M-row GEMMs are `encode_gemm_rows` without Steel, the kernels
//!   speculative verify already holds equal to their GEMVs;
//! - every norm, RoPE and attention dispatch is the per-token arm's own
//!   kernel, called once per row (attention reads the same ring the decode
//!   path reads, with the same window start);
//! - the per-head q/k norms and the elementwise ops (Q scale, sigmoid gate,
//!   SiLU multiply, residual adds) run once over all M rows, which is the
//!   same computation per head or per element.
//!
//! `real_forward_museglimmer_chunked.rs` holds it to the sequential logits
//! byte for byte. A Steel arm would round differently and need its own
//! distribution gate, so it is not here.

use model_io::{ArchConfig, ResidentIndex};

use super::layer_tensor;
use super::state::{RealMuseState, POST_NORM_EPS, QK_SCALE_FACTOR, RMS_EPS};
use crate::kv_write::{encode_attention_any, kv_write_target, KvHalf};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_gemm_rows, int4_mma8_mode, Int4Mma8Mode};
use crate::real_forward_types::{DecodeScratch, RealForwardError, MAX_PREFILL_BATCH};
use crate::real_forward_utils::{entry, norm_view};
use crate::resid_capture::encode_resid_capture;
use crate::steering::encode_steering;

/// The projections one layer multiplies, all of which must have an M-row
/// kernel.
const PROJECTIONS: [&str; 8] = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.gate_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
];

/// Transient M-row buffers; the residual rows already live in
/// `DecodeScratch::x`.
pub(crate) struct MuseBatchScratch {
    normed: gpu::MetalBuffer,
    q: gpu::MetalBuffer,
    gate: gpu::MetalBuffer,
    attn_out: gpu::MetalBuffer,
    o: gpu::MetalBuffer,
    o_normed: gpu::MetalBuffer,
    ffn_gate: gpu::MetalBuffer,
    ffn_up: gpu::MetalBuffer,
    ffn_act: gpu::MetalBuffer,
    ffn_out: gpu::MetalBuffer,
}

impl RealForwardRunner {
    /// Which arm the next prefill chunk runs. Forced
    /// (`TURBOSPARK_BATCHED_GEMV=1`) refuses BY NAME where the batched arm
    /// cannot serve, so the per-token loop is never measured under its label
    /// (crate Gotcha 22's rule). Unset takes it for every text prompt it can
    /// serve; `=0` never does. An image prompt keeps the per-token loop
    /// until the batched arm is checked over injected rows on a real install.
    pub(super) fn muse_takes_batched_prefill(&self) -> Result<bool, RealForwardError> {
        if !self.batched_gemv_prefill {
            return Ok(self.batched_gemv_prefill_auto
                && self.prompt_vision.is_none()
                && self.muse_batched_refusal().is_none());
        }
        match self.muse_batched_refusal() {
            Some(reason) => Err(RealForwardError::Unsupported(format!(
                "TURBOSPARK_BATCHED_GEMV cannot serve this install: {reason}"
            ))),
            None => Ok(true),
        }
    }

    /// Why the batched arm cannot serve this install, or `None` if it can.
    pub(super) fn muse_batched_refusal(&self) -> Option<String> {
        let arch = &self.arch;
        if int4_mma8_mode() == Int4Mma8Mode::Verify {
            return Some("TURBOSPARK_INT4_MMA8=verify makes M-row kernels drift".into());
        }
        // The census writes each layer's activation into its own capture
        // region, one token at a time.
        if self.ffn_hist.is_some() {
            return Some("the FFN activation census runs per token".into());
        }
        let kv_bytes = arch.num_full_kv_heads as usize * arch.full_head_dim as usize * 2;
        for layer in 0..arch.num_layers as usize {
            // A quantized layer stages ONE row; an M-row projection needs M
            // consecutive FP16 slots.
            if self.kv.layer_quant(layer).is_some() {
                return Some(format!("layer {layer} holds a TurboQuant-quantized cache"));
            }
            if self.kv.k_stride(layer) != kv_bytes || self.kv.v_stride(layer) != kv_bytes {
                return Some(format!("layer {layer} does not store packed K/V rows"));
            }
            // M rows are written before the first one attends, so the ring
            // must hold the window plus the batch without overwriting a row
            // still inside some row's window.
            let ring = self.kv.ring_capacity(layer);
            if ring != 0 && ring < arch.sliding_window as usize + MAX_PREFILL_BATCH - 1 {
                return Some(format!(
                    "layer {layer}'s ring of {ring} has no headroom for a {MAX_PREFILL_BATCH}-row batch"
                ));
            }
            for suffix in PROJECTIONS {
                let name = layer_tensor(layer, suffix);
                let Ok(e) = entry(&self.index, &name) else {
                    return Some(format!("tensor {name} is not resident"));
                };
                // The dtypes `encode_gemm_any` serves.
                if !matches!(e.dtype, 1 | 4 | 5 | 6 | 7 | 8 | 13 | 15 | 16) {
                    return Some(format!(
                        "tensor {name} (dtype {}) has no M-row kernel",
                        e.dtype
                    ));
                }
            }
        }
        None
    }

    /// The longest batch starting at `position` whose rows land in
    /// consecutive slots of every ring.
    pub(super) fn muse_ring_run(&self, position: usize) -> usize {
        (0..self.arch.num_layers as usize)
            .map(|layer| match self.kv.ring_capacity(layer) {
                0 => usize::MAX,
                ring => ring - position % ring,
            })
            .min()
            .unwrap_or(usize::MAX)
    }

    pub(super) fn ensure_muse_prefill_batch(&mut self) -> Result<(), RealForwardError> {
        let hidden = self.arch.hidden_size as usize;
        let inter = self.arch.intermediate_size as usize;
        let q_dim = self.arch.num_heads as usize * self.arch.full_head_dim as usize;
        let context = &self.context;
        let muse = self
            .real_muse
            .as_mut()
            .ok_or_else(|| RealForwardError::Unsupported("not a muse_glimmer install".into()))?;
        if muse.prefill_batch.is_none() {
            let rows = |width: usize| {
                context.new_output_buffer((width.max(1) * MAX_PREFILL_BATCH * 2) as u64)
            };
            muse.prefill_batch = Some(MuseBatchScratch {
                normed: rows(hidden),
                q: rows(q_dim),
                gate: rows(q_dim),
                attn_out: rows(q_dim),
                o: rows(hidden),
                o_normed: rows(hidden),
                ffn_gate: rows(inter),
                ffn_up: rows(inter),
                ffn_act: rows(inter),
                ffn_out: rows(hidden),
            });
        }
        Ok(())
    }
}

/// One layer over one micro-batch of `m` rows starting at `start_position`.
pub(super) struct LayerBatch<'a> {
    pub(super) weights: &'a gpu::ResidentGpuWeights,
    pub(super) index: &'a ResidentIndex,
    pub(super) arch: &'a ArchConfig,
    pub(super) muse: &'a RealMuseState,
    pub(super) scratch: &'a DecodeScratch,
    pub(super) kv: &'a gpu::KvCacheManager,
    pub(super) steering: Option<&'a crate::steering::SteeringState>,
    pub(super) resid_capture: Option<&'a crate::resid_capture::ResidCapture>,
    pub(super) layer: usize,
    pub(super) start_position: usize,
    pub(super) m: usize,
}

pub(super) fn encode_layer_batched(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    l: &LayerBatch<'_>,
) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let LayerBatch {
        weights,
        index,
        arch,
        muse,
        scratch,
        kv,
        layer,
        start_position,
        m,
        ..
    } = *l;
    let batch = muse
        .prefill_batch
        .as_ref()
        .expect("ensure_muse_prefill_batch ran before the batched arm");
    let hidden = arch.hidden_size as usize;
    let inter = arch.intermediate_size as usize;
    let num_heads = arch.num_heads as u32;
    let num_kv = arch.num_full_kv_heads as u32;
    let head_dim = arch.full_head_dim as u32;
    let q_dim = (num_heads * head_dim) as usize;
    let kv_dim = (num_kv * head_dim) as usize;
    let row = |width: usize, t: usize| (t * width * 2) as u64;
    let name = |suffix: &str| layer_tensor(layer, suffix);
    let gemm = |context: &mut gpu::MetalContext,
                suffix: &str,
                rows: usize,
                cols: usize,
                x: (&gpu::MetalBuffer, u64),
                y: (&gpu::MetalBuffer, u64)| {
        encode_gemm_rows(
            context,
            pass,
            weights,
            index,
            &name(suffix),
            rows,
            cols,
            x,
            y,
            m,
            false,
        )
    };
    let norm = |suffix: &str| norm_view(weights, index, &name(suffix), hidden);
    // The centered per-row norm, the per-token arm's own kernel row by row.
    let norm_rows = |context: &mut gpu::MetalContext,
                     weight: (&gpu::MetalBuffer, u64),
                     x: &gpu::MetalBuffer,
                     out: &gpu::MetalBuffer,
                     eps: f32| {
        for t in 0..m {
            gpu::encode_rms_norm_bf16w_centered(
                context,
                pass,
                (x, row(hidden, t)),
                weight,
                (out, row(hidden, t)),
                hidden as u32,
                eps,
            )
            .map_err(gpu_err)?;
        }
        Ok::<(), RealForwardError>(())
    };

    norm_rows(
        context,
        norm("input_layernorm.weight")?,
        &scratch.x,
        &batch.normed,
        RMS_EPS,
    )?;

    // K and V go straight into M consecutive cache slots; the driver cuts
    // the batch where a ring would wrap.
    let (k_buf, k_off) = kv_write_target(kv, scratch, KvHalf::K, layer, start_position);
    let (v_buf, v_off) = kv_write_target(kv, scratch, KvHalf::V, layer, start_position);
    let normed = (&batch.normed, 0);
    gemm(
        context,
        "self_attn.q_proj.weight",
        q_dim,
        hidden,
        normed,
        (&batch.q, 0),
    )?;
    gemm(
        context,
        "self_attn.k_proj.weight",
        kv_dim,
        hidden,
        normed,
        (k_buf, k_off),
    )?;
    gemm(
        context,
        "self_attn.v_proj.weight",
        kv_dim,
        hidden,
        normed,
        (v_buf, v_off),
    )?;
    gemm(
        context,
        "self_attn.gate_proj.weight",
        q_dim,
        hidden,
        normed,
        (&batch.gate, 0),
    )?;

    // No-scale per-head norms on q and k (not v), one head per threadgroup,
    // so M rows are M times the heads of one.
    for (data, heads) in [
        ((&batch.q, 0u64), num_heads * m as u32),
        ((k_buf, k_off), num_kv * m as u32),
    ] {
        gpu::encode_rms_norm_no_scale_perhead(context, pass, data, data, heads, head_dim, RMS_EPS)
            .map_err(gpu_err)?;
    }
    gpu::encode_scalar_mul(
        context,
        pass,
        (&batch.q, 0),
        QK_SCALE_FACTOR,
        (m * q_dim) as u32,
    )
    .map_err(gpu_err)?;

    let is_full = arch
        .full_attention_layer_mask
        .get(layer)
        .copied()
        .unwrap_or(1)
        == 1;
    if !is_full {
        let theta = arch.rope_theta as f32;
        for t in 0..m {
            let position = start_position + t;
            let (k_row, k_row_off) = kv_write_target(kv, scratch, KvHalf::K, layer, position);
            for (data, heads) in [
                ((&batch.q, row(q_dim, t)), num_heads),
                ((k_row, k_row_off), num_kv),
            ] {
                gpu::encode_rope_proportional_neox(
                    context,
                    pass,
                    data,
                    position as u32,
                    heads,
                    head_dim,
                    muse.rotated_pairs,
                    theta,
                )
                .map_err(gpu_err)?;
            }
        }
    }

    // Every K/V row is finished before the first row attends. A row's span
    // ends at its own position, so the later rows are invisible to it.
    for t in 0..m {
        let position = start_position + t;
        let seq_len = (position + 1) as u32;
        let (kv_start, active_ring) = if is_full {
            (0, 0)
        } else {
            let ring = kv.ring_capacity(layer) as u32;
            (
                seq_len.saturating_sub(arch.sliding_window as u32),
                if ring > 0 && seq_len > ring { ring } else { 0 },
            )
        };
        encode_attention_any(
            context,
            pass,
            (&batch.q, row(q_dim, t)),
            kv,
            scratch,
            (&batch.attn_out, row(q_dim, t)),
            layer,
            position,
            head_dim,
            num_heads,
            num_kv,
            seq_len,
            kv_start,
            active_ring,
            arch.attention_scale as f32,
            None,
        )?;
    }
    gpu::encode_sigmoid_gate_mul(
        context,
        pass,
        (&batch.attn_out, 0),
        (&batch.gate, 0),
        (m * q_dim) as u32,
    )
    .map_err(gpu_err)?;
    gemm(
        context,
        "self_attn.o_proj.weight",
        hidden,
        q_dim,
        (&batch.attn_out, 0),
        (&batch.o, 0),
    )?;

    // Sandwich tail, half one.
    norm_rows(
        context,
        norm("post_attention_layernorm.weight")?,
        &batch.o,
        &batch.o_normed,
        POST_NORM_EPS,
    )?;
    gpu::encode_residual_add(
        context,
        pass,
        (&scratch.x, 0),
        (&batch.o_normed, 0),
        (m * hidden) as u32,
    )
    .map_err(gpu_err)?;

    norm_rows(
        context,
        norm("pre_feedforward_layernorm.weight")?,
        &scratch.x,
        &batch.normed,
        RMS_EPS,
    )?;
    let ffn_in = (&batch.normed, 0);
    gemm(
        context,
        "mlp.gate_proj.weight",
        inter,
        hidden,
        ffn_in,
        (&batch.ffn_gate, 0),
    )?;
    gemm(
        context,
        "mlp.up_proj.weight",
        inter,
        hidden,
        ffn_in,
        (&batch.ffn_up, 0),
    )?;
    gpu::encode_silu_mul(
        context,
        pass,
        (&batch.ffn_gate, 0),
        (&batch.ffn_up, 0),
        (&batch.ffn_act, 0),
        (m * inter) as u32,
    )
    .map_err(gpu_err)?;
    gemm(
        context,
        "mlp.down_proj.weight",
        hidden,
        inter,
        (&batch.ffn_act, 0),
        (&batch.ffn_out, 0),
    )?;

    // Sandwich tail, half two.
    norm_rows(
        context,
        norm("post_feedforward_layernorm.weight")?,
        &batch.ffn_out,
        &batch.o_normed,
        POST_NORM_EPS,
    )?;
    gpu::encode_residual_add(
        context,
        pass,
        (&scratch.x, 0),
        (&batch.o_normed, 0),
        (m * hidden) as u32,
    )
    .map_err(gpu_err)?;

    // Steering first, then the capture, per row, as the per-token arm does.
    for t in 0..m {
        let x_off = row(hidden, t);
        encode_steering(context, pass, scratch, l.steering, layer, hidden, 1, x_off)?;
        encode_resid_capture(
            context,
            pass,
            scratch,
            l.resid_capture,
            layer,
            hidden,
            x_off,
        )?;
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[path = "prefill_batched_tests.rs"]
mod tests;
