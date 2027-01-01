//! The batched arms of `muse_glimmer` prefill: every projection runs once
//! over the micro-batch's M rows instead of once per token, so the weights
//! are read once per M tokens. Per token they are the whole cost: the
//! per-token loop prefills at decode speed.
//!
//! There are two, and they differ in what they promise.
//!
//! - **Exact** ([`MAX_PREFILL_BATCH`] rows): bit-identical to the per-token
//!   loop, and it has to stay that way
//!   (`real_forward_museglimmer_chunked.rs`). Its M-row GEMMs are
//!   `encode_gemm_rows` without Steel, the kernels speculative verify already
//!   holds equal to their GEMVs.
//! - **Steel** (up to [`QWEN_STEEL_PREFILL_BATCH`] rows): the same layer with
//!   the GEMMs on the matrix units: INT4, and the 5, 6, 8-bit and Q4_1
//!   matrices of an OptiQ build. They round and reduce in another
//!   order, so it is held to a distribution bound (`muse15_prefill_arm_probe`),
//!   never to equality. `TURBOSPARK_PREFILL_STEEL=0` falls back to the exact
//!   arm.
//!
//! Everything else is shared and computes the per-token loop's bits: the
//! norms, RoPE and elementwise ops run once over all M rows with an
//! independent result per row, and attention is the one-row decode kernel,
//! row by row, because each sliding row has its own window start.

use model_io::{ArchConfig, ResidentIndex};

use super::layer_tensor;
use super::state::{RealMuseState, POST_NORM_EPS, QK_SCALE_FACTOR, RMS_EPS};
use crate::int4_strips::DTYPE_INT4_STRIPS;
use crate::kv_write::{encode_attention_any, kv_write_target, KvHalf};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_gemm_rows, encode_gemm_rows_steel_any};
use crate::real_forward_types::{
    DecodeScratch, RealForwardError, MAX_PREFILL_BATCH, QWEN_STEEL_PREFILL_BATCH,
};
use crate::real_forward_utils::{entry, norm_view, ring_spans};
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
    /// Rows every buffer below holds: the micro-batch's upper bound.
    rows: usize,
    /// Whether the GEMMs may run Steel.
    steel: bool,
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

impl MuseBatchScratch {
    pub(super) fn new(
        context: &gpu::MetalContext,
        arch: &ArchConfig,
        rows: usize,
        steel: bool,
    ) -> Self {
        let hidden = arch.hidden_size as usize;
        let inter = arch.intermediate_size as usize;
        let q_dim = arch.num_heads as usize * arch.full_head_dim as usize;
        let buffer = |dim: usize| context.new_output_buffer((dim.max(1) * rows * 2) as u64);
        Self {
            rows,
            steel,
            normed: buffer(hidden),
            q: buffer(q_dim),
            gate: buffer(q_dim),
            attn_out: buffer(q_dim),
            o: buffer(hidden),
            o_normed: buffer(hidden),
            ffn_gate: buffer(inter),
            ffn_up: buffer(inter),
            ffn_act: buffer(inter),
            ffn_out: buffer(hidden),
        }
    }

    pub(super) fn rows(&self) -> usize {
        self.rows
    }

    /// The transient the verify's final norm writes into.
    pub(super) fn normed(&self) -> &gpu::MetalBuffer {
        &self.normed
    }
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
    pub(crate) fn muse_batched_refusal(&self) -> Option<String> {
        let arch = &self.arch;
        if self.context.int4_mma8() == gpu::Int4Mma8Mode::Verify {
            return Some("TURBOSPARK_INT4_MMA8=verify makes M-row kernels drift".into());
        }
        // The census writes each layer's activation into its own capture
        // region, one token at a time.
        if self.ffn_hist.is_some() {
            return Some("the FFN activation census runs per token".into());
        }
        let kv_bytes = arch.num_full_kv_heads as usize * arch.full_head_dim as usize * 2;
        // Weights in strips have the tile and Steel, and no batched GEMV.
        let strips =
            self.context.int4_mma8() != gpu::Int4Mma8Mode::Off || self.muse_steel_rows().is_some();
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
                let served = match e.dtype {
                    DTYPE_INT4_STRIPS => strips,
                    dtype => matches!(dtype, 1 | 4 | 5 | 6 | 7 | 8 | 13 | 15 | 16 | 27 | 37 | 38),
                };
                if !served {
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

    /// The Steel arm's micro-batch, or `None` where the exact arm runs: the
    /// knob off, no INT4 projection for Steel to serve, or a ring too tight
    /// for a batch wider than the exact arm's.
    ///
    /// The other widths OptiQ mixes in take the same tile
    /// (`encode_gemm_rows_steel_any`). A matrix it cannot serve, and a batch
    /// under 32 rows, runs its exact M-row kernel in slices, which
    /// `muse_batched_refusal` has already required.
    fn muse_steel_rows(&self) -> Option<usize> {
        if !self.prefill_steel {
            return None;
        }
        let window = self.arch.sliding_window as usize;
        let mut rows = QWEN_STEEL_PREFILL_BATCH;
        let mut any_int4 = false;
        for layer in 0..self.arch.num_layers as usize {
            // The headroom rule `muse_batched_refusal` applies at 16 rows.
            let ring = self.kv.ring_capacity(layer);
            if ring != 0 {
                rows = rows.min((ring + 1).saturating_sub(window));
            }
            any_int4 |= PROJECTIONS.iter().any(|suffix| {
                entry(&self.index, &layer_tensor(layer, suffix))
                    .is_ok_and(|e| matches!(e.dtype, 4 | DTYPE_INT4_STRIPS))
            });
        }
        (any_int4 && rows > MAX_PREFILL_BATCH).then_some(rows)
    }

    /// Allocates the scratch for whichever batched arm applies and returns
    /// its micro-batch width.
    pub(super) fn ensure_muse_prefill_batch(&mut self) -> Result<usize, RealForwardError> {
        let steel_rows = self.muse_steel_rows();
        let steel = steel_rows.is_some();
        let width = steel_rows.unwrap_or(MAX_PREFILL_BATCH);
        let muse = self
            .real_muse
            .as_mut()
            .ok_or_else(|| RealForwardError::Unsupported("not a muse_glimmer install".into()))?;
        let current = muse.prefill_batch.as_ref().map(|b| (b.rows, b.steel));
        if current != Some((width, steel)) {
            muse.prefill_batch = Some(MuseBatchScratch::new(
                &self.context,
                &self.arch,
                width,
                steel,
            ));
        }
        Ok(width)
    }
}

/// One layer over one micro-batch of `m` rows starting at `start_position`.
pub(super) struct LayerBatch<'a> {
    pub(super) weights: &'a gpu::ResidentGpuWeights,
    pub(super) index: &'a ResidentIndex,
    pub(super) arch: &'a ArchConfig,
    pub(super) muse: &'a RealMuseState,
    pub(super) batch: &'a MuseBatchScratch,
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
        batch,
        scratch,
        kv,
        layer,
        start_position,
        m,
        ..
    } = *l;
    debug_assert!(m <= batch.rows, "{m} rows in a {}-row scratch", batch.rows);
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
                y: (&gpu::MetalBuffer, u64),
                m: usize| {
        let name = name(suffix);
        if batch.steel {
            return encode_gemm_rows_steel_any(
                context, pass, weights, index, &name, rows, cols, x, y, m,
            );
        }
        encode_gemm_rows(
            context, pass, weights, index, &name, rows, cols, x, y, m, false,
        )
    };
    let norm = |suffix: &str| norm_view(weights, index, &name(suffix), hidden);
    // The centered norm with each row as one "head": an independent statistic
    // per row, the bits of the per-token arm's whole-vector norm
    // (`crates/gpu/tests/rms_norm_rows_as_heads.rs`).
    let norm_rows = |context: &mut gpu::MetalContext,
                     weight: (&gpu::MetalBuffer, u64),
                     x: &gpu::MetalBuffer,
                     out: &gpu::MetalBuffer,
                     eps: f32| {
        gpu::encode_rms_norm_bf16w_perhead_centered(
            context,
            pass,
            (x, 0),
            weight,
            (out, 0),
            m as u32,
            hidden as u32,
            eps,
        )
        .map_err(gpu_err)
    };

    norm_rows(
        context,
        norm("input_layernorm.weight")?,
        &scratch.x,
        &batch.normed,
        RMS_EPS,
    )?;

    // K and V go straight into consecutive cache slots, so a batch that
    // crosses a ring's wrap writes two runs. Prefill cuts its batches there
    // and always has one; a verify cannot.
    let spans = match kv.ring_capacity(layer) {
        0 => [(0, m), (m, 0)],
        ring => ring_spans(ring, start_position, m),
    };
    let spans = || spans.into_iter().filter(|s| s.1 > 0);
    let slot = |half: KvHalf, first: usize| {
        kv_write_target(kv, scratch, half, layer, start_position + first)
    };
    let normed = (&batch.normed, 0);
    gemm(
        context,
        "self_attn.q_proj.weight",
        q_dim,
        hidden,
        normed,
        (&batch.q, 0),
        m,
    )?;
    for (suffix, half) in [
        ("self_attn.k_proj.weight", KvHalf::K),
        ("self_attn.v_proj.weight", KvHalf::V),
    ] {
        for (first, count) in spans() {
            let x = (&batch.normed, row(hidden, first));
            gemm(context, suffix, kv_dim, hidden, x, slot(half, first), count)?;
        }
    }
    gemm(
        context,
        "self_attn.gate_proj.weight",
        q_dim,
        hidden,
        normed,
        (&batch.gate, 0),
        m,
    )?;

    // No-scale per-head norms on q and k (not v), one head per threadgroup,
    // so M rows are M times the heads of one.
    let no_scale = |context: &mut gpu::MetalContext, data: (&gpu::MetalBuffer, u64), heads| {
        gpu::encode_rms_norm_no_scale_perhead(context, pass, data, data, heads, head_dim, RMS_EPS)
            .map_err(gpu_err)
    };
    no_scale(context, (&batch.q, 0), num_heads * m as u32)?;
    for (first, count) in spans() {
        no_scale(context, slot(KvHalf::K, first), num_kv * count as u32)?;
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
        let rope = |context: &mut gpu::MetalContext,
                    data: (&gpu::MetalBuffer, u64),
                    first: usize,
                    count: usize,
                    heads: u32| {
            gpu::encode_rope_proportional_neox_rows(
                context,
                pass,
                data,
                (start_position + first) as u32,
                count as u32,
                heads,
                head_dim,
                muse.rotated_pairs,
                theta,
            )
            .map_err(gpu_err)
        };
        rope(context, (&batch.q, 0), 0, m, num_heads)?;
        for (first, count) in spans() {
            rope(context, slot(KvHalf::K, first), first, count, num_kv)?;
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
        m,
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
        m,
    )?;
    gemm(
        context,
        "mlp.up_proj.weight",
        inter,
        hidden,
        ffn_in,
        (&batch.ffn_up, 0),
        m,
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
        m,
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
