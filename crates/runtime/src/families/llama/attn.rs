//! The `llama` architecture's attention block: plain grouped-query attention
//! (ROADMAP Phase M2).
//!
//! Q/K normalization is family-selected: none for Llama, per-head for
//! Qwen3, whole-projection for MiniMax. RoPE follows normalization and can
//! leave an unrotated tail. All use full attention without output gates.

use model_io::{ArchConfig, ResidentIndex};

use crate::families::llama::{layer_tensor, RealLlamaState};
use crate::kv_write::{
    encode_attention_any, encode_kv_commit, encode_unpack_layer, kv_write_target, KvHalf,
};
use crate::real_forward_dispatch::encode_gemv_any;
use crate::real_forward_types::{DecodeScratch, RealForwardError};

/// Query rows prepared for the dense-Llama batch attention encoder.
///
/// K/V remain in their existing linear cache slots. The caller must commit
/// and wait for the pass that populated those slots before dispatching
/// attention.
#[allow(dead_code)] // The chunked-prefill caller consumes this after its batch dispatch is wired.
pub(crate) struct PreparedAttentionRows<'a> {
    pub(crate) query: &'a gpu::MetalBuffer,
    pub(crate) first_query_position: usize,
    pub(crate) row_count: usize,
}

#[allow(clippy::too_many_arguments)]
#[allow(dead_code)] // Used by the dense chunked-prefill staging path.
pub(crate) fn encode_attention_inputs_batch<'a>(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    llama: &'a RealLlamaState,
    scratch: &DecodeScratch,
    kv: &gpu::KvCacheManager,
    layer: usize,
    first_query_position: usize,
    rope_positions: &[crate::vision::RopePosition],
) -> Result<PreparedAttentionRows<'a>, RealForwardError> {
    let row_count = rope_positions.len();
    if row_count == 0 || row_count > crate::real_forward_types::MAX_PREFILL_BATCH {
        return Err(RealForwardError::Unsupported(format!(
            "dense Llama attention staging row count {row_count} is outside 1..={}",
            crate::real_forward_types::MAX_PREFILL_BATCH
        )));
    }
    let num_layers = usize::try_from(arch.num_layers)
        .map_err(|_| RealForwardError::Unsupported("invalid Llama layer count".into()))?;
    if arch.family != model_io::ModelFamily::Llama
        || arch.num_experts != 0
        || arch.full_attention_layer_mask.len() != num_layers
        || arch.full_attention_layer_mask.iter().any(|&mask| mask != 1)
        || layer >= num_layers
    {
        return Err(RealForwardError::Unsupported(
            "batch attention staging requires dense full-attention Llama".into(),
        ));
    }
    if (0..num_layers).any(|layer| kv.layer_quant(layer).is_some()) {
        return Err(RealForwardError::Unsupported(
            "dense Llama attention staging requires unquantized KV".into(),
        ));
    }
    let batch = llama.batch_attention_buffers.as_ref().ok_or_else(|| {
        RealForwardError::Unsupported(
            "batch attention buffers are unavailable for this Llama architecture".into(),
        )
    })?;

    let hidden = arch.hidden_size as usize;
    let q_dim = (arch.num_heads as usize)
        .checked_mul(arch.full_head_dim as usize)
        .ok_or_else(|| RealForwardError::Unsupported("query row size overflow".into()))?;
    let q_row_bytes = q_dim
        .checked_mul(2)
        .ok_or_else(|| RealForwardError::Unsupported("query row byte size overflow".into()))?;
    let required_q_bytes = q_row_bytes
        .checked_mul(row_count)
        .ok_or_else(|| RealForwardError::Unsupported("query batch size overflow".into()))?;
    if required_q_bytes > batch.q.length() as usize {
        return Err(RealForwardError::Unsupported(format!(
            "query batch needs {required_q_bytes} bytes but its buffer has {}",
            batch.q.length()
        )));
    }
    let required_input_bytes = hidden
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_mul(row_count))
        .ok_or_else(|| RealForwardError::Unsupported("input batch size overflow".into()))?;
    if required_input_bytes > scratch.x.length() as usize {
        return Err(RealForwardError::Unsupported(format!(
            "input batch needs {required_input_bytes} bytes but its buffer has {}",
            scratch.x.length()
        )));
    }
    let final_position = first_query_position
        .checked_add(row_count - 1)
        .ok_or_else(|| RealForwardError::Unsupported("query position range overflow".into()))?;
    u32::try_from(final_position).map_err(|_| {
        RealForwardError::Unsupported(format!(
            "query position {final_position} exceeds the GPU position range"
        ))
    })?;

    let input_norm = crate::real_forward_utils::norm_view(
        weights,
        index,
        &layer_tensor(layer, "input_layernorm.weight"),
        hidden,
    )?;
    for (row, &rope_position) in rope_positions.iter().enumerate() {
        let position = first_query_position + row;
        let input_offset = row * hidden * 2;
        gpu::encode_rms_norm_bf16w(
            context,
            pass,
            (&scratch.x, input_offset as u64),
            input_norm,
            (&scratch.normed, 0),
            hidden as u32,
            llama.rms_eps,
        )
        .map_err(RealForwardError::Gpu)?;

        let query_offset = row * q_row_bytes;
        encode_attention_input_row(
            context,
            pass,
            weights,
            index,
            arch,
            llama,
            scratch,
            kv,
            layer,
            position,
            rope_position,
            (&batch.q, query_offset as u64),
        )?;
    }

    Ok(PreparedAttentionRows {
        query: &batch.q,
        first_query_position,
        row_count,
    })
}

#[allow(clippy::too_many_arguments)]
fn encode_attention_input_row(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    llama: &RealLlamaState,
    scratch: &DecodeScratch,
    kv: &gpu::KvCacheManager,
    layer: usize,
    position: usize,
    rope_position: crate::vision::RopePosition,
    query: (&gpu::MetalBuffer, u64),
) -> Result<(), RealForwardError> {
    let hidden = arch.hidden_size as usize;
    let q_dim = arch.num_heads as usize * arch.full_head_dim as usize;
    let kv_dim = arch.num_full_kv_heads as usize * arch.full_head_dim as usize;
    let name = |suffix: &str| layer_tensor(layer, &format!("self_attn.{suffix}"));

    // K and V are written STRAIGHT INTO the cache slot by the GEMV on an
    // FP16 layer (zero-copy decode; no separate V buffer to alias, unlike
    // Gemma's `attention_k_eq_v` layers), or into a staging row on a
    // TurboQuant-quantized one -- `kv_write_target` picks which, and
    // everything below (the projection, the optional qk-norm, RoPE) runs
    // identically either way. `encode_kv_commit` quantizes staging into the
    // cache afterward; it is a no-op on an FP16 layer.
    let (k_buf, k_off) = kv_write_target(kv, scratch, KvHalf::K, layer, position);
    let (v_buf, v_off) = kv_write_target(kv, scratch, KvHalf::V, layer, position);
    encode_gemv_any(
        context,
        pass,
        weights,
        index,
        &name("q_proj.weight"),
        q_dim,
        hidden,
        (&scratch.normed, 0),
        query,
    )?;
    for (suffix, out) in [
        ("k_proj.weight", (k_buf, k_off)),
        ("v_proj.weight", (v_buf, v_off)),
    ] {
        encode_gemv_any(
            context,
            pass,
            weights,
            index,
            &name(suffix),
            kv_dim,
            hidden,
            (&scratch.normed, 0),
            out,
        )?;
    }

    encode_attention_row_post(
        context,
        pass,
        weights,
        index,
        arch,
        llama,
        layer,
        position,
        rope_position,
        query,
        (k_buf, k_off),
        (v_buf, v_off),
        splits_key_bias(kv, layer, position),
    )
}

/// Whether `layer`'s K rows are quantized without their projection bias, so
/// the row must skip it here and attention must add it back.
pub(super) fn splits_key_bias(kv: &gpu::KvCacheManager, layer: usize, position: usize) -> bool {
    kv.layer_quant(layer).is_some() && kv.key_angle_slot(position).is_some()
}

/// Everything one position's Q/K/V still needs after the projections: the
/// biases, the q/k norm and RoPE, in place. The batched prefill arm
/// (`prefill_batched`) runs it per row after its M-row GEMMs, so the two arms
/// cannot drift.
///
/// `split_key_bias` leaves the K bias out of the row
/// ([`model_io::splits_key_bias`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_attention_row_post(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    llama: &RealLlamaState,
    layer: usize,
    position: usize,
    rope_position: crate::vision::RopePosition,
    query: (&gpu::MetalBuffer, u64),
    (k_buf, k_off): (&gpu::MetalBuffer, u64),
    (v_buf, v_off): (&gpu::MetalBuffer, u64),
    split_key_bias: bool,
) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let num_heads = arch.num_heads as u32;
    let num_kv = arch.num_full_kv_heads as u32;
    let head_dim = arch.full_head_dim as u32;
    let q_dim = (num_heads * head_dim) as usize;
    let kv_dim = (num_kv * head_dim) as usize;
    let name = |suffix: &str| layer_tensor(layer, &format!("self_attn.{suffix}"));

    // Qwen2 applies all three projection biases before RoPE. Applying them
    // after rotation would rotate the learned bias differently at every
    // position, producing finite but incorrect attention logits.
    if llama.qkv_bias {
        for (suffix, elems, out) in [
            ("q_proj.bias", q_dim, query),
            ("k_proj.bias", kv_dim, (k_buf, k_off)),
            ("v_proj.bias", kv_dim, (v_buf, v_off)),
        ] {
            if split_key_bias && suffix == "k_proj.bias" {
                continue;
            }
            let bias = crate::real_forward_utils::norm_view(weights, index, &name(suffix), elems)?;
            gpu::encode_bias_add(context, pass, out, bias, elems as u32).map_err(gpu_err)?;
        }
    }

    // Normalize before RoPE: learned norm weights make the reverse order
    // a different function, even when its outputs look plausible.
    for (data, heads, suffix) in [
        (query, num_heads, "q_norm.weight"),
        ((k_buf, k_off), num_kv, "k_norm.weight"),
    ] {
        use super::state::QkNorm;
        match llama.qk_norm {
            QkNorm::None => {}
            QkNorm::PerHead => {
                let w = crate::real_forward_utils::norm_view(
                    weights,
                    index,
                    &name(suffix),
                    head_dim as usize,
                )?;
                gpu::encode_rms_norm_bf16w_perhead(
                    context,
                    pass,
                    data,
                    w,
                    data,
                    heads,
                    head_dim,
                    llama.rms_eps,
                )
                .map_err(gpu_err)?;
            }
            QkNorm::Projection => {
                let width = heads * head_dim;
                let w = crate::real_forward_utils::norm_view(
                    weights,
                    index,
                    &name(suffix),
                    width as usize,
                )?;
                gpu::encode_rms_norm_bf16w(context, pass, data, w, data, width, llama.rms_eps)
                    .map_err(gpu_err)?;
            }
        }
    }

    for (data, heads) in [(query, num_heads), ((k_buf, k_off), num_kv)] {
        encode_row_rope(
            context,
            pass,
            arch,
            llama,
            position,
            rope_position,
            data,
            heads,
        )?;
    }
    Ok(())
}

/// Rotates `heads` heads of one row at `data`, in place, by the angles of
/// `position` (or of the image triple that overrides it).
#[allow(clippy::too_many_arguments)]
fn encode_row_rope(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    arch: &ArchConfig,
    llama: &RealLlamaState,
    position: usize,
    rope_position: crate::vision::RopePosition,
    data: (&gpu::MetalBuffer, u64),
    heads: u32,
) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let head_dim = arch.full_head_dim as u32;

    // One theta for every layer: this architecture publishes `rope.freq_base`
    // and no `freq_base_swa`, so `arch_from_gguf` sets both fields from it.
    //
    // The mRoPE arm is `qwen3_vl`'s image positions and is the SAME
    // construction `families/qwen/attn.rs` runs for its tower, one flow over:
    // `position` keeps its KV-slot and attention-span jobs either way and
    // only the ANGLE moves, `t == h == w` still takes the pre-existing kernel
    // below, and the interleaved kernel shares `apply_neox_pair` with
    // `encode_rope_neox_subdim` -- at `rotated_pairs * 2 == head_dim`
    // (qwen3_vl's FULL rotary, `partial_rotary_factor` 1.0) its pair
    // structure is `rope_proportional_neox`'s exactly, which is what makes
    // the degenerate arm a bit-identity here too.
    let mrope = match rope_position {
        crate::vision::RopePosition::Sequential => None,
        crate::vision::RopePosition::Triple(t, h, w) if t == h && h == w => None,
        crate::vision::RopePosition::Triple(t, h, w) => Some((t as u32, h as u32, w as u32)),
    };
    let scalar = match rope_position {
        crate::vision::RopePosition::Sequential => position as u32,
        crate::vision::RopePosition::Triple(t, _, _) => t as u32,
    };
    let section = arch.vision.mrope_section;
    let theta = arch.full_rope_theta as f32;
    // Qwen2.5-VL splits the rotary pairs into three CONTIGUOUS runs where
    // Qwen3-VL interleaves them; the tower kind says which the trunk was
    // trained with (`docs/QWEN25_VL_VISION_PHASE0.md`). Qwen2-VL is the same
    // chunked scheme: the two references' `get_rope_index` agree on images
    // (their diff is video-only, `second_per_grid_ts`), so the 2-VL kind
    // takes the chunked kernel too (`docs/QWEN2VL_VISION_PHASE0.md`).
    let chunked_mrope = matches!(
        arch.vision.tower,
        model_io::VisionTowerKind::Qwen25Vl | model_io::VisionTowerKind::Qwen2Vl
    );
    if let Some(positions) = mrope {
        let sections = (section[0] as u32, section[1] as u32, section[2] as u32);
        if chunked_mrope {
            gpu::encode_rope_mrope_chunked(
                context,
                pass,
                data,
                positions,
                heads,
                head_dim,
                llama.rotated_pairs * 2,
                sections,
                theta,
            )
            .map_err(gpu_err)?;
        } else {
            gpu::encode_rope_mrope_interleaved(
                context,
                pass,
                data,
                positions,
                heads,
                head_dim,
                llama.rotated_pairs * 2,
                sections,
                theta,
            )
            .map_err(gpu_err)?;
        }
    } else if let Some(frequencies) = llama.rope_frequencies.as_ref() {
        // Llama 3.x or LongRoPE (Phi-3.5): the per-pair angle table built
        // at open. `rope_mscale` is 1.0 for Llama 3 and `attn_factor` for
        // LongRoPE.
        gpu::encode_rope_neox_freqs(
            context,
            pass,
            data,
            scalar,
            heads,
            head_dim,
            llama.rotated_pairs,
            (frequencies, 0),
            llama.rope_mscale,
        )
        .map_err(gpu_err)?;
    } else if arch.rope_neox_subdim {
        gpu::encode_rope_neox_subdim(
            context,
            pass,
            data,
            scalar,
            heads,
            head_dim,
            llama.rotated_pairs * 2,
            theta,
        )
        .map_err(gpu_err)?;
    } else {
        gpu::encode_rope_proportional_neox(
            context,
            pass,
            data,
            scalar,
            heads,
            head_dim,
            llama.rotated_pairs,
            theta,
        )
        .map_err(gpu_err)?;
    }
    Ok(())
}

/// Writes `position`'s `[cos.., sin..]` row: the flow's own RoPE applied to
/// ones in the lower half and zeros in the upper, so scaled and multi-axis
/// rotary variants land in it without a second copy of their angle rules.
///
/// The seed is a host write, visible to this pass because it lands before the
/// pass commits. It must be rewritten every time: RoPE is in place, and a
/// rewound position would otherwise rotate a row that is already rotated.
fn encode_key_angles(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    arch: &ArchConfig,
    llama: &RealLlamaState,
    kv: &gpu::KvCacheManager,
    position: usize,
    rope_position: crate::vision::RopePosition,
) -> Result<(), RealForwardError> {
    let head_dim = arch.full_head_dim as usize;
    if llama.rotated_pairs as usize * 2 != head_dim {
        return Err(RealForwardError::Unsupported(
            "the split K bias needs RoPE over the whole head".into(),
        ));
    }
    let (angles, offset) = kv.key_angle_slot(position).ok_or_else(|| {
        RealForwardError::Unsupported("this KV cache holds no key angle rows".into())
    })?;
    let seed: Vec<u8> = (0..head_dim)
        .flat_map(|i| {
            let value = if i < head_dim / 2 { 1.0 } else { 0.0 };
            half::f16::from_f32(value).to_bits().to_le_bytes()
        })
        .collect();
    gpu::write_buffer_bytes(angles, offset as usize, &seed);
    encode_row_rope(
        context,
        pass,
        arch,
        llama,
        position,
        rope_position,
        (angles, offset),
        1,
    )
}

/// [`encode_unpack_layer`] up to and including the rows just written at
/// `start_position`, one per entry of `rope_positions`, with the K bias the
/// packed rows leave out.
#[allow(clippy::too_many_arguments)]
pub(super) fn encode_unpack_rows<'a>(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    llama: &RealLlamaState,
    kv: &'a gpu::KvCacheManager,
    layer: usize,
    start_position: usize,
    rope_positions: &[crate::vision::RopePosition],
) -> Result<(&'a gpu::MetalBuffer, &'a gpu::MetalBuffer), RealForwardError> {
    let num_kv = arch.num_full_kv_heads as u32;
    let head_dim = arch.full_head_dim as u32;
    let key_bias = if splits_key_bias(kv, layer, start_position) {
        // Every layer reads the same angle rows, so the first quantized one
        // writes these positions'.
        if (0..layer).all(|earlier| kv.layer_quant(earlier).is_none()) {
            for (t, &rope_position) in rope_positions.iter().enumerate() {
                let position = start_position + t;
                encode_key_angles(context, pass, arch, llama, kv, position, rope_position)?;
            }
        }
        Some(crate::real_forward_utils::norm_view(
            weights,
            index,
            &layer_tensor(layer, "self_attn.k_proj.bias"),
            (num_kv * head_dim) as usize,
        )?)
    } else {
        None
    };
    encode_unpack_layer(
        context,
        pass,
        kv,
        layer,
        start_position + rope_positions.len(),
        head_dim,
        num_kv,
        key_bias,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_attention_block(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    llama: &RealLlamaState,
    scratch: &DecodeScratch,
    kv: &gpu::KvCacheManager,
    layer: usize,
    position: usize,
    rope_position: crate::vision::RopePosition,
) -> Result<(), RealForwardError> {
    let hidden = arch.hidden_size as usize;
    let num_heads = arch.num_heads as u32;
    let num_kv = arch.num_full_kv_heads as u32;
    let head_dim = arch.full_head_dim as u32;
    let q_dim = (num_heads * head_dim) as usize;
    let name = |suffix: &str| layer_tensor(layer, &format!("self_attn.{suffix}"));

    encode_attention_input_row(
        context,
        pass,
        weights,
        index,
        arch,
        llama,
        scratch,
        kv,
        layer,
        position,
        rope_position,
        (&scratch.q, 0),
    )?;

    // No-op on an FP16 layer; quantizes the (now normed and RoPE'd) staging
    // row into the cache on a TurboQuant-quantized one.
    encode_kv_commit(
        context, pass, kv, scratch, layer, position, head_dim, num_kv,
    )?;

    if kv.recent_slot(layer, position).is_some() {
        let (k_rows, v_rows) = encode_unpack_rows(
            context,
            pass,
            weights,
            index,
            arch,
            llama,
            kv,
            layer,
            position,
            &[rope_position],
        )?;
        gpu::encode_attention_decode(
            context,
            pass,
            (&scratch.q, 0),
            k_rows,
            v_rows,
            &scratch.attn,
            (&scratch.attn_out, 0),
            head_dim,
            num_heads,
            num_kv,
            (position + 1) as u32,
            0,
            0,
            arch.attention_scale as f32,
            None,
        )
        .map_err(RealForwardError::Gpu)?;
    } else {
        encode_attention_any(
            context,
            pass,
            (&scratch.q, 0),
            kv,
            scratch,
            (&scratch.attn_out, 0),
            layer,
            position,
            head_dim,
            num_heads,
            num_kv,
            (position + 1) as u32,
            // No sliding window and no ring: every layer is full attention,
            // so the KV layout is linear and the start is 0.
            0,
            0,
            arch.attention_scale as f32,
            None,
        )?;
    }
    encode_gemv_any(
        context,
        pass,
        weights,
        index,
        &name("o_proj.weight"),
        hidden,
        q_dim,
        (&scratch.attn_out, 0),
        (&scratch.o, 0),
    )
}

#[cfg(all(test, target_os = "macos"))]
#[path = "attn_tests.rs"]
mod tests;

impl crate::real_forward::RealForwardRunner {
    /// Encodes the attention and router GEMV pass (`cb1`) for a single token `t`
    /// at `position` within a micro-batch.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_llama_layer_attn_and_router(
        &mut self,
        pass: &gpu::PassEncoder,
        layer: usize,
        position: usize,
        t: usize,
        hidden: usize,
        num_experts: usize,
    ) -> Result<(), RealForwardError> {
        let gpu_err = RealForwardError::Gpu;
        let x_off = (t * hidden * 2) as u64;
        let input_norm = crate::real_forward_utils::norm_view(
            &self.weights,
            &self.index,
            &layer_tensor(layer, "input_layernorm.weight"),
            hidden,
        )?;
        let post_attn_norm = crate::real_forward_utils::norm_view(
            &self.weights,
            &self.index,
            &layer_tensor(layer, "post_attention_layernorm.weight"),
            hidden,
        )?;
        let llama = self.real_llama.as_ref().expect("real llama state present");

        gpu::encode_rms_norm_bf16w(
            &mut self.context,
            pass,
            (&self.scratch.x, x_off),
            input_norm,
            (&self.scratch.normed, 0),
            hidden as u32,
            llama.rms_eps,
        )
        .map_err(gpu_err)?;

        // The MoE chunked driver serves no vision-capable family (the
        // qwen3_vl trunk is dense), so its angle is always the raw position.
        encode_attention_block(
            &mut self.context,
            pass,
            &self.weights,
            &self.index,
            &self.arch,
            llama,
            &self.scratch,
            &self.kv,
            layer,
            position,
            crate::vision::RopePosition::Sequential,
        )?;

        // RAW residual add, matching the sequential flow: this
        // architecture normalizes neither the attention output nor
        // the FFN output on the way back into the stream.
        gpu::encode_residual_add(
            &mut self.context,
            pass,
            (&self.scratch.x, x_off),
            (&self.scratch.o, 0),
            hidden as u32,
        )
        .map_err(gpu_err)?;

        // The post-attention norm feeds the router AND the routed
        // experts, and both happen after `cb1` commits, so it needs
        // this token's OWN row (`RealLlamaState::moe_x` is M-row,
        // matching `RealGemmaState::routed_x`).
        let llama = self.real_llama.as_ref().expect("real llama state present");
        gpu::encode_rms_norm_bf16w(
            &mut self.context,
            pass,
            (&self.scratch.x, x_off),
            post_attn_norm,
            (&llama.moe_x, x_off),
            hidden as u32,
            llama.rms_eps,
        )
        .map_err(gpu_err)?;

        super::router::encode(
            &mut self.context,
            pass,
            &self.weights,
            &self.index,
            llama,
            layer,
            t,
            hidden,
            num_experts,
        )?;

        Ok(())
    }
}

/// Which mRoPE selector the shared llama flow runs per vision tower kind
/// (`docs/QWEN2VL_VISION_PHASE0.md`). A real-install transcription passes with
/// either selector, so this seam is pinned on a synthetic Qwen2 trunk. A unit
/// test because open() checks the manifest's arch, and a manifest declaring a
/// tower must also ship one.
#[cfg(all(test, target_os = "macos"))]
mod mrope_seam_tests {
    use crate::vision::VisionEmbedding;
    use crate::{LogitProducer, RealForwardRunner};
    use foundation::LogitValue as F16;
    use model_io::VisionTowerKind;
    use turbospark_vision_io::{mrope_position_triples, GridThw, VisionSpecialIds};

    const VOCAB: i64 = 256;
    const PAD: i32 = 22;

    /// Last-position logits of one image prompt under `tower`.
    fn logits_for(dir: &std::path::Path, tower: VisionTowerKind) -> Vec<u16> {
        let arch = turbospark_repack::peek_manifest_arch(dir).expect("peeks");
        let mut runner = RealForwardRunner::open(dir, arch).expect("opens");
        let hidden = runner.arch.hidden_size as usize;
        runner.arch.vision.tower = tower;
        // 16 rotary pairs. Chunked and interleaved disagree on this split.
        runner.arch.vision.mrope_section = [4, 6, 6];

        // A 2x2 merged block, so h and w both vary inside the image.
        let ids: Vec<i32> = vec![3, 7, 21, PAD, PAD, PAD, PAD, 23, 13, 17];
        let grid = GridThw::new(1, 4, 4);
        let special = VisionSpecialIds {
            vision_start: 21,
            image_pad: PAD,
        };
        let positions = mrope_position_triples(&ids, &[grid], special, 2).expect("walks");
        let embedding = VisionEmbedding {
            rows: (0..4 * hidden)
                .map(|i| half::f16::from_f32((i as f32 * 0.37).sin()).to_bits())
                .collect(),
            merged_tokens: 4,
            out_hidden: hidden,
            grid,
            deepstack: Vec::new(),
        };
        runner
            .set_prompt_vision(&[embedding], &positions, ids.len())
            .expect("the map validates");

        let mut head = vec![F16::from_f32(0.0); VOCAB as usize];
        for (position, &token) in ids.iter().enumerate() {
            runner
                .produce(token, position, &mut head)
                .expect("produces");
        }
        head.into_iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn qwen2_vl_takes_the_chunked_mrope_selector() {
        let dir =
            std::env::temp_dir().join(format!("turbospark-qwen2vl-mrope-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("temp dir");
        turbospark_repack::build_synthetic_qwen2_install(&dir, VOCAB, 4, "tiny-qwen2-mrope")
            .expect("builds");

        let qwen2 = logits_for(&dir, VisionTowerKind::Qwen2Vl);
        let qwen25 = logits_for(&dir, VisionTowerKind::Qwen25Vl);
        let interleaved = logits_for(&dir, VisionTowerKind::QwenSiglip);
        let _ = std::fs::remove_dir_all(&dir);

        assert_ne!(
            qwen25, interleaved,
            "the fixture must be able to tell the two selectors apart"
        );
        assert_eq!(qwen2, qwen25, "qwen2_vl must run the chunked selector");
    }
}
