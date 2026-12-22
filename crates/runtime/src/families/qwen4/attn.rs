//! The two sublayer branches a `qwen4_exp` layer's `attn_hc` output feeds:
//! gated DeltaNet (mask-2 layers, 36 of 48) or QSA-as-dense-attention
//! (mask-1, 12 of 48). Both read `mixed` (`hidden`-wide) and write
//! `scratch.o` (`hidden`-wide), matching `families/qwen/attn.rs`'s shape
//! closely enough that this is a copy-and-adapt rather than a new design --
//! see `mod.rs`'s "## GDN" / "## QSA-as-dense-attention" sections for what
//! differs and why neither is shared code with that file.

use model_io::{ArchConfig, ResidentIndex};

use crate::families::qwen4::batched::{BatchedGemvScratch, PreProjected};
use crate::families::qwen4::state::RealQwen4State;
use crate::families::qwen4::{layer_tensor, RMS_EPS};
use crate::kv_write::{encode_attention_any, encode_kv_commit, kv_write_target, KvHalf};
use crate::real_forward_dispatch::encode_gemv_any;
use crate::real_forward_types::{DecodeScratch, RealForwardError};
use crate::real_forward_utils::{entry, norm_view, resident_matrix};
use crate::vision::RopePosition;

/// Mask-2 layer: gated DeltaNet. Identical dataflow to
/// `families/qwen/attn.rs::encode_linear_block`, differing in the state
/// type and in the gated output norm's SIGMOID variant
/// (`docs/QWEN4_PHASE0.md` item 0 finding 4, `linear_attention.output_gate_sigmoid`).
/// `mixed` is the `attn_hc` output (`hidden`-wide); this family's own
/// causal conv is UNDILATED (`dilation = 1`), unlike PLE's separate
/// dilated one -- the two are different tensors (`linear_attn.conv1d` vs
/// `ple.conv1d`) and different call sites.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_linear_block(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    qwen4: &RealQwen4State,
    mixed: (&gpu::MetalBuffer, u64),
    scratch: &DecodeScratch,
    layer: usize,
    position: usize,
    capture_norm: bool,
    pre: Option<&PreProjected>,
) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let hidden = arch.hidden_size as usize;
    let shape = qwen4.shape;
    let qkv_dim = shape.qkv_dim() as usize;
    let value_dim = shape.value_dim() as usize;
    let v_heads = shape.num_v_heads as usize;
    // Where this token's projections live: its row of the chunked driver's
    // M-row GEMM outputs, or the single-row buffers the GEMVs below fill.
    let (qkv_raw, z, a, b) = match pre {
        Some(p) => (
            (&p.rows.gdn_qkv_raw, BatchedGemvScratch::row(p.t, qkv_dim)),
            (&p.rows.gdn_z, BatchedGemvScratch::row(p.t, value_dim)),
            (&p.rows.gdn_a, BatchedGemvScratch::row(p.t, v_heads)),
            (&p.rows.gdn_b, BatchedGemvScratch::row(p.t, v_heads)),
        ),
        None => (
            (&qwen4.gdn_qkv_raw, 0),
            (&qwen4.gdn_z, 0),
            (&qwen4.gdn_a, 0),
            (&qwen4.gdn_b, 0),
        ),
    };

    let name = |suffix: &str| layer_tensor(layer, &format!("linear_attn.{suffix}"));
    let in_proj = [
        ("in_proj_qkv.weight", qkv_dim, &qwen4.gdn_qkv_raw),
        ("in_proj_z.weight", value_dim, &qwen4.gdn_z),
        ("in_proj_a.weight", v_heads, &qwen4.gdn_a),
        ("in_proj_b.weight", v_heads, &qwen4.gdn_b),
    ];
    // The fused in-proj is GEMV arithmetic. Under `TURBOSPARK_INT4_MMA8`,
    // once any of its matrices is a shape the shared tile serves, the
    // per-tensor arm below takes over so decode meets verify's kernel.
    let mma8_served = in_proj
        .iter()
        .any(|(_, rows, _)| crate::real_forward_dispatch::int4_mma8_takes(context, *rows));
    if pre.is_some() {
        // Projected already, as one GEMM per matrix over the micro-batch.
    } else if entry(index, &name(in_proj[0].0))?.dtype == 4 && !mma8_served {
        let projection = |suffix: &str, rows: usize| {
            resident_matrix(weights, index, &name(suffix), rows, hidden)
        };
        let (qkv_w, z_w, a_w, b_w) = (
            projection(in_proj[0].0, qkv_dim)?,
            projection(in_proj[1].0, value_dim)?,
            projection(in_proj[2].0, v_heads)?,
            projection(in_proj[3].0, v_heads)?,
        );
        gpu::encode_gdn_in_proj(
            context,
            pass,
            &qkv_w,
            &z_w,
            &a_w,
            &b_w,
            mixed,
            (&qwen4.gdn_qkv_raw, 0),
            (&qwen4.gdn_z, 0),
            (&qwen4.gdn_a, 0),
            (&qwen4.gdn_b, 0),
        )
        .map_err(gpu_err)?;
    } else {
        for (suffix, rows, out) in in_proj {
            encode_gemv_any(
                context,
                pass,
                weights,
                index,
                &name(suffix),
                rows,
                hidden,
                mixed,
                (out, 0),
            )?;
        }
    }

    let conv_w = norm_view(
        weights,
        index,
        &name("conv1d.weight"),
        qkv_dim * shape.conv_kernel_size as usize,
    )?;
    gpu::encode_gdn_conv_decode(
        context,
        pass,
        shape,
        (qwen4.gdn.conv_tail_buffer(layer), 0),
        qkv_raw,
        conv_w,
        (&qwen4.gdn_conv_out, 0),
        1, // this chain's own conv is undilated; PLE's is the dilated one.
    )
    .map_err(gpu_err)?;
    let capture = if capture_norm {
        qwen4
            .gdn_norm_capture
            .as_ref()
            .filter(|capture| capture.claim_layer(layer, position))
    } else {
        None
    };
    if let Some(capture) = capture {
        gpu::encode_dflash_copy_rows(
            context,
            pass,
            (&qwen4.gdn_conv_out, 0),
            (&capture.buffer, 0),
            1,
            shape.qkv_dim(),
            shape.qkv_dim(),
        )
        .map_err(gpu_err)?;
    }
    // SlotStream's Qwen4 reference uses direct L2 normalization with eps
    // 1e-6. This kernel computes RMS in mean space, so divide epsilon by Dk
    // to preserve the reference's denominator. Other GDN families retain
    // the shared kernel's historical epsilon via the default entrypoint.
    gpu::encode_gdn_qk_norm_with_rms_epsilon(
        context,
        pass,
        shape,
        (&qwen4.gdn_conv_out, 0),
        1,
        1e-6 / shape.key_head_dim as f32,
    )
    .map_err(gpu_err)?;
    if let Some(capture) = capture {
        gpu::encode_dflash_copy_rows(
            context,
            pass,
            (&qwen4.gdn_conv_out, 0),
            (&capture.buffer, (qkv_dim * 2) as u64),
            1,
            shape.qkv_dim(),
            shape.qkv_dim(),
        )
        .map_err(gpu_err)?;
    }

    let a_log = norm_view(weights, index, &name("A_log"), v_heads)?;
    let dt_bias = norm_view(weights, index, &name("dt_bias"), v_heads)?;
    gpu::encode_gdn_delta_decode(
        context,
        pass,
        shape,
        (&qwen4.gdn_conv_out, 0),
        a,
        b,
        a_log,
        dt_bias,
        qwen4.gdn.state_buffer(layer),
        (&qwen4.gdn_y, 0),
    )
    .map_err(gpu_err)?;
    // A capturing verify keeps this row's state (conv tail and recurrence
    // are both final here) for a partial round's restore (`verify.rs`).
    super::verify::capture_gdn_row(context, pass, qwen4, layer, position)?;

    let gated_norm = norm_view(
        weights,
        index,
        &name("norm.weight"),
        shape.value_head_dim as usize,
    )?;
    // SIGMOID variant: `qwen4_exp`'s `output_gate_sigmoid`, unlike
    // `qwen3_5`/`qwen3_6`'s silu (`crates/gpu/CLAUDE.md` Gotcha 12).
    let gated_out = match pre {
        Some(p) => (&p.rows.gdn_out, BatchedGemvScratch::row(p.t, value_dim)),
        None => (&qwen4.gdn_out, 0),
    };
    gpu::encode_gdn_gated_norm_sigmoid(
        context,
        pass,
        shape,
        (&qwen4.gdn_y, 0),
        z,
        gated_norm,
        gated_out,
        1,
    )
    .map_err(gpu_err)?;
    if pre.is_some() {
        // `out_proj` runs once over the micro-batch's rows.
        return Ok(());
    }
    encode_gemv_any(
        context,
        pass,
        weights,
        index,
        &name("out_proj.weight"),
        hidden,
        value_dim,
        (&qwen4.gdn_out, 0),
        (&scratch.o, 0),
    )
}

/// Mask-1 layer: QSA (query-sparse attention), `docs/QWEN4_PHASE0.md`
/// section 5. Packed `[query; gate]` in `q_proj`, per-head `q_norm`/`k_norm`
/// CENTERED (unconditionally -- unlike `families/qwen/attn.rs`, this family
/// has no plain-norm sibling tensor sharing this call, so there is no
/// `QkNormConvention` parameter), `rope_neox_subdim` at `rotary_dim = 64`,
/// or the interleaved mRoPE at an image position whose triple diverges
/// (`rope`, the same dispatch condition as `families/qwen/attn.rs`).
///
/// **THE INDEXER RUNS EVERY TOKEN; SELECTION RUNS ONLY ABOVE BUDGET.**
/// Every token projects `index_qk_proj`, stores its raw key in the
/// indexer cache and pools/norms/ropes whichever blocks just completed, so
/// the pooled-block cache is current the moment the budget is crossed. At
/// or below `index_top_k` complete blocks (`visible <= 2051` on the real
/// checkpoint) nothing is scored and the trunk's dispatch stream is what it
/// was before the indexer existed: dense causal attention, byte for byte,
/// which is what keeps every frozen digest where it is. Above it: the
/// indexer query is normed and roped, `qsa_score_blocks_fp16` scores every
/// complete block, GPU top-k writes the ascending position list and count,
/// and `attention_decode_indexed_partial` consumes them without a host
/// readback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_full_attention_block(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    qwen4: &mut RealQwen4State,
    mixed: (&gpu::MetalBuffer, u64),
    scratch: &DecodeScratch,
    kv: &gpu::KvCacheManager,
    layer: usize,
    position: usize,
    rope: RopePosition,
    pre: Option<&PreProjected>,
) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let hidden = arch.hidden_size as usize;
    let num_heads = arch.num_heads as u32;
    let num_kv = arch.num_full_kv_heads as u32;
    let head_dim = arch.full_head_dim as u32;
    let q_dim = (num_heads * head_dim) as usize;
    let kv_dim = (num_kv * head_dim) as usize;
    let theta = arch.full_rope_theta as f32;
    let name = |suffix: &str| layer_tensor(layer, &format!("self_attn.{suffix}"));

    // --- The indexer, every token: raw key into the cache, new blocks pooled.
    let idx_heads = qwen4.idx_heads;
    let idx_dim = qwen4.idx_head_dim;
    let compress = qwen4.idx_compress;
    let visible = position + 1;
    let complete_blocks = visible / compress as usize;
    let idx_len = ((idx_heads + 1) * idx_dim) as usize;
    // This token's indexer projection: its row of the chunked driver's GEMM
    // output, or the single-row buffer the GEMV fills. Normed and roped in
    // place below either way.
    let idx_qk_buf = qwen4.idx_qk.clone();
    let idx_qk = match pre {
        Some(p) => (&p.rows.idx_qk, BatchedGemvScratch::row(p.t, idx_len)),
        None => {
            encode_gemv_any(
                context,
                pass,
                weights,
                index,
                &name("indexer.index_qk_proj.weight"),
                idx_len,
                hidden,
                mixed,
                (&idx_qk_buf, 0),
            )?;
            (&idx_qk_buf, 0)
        }
    };
    // The raw (un-normed, un-roped) key is the projection's LAST head. A
    // plain strided row copy; the kernel's name says what first needed it.
    let (raw_buf, raw_off) = qwen4.qsa.raw_key_slot(layer, position);
    gpu::encode_dflash_copy_rows(
        context,
        pass,
        (idx_qk.0, idx_qk.1 + (idx_heads * idx_dim) as u64 * 2),
        (raw_buf, raw_off as u64),
        1,
        idx_dim,
        idx_dim,
    )
    .map_err(gpu_err)?;
    let pooled_count = qwen4.qsa.pooled_block_count(layer);
    if complete_blocks > pooled_count {
        let k_norm = norm_view(
            weights,
            index,
            &name("indexer.k_layernorm.weight"),
            idx_dim as usize,
        )?;
        gpu::encode_qsa_advance_blocks(
            context,
            pass,
            (qwen4.qsa.raw_keys_view(layer), 0),
            (qwen4.qsa.pooled_blocks_buffer(layer), 0),
            k_norm,
            compress,
            idx_dim,
            qwen4.rotary_dim,
            theta,
            RMS_EPS,
            pooled_count as u32,
            (complete_blocks - pooled_count) as u32,
            0,
        )
        .map_err(gpu_err)?;
        // Recorded at encode time: the dispatch precedes every reader of
        // these rows in this pass, and a `?` that drops the pass uncommitted
        // fails the whole token, after which `reset()` rewinds this cursor.
        qwen4.qsa.advance_pooled_blocks(layer, complete_blocks);
    }

    // --- Attention proper: projections, norms, RoPE, KV write.
    let (k_buf, k_off) = kv_write_target(kv, scratch, KvHalf::K, layer, position);
    let (v_buf, v_off) = kv_write_target(kv, scratch, KvHalf::V, layer, position);
    let q_packed = match pre {
        Some(p) => (&p.rows.q_packed, BatchedGemvScratch::row(p.t, 2 * q_dim)),
        None => {
            encode_gemv_any(
                context,
                pass,
                weights,
                index,
                &name("q_proj.weight"),
                2 * q_dim,
                hidden,
                mixed,
                (&qwen4.q_packed, 0),
            )?;
            (&qwen4.q_packed, 0)
        }
    };
    gpu::encode_split_q_gate(
        context,
        pass,
        q_packed,
        (&scratch.q, 0),
        (&qwen4.attn_gate, 0),
        num_heads,
        head_dim,
    )
    .map_err(gpu_err)?;
    match pre {
        // A bit copy of this token's GEMM rows into the slots the GEMVs
        // would have written.
        Some(p) => {
            let row = BatchedGemvScratch::row(p.t, kv_dim);
            for (src, dst) in [(&p.rows.k, (k_buf, k_off)), (&p.rows.v, (v_buf, v_off))] {
                gpu::encode_dflash_copy_rows(
                    context,
                    pass,
                    (src, row),
                    dst,
                    1,
                    kv_dim as u32,
                    kv_dim as u32,
                )
                .map_err(gpu_err)?;
            }
        }
        None => {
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
                    mixed,
                    out,
                )?;
            }
        }
    }

    for (suffix, data, heads) in [
        ("q_norm.weight", (&scratch.q, 0u64), num_heads),
        ("k_norm.weight", (k_buf, k_off), num_kv),
    ] {
        let weight = norm_view(weights, index, &name(suffix), head_dim as usize)?;
        super::rms_norm_perhead(
            qwen4.norms_centered,
            context,
            pass,
            data,
            weight,
            data,
            heads,
            head_dim,
            RMS_EPS,
        )
        .map_err(gpu_err)?;
    }

    // mRoPE only where the triple diverges, which on a real prompt is image
    // positions alone; a text token of a mixed prompt keeps the scalar kernel
    // at `t`, bit-identical at `t == h == w` (`families/qwen/attn.rs` has the
    // full argument). `position` keeps its KV-slot and attention-span jobs.
    let mrope = match rope {
        RopePosition::Sequential => None,
        RopePosition::Triple(t, h, w) if t == h && h == w => None,
        RopePosition::Triple(t, h, w) => Some((t as u32, h as u32, w as u32)),
    };
    let scalar = match rope {
        RopePosition::Sequential => position as u32,
        RopePosition::Triple(t, _, _) => t as u32,
    };
    let section = arch.vision.mrope_section;
    for (data, heads) in [((&scratch.q, 0u64), num_heads), ((k_buf, k_off), num_kv)] {
        match mrope {
            Some(positions) => gpu::encode_rope_mrope_interleaved(
                context,
                pass,
                data,
                positions,
                heads,
                head_dim,
                qwen4.rotary_dim,
                (section[0] as u32, section[1] as u32, section[2] as u32),
                theta,
            )
            .map_err(gpu_err)?,
            None => gpu::encode_rope_neox_subdim(
                context,
                pass,
                data,
                scalar,
                heads,
                head_dim,
                qwen4.rotary_dim,
                theta,
            )
            .map_err(gpu_err)?,
        }
    }

    // On a TurboQuant-quantized layer, quantize the staging row into the
    // real cache slot now that it is normed and RoPE'd -- a no-op on an
    // FP16 layer (`crate::kv_write`'s doc). Placed before block selection
    // since both the dense and the indexed attention kernels below read
    // from the committed cache slot, never from the staging row.
    encode_kv_commit(
        context, pass, kv, scratch, layer, position, head_dim, num_kv,
    )?;

    // --- Block selection, above budget only.
    let sparse = complete_blocks > qwen4.idx_block_topk && !qwen4.qsa_force_dense;
    if qwen4.qsa_force_dense && complete_blocks > qwen4.idx_block_topk {
        foundation::engaged!("qsa_force_dense");
    }
    if qwen4.qsa_index_pool {
        foundation::engaged!("qsa_index_pool");
    }
    if sparse {
        // The indexer query: per-head scaled norm, then the trunk's own
        // RoPE at the current position (one shared object in the reference,
        // `crates/compute/src/qsa_indexer.rs`'s module doc).
        let q_norm = norm_view(
            weights,
            index,
            &name("indexer.q_layernorm.weight"),
            idx_dim as usize,
        )?;
        super::rms_norm_perhead(
            qwen4.norms_centered,
            context,
            pass,
            idx_qk,
            q_norm,
            idx_qk,
            idx_heads,
            idx_dim,
            RMS_EPS,
        )
        .map_err(gpu_err)?;
        gpu::encode_rope_neox_subdim(
            context,
            pass,
            idx_qk,
            position as u32,
            idx_heads,
            idx_dim,
            qwen4.rotary_dim,
            theta,
        )
        .map_err(gpu_err)?;
        gpu::encode_qsa_score_blocks(
            context,
            pass,
            idx_qk,
            (qwen4.qsa.pooled_blocks_buffer(layer), 0),
            (&qwen4.qsa_scores, 0),
            idx_heads,
            idx_dim,
            complete_blocks as u32,
        )
        .map_err(gpu_err)?;

        let selected_blocks = qwen4.idx_block_topk.min(complete_blocks);
        let max_selected_positions = selected_blocks
            .checked_mul(compress as usize)
            .and_then(|n| n.checked_add(visible % compress as usize))
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| {
                RealForwardError::Unsupported(
                    "qwen4_exp QSA selected-position count exceeds the GPU limit".to_string(),
                )
            })?;
        let block_topk = u32::try_from(qwen4.idx_block_topk).map_err(|_| {
            RealForwardError::Unsupported(
                "qwen4_exp QSA index_top_k exceeds the GPU limit".to_string(),
            )
        })?;
        gpu::encode_qsa_topk_positions(
            context,
            pass,
            &qwen4.qsa_scores,
            qwen4.qsa.selection_ranks_buffer(layer),
            qwen4.qsa.selected_positions_buffer(layer),
            qwen4.qsa.selected_count_buffer(layer),
            qwen4.qsa.selection_status_buffer(layer),
            complete_blocks as u32,
            visible as u32,
            block_topk,
            compress,
        )
        .map_err(gpu_err)?;

        // TurboQuant fork, matching `crate::kv_write::encode_attention_any`'s
        // dense-path fork -- kept separate here because the QSA sparse
        // kernel is a fourth shape (`crate::kv_write`'s doc only covers the
        // two dense variants) rather than a case that helper can express.
        let (k_cache, _) = kv.k_slot(layer, position);
        let (v_cache, _) = kv.v_slot(layer, position);
        match kv.layer_quant(layer) {
            Some(_) => {
                let tables = kv
                    .quant_tables()
                    .expect("quant_tables is Some whenever a layer's layer_quant is Some");
                let tq_scratch = scratch
                    .tq_attn
                    .as_ref()
                    .expect("tq_attn is allocated whenever any layer is TurboQuant-quantized");
                gpu::encode_attention_decode_indexed_tq_from_count(
                    context,
                    pass,
                    (&scratch.q, 0),
                    k_cache,
                    v_cache,
                    (qwen4.qsa.selected_positions_buffer(layer), 0),
                    (qwen4.qsa.selected_count_buffer(layer), 0),
                    max_selected_positions,
                    tq_scratch,
                    (&scratch.attn_out, 0),
                    head_dim,
                    num_heads,
                    num_kv,
                    arch.attention_scale as f32,
                    tables,
                )
                .map_err(gpu_err)?;
            }
            None => {
                gpu::encode_attention_decode_indexed_from_count(
                    context,
                    pass,
                    (&scratch.q, 0),
                    k_cache,
                    v_cache,
                    (qwen4.qsa.selected_positions_buffer(layer), 0),
                    (qwen4.qsa.selected_count_buffer(layer), 0),
                    max_selected_positions,
                    &scratch.attn,
                    (&scratch.attn_out, 0),
                    head_dim,
                    num_heads,
                    num_kv,
                    arch.attention_scale as f32,
                )
                .map_err(gpu_err)?;
            }
        }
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
            visible as u32,
            0,
            0,
            arch.attention_scale as f32,
            None,
        )?;
    }
    gpu::encode_sigmoid_gate_mul(
        context,
        pass,
        (&scratch.attn_out, 0),
        (&qwen4.attn_gate, 0),
        q_dim as u32,
    )
    .map_err(gpu_err)?;
    if let Some(p) = pre {
        // `o_proj` runs once over the micro-batch's rows.
        return gpu::encode_dflash_copy_rows(
            context,
            pass,
            (&scratch.attn_out, 0),
            (&p.rows.attn_out, BatchedGemvScratch::row(p.t, q_dim)),
            1,
            q_dim as u32,
            q_dim as u32,
        )
        .map_err(gpu_err);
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
