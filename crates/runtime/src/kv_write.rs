//! Write-path helpers for a TurboQuant-quantized layer
//! (`model_io::KvQuant`), used by every family's attention block instead
//! of `kv.k_slot` / `kv.v_slot` / `gpu::encode_attention_decode` directly.
//!
//! **A quantized layer's cache row is never an in-place write target.**
//! Every family projects K/V straight into the cache slot and norms/RoPEs
//! it there; a quantized layer instead projects into a FP16 STAGING row
//! ([`crate::real_forward_types::KvStage`]), norms/RoPEs the staging row
//! in place exactly as an FP16 layer's slot would be, then
//! [`encode_kv_commit`] quantizes staging into the real slot.
//!
//! **Chunked prefill gets this for free where a family's driver reuses its
//! own per-token attention block** (`llama`, `gemma4`, and by the same
//! pattern `gpt-oss`/`muse_glimmer`/dense `qwen`'s drivers, all of which
//! keep attention itself per-token and unbatched -- see each family's own
//! `CLAUDE.md` entry): wiring the sequential function wires every caller
//! of it. Qwen2's M-row prefill is wired separately, through the FP16 recent
//! rows its cache keeps ([`encode_kv_commit_rows`], [`encode_unpack_layer`]).
//! **What is NOT wired is the M-ROW BATCHED GEMM path**
//! (`TURBOSPARK_BATCHED_GEMV`'s widened K/V projections in
//! `attn_batch.rs`/`batched_layers.rs`, and the MTP/DFlash2 verify's own
//! M-row forward), which writes K/V straight into the cache via a GEMM and
//! bypasses this module entirely -- each such site must refuse a
//! quantized layer by name until it is (`docs/TRUBOQUANT.md`'s follow-ups).

use crate::real_forward_types::{DecodeScratch, RealForwardError};

/// Which half of a K/V pair a call concerns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KvHalf {
    K,
    V,
}

/// The write target for one layer's K or V projection at `position`: the
/// cache slot itself on an FP16 layer (unchanged from before this
/// feature), the staging row on a TurboQuant-quantized one, or that layer's
/// FP16 recent-row slot when the cache keeps them. A quantized
/// layer's own cache slot is reached only by [`encode_kv_commit`], never
/// by a projection GEMV directly -- see this module's doc.
pub(crate) fn kv_write_target<'a>(
    kv: &'a gpu::KvCacheManager,
    scratch: &'a DecodeScratch,
    half: KvHalf,
    layer: usize,
    position: usize,
) -> (&'a gpu::MetalBuffer, u64) {
    if let Some((k, v, offset)) = kv.recent_slot(layer, position) {
        match half {
            KvHalf::K => (k, offset as u64),
            KvHalf::V => (v, offset as u64),
        }
    } else if kv.layer_quant(layer).is_some() {
        let stage = scratch
            .kv_stage
            .as_ref()
            .expect("kv_stage is allocated whenever any layer is TurboQuant-quantized");
        match half {
            KvHalf::K => (&stage.k, 0),
            KvHalf::V => (&stage.v, 0),
        }
    } else {
        let (buf, off) = match half {
            KvHalf::K => kv.k_slot(layer, position),
            KvHalf::V => kv.v_slot(layer, position),
        };
        (buf, off as u64)
    }
}

/// No-op on an FP16 layer. On a TurboQuant-quantized one, quantizes the
/// staging row (already normed and RoPE'd by the caller, exactly as an
/// FP16 layer's cache slot would have been) into the real cache slot at
/// `position`, for both K and V.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_kv_commit(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    kv: &gpu::KvCacheManager,
    scratch: &DecodeScratch,
    layer: usize,
    position: usize,
    head_dim: u32,
    num_kv_heads: u32,
) -> Result<(), RealForwardError> {
    encode_kv_commit_rows(
        context,
        pass,
        kv,
        scratch,
        layer,
        position,
        1,
        head_dim,
        num_kv_heads,
    )
}

/// [`encode_kv_commit`] for `rows` positions from `position` on, which must
/// sit in consecutive rows of their write target
/// (`KvCacheManager::recent_run`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_kv_commit_rows(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    kv: &gpu::KvCacheManager,
    scratch: &DecodeScratch,
    layer: usize,
    position: usize,
    rows: u32,
    head_dim: u32,
    num_kv_heads: u32,
) -> Result<(), RealForwardError> {
    let Some((k_bits, v_bits)) = kv.layer_quant(layer) else {
        return Ok(());
    };
    match (k_bits, v_bits) {
        (2, 2) => foundation::engaged!("kv_bits_2"),
        (3, 3) => foundation::engaged!("kv_bits_3"),
        (3, 4) => foundation::engaged!("kv_bits_3_5"),
        (4, 4) => foundation::engaged!("kv_bits_4"),
        (6, 6) => foundation::engaged!("kv_bits_6"),
        _ => {}
    }
    let tables = kv
        .quant_tables()
        .expect("quant_tables is Some whenever a layer's layer_quant is Some");
    let k_rows = kv_write_target(kv, scratch, KvHalf::K, layer, position);
    let v_rows = kv_write_target(kv, scratch, KvHalf::V, layer, position);
    let row_elems = num_kv_heads * head_dim;

    let (k_buf, k_off) = kv.k_slot(layer, position);
    gpu::encode_kv_quantize_tq(
        context,
        pass,
        k_rows,
        row_elems,
        (k_buf, k_off as u64),
        &tables.k,
        head_dim,
        num_kv_heads,
        rows,
    )
    .map_err(RealForwardError::Gpu)?;

    let (v_buf, v_off) = kv.v_slot(layer, position);
    gpu::encode_kv_quantize_tq(
        context,
        pass,
        v_rows,
        row_elems,
        (v_buf, v_off as u64),
        &tables.v,
        head_dim,
        num_kv_heads,
        rows,
    )
    .map_err(RealForwardError::Gpu)?;
    Ok(())
}

/// Dispatches decode attention over `layer`'s cache, forking on whether
/// that layer is TurboQuant-quantized. `position` locates the layer's
/// underlying K/V buffer (the returned offset is unused here -- attention
/// always reads from row 0 of the buffer under linear addressing).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_attention_any(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    q: (&gpu::MetalBuffer, u64),
    kv: &gpu::KvCacheManager,
    scratch: &DecodeScratch,
    out: (&gpu::MetalBuffer, u64),
    layer: usize,
    position: usize,
    head_dim: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    kv_start: u32,
    ring_capacity: u32,
    scale: f32,
    sinks: Option<(&gpu::MetalBuffer, u64)>,
) -> Result<(), RealForwardError> {
    let (k_buf, _) = kv.k_slot(layer, position);
    let (v_buf, _) = kv.v_slot(layer, position);
    if kv.layer_quant(layer).is_some() {
        // The TurboQuant attention kernel has no score soft cap, so a capped
        // family on a quantized KV layer would decode with the cap silently
        // missing: fluent and wrong. Refused by name, loudly, per dispatch.
        if scratch.attn.softcap() != 0.0 {
            return Err(RealForwardError::Unsupported(
                "this family's attention-score soft cap (Gemma 2) is not implemented for \
                 TurboQuant-quantized KV; run with --kv-bits off"
                    .to_string(),
            ));
        }
        assert_eq!(
            ring_capacity, 0,
            "a TurboQuant-quantized layer is never a sliding-window ring"
        );
        let tables = kv
            .quant_tables()
            .expect("quant_tables is Some whenever a layer's layer_quant is Some");
        let tq_scratch = scratch
            .tq_attn
            .as_ref()
            .expect("tq_attn is allocated whenever any layer is TurboQuant-quantized");
        gpu::encode_attention_decode_tq(
            context,
            pass,
            q,
            k_buf,
            v_buf,
            tq_scratch,
            out,
            head_dim,
            num_q_heads,
            num_kv_heads,
            seq_len,
            kv_start,
            scale,
            tables,
            sinks,
        )
        .map_err(RealForwardError::Gpu)
    } else {
        gpu::encode_attention_decode(
            context,
            pass,
            q,
            k_buf,
            v_buf,
            &scratch.attn,
            out,
            head_dim,
            num_q_heads,
            num_kv_heads,
            seq_len,
            kv_start,
            ring_capacity,
            scale,
            sinks,
        )
        .map_err(RealForwardError::Gpu)
    }
}

/// Rebuilds `[0, end)` of a quantized `layer` in the cache's one-layer FP16
/// scratch, and returns that scratch: packed rows decoded, the first and
/// recent ones copied (`KvCacheManager::recent_split`). `key_bias` is the K
/// projection bias the stored rows leave out ([`model_io::splits_key_bias`]),
/// BF16 `[num_kv_heads, head_dim]`.
///
/// The FP16 attention kernels read it, so a quantized cache takes the same
/// decode and multi-row prefill kernels as an FP16 one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_unpack_layer<'a>(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    kv: &'a gpu::KvCacheManager,
    layer: usize,
    end: usize,
    head_dim: u32,
    num_kv_heads: u32,
    key_bias: Option<(&gpu::MetalBuffer, u64)>,
) -> Result<(&'a gpu::MetalBuffer, &'a gpu::MetalBuffer), RealForwardError> {
    let missing =
        || RealForwardError::Unsupported(format!("layer {layer} keeps no recent K/V rows"));
    let split = kv.recent_split(end).ok_or_else(missing)?;
    let (k_out, v_out) = kv.unpacked_rows().ok_or_else(missing)?;
    let (k_recent, v_recent, _) = kv.recent_slot(layer, 0).ok_or_else(missing)?;
    let tables = kv.quant_tables().ok_or_else(missing)?;
    let key_bias = match key_bias {
        None => None,
        Some(bias) => Some(gpu::TqKeyBias {
            bias,
            angles: kv.key_angle_slot(0).ok_or_else(missing)?,
        }),
    };

    // (first row, its row in the source, rows, whether it is packed)
    let mut runs = vec![(split.first, split.first, split.recent - split.first, true)];
    for (mut at, to) in [(0, split.first), (split.recent, end)] {
        while at < to {
            let slot = kv.recent_slot_index(at).ok_or_else(missing)?;
            let rows = (to - at).min(kv.recent_run(at));
            runs.push((at, slot, rows, false));
            at += rows;
        }
    }
    for (first, source, rows, packed) in runs {
        for (cache, recent, out, tables, key_bias) in [
            (kv.k_slot(layer, 0).0, k_recent, k_out, &tables.k, key_bias),
            (kv.v_slot(layer, 0).0, v_recent, v_out, &tables.v, None),
        ] {
            gpu::encode_kv_unpack_rows(
                context,
                pass,
                gpu::KvRowSource {
                    buffer: if packed { cache } else { recent },
                    first: source as u32,
                    packed: packed.then_some(tables),
                },
                out,
                head_dim,
                num_kv_heads,
                first as u32,
                rows as u32,
                key_bias,
            )
            .map_err(RealForwardError::Gpu)?;
        }
    }
    Ok((k_out, v_out))
}
