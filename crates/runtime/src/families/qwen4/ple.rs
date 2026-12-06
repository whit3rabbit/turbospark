//! The PLE (per-layer n-gram embedding) sublayer, `mod.rs`'s "## PLE"
//! pseudocode, layer index [`RealQwen4State::ple_layer`] only.
//!
//! The 16 row lookups are HOST-side (dequant on the CPU, per the plan: 16
//! rows a token is not worth a GPU kernel until a phase table says so),
//! then one small upload starts the GPU half.

use half::f16;
use model_io::ResidentIndex;

use crate::families::qwen4::state::RealQwen4State;
use crate::families::qwen4::{layer_tensor, RMS_EPS};
use crate::real_forward_dispatch::encode_gemv_any;
use crate::real_forward_types::RealForwardError;
use crate::real_forward_utils::norm_view;

/// A `GdnShape` whose ONLY purpose is making `encode_gdn_conv_decode`'s
/// `channels`/`taps` derivation (`shape.qkv_dim()` / `shape.conv_kernel_size`)
/// equal PLE's own (`wide_dim`, 4): that dispatch was built for the GDN
/// chain and has no plain-channels-and-taps entry point, and its k/v head
/// split is otherwise meaningless here -- the conv reads only the two
/// derived numbers, never the split itself. `key_head_dim` is pinned at the
/// smallest `GdnShape::validate` accepts (32); `value_head_dim` is whatever
/// makes the two terms sum to `wide_dim`.
fn ple_conv_shape(wide_dim: usize) -> Result<gpu::GdnShape, RealForwardError> {
    const KEY_HEAD_DIM: usize = 32;
    let two_k = 2 * KEY_HEAD_DIM;
    if wide_dim <= two_k || (wide_dim - two_k) % 4 != 0 {
        return Err(RealForwardError::Unsupported(format!(
            "qwen4_exp's wide residual ({wide_dim}) does not fit the dilated conv's shape \
             adapter; it must exceed {two_k} by a multiple of 4"
        )));
    }
    let shape = gpu::GdnShape {
        num_k_heads: 1,
        num_v_heads: 1,
        key_head_dim: KEY_HEAD_DIM as u32,
        value_head_dim: (wide_dim - two_k) as u32,
        conv_kernel_size: 4,
    };
    shape.validate().map_err(RealForwardError::Gpu)?;
    Ok(shape)
}

/// The host half of one PLE step for an already-advanced n-gram context:
/// the 16 row ids, their dequantized rows concatenated to `hidden`, as FP16
/// little-endian bytes ready for `qwen4.ngram_emb`. Pure (reads the mapped
/// table, writes nothing), so the prefetch worker can run it off the
/// decode thread and produce the same bytes.
pub(crate) fn ple_embedding_f16(
    layout: &model_io::NgramTableLayout,
    table: &[u8],
    ctx: &[i64],
    heads_per_ngram: usize,
    hidden: usize,
) -> Result<Vec<u8>, RealForwardError> {
    let rows = model_io::ple_ngram_rows(
        ctx,
        heads_per_ngram as i64,
        &layout.multipliers,
        &layout.head_vocab_sizes,
        &layout.head_offsets,
    );
    let head_dim = layout.head_dim as usize;
    let mut emb = Vec::with_capacity(hidden);
    for &gid in &rows {
        let offset = layout.row_offset(gid).ok_or_else(|| {
            RealForwardError::Unsupported(format!(
                "PLE row id {gid} is outside the n-gram table's {} rows",
                layout.rows
            ))
        })? as usize;
        let record_bytes = layout.record_bytes as usize;
        let record = &table[offset..offset + record_bytes];
        let weight_bytes = layout.weight_bytes as usize;
        let scale_bytes = layout.scale_bytes as usize;
        let packed = &record[..weight_bytes];
        let dequanted = match layout.ggml_type.as_deref() {
            Some(name) => dequantize_inline_row(name, packed, head_dim)?,
            None => {
                let rest = &record[weight_bytes..];
                let (scales, biases) = rest.split_at(scale_bytes);
                compute::dequant_ngram_row_bits(
                    packed,
                    scales,
                    biases,
                    head_dim,
                    layout.group_size as usize,
                    layout.bits as usize,
                )
            }
        };
        emb.extend_from_slice(&dequanted);
    }
    if emb.len() != hidden {
        return Err(RealForwardError::Unsupported(format!(
            "PLE's 16-head concat produced {} values, expected hidden ({hidden})",
            emb.len()
        )));
    }
    Ok(emb
        .iter()
        .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
        .collect())
}

/// Dequantizes one inline GGUF PLE row. The arms are exactly
/// `model_io::ngram_inline_row_type`'s names; a type listed there with no arm
/// here is refused rather than read as some other type
/// (`inline_row_decoder_covers_every_listed_type`).
fn dequantize_inline_row(
    name: &str,
    packed: &[u8],
    head_dim: usize,
) -> Result<Vec<f32>, RealForwardError> {
    use compute::quant_gguf as q;
    Ok(match name {
        "iq4_nl" => compute::quant_gguf_iq::dequantize_iq4_nl(packed, head_dim),
        "q4_0" => q::dequantize_q4_0(packed, head_dim),
        "q4_1" => q::dequantize_q4_1(packed, head_dim),
        "q5_0" => q::dequantize_q5_0(packed, head_dim),
        "q5_1" => q::dequantize_q5_1(packed, head_dim),
        "q8_0" => q::dequantize_q8_0(packed, head_dim),
        "f16" => packed
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        "bf16" => packed
            .chunks_exact(2)
            .map(|b| half::bf16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        "f32" => packed
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => {
            return Err(RealForwardError::Unsupported(format!(
                "PLE n-gram row type {other:?} has no decoder"
            )))
        }
    })
}

/// A PLE embedding being built on a worker thread
/// (`RealQwen4State::ple_prefetch`).
pub(crate) type PlePrefetch = std::thread::JoinHandle<Result<Vec<u8>, String>>;

/// Advances `ngram_context` for `token` on the calling thread (it is
/// recurrent state and must step exactly once per token), then builds that
/// token's embedding on a worker so the row reads and dequant overlap the
/// layers before the PLE layer. Join it with [`join_ple_prefetch`] and pass
/// the bytes to [`encode_ple_layer`].
pub(crate) fn spawn_ple_prefetch(
    qwen4: &mut RealQwen4State,
    token: i32,
    heads_per_ngram: usize,
    hidden: usize,
) -> Option<PlePrefetch> {
    // No PLE layer (no table): nothing to prefetch, and the context must not
    // step, exactly as on the inline path.
    let table = std::sync::Arc::clone(qwen4.ngram_table.as_ref()?);
    let layout = qwen4.ngram_layout.clone()?;
    let ctx = qwen4.ngram_context.step(token as i64, qwen4.eos_token_id);
    Some(std::thread::spawn(move || {
        ple_embedding_f16(&layout, table.data(), &ctx, heads_per_ngram, hidden)
            .map_err(|e| e.to_string())
    }))
}

/// Waits for [`spawn_ple_prefetch`]'s worker.
pub(crate) fn join_ple_prefetch(handle: PlePrefetch) -> Result<Vec<u8>, RealForwardError> {
    handle
        .join()
        .map_err(|_| RealForwardError::Unsupported("PLE prefetch worker panicked".to_string()))?
        .map_err(RealForwardError::Unsupported)
}

/// Encodes one PLE layer step: the host-side n-gram hash and table lookup,
/// then the GPU half (`key`/`value`/`query`/`ple_gate`/dilated conv),
/// returning the `hc_count * hidden`-wide value the caller adds directly
/// into the residual (`docs/QWEN4_PHASE0.md` item 4: `hidden = hidden +
/// ple(hidden, input_ids)`, a plain add and NOT a hyper-connection
/// injection -- this sublayer has no `attn_hc`/`mlp_hc` of its own).
///
/// `emb_row_offset` is the byte offset into `qwen4.ngram_emb` this token's
/// dequantized n-gram embedding lands at and is read back from: `0` on the
/// sequential decode path (single row), `t * hidden * 2` inside a
/// chunked-prefill micro-batch. **This is not an optimization, it is a
/// correctness requirement**: `gpu::write_buffer_bytes` below is a HOST
/// write, executed the instant this function runs, not a GPU dispatch
/// queued for later -- so it does not respect command-buffer commit order
/// the way every other per-token buffer in this file does. A micro-batch
/// that calls this once per token into one uncommitted pass encodes EVERY
/// token's `key_proj`/`value_proj` GEMV before ANY of them execute, so a
/// single-row `ngram_emb` would hold only the LAST token's embedding by the
/// time the GPU actually runs the pass -- every earlier token's PLE output
/// would be computed from the wrong token's n-gram embedding, silently
/// (`prefill.rs`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_ple_layer(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    qwen4: &mut RealQwen4State,
    wide: (&gpu::MetalBuffer, u64),
    hidden: usize,
    heads_per_ngram: usize,
    token: i32,
    emb_row_offset: u64,
    prefetched: Option<Vec<u8>>,
) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let hc_count = qwen4.hc_count;
    let wide_dim = hidden * hc_count;
    // Callers only reach this on `Some(layer) == qwen4.ple_layer`, so `None`
    // here is a dispatch bug, refused rather than unwrapped.
    let missing = || {
        RealForwardError::Unsupported(
            "encode_ple_layer reached on an install with no PLE table".to_string(),
        )
    };
    let layer = qwen4.ple_layer.ok_or_else(missing)?;
    let name = |suffix: &str| layer_tensor(layer, &format!("ple.{suffix}"));

    // --- HOST: hash, 16 row lookups, dequant, concatenate ---
    // A prefetched embedding already advanced `ngram_context` for this
    // token (`spawn_ple_prefetch`), so it must not be stepped again.
    let emb_f16 = match prefetched {
        Some(bytes) => bytes,
        None => {
            let ngram_layout = qwen4.ngram_layout.as_ref().ok_or_else(missing)?;
            let ngram_table = qwen4.ngram_table.as_ref().ok_or_else(missing)?;
            let ctx = qwen4.ngram_context.step(token as i64, qwen4.eos_token_id);
            ple_embedding_f16(
                ngram_layout,
                ngram_table.data(),
                &ctx,
                heads_per_ngram,
                hidden,
            )?
        }
    };
    gpu::write_buffer_bytes(&qwen4.ngram_emb, emb_row_offset as usize, &emb_f16);

    // --- GPU: key = norm_key(key_proj(emb)).view(C, H) ---
    encode_gemv_any(
        context,
        pass,
        weights,
        index,
        &name("key_proj.weight"),
        wide_dim,
        hidden,
        (&qwen4.ngram_emb, emb_row_offset),
        (&qwen4.ple_key, 0),
    )?;
    let norm_key_w = norm_view(weights, index, &name("norm_key.weight"), wide_dim)?;
    super::rms_norm_grouped(
        qwen4.norms_centered,
        context,
        pass,
        (&qwen4.ple_key, 0),
        norm_key_w,
        (&qwen4.ple_key, 0),
        hc_count as u32,
        hidden as u32,
        RMS_EPS,
    )
    .map_err(gpu_err)?;

    // value = value_proj(emb), NO norm -- shared across every stream.
    encode_gemv_any(
        context,
        pass,
        weights,
        index,
        &name("value_proj.weight"),
        hidden,
        hidden,
        (&qwen4.ngram_emb, emb_row_offset),
        (&qwen4.ple_value, 0),
    )?;

    // query = norm_query(hidden).view(C, H) -- reads the WIDE residual
    // directly; there is no query projection (the checkpoint's own tensor
    // list has key_proj and value_proj only).
    let norm_query_w = norm_view(weights, index, &name("norm_query.weight"), wide_dim)?;
    super::rms_norm_grouped(
        qwen4.norms_centered,
        context,
        pass,
        wide,
        norm_query_w,
        (&qwen4.ple_query, 0),
        hc_count as u32,
        hidden as u32,
        RMS_EPS,
    )
    .map_err(gpu_err)?;

    // gv = sigmoid(signed_sqrt((key . query) / sqrt(H))) * value
    gpu::encode_ple_gate(
        context,
        pass,
        (&qwen4.ple_key, 0),
        (&qwen4.ple_query, 0),
        (&qwen4.ple_value, 0),
        (&qwen4.ple_gv, 0),
        hc_count as u32,
        hidden as u32,
    )
    .map_err(gpu_err)?;

    // out = gv + silu(dilated_conv(norm_conv(gv))). The shared GDN decode
    // dispatch already applies SiLU to its convolution output; do not apply
    // it again here. The conv reads the NORMED gated value, then joins the
    // UN-normed `ple_gv` (`docs/QWEN4_PHASE0.md` item 4).
    let norm_conv_w = norm_view(weights, index, &name("norm_conv.weight"), wide_dim)?;
    super::rms_norm_grouped(
        qwen4.norms_centered,
        context,
        pass,
        (&qwen4.ple_gv, 0),
        norm_conv_w,
        (&qwen4.ple_conv_normed, 0),
        hc_count as u32,
        hidden as u32,
        RMS_EPS,
    )
    .map_err(gpu_err)?;

    let conv_shape = ple_conv_shape(wide_dim)?;
    let conv_w = norm_view(weights, index, &name("conv1d.weight"), wide_dim * 4)?;
    gpu::encode_gdn_conv_decode(
        context,
        pass,
        conv_shape,
        (&qwen4.ple_conv_tail, 0),
        (&qwen4.ple_conv_normed, 0),
        conv_w,
        (&qwen4.ple_conv_out, 0),
        // `dilation = ngram_size`, never the port's usual 1.
        // `ngram_context_len` is `ngram_size - 1` BY CONSTRUCTION
        // (`RealQwen4State::build`), so `+ 1` recovers `ngram_size`
        // directly -- unlike a derivation from `PLE_CONV_HISTORY`, which
        // is `(taps - 1) * dilation` and only coincides with `ngram_size`
        // through an unrelated factor (the exact trap
        // `RealQwen4State::ngram_context_len`'s own doc comment records
        // catching once already).
        (qwen4.ngram_context_len + 1) as u32,
    )
    .map_err(gpu_err)?;

    // hidden += gv + conv_out (both wide), a PLAIN add per the pseudocode
    // above -- the caller's residual (`wide`) is written in place.
    gpu::encode_residual_add(context, pass, wide, (&qwen4.ple_gv, 0), wide_dim as u32)
        .map_err(gpu_err)?;
    gpu::encode_residual_add(
        context,
        pass,
        wide,
        (&qwen4.ple_conv_out, 0),
        wide_dim as u32,
    )
    .map_err(gpu_err)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::dequantize_inline_row;

    #[test]
    fn inline_row_decoder_covers_every_listed_type() {
        for name in [
            "iq4_nl", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "f16", "bf16", "f32",
        ] {
            let row_type = model_io::ngram_inline_row_type(name).expect("listed");
            let head_dim = 160usize;
            let bytes = (head_dim as u64 / row_type.block_elements * row_type.block_bytes) as usize;
            let row = dequantize_inline_row(name, &vec![0u8; bytes], head_dim)
                .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            assert_eq!(row.len(), head_dim, "{name}");
        }
        assert!(dequantize_inline_row("q4_k", &[0u8; 144], 256).is_err());
    }

    /// Each row type decodes its own known bytes. A swapped arm (Q5_1 read
    /// as Q5_0, BF16 read as F16) gives finite wrong values, so the values
    /// are pinned rather than only the length.
    #[test]
    fn inline_rows_decode_to_their_types_values() {
        // Q8_0: f16 scale 0.5, then quants 0..32 -> 0.0, 0.5, 1.0, ...
        let mut q8 = 0x3800u16.to_le_bytes().to_vec();
        q8.extend((0..32).map(|i| i as u8));
        let row = dequantize_inline_row("q8_0", &q8, 32).unwrap();
        assert_eq!(row[0], 0.0);
        assert_eq!(row[3], 1.5);
        assert_eq!(row[31], 15.5);

        // Q5_1: d = 1.0, m = -16.0, every 5-bit quant 0 except value 0,
        // whose low nibble is 3 and whose high bit is set (3 + 16 = 19).
        let mut q51 = 0x3c00u16.to_le_bytes().to_vec(); // d
        q51.extend(0xcc00u16.to_le_bytes()); // m = -16.0
        q51.extend(1u32.to_le_bytes()); // qh: bit 0 -> value 0's high bit
        let mut qs = [0u8; 16];
        qs[0] = 3;
        q51.extend(qs);
        let row = dequantize_inline_row("q5_1", &q51, 32).unwrap();
        assert_eq!(row[0], 3.0, "19 * 1.0 - 16.0");
        assert_eq!(row[1], -16.0);
        // Read as Q5_0 the same bytes are a different layout; the arm must
        // not route there.
        assert_ne!(
            dequantize_inline_row("q5_0", &q51[..22], 32).unwrap()[0],
            row[0]
        );

        // BF16 1.5 is 0x3fc0; as F16 the same bits are ~1.94.
        let bf = 0x3fc0u16.to_le_bytes();
        assert_eq!(dequantize_inline_row("bf16", &bf, 1).unwrap(), vec![1.5]);
        assert_ne!(dequantize_inline_row("f16", &bf, 1).unwrap(), vec![1.5]);
    }
}
