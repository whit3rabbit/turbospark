//! Host-side dispatch for `shaders/kv_quantize_tq.metal`: quantizes M rows
//! of FP16 K or V into TurboQuant's packed format. One dispatch handles
//! both the K and V side of a commit -- callers make two calls, one per
//! side, each with that side's own [`crate::TqSideTables`].

use crate::attention_decode::MAX_DECODE_ATTENTION_HEAD_DIM;
use crate::bytes::u32_bytes;
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::kv_quant_tables::TqSideTables;

const SOURCE: &str = include_str!("shaders/kv_quantize_tq.metal");
const THREADS_PER_GROUP: u64 = 256;

/// Quantizes `rows` rows of `num_kv_heads` heads each from `src` (FP16,
/// `head_dim` elements per head, `source_row_stride_elems` elements
/// between one row's start and the next -- i.e. `num_kv_heads * head_dim`
/// for a tightly packed staging buffer) into `dst`, one packed row per
/// (row, kv_head): `[1 + packed_words]` `u32` words, word 0 the row's
/// `f32` norm bit pattern.
///
/// `dst` must be laid out `[rows, num_kv_heads, 1 + packed_words]` and the
/// caller writes it at the RIGHT physical offset for the cache's own
/// addressing (a full-attention layer's capacity equals `max_context`, so
/// `validate_range` on the caller's `KvCacheManager` already forbids a
/// wraparound write here — this dispatch itself has no notion of a ring).
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_quantize_tq(
    context: &mut MetalContext,
    pass: &PassEncoder,
    src: (&metal::Buffer, u64),
    source_row_stride_elems: u32,
    dst: (&metal::Buffer, u64),
    tables: &TqSideTables,
    head_dim: u32,
    num_kv_heads: u32,
    rows: u32,
) -> Result<(), GpuError> {
    assert!(head_dim <= MAX_DECODE_ATTENTION_HEAD_DIM);
    assert_eq!(tables.dim, head_dim as usize);
    let packed_words = model_io::tq_packed_words(head_dim as i64, tables.bits) as u32;
    let levels_minus_one = tables.levels.saturating_sub(1);
    let bits = tables.bits as u32;
    let constants = metal::FunctionConstantValues::new();
    let mut key: &[u8] = &[];
    let mut buffers = vec![
        (src.0, 0, src.1),
        (dst.0, 1, dst.1),
        (&tables.signs, 2, 0),
        (&tables.midpoints, 3, 0),
    ];
    if tables.corrects_norm {
        constants.set_constant_value_at_index(
            (&true as *const bool).cast(),
            metal::MTLDataType::Bool,
            85,
        );
        key = &[1];
        buffers.push((&tables.codebook, 10, 0));
    }
    let pipeline = context.pipeline(SOURCE, "kv_quantize_tq", &constants, key)?;
    pass.encode_threadgroups(
        &pipeline,
        &buffers,
        &[
            (u32_bytes(&head_dim), 4),
            (u32_bytes(&num_kv_heads), 5),
            (u32_bytes(&bits), 6),
            (u32_bytes(&packed_words), 7),
            (u32_bytes(&source_row_stride_elems), 8),
            (u32_bytes(&levels_minus_one), 9),
        ],
        (rows * num_kv_heads) as u64,
        THREADS_PER_GROUP,
    );
    Ok(())
}

const UNPACK_SOURCE: &str = include_str!("shaders/kv_dequantize_tq.metal");
/// Eight simdgroups of 32, each decoding `kTqDeqRun` (row, kv_head) pairs.
const UNPACK_THREADS_PER_GROUP: u64 = 256;
const UNPACK_PAIRS_PER_GROUP: u32 = 8 * 4;

/// The K projection bias packed rows left out, and the angle rows that place
/// it at each position (`KvCacheManager::key_angle_slot`).
///
/// `bias` is BF16 `[num_kv_heads, head_dim]`; `angles` is FP16
/// `[seq_len, head_dim]`, each row the flow's own RoPE applied to a vector of
/// ones in the lower half and zeros in the upper, so `[cos.., sin..]`.
#[derive(Clone, Copy)]
pub struct TqKeyBias<'a> {
    pub bias: (&'a metal::Buffer, u64),
    pub angles: (&'a metal::Buffer, u64),
}

/// The rows [`encode_kv_unpack_rows`] reads: `first` is the row of `buffer`
/// that holds the destination's first row.
#[derive(Clone, Copy)]
pub struct KvRowSource<'a> {
    pub buffer: &'a metal::Buffer,
    pub first: u32,
    /// The codec of packed rows ([`encode_kv_quantize_tq`]'s layout), or
    /// `None` for FP16 `[rows, num_kv_heads, head_dim]`.
    pub packed: Option<&'a TqSideTables>,
}

/// Writes `rows` rows of `source` into `dst` at `first_row`, as FP16
/// `[seq, num_kv_heads, head_dim]`, decoding packed ones.
///
/// `key_bias` adds back the projection bias a split K row left out
/// ([`model_io::splits_key_bias`]); its angle rows are indexed by the
/// destination row.
#[allow(clippy::too_many_arguments)]
pub fn encode_kv_unpack_rows(
    context: &mut MetalContext,
    pass: &PassEncoder,
    source: KvRowSource<'_>,
    dst: &metal::Buffer,
    head_dim: u32,
    num_kv_heads: u32,
    first_row: u32,
    rows: u32,
    key_bias: Option<TqKeyBias<'_>>,
) -> Result<(), GpuError> {
    assert!(model_io::rht_supported(i64::from(head_dim)));
    if rows == 0 {
        return Ok(());
    }
    let dense = u64::from(num_kv_heads) * u64::from(head_dim) * 2;
    let (bits, source_row) = match source.packed {
        Some(tables) => {
            assert_eq!(tables.dim, head_dim as usize);
            let row =
                model_io::tq_row_bytes(i64::from(num_kv_heads), i64::from(head_dim), tables.bits);
            (u32::from(tables.bits), row)
        }
        None => (16, dense),
    };
    let end = u64::from(first_row) + u64::from(rows);
    let source_end = u64::from(source.first) + u64::from(rows);
    assert!(
        source.buffer.length() >= source_end * source_row,
        "source rows out of range"
    );
    assert!(dst.length() >= end * dense, "unpacked rows out of range");

    let pairs = rows * num_kv_heads;
    let split = key_bias.is_some();
    let constants = metal::FunctionConstantValues::new();
    for (value, index) in [(head_dim, 82), (bits, 83)] {
        constants.set_constant_value_at_index(
            (&value as *const u32).cast(),
            metal::MTLDataType::UInt,
            index,
        );
    }
    constants.set_constant_value_at_index(
        (&split as *const bool).cast(),
        metal::MTLDataType::Bool,
        84,
    );
    let mut key = Vec::with_capacity(9);
    key.extend_from_slice(&head_dim.to_le_bytes());
    key.extend_from_slice(&bits.to_le_bytes());
    key.push(u8::from(split));
    let pipeline = context.pipeline(UNPACK_SOURCE, "kv_dequantize_tq", &constants, &key)?;

    let mut buffers = vec![(source.buffer, 0, 0), (dst, 1, 0)];
    if let Some(tables) = source.packed {
        buffers.push((&tables.signs, 2, 0));
        buffers.push((&tables.codebook, 3, 0));
    }
    if let Some(split) = key_bias {
        let row_bytes = u64::from(head_dim) * 2;
        assert!(split.bias.0.length() >= split.bias.1 + dense);
        assert!(split.angles.0.length() >= split.angles.1 + end * row_bytes);
        buffers.push((split.bias.0, 6, split.bias.1));
        buffers.push((split.angles.0, 7, split.angles.1));
    }
    pass.encode_threadgroups(
        &pipeline,
        &buffers,
        &[
            (u32_bytes(&first_row), 4),
            (u32_bytes(&num_kv_heads), 5),
            (u32_bytes(&pairs), 8),
            (u32_bytes(&source.first), 9),
        ],
        u64::from(pairs.div_ceil(UNPACK_PAIRS_PER_GROUP)),
        UNPACK_THREADS_PER_GROUP,
    );
    Ok(())
}
