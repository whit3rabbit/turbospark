//! MLX affine matrices at 3, 5 or 6 bits, read at their own width by
//! `shaders/dequant_affine_bits.metal`: the decode GEMV and the M-row pass
//! are one kernel, so a batched row is bit-identical to its one-row result
//! (`tests/dequant_affine_bits_parity.rs`).
//!
//! The alternative is the lossless INT4 / INT8 rewrite an install stored
//! before these existed (`reexpressed_affine_bits` in `crates/repack`).
//! `tests/affine_native_width_bench.rs` times one against the other; 3 bits
//! is here for that comparison and no install stores it
//! (`docs/BATCHED_PREFILL.md`).

use metal::{FunctionConstantValues, MTLDataType};

use crate::context::{GpuError, MetalContext, PassEncoder};

const SOURCE: &str = include_str!("shaders/dequant_affine_bits.metal");
const SIMDGROUPS_PER_THREADGROUP: usize = 8;
const THREADS_PER_GROUP: u64 = 256;
/// The shader's `kAffbMaxBatch`, the other batched kernels' cap.
const MAX_BATCH: usize = crate::MAX_BATCH_ROWS;
/// The shader's `kAffbMaxRows`.
const MAX_ROW_BLOCK: usize = 4;

/// One matrix addressed in place: `rows * cols * bits / 8` code bytes, then
/// BF16 planes of `rows * cols / group_size` values each.
pub struct AffineBitsMatrix<'a> {
    pub buffer: &'a metal::Buffer,
    pub weights_offset: u64,
    pub scales_offset: u64,
    pub biases_offset: u64,
    pub rows: usize,
    pub cols: usize,
    /// 3, 5 or 6.
    pub bits: u32,
    /// 64 or 128.
    pub group_size: usize,
}

/// Output rows per SIMD group at a batch width, a throughput choice only:
/// every value is bit-exact. Measured at batch 1, 2, 4, 8 and 16 on an M4 Max
/// (`tests/affine_native_width_bench.rs`); the widths between take the
/// neighbour's choice. One row past batch 2 is the worst choice there is.
fn best_row_block(batch: usize) -> usize {
    match batch {
        0..=2 => 1,
        3..=7 => 2,
        _ => MAX_ROW_BLOCK,
    }
}

/// `y[b, m] = sum_n W[m, n] * x[b, n]` for `batch` rows of `x`, both
/// token-major FP16. `batch` 1 is the decode GEMV.
pub fn encode_dequant_affine_bits_resident(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &AffineBitsMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    batch: usize,
) -> Result<(), GpuError> {
    encode_dequant_affine_bits_resident_blocked(
        context,
        pass,
        w,
        x,
        y,
        batch,
        best_row_block(batch),
    )
}

/// [`encode_dequant_affine_bits_resident`] at a chosen row block (1 to 4).
pub fn encode_dequant_affine_bits_resident_blocked(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &AffineBitsMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    batch: usize,
    row_block: usize,
) -> Result<(), GpuError> {
    assert!(matches!(w.bits, 3 | 5 | 6), "no kernel at {} bits", w.bits);
    assert!(
        matches!(w.group_size, 64 | 128),
        "no kernel at group {}",
        w.group_size
    );
    assert!(w.rows > 0 && w.cols > 0);
    assert_eq!(w.cols % w.group_size, 0, "N must be whole groups");
    assert!(
        (1..=MAX_BATCH).contains(&batch),
        "batch {batch} outside 1..={MAX_BATCH}"
    );
    assert!(
        (1..=MAX_ROW_BLOCK).contains(&row_block),
        "row_block {row_block} outside 1..={MAX_ROW_BLOCK}"
    );
    // Baked values and key come from one list: a shape missing from the key
    // would serve another shape's pipeline.
    let shape = [
        w.bits,
        w.group_size as u32,
        w.rows as u32,
        w.cols as u32,
        batch as u32,
        row_block as u32,
    ];
    let values = FunctionConstantValues::new();
    let mut key = [0u8; 24];
    for (i, v) in shape.iter().enumerate() {
        values.set_constant_value_at_index((v as *const u32).cast(), MTLDataType::UInt, i as u64);
        key[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let pipeline = context.pipeline(SOURCE, "dequant_affine_bits_simd", &values, &key)?;
    pass.encode_threadgroups(
        &pipeline,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, w.scales_offset),
            (w.buffer, 2, w.biases_offset),
            (x.0, 3, x.1),
            (y.0, 4, y.1),
        ],
        &[],
        w.rows.div_ceil(SIMDGROUPS_PER_THREADGROUP * row_block) as u64,
        THREADS_PER_GROUP,
    );
    Ok(())
}
