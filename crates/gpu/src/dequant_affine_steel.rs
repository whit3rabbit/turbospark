//! The Steel prefill tile over the widths an OptiQ install stores besides
//! INT4: MLX affine at 5, 6 and 8 bits, and GGUF Q4_1
//! (`shaders/dequant_affine_steel.metal`, appended to the vendored shader).
//!
//! It rounds and reduces as [`crate::encode_dequant_int4_gemm_steel`] does,
//! so it is NOT bit-exact against the scalar kernels: prefill only, from a
//! family whose own quality gate covers these widths.

use metal::{FunctionConstantValues, MTLDataType};

use crate::bytes::u32_bytes;
use crate::context::{GpuError, MetalContext, PassEncoder};

static SOURCE: &str = concat!(
    include_str!("shaders/dequant_int4_steel.metal"),
    include_str!("shaders/dequant_affine_steel.metal")
);

/// The tile's rows, columns and depth.
const TILE: usize = 32;
const THREADS_PER_GROUP: u64 = 128;

/// How a matrix's codes, scales and biases are laid out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineSteelCodes {
    /// One little-endian run per row, with BF16 planes of one scale and one
    /// bias per `group_size` codes.
    Mlx {
        /// 5, 6 or 8.
        bits: u32,
        /// 64 or 128.
        group_size: usize,
        scales_offset: u64,
        biases_offset: u64,
    },
    /// 20-byte blocks of 32 codes, each with its own FP16 scale and bias.
    Q4_1,
}

/// One matrix addressed in place.
pub struct AffineSteelMatrix<'a> {
    pub buffer: &'a metal::Buffer,
    pub weights_offset: u64,
    pub rows: usize,
    pub cols: usize,
    pub codes: AffineSteelCodes,
}

/// Whether the tile serves `w`: whole 32-row output tiles, whole groups, and
/// a width it has a loader for.
pub fn affine_steel_supports(w: &AffineSteelMatrix<'_>) -> bool {
    let (group, known) = match w.codes {
        AffineSteelCodes::Mlx {
            bits, group_size, ..
        } => (
            group_size,
            matches!(bits, 5 | 6 | 8) && matches!(group_size, 64 | 128),
        ),
        AffineSteelCodes::Q4_1 => (TILE, true),
    };
    known
        && w.rows > 0
        && w.cols > 0
        && w.rows.is_multiple_of(TILE)
        && w.cols.is_multiple_of(group)
        && w.weights_offset.is_multiple_of(2)
        && i32::try_from(w.rows).is_ok()
        && i32::try_from(w.cols).is_ok()
}

/// `y[batch, rows] = x[batch, cols] * dequant(w)^T` on the matrix units, for
/// any positive `batch`. `x` and `y` are row-major FP16 views.
pub fn encode_dequant_affine_steel(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &AffineSteelMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    batch: usize,
) -> Result<(), GpuError> {
    assert!(
        affine_steel_supports(w),
        "{} x {} {:?} does not fit the Steel tile",
        w.rows,
        w.cols,
        w.codes
    );
    assert!(batch > 0, "an empty batch has nothing to multiply");
    let m = i32::try_from(batch).expect("batch fits i32") as u32;
    assert!(
        x.0.length() >= x.1 + (batch * w.cols * 2) as u64,
        "x is short"
    );
    assert!(
        y.0.length() >= y.1 + (batch * w.rows * 2) as u64,
        "y is short"
    );
    // Q4_1 reads no planes: bind the weights so the slots are not empty.
    let (bits, group, scales, biases) = match w.codes {
        AffineSteelCodes::Mlx {
            bits,
            group_size,
            scales_offset,
            biases_offset,
        } => (bits, group_size as u32, scales_offset, biases_offset),
        AffineSteelCodes::Q4_1 => (0, TILE as u32, w.weights_offset, w.weights_offset),
    };
    let values = FunctionConstantValues::new();
    let mut key = [0u8; 8];
    for (i, v) in [bits, group].iter().enumerate() {
        values.set_constant_value_at_index((v as *const u32).cast(), MTLDataType::UInt, i as u64);
        key[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let pipeline = context.pipeline(SOURCE, "dequant_affine_steel_32_32_32", &values, &key)?;
    let (k, n) = (w.cols as u32, w.rows as u32);
    pass.encode_threadgroups_3d(
        &pipeline,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, scales),
            (w.buffer, 2, biases),
            (x.0, 3, x.1),
            (y.0, 4, y.1),
        ],
        &[(u32_bytes(&k), 5), (u32_bytes(&n), 6), (u32_bytes(&m), 7)],
        ((w.rows / TILE) as u64, batch.div_ceil(TILE) as u64, 1),
        (THREADS_PER_GROUP, 1, 1),
    );
    Ok(())
}
