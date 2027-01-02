//! A LoRA delta applied at run time: `y += scale * B (A x)` beside a frozen
//! quantized matrix, which cannot hold the sum in its own 4-bit codes.
//!
//! Activations are FP16 in and out. The factors are BF16 and both products
//! accumulate in FP32 (`encode_dense_bf16_steel`), so the only rounding of the
//! delta itself is the factors' own.

use metal::FunctionConstantValues;

use crate::bytes::u32_bytes;
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::dense_bf16_steel::{encode_dense_bf16_steel, DenseTile};

pub(crate) static SOURCE: &str = include_str!("shaders/lora.metal");
const THREADS_PER_GROUP: u64 = 256;
const TILE: DenseTile = DenseTile::M64N64;

/// One matrix's factors: `a` is `[rank, cols]` and `b` is `[rows, rank]`,
/// both BF16 and row-major, as `(buffer, byte offset)`.
#[derive(Clone, Copy)]
pub struct LoraFactors<'a> {
    pub a: (&'a metal::Buffer, u64),
    pub b: (&'a metal::Buffer, u64),
    pub rank: usize,
    pub rows: usize,
    pub cols: usize,
}

impl LoraFactors<'_> {
    /// Whether the Steel tile runs both products (each steps its reduction
    /// dimension 16 at a time).
    pub fn supported(rank: usize, rows: usize, cols: usize) -> bool {
        rows > 0 && TILE.supports(rank) && TILE.supports(cols)
    }
}

/// FP32 rows between the two products, for up to `batch` rows of any matrix
/// within the given bounds.
pub struct LoraScratch {
    x: metal::Buffer,
    low: metal::Buffer,
    delta: metal::Buffer,
}

impl LoraScratch {
    pub fn new(
        context: &MetalContext,
        batch: usize,
        rank: usize,
        max_rows: usize,
        max_cols: usize,
    ) -> Self {
        let floats = |n: usize| context.new_output_buffer((n * batch * 4) as u64);
        Self {
            x: floats(max_cols),
            low: floats(rank),
            delta: floats(max_rows),
        }
    }
}

/// `y[m] += scale * B (A x[m])` for `batch` contiguous FP16 rows.
#[allow(clippy::too_many_arguments)]
pub fn encode_lora_delta(
    context: &mut MetalContext,
    pass: &PassEncoder,
    f: LoraFactors<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    scratch: &LoraScratch,
    batch: usize,
    scale: f32,
) -> Result<(), GpuError> {
    let bytes = |n: usize, width: usize| (n * batch * width) as u64;
    if batch == 0
        || !LoraFactors::supported(f.rank, f.rows, f.cols)
        || x.0.length() < x.1 + bytes(f.cols, 2)
        || y.0.length() < y.1 + bytes(f.rows, 2)
        || scratch.x.length() < bytes(f.cols, 4)
        || scratch.low.length() < bytes(f.rank, 4)
        || scratch.delta.length() < bytes(f.rows, 4)
    {
        return Err(GpuError::InvalidInput(format!(
            "lora: {batch} rows of a rank {} delta on {} x {} do not fit",
            f.rank, f.rows, f.cols
        )));
    }
    let elementwise = |context: &mut MetalContext,
                       name: &'static str,
                       buffers: &[(&metal::Buffer, u64, u64)],
                       n: usize,
                       extra: &[(&[u8], u64)]|
     -> Result<(), GpuError> {
        let count = u32::try_from(n * batch)
            .map_err(|_| GpuError::InvalidInput("lora: the batch is too large".into()))?;
        let pipeline = context.pipeline(SOURCE, name, &FunctionConstantValues::new(), b"")?;
        let mut constants = vec![(u32_bytes(&count), 2)];
        constants.extend_from_slice(extra);
        pass.encode_threads_3d(
            &pipeline,
            buffers,
            &constants,
            (
                u64::from(count).div_ceil(THREADS_PER_GROUP) * THREADS_PER_GROUP,
                1,
                1,
            ),
            (THREADS_PER_GROUP, 1, 1),
        );
        Ok(())
    };
    elementwise(
        context,
        "lora_widen_fp16",
        &[(x.0, 0, x.1), (&scratch.x, 1, 0)],
        f.cols,
        &[],
    )?;
    encode_dense_bf16_steel(
        context,
        pass,
        f.a,
        (&scratch.x, 0),
        (&scratch.low, 0),
        batch,
        f.rank,
        f.cols,
        TILE,
    )?;
    encode_dense_bf16_steel(
        context,
        pass,
        f.b,
        (&scratch.low, 0),
        (&scratch.delta, 0),
        batch,
        f.rows,
        f.rank,
        TILE,
    )?;
    elementwise(
        context,
        "lora_add_scaled",
        &[(y.0, 0, y.1), (&scratch.delta, 1, 0)],
        f.rows,
        &[(&scale.to_le_bytes(), 3)],
    )
}
