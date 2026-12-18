//! INT4 GEMM on Metal 4 tensor ops (`matmul2d`), the path M5-class GPUs
//! run on their per-core matrix units. Design and gate:
//! `docs/designs/tensor-ops.md`.
//!
//! **Opt-in and unmeasured where it matters.** It is correct on M4 (where
//! `matmul2d` runs as shader code) but no M5 has run it, so no default
//! takes it. Same operands as Steel (FP32 dequant rounded to an FP16
//! operand, FP32 accumulation), different reduction order: prefill only,
//! from a caller that already accepted Steel's rounding.
//!
//! The shader needs the Metal 4 language. `build.rs` precompiles every
//! static named `SOURCE` or `*_SOURCE` at `-std=metal3.1`, so this one is
//! named [`TENSOR_OPS_MSL`] to stay out of that inventory. On an OS that
//! cannot compile it the runtime compile fails once, [`tensorop_available`]
//! remembers that for the process, and callers keep their current kernel.

use std::sync::atomic::{AtomicU8, Ordering};

use metal::FunctionConstantValues;

use crate::bytes::u32_bytes;
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::dequant_int4_gemv::Int4ResidentMatrix;

/// Not `SOURCE`: see the module docs.
static TENSOR_OPS_MSL: &str = include_str!("shaders/dequant_int4_tensorop.metal");
const FUNCTION: &str = "dequant_int4_tensorop_32_32";
const THREADS_PER_GROUP: u64 = 128;
const TILE_M: usize = 32;
const TILE_N: usize = 32;
const GROUP_SIZE: usize = 64;

const UNKNOWN: u8 = 0;
const AVAILABLE: u8 = 1;
const UNAVAILABLE: u8 = 2;
/// One device per process in this engine, so one answer per process.
static STATE: AtomicU8 = AtomicU8::new(UNKNOWN);

/// Whether the tensor-op pipeline builds on this device and OS. The first
/// call compiles it (the pipeline cache keeps the result); a failure is
/// reported once on stderr and cached, so later calls cost an atomic load.
pub fn tensorop_available(context: &mut MetalContext) -> bool {
    match STATE.load(Ordering::Acquire) {
        AVAILABLE => return true,
        UNAVAILABLE => return false,
        _ => {}
    }
    let ok = match context.pipeline(
        TENSOR_OPS_MSL,
        FUNCTION,
        &FunctionConstantValues::new(),
        &[],
    ) {
        Ok(_) => true,
        Err(err) => {
            eprintln!("tensor-op INT4 GEMM unavailable, keeping the current kernel: {err}");
            false
        }
    };
    STATE.store(if ok { AVAILABLE } else { UNAVAILABLE }, Ordering::Release);
    ok
}

/// Whether `w` fits the kernel: whole 64-wide quantization groups of input
/// and shapes that fit `i32`. Any output row count (the last tile is masked).
pub fn tensorop_supports(w: &Int4ResidentMatrix<'_>) -> bool {
    w.rows > 0
        && w.cols > 0
        && w.cols % GROUP_SIZE == 0
        && i32::try_from(w.rows).is_ok()
        && i32::try_from(w.cols).is_ok()
}

/// `y[batch, rows] = x[batch, cols] * dequant(w)^T` through `matmul2d`.
/// `x` and `y` are row-major FP16 `(buffer, byte offset)` views; `batch` is
/// any positive count. Call [`tensorop_available`] first: this returns the
/// compile error otherwise.
pub fn encode_dequant_int4_gemm_tensorop(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &Int4ResidentMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    batch: usize,
) -> Result<(), GpuError> {
    assert!(
        tensorop_supports(w),
        "{} x {} does not fit the tensor-op kernel",
        w.rows,
        w.cols
    );
    assert!(batch > 0, "an empty batch has nothing to multiply");
    let batch_i32 = i32::try_from(batch).expect("batch fits i32");
    assert!(
        x.0.length() >= x.1 + (batch * w.cols * 2) as u64,
        "x holds fewer than {batch} rows of {} halfs",
        w.cols
    );
    assert!(
        y.0.length() >= y.1 + (batch * w.rows * 2) as u64,
        "y holds fewer than {batch} rows of {} halfs",
        w.rows
    );
    let (k, n, m) = (w.cols as u32, w.rows as u32, batch_i32 as u32);
    let pipeline = context.pipeline(
        TENSOR_OPS_MSL,
        FUNCTION,
        &FunctionConstantValues::new(),
        &[],
    )?;
    pass.encode_threadgroups_3d(
        &pipeline,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, w.scales_offset),
            (w.buffer, 2, w.biases_offset),
            (x.0, 3, x.1),
            (y.0, 4, y.1),
        ],
        &[(u32_bytes(&k), 5), (u32_bytes(&n), 6), (u32_bytes(&m), 7)],
        (
            w.rows.div_ceil(TILE_N) as u64,
            batch.div_ceil(TILE_M) as u64,
            1,
        ),
        (THREADS_PER_GROUP, 1, 1),
    );
    Ok(())
}
