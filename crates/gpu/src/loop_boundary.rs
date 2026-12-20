//! Host side of `shaders/loop_boundary.metal`: the state update in front of
//! every visit of a looped layer range. One caller, the ACE Music V1 Flash
//! language model (`crates/runtime/src/families/qwen/looped.rs`).

use metal::FunctionConstantValues;

use crate::bytes::{f32_bytes, u32_bytes};
use crate::context::{GpuError, MetalContext, PassEncoder};

static SOURCE: &str = include_str!("shaders/loop_boundary.metal");

/// `kLoopThreads` in the shader.
const THREADS_PER_GROUP: u64 = 256;

/// The buffers of one boundary, every one starting at row 0.
pub struct LoopBoundary<'a> {
    /// FP16 `[rows, hidden]`, the stream, updated in place.
    pub x: &'a metal::Buffer,
    /// FP16 `[rows, hidden]`, the projected stream. Read on the first visit.
    pub projected: &'a metal::Buffer,
    /// FP32 `[rows, hidden]`: written by the first visit, read by the others.
    pub write: &'a metal::Buffer,
    /// FP32 `[rows, hidden]`: each row's starting state. Read on the first
    /// visit.
    pub initial: &'a metal::Buffer,
    /// FP32 `[hidden]`.
    pub scale: &'a metal::Buffer,
    /// FP32 `[hidden]`.
    pub decay: &'a metal::Buffer,
}

/// Encodes one boundary over `rows` rows.
pub fn encode_loop_boundary(
    context: &mut MetalContext,
    pass: &PassEncoder,
    b: &LoopBoundary<'_>,
    rows: usize,
    hidden: usize,
    first: bool,
    eps: f32,
) -> Result<(), GpuError> {
    let cells = (rows * hidden) as u64;
    let fits = rows > 0
        && hidden > 0
        && b.x.length() >= cells * 2
        && b.projected.length() >= cells * 2
        && b.write.length() >= cells * 4
        && b.initial.length() >= cells * 4
        && b.scale.length() >= hidden as u64 * 4
        && b.decay.length() >= hidden as u64 * 4;
    if !fits {
        return Err(GpuError::InvalidInput(format!(
            "loop boundary: buffers do not hold {rows} rows of {hidden}"
        )));
    }
    let pipeline =
        context.pipeline(SOURCE, "loop_boundary", &FunctionConstantValues::new(), b"")?;
    pass.encode_threadgroups(
        &pipeline,
        &[
            (b.x, 0, 0),
            (b.projected, 1, 0),
            (b.write, 2, 0),
            (b.initial, 3, 0),
            (b.scale, 4, 0),
            (b.decay, 5, 0),
        ],
        &[
            (u32_bytes(&(hidden as u32)), 6),
            (u32_bytes(&u32::from(first)), 7),
            (f32_bytes(&eps), 8),
        ],
        rows as u64,
        THREADS_PER_GROUP,
    );
    Ok(())
}
