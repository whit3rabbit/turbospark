//! Host-side dispatch for the GATELESS MXFP4 expert pair (`mistral_large5`):
//! `up` then clamped squared ReLU, and a `down` sum over the checkpoint's own
//! `top_k` (10) rather than this module's fixed eight slots.
//!
//! No function constants, so both pipeline keys are empty.

use metal::FunctionConstantValues;

use super::{ROWS_PER_THREADGROUP, SOURCE, THREADS_PER_GROUP};
use crate::bytes::{f32_bytes, u32_bytes};
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::moe_decode::{MoeExpertOffsets, RoutedBlobsBuffer, MAX_STREAMED_EXPERTS};
use crate::moe_gguf::MXFP4_BLOCK_ELEMS;

fn check(width: u32, what: &str, top_k: u32) -> Result<(), GpuError> {
    if width == 0 || width as usize % MXFP4_BLOCK_ELEMS != 0 {
        return Err(GpuError::InvalidInput(format!(
            "MXFP4 {what} width {width} must be a positive multiple of {MXFP4_BLOCK_ELEMS}"
        )));
    }
    if top_k == 0 || top_k as usize > MAX_STREAMED_EXPERTS {
        return Err(GpuError::InvalidInput(format!(
            "top_k {top_k} is outside 1..={MAX_STREAMED_EXPERTS}"
        )));
    }
    Ok(())
}

/// `acts[slot * f_dim + f] = crelu2(up_f(x))` for each of `top_k` slots.
/// Only `offsets.up_w` is read. `x` holds `d_dim` halfs.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_phase1_mxfp4_crelu2(
    context: &mut MetalContext,
    pass: &PassEncoder,
    routed: &RoutedBlobsBuffer,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    clamp: f32,
) -> Result<(), GpuError> {
    check(d_dim, "up", top_k)?;
    if !(clamp.is_finite() && clamp > 0.0) {
        return Err(GpuError::InvalidInput(format!(
            "crelu2 clamp {clamp} must be positive and finite"
        )));
    }
    let rows = top_k
        .checked_mul(f_dim)
        .ok_or_else(|| GpuError::InvalidInput("moe phase1 top_k * f_dim overflows u32".into()))?;
    let pipeline = context.pipeline(
        SOURCE,
        "moe_phase1_up_crelu2_mxfp4",
        &FunctionConstantValues::new(),
        b"",
    )?;
    pass.encode_threadgroups(
        &pipeline,
        &[(routed.buffer(), 0, 0), (x.0, 2, x.1), (acts.0, 3, acts.1)],
        &[
            (&offsets.bytes(), 1),
            (u32_bytes(&d_dim), 4),
            (u32_bytes(&f_dim), 5),
            (u32_bytes(&top_k), 6),
            (f32_bytes(&clamp), 7),
        ],
        u64::from(rows).div_ceil(ROWS_PER_THREADGROUP),
        THREADS_PER_GROUP,
    );
    Ok(())
}

/// `y[d] = sum_slot routing_w[slot] * down_d(acts[slot])` over exactly the
/// first `top_k` slots, in slot order (slot order is reduction order). Only
/// `offsets.down_w` is read.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_phase2_mxfp4_sum(
    context: &mut MetalContext,
    pass: &PassEncoder,
    routed: &RoutedBlobsBuffer,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    routing_w: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
) -> Result<(), GpuError> {
    check(f_dim, "down", top_k)?;
    let pipeline = context.pipeline(
        SOURCE,
        "moe_phase2_down_sum_mxfp4",
        &FunctionConstantValues::new(),
        b"",
    )?;
    pass.encode_threadgroups(
        &pipeline,
        &[
            (routed.buffer(), 0, 0),
            (acts.0, 2, acts.1),
            (routing_w.0, 3, routing_w.1),
            (y.0, 4, y.1),
        ],
        &[(&offsets.bytes(), 1), (u32_bytes(&f_dim), 5)],
        u64::from(d_dim),
        u64::from(top_k) * 32,
    );
    Ok(())
}
