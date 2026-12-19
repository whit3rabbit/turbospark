//! Chunked prefill for `mistral_large5`'s latent MoE
//! (`shaders/moe_prefill_grouped_mxfp4.metal`): the gateless MXFP4 pair with
//! routes grouped by expert, its rank-order sum, and the INT8 router over many
//! rows. Each is bit-identical to the decode kernel it stands in for
//! (`tests/mistral5_prefill_parity.rs`).
//!
//! The argument buffer, the chunk type and the grouping are the K-quant
//! pair's ([`crate::moe_prefill_grouped_gguf`]).
//!
//! No function constants, so every pipeline key is empty.

use metal::FunctionConstantValues;

use crate::bytes::{f32_bytes, u32_bytes};
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::dequant_int8_gemv::Int8ResidentMatrix;
use crate::moe_decode::MoeExpertOffsets;
use crate::moe_gguf::MXFP4_BLOCK_ELEMS;
use crate::moe_prefill_batch::MoePrefillRoute;
use crate::moe_prefill_grouped_gguf::{group_routes_with, MoeGroupChunk, RoutedBlobsGroupedBuffer};

const SOURCE: &str = concat!(
    include_str!("shaders/moe.metal"),
    include_str!("shaders/dequant_q4_k.metal"),
    include_str!("shaders/dequant_q5_k.metal"),
    include_str!("shaders/dequant_q6_k.metal"),
    include_str!("shaders/dequant_iq_lowbit_tables.metal"),
    include_str!("shaders/dequant_iq.metal"),
    include_str!("shaders/moe_gguf.metal"),
    include_str!("shaders/moe_prefill_batch.metal"),
    include_str!("shaders/moe_prefill_batch_gguf.metal"),
    include_str!("shaders/moe_prefill_grouped_gguf.metal"),
    include_str!("shaders/moe_prefill_grouped_mxfp4.metal")
);

/// `kGroupedMxfp4Pairs` in the shader: the most pairs one SIMD group carries.
pub const GROUPED_MXFP4_PAIRS: usize = 16;
/// `kRouterMaxRows` in the shader.
pub const ROUTER_INT8_MAX_ROWS: usize = 16;

const ROWS_PER_THREADGROUP: u64 = 8;
const THREADS: (u64, u64, u64) = (256, 1, 1);

fn pipeline(
    context: &mut MetalContext,
    name: &'static str,
) -> Result<metal::ComputePipelineState, GpuError> {
    context.pipeline(SOURCE, name, &FunctionConstantValues::new(), b"")
}

fn check(width: u32, what: &str, top_k: u32) -> Result<(), GpuError> {
    if width == 0 || width as usize % MXFP4_BLOCK_ELEMS != 0 || top_k == 0 {
        return Err(GpuError::InvalidInput(format!(
            "grouped MXFP4 {what} width {width} must be a positive multiple of \
             {MXFP4_BLOCK_ELEMS}, and top_k {top_k} positive"
        )));
    }
    Ok(())
}

/// Pairs the compiled kernels carry: a chunk runs the narrowest that holds it.
const WIDTHS: [(u32, &str, &str); 5] = [
    (
        1,
        "moe_prefill_grouped_up_crelu2_mxfp4_n1",
        "moe_prefill_grouped_down_mxfp4_n1",
    ),
    (
        2,
        "moe_prefill_grouped_up_crelu2_mxfp4_n2",
        "moe_prefill_grouped_down_mxfp4_n2",
    ),
    (
        4,
        "moe_prefill_grouped_up_crelu2_mxfp4_n4",
        "moe_prefill_grouped_down_mxfp4_n4",
    ),
    (
        8,
        "moe_prefill_grouped_up_crelu2_mxfp4_n8",
        "moe_prefill_grouped_down_mxfp4_n8",
    ),
    (
        16,
        "moe_prefill_grouped_up_crelu2_mxfp4_n16",
        "moe_prefill_grouped_down_mxfp4_n16",
    ),
];

/// [`crate::group_routes_with`] for this pair: chunks ordered by the width
/// they run at, which is what lets one dispatch cover each width.
pub fn group_mxfp4_routes(
    routes: &[MoePrefillRoute],
    top_k: u32,
) -> (Vec<MoeGroupChunk>, Vec<u32>) {
    let (mut chunks, pairs) = group_routes_with(routes, top_k, GROUPED_MXFP4_PAIRS);
    chunks.sort_by_key(|c| c.count.next_power_of_two());
    (chunks, pairs)
}

/// The work one grouped dispatch covers. `pairs[i]` is `row * top_k + rank`
/// within `x`'s rows, and the chunks' `start` counts from `pairs`' own
/// offset. Every chunk's `binding` must be bound in `routed`. `chunks` is what
/// [`group_mxfp4_routes`] returned, whose bytes are already in `chunk_buffer`.
#[derive(Clone, Copy)]
pub struct Mxfp4Groups<'a> {
    pub routed: &'a RoutedBlobsGroupedBuffer,
    pub chunks: &'a [MoeGroupChunk],
    pub chunk_buffer: (&'a metal::Buffer, u64),
    pub pairs: (&'a metal::Buffer, u64),
    pub top_k: u32,
}

impl Mxfp4Groups<'_> {
    /// `(up kernel, down kernel, first chunk, chunks)` per width in use.
    fn runs(&self) -> Result<Vec<(&'static str, &'static str, u64, u64)>, GpuError> {
        let mut runs = Vec::new();
        let mut first = 0;
        for (width, up, down) in WIDTHS {
            let n = self.chunks[first..]
                .iter()
                .take_while(|c| c.count.next_power_of_two() == width)
                .count();
            if n > 0 {
                runs.push((up, down, first as u64, n as u64));
            }
            first += n;
        }
        if first != self.chunks.len() {
            return Err(GpuError::InvalidInput(format!(
                "grouped MXFP4 chunk {first} holds {} pairs: chunks must be ordered by width, \
                 1..={GROUPED_MXFP4_PAIRS} pairs each",
                self.chunks[first].count
            )));
        }
        Ok(runs)
    }
}

/// `acts[i * f_dim + f] = crelu2(up_f(x[pairs[i] / top_k]))`, by position `i`
/// in the pair list.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_phase1_mxfp4_crelu2(
    context: &mut MetalContext,
    pass: &PassEncoder,
    groups: Mxfp4Groups<'_>,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    d_dim: u32,
    f_dim: u32,
    clamp: f32,
) -> Result<(), GpuError> {
    check(d_dim, "up", groups.top_k)?;
    if !(clamp.is_finite() && clamp > 0.0) {
        return Err(GpuError::InvalidInput(format!(
            "crelu2 clamp {clamp} must be positive and finite"
        )));
    }
    let stride = MoeGroupChunk::STRIDE_BYTES as u64;
    for (up, _, first, count) in groups.runs()? {
        let p = pipeline(context, up)?;
        pass.encode_threadgroups_3d(
            &p,
            &[
                (groups.routed.buffer(), 0, 0),
                (x.0, 2, x.1),
                (acts.0, 3, acts.1),
                (
                    groups.chunk_buffer.0,
                    8,
                    groups.chunk_buffer.1 + first * stride,
                ),
                (groups.pairs.0, 9, groups.pairs.1),
            ],
            &[
                (&offsets.bytes(), 1),
                (u32_bytes(&d_dim), 4),
                (u32_bytes(&f_dim), 5),
                (u32_bytes(&groups.top_k), 6),
                (f32_bytes(&clamp), 7),
            ],
            (u64::from(f_dim).div_ceil(ROWS_PER_THREADGROUP), count, 1),
            THREADS,
        );
    }
    Ok(())
}

/// `terms[pair * d_dim + d] = routing_w[pair] * down_d(acts[i])`, FP32, for
/// [`encode_moe_prefill_grouped_sum`]. `acts` is phase 1's for the same
/// `groups`.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_phase2_mxfp4(
    context: &mut MetalContext,
    pass: &PassEncoder,
    groups: Mxfp4Groups<'_>,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    routing_w: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    d_dim: u32,
    f_dim: u32,
) -> Result<(), GpuError> {
    check(f_dim, "down", groups.top_k)?;
    let stride = MoeGroupChunk::STRIDE_BYTES as u64;
    for (_, down, first, count) in groups.runs()? {
        let p = pipeline(context, down)?;
        pass.encode_threadgroups_3d(
            &p,
            &[
                (groups.routed.buffer(), 0, 0),
                (acts.0, 2, acts.1),
                (routing_w.0, 3, routing_w.1),
                (terms.0, 4, terms.1),
                (
                    groups.chunk_buffer.0,
                    8,
                    groups.chunk_buffer.1 + first * stride,
                ),
                (groups.pairs.0, 9, groups.pairs.1),
            ],
            &[
                (&offsets.bytes(), 1),
                (u32_bytes(&d_dim), 5),
                (u32_bytes(&f_dim), 6),
            ],
            (u64::from(d_dim).div_ceil(ROWS_PER_THREADGROUP), count, 1),
            THREADS,
        );
    }
    Ok(())
}

/// `y[row, d] = sum_k terms[row * top_k + k, d]` in rank order, over `rows`
/// rows. Every pair it reads must have gone through phase 2.
pub fn encode_moe_prefill_grouped_sum(
    context: &mut MetalContext,
    pass: &PassEncoder,
    terms: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    d_dim: u32,
    top_k: u32,
    rows: u32,
) -> Result<(), GpuError> {
    if d_dim == 0 || rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "moe_prefill_grouped_sum")?;
    pass.encode_threads_3d(
        &p,
        &[(terms.0, 0, terms.1), (y.0, 1, y.1)],
        &[(u32_bytes(&d_dim), 2), (u32_bytes(&top_k), 3)],
        (u64::from(d_dim), u64::from(rows), 1),
        (THREADS.0.min(u64::from(d_dim)), 1, 1),
    );
    Ok(())
}

/// `logits[row, e] = W[e] . x[row]`, FP32, for up to
/// [`ROUTER_INT8_MAX_ROWS`] rows of `w.cols` halfs. Row for row
/// [`crate::encode_router_gemv_gemma4`] with a unit effective scale.
pub fn encode_router_int8_rows(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &Int8ResidentMatrix<'_>,
    x: (&metal::Buffer, u64),
    logits: (&metal::Buffer, u64),
    rows: u32,
) -> Result<(), GpuError> {
    if w.cols % 64 != 0 || rows == 0 || rows as usize > ROUTER_INT8_MAX_ROWS {
        return Err(GpuError::InvalidInput(format!(
            "INT8 router: {rows} rows of {} columns; needs 1..={ROUTER_INT8_MAX_ROWS} rows and \
             a multiple of 64",
            w.cols
        )));
    }
    let (experts, d_dim) = (w.rows as u32, w.cols as u32);
    let p = pipeline(
        context,
        match rows.next_power_of_two() {
            1 => "router_int8_rows_n1",
            2 => "router_int8_rows_n2",
            4 => "router_int8_rows_n4",
            8 => "router_int8_rows_n8",
            _ => "router_int8_rows_n16",
        },
    )?;
    pass.encode_threadgroups_3d(
        &p,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, w.scales_offset),
            (w.buffer, 2, w.biases_offset),
            (x.0, 3, x.1),
            (logits.0, 4, logits.1),
        ],
        &[
            (u32_bytes(&experts), 5),
            (u32_bytes(&d_dim), 6),
            (u32_bytes(&rows), 7),
        ],
        (u64::from(experts).div_ceil(ROWS_PER_THREADGROUP), 1, 1),
        THREADS,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A host cap past the shader's array bound drops pairs silently.
    #[test]
    fn the_host_caps_match_the_shader() {
        assert!(SOURCE.contains(&format!(
            "constant constexpr uint kGroupedMxfp4Pairs = {GROUPED_MXFP4_PAIRS};"
        )));
        assert!(SOURCE.contains(&format!(
            "constant constexpr uint kRouterMaxRows = {ROUTER_INT8_MAX_ROWS};"
        )));
    }
}
