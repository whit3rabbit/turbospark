//! Expert-grouped routed pair for chunked prefill over K-quant blobs
//! (`shaders/moe_prefill_grouped_gguf.metal`). Bit-identical to the decode
//! pair, like the per-route pair in `moe_prefill_batch_gguf.rs`, but each
//! expert's weight rows are decoded once per sub-batch for all of its routed
//! pairs instead of once per pair.
//!
//! Three dispatches per layer: phase 1 (gate/up and activation per pair),
//! phase 2 (each pair's weighted down term, F32), and a reduce that adds the
//! terms to the seed in rank order. The binding table holds up to
//! [`MAX_GROUPED_BINDINGS`] experts, so a sub-batch's expert union is bounded
//! by the cache's slot count rather than by the per-route pair's 32.

use crate::bytes::u32_bytes;
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::moe_decode::{constants_key, moe_function_constants, MoeExpertOffsets};
use crate::moe_prefill_batch::MoePrefillRoute;
use crate::moe_prefill_batch_gguf::{kquant_check, KquantPrefillType};
use metal::MTLResourceOptions;

pub const SOURCE: &str = concat!(
    include_str!("shaders/moe.metal"),
    include_str!("shaders/dequant_q4_k.metal"),
    include_str!("shaders/dequant_q5_k.metal"),
    include_str!("shaders/dequant_q6_k.metal"),
    include_str!("shaders/dequant_iq_lowbit_tables.metal"),
    include_str!("shaders/dequant_iq.metal"),
    include_str!("shaders/moe_gguf.metal"),
    include_str!("shaders/moe_prefill_batch.metal"),
    include_str!("shaders/moe_prefill_batch_gguf.metal"),
    include_str!("shaders/moe_prefill_grouped_gguf.metal")
);

/// [`SOURCE`] plus the tensor-op form of the grouped pair
/// (`docs/designs/tensor-ops.md`). Not named `SOURCE`: it needs the Metal 4
/// language, and `build.rs` precompiles every `SOURCE` at Metal 3.1.
static GROUPED_TENSOR_OPS_MSL: &str = concat!(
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
    include_str!("shaders/moe_prefill_grouped_tensorop.metal")
);

/// `kMaxGroupedBindings` in the shader. Covers every expert of a 512-expert
/// layer, so the union cap is the cache's slot count.
pub const MAX_GROUPED_BINDINGS: usize = 512;
/// `kGroupedPairs` in the shader: pairs one SIMD group carries per chunk.
pub const GROUPED_PAIRS: usize = 8;
/// `kGroupedMmaPairs` in the shader: pairs one matrix-unit chunk carries
/// (four 8-wide tiles).
pub const GROUPED_MMA_PAIRS: usize = 32;
/// Weight rows one matrix-unit threadgroup covers (4 simdgroups of 8).
const MMA_ROWS_PER_THREADGROUP: u64 = 32;
const MMA_THREADS_PER_GROUP: u64 = 128;
/// Weight rows one tensor-op threadgroup covers (`kGtoRows` in the shader).
const TENSOROP_ROWS_PER_THREADGROUP: u64 = 32;

const ROWS_PER_THREADGROUP: u64 = 8;
const THREADS_PER_GROUP: u64 = 256;
/// The function the argument encoder is taken from. Every grouped kernel
/// declares the same `RoutedBlobsGrouped` at buffer 0.
const ENCODER_FUNCTION: &str = "moe_prefill_grouped_phase1_q4_k";

/// One run of up to [`GROUPED_PAIRS`] pairs routed to one bound expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MoeGroupChunk {
    pub binding: u32,
    pub start: u32,
    pub count: u32,
}

impl MoeGroupChunk {
    pub const STRIDE_BYTES: usize = 16;

    pub fn bytes(chunks: &[MoeGroupChunk]) -> Vec<u8> {
        let mut out = Vec::with_capacity(chunks.len() * Self::STRIDE_BYTES);
        for c in chunks {
            out.extend_from_slice(&c.binding.to_le_bytes());
            out.extend_from_slice(&c.start.to_le_bytes());
            out.extend_from_slice(&c.count.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        out
    }
}

/// Groups a sub-batch's routes by binding: the pair list (`token * top_k +
/// rank`, each route once) and its chunks. Bindings come out in ascending
/// order and pairs in route order within a binding; neither order reaches an
/// output bit (the reduce runs over ranks), so the choice is only locality.
pub fn group_routes(routes: &[MoePrefillRoute], top_k: u32) -> (Vec<MoeGroupChunk>, Vec<u32>) {
    group_routes_with(routes, top_k, GROUPED_PAIRS)
}

/// [`group_routes`] with chunks of up to `max_pairs`: [`GROUPED_PAIRS`] for
/// the exact pair, [`GROUPED_MMA_PAIRS`] for the matrix-unit one.
pub fn group_routes_with(
    routes: &[MoePrefillRoute],
    top_k: u32,
    max_pairs: usize,
) -> (Vec<MoeGroupChunk>, Vec<u32>) {
    assert!(
        max_pairs > 0,
        "group_routes_with: max_pairs must be positive"
    );
    let mut order: Vec<usize> = (0..routes.len()).collect();
    order.sort_by_key(|&i| routes[i].slot);
    let pairs: Vec<u32> = order
        .iter()
        .map(|&i| routes[i].token * top_k + routes[i].rank)
        .collect();
    let mut chunks = Vec::new();
    let mut at = 0usize;
    while at < order.len() {
        let binding = routes[order[at]].slot;
        let mut end = at;
        while end < order.len() && routes[order[end]].slot == binding {
            end += 1;
        }
        let mut start = at;
        while start < end {
            let count = (end - start).min(max_pairs);
            chunks.push(MoeGroupChunk {
                binding,
                start: start as u32,
                count: count as u32,
            });
            start += count;
        }
        at = end;
    }
    (chunks, pairs)
}

/// The grouped pair's argument buffer: up to [`MAX_GROUPED_BINDINGS`] expert
/// blobs. Only the bound prefix is written; the kernels refuse a binding at
/// or past the bound count, so the rest is never read.
#[derive(Clone)]
pub struct RoutedBlobsGroupedBuffer {
    buffer: metal::Buffer,
}

impl RoutedBlobsGroupedBuffer {
    pub fn new(context: &mut MetalContext, use_silu: bool) -> Result<Self, GpuError> {
        let encoder = context.argument_encoder(
            SOURCE,
            ENCODER_FUNCTION,
            &moe_function_constants(use_silu),
            &constants_key(use_silu),
            0,
        )?;
        let buffer = context.device().new_buffer(
            encoder.encoded_length(),
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self { buffer })
    }

    pub fn bind(
        &self,
        context: &mut MetalContext,
        use_silu: bool,
        blobs: &[(&metal::Buffer, u64)],
    ) -> Result<(), GpuError> {
        if blobs.is_empty() || blobs.len() > MAX_GROUPED_BINDINGS {
            return Err(GpuError::InvalidInput(format!(
                "grouped routed pair binds 1..={MAX_GROUPED_BINDINGS} experts, got {}",
                blobs.len()
            )));
        }
        let encoder = context.argument_encoder(
            SOURCE,
            ENCODER_FUNCTION,
            &moe_function_constants(use_silu),
            &constants_key(use_silu),
            0,
        )?;
        encoder.set_argument_buffer(&self.buffer, 0);
        for (i, &(buffer, offset)) in blobs.iter().enumerate() {
            encoder.set_buffer(i as u64, buffer, offset);
        }
        Ok(())
    }

    pub fn buffer(&self) -> &metal::Buffer {
        &self.buffer
    }
}

fn phase1_kernel(kind: KquantPrefillType, mma: bool) -> &'static str {
    match (kind, mma) {
        (KquantPrefillType::Q4K, false) => "moe_prefill_grouped_phase1_q4_k",
        (KquantPrefillType::Q5K, false) => "moe_prefill_grouped_phase1_q5_k",
        (KquantPrefillType::Q6K, false) => "moe_prefill_grouped_phase1_q6_k",
        (KquantPrefillType::Q4K, true) => "moe_prefill_grouped_mma_phase1_q4_k",
        (KquantPrefillType::Q5K, true) => "moe_prefill_grouped_mma_phase1_q5_k",
        (KquantPrefillType::Q6K, true) => "moe_prefill_grouped_mma_phase1_q6_k",
    }
}

fn phase2_kernel(kind: KquantPrefillType, mma: bool) -> &'static str {
    match (kind, mma) {
        (KquantPrefillType::Q4K, false) => "moe_prefill_grouped_phase2_q4_k",
        (KquantPrefillType::Q5K, false) => "moe_prefill_grouped_phase2_q5_k",
        (KquantPrefillType::Q6K, false) => "moe_prefill_grouped_phase2_q6_k",
        (KquantPrefillType::Q4K, true) => "moe_prefill_grouped_mma_phase2_q4_k",
        (KquantPrefillType::Q5K, true) => "moe_prefill_grouped_mma_phase2_q5_k",
        (KquantPrefillType::Q6K, true) => "moe_prefill_grouped_mma_phase2_q6_k",
    }
}

fn tensorop_kernels(kind: KquantPrefillType) -> (&'static str, &'static str) {
    match kind {
        KquantPrefillType::Q4K => (
            "moe_prefill_grouped_tensorop_phase1_q4_k",
            "moe_prefill_grouped_tensorop_phase2_q4_k",
        ),
        KquantPrefillType::Q5K => (
            "moe_prefill_grouped_tensorop_phase1_q5_k",
            "moe_prefill_grouped_tensorop_phase2_q5_k",
        ),
        KquantPrefillType::Q6K => (
            "moe_prefill_grouped_tensorop_phase1_q6_k",
            "moe_prefill_grouped_tensorop_phase2_q6_k",
        ),
    }
}

/// (rows per threadgroup, threads per threadgroup) of a grouped dispatch.
fn grouped_shape(mma: bool) -> (u64, u64) {
    if mma {
        (MMA_ROWS_PER_THREADGROUP, MMA_THREADS_PER_GROUP)
    } else {
        (ROWS_PER_THREADGROUP, THREADS_PER_GROUP)
    }
}

/// The chunk list and pair list a grouped dispatch reads, plus the bound
/// binding count the kernels check every chunk against. `mma` picks the
/// matrix-unit kernels (KL-bounded); its chunks must come from
/// [`group_routes_with`] with [`GROUPED_MMA_PAIRS`] or fewer per chunk, the
/// exact kernels' from [`group_routes`].
#[derive(Clone, Copy)]
pub struct GroupedRoutes<'a> {
    pub chunks: (&'a metal::Buffer, u64),
    pub pairs: (&'a metal::Buffer, u64),
    pub chunk_count: u32,
    pub bound: u32,
    pub mma: bool,
}

/// Phase 1: `acts[pair * f_dim + f]` for every pair of every chunk.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_phase1_kquant(
    context: &mut MetalContext,
    pass: &PassEncoder,
    kind: KquantPrefillType,
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    use_silu: bool,
) -> Result<(), GpuError> {
    kquant_check(kind, "grouped phase 1", "d_dim", d_dim, top_k)?;
    encode_phase1(
        context,
        pass,
        SOURCE,
        phase1_kernel(kind, groups.mma),
        grouped_shape(groups.mma),
        routed,
        offsets,
        x,
        acts,
        groups,
        (d_dim, f_dim, top_k),
        use_silu,
    )
}

/// The dispatch every phase-1 form shares: same bindings, one threadgroup
/// per `rows` weight rows per chunk.
#[allow(clippy::too_many_arguments)]
fn encode_phase1(
    context: &mut MetalContext,
    pass: &PassEncoder,
    source: &'static str,
    function: &'static str,
    (rows, threads): (u64, u64),
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    (d_dim, f_dim, top_k): (u32, u32, u32),
    use_silu: bool,
) -> Result<(), GpuError> {
    if groups.chunk_count == 0 {
        return Ok(());
    }
    let pipeline = context.pipeline(
        source,
        function,
        &moe_function_constants(use_silu),
        &constants_key(use_silu),
    )?;
    pass.encode_threadgroups_3d(
        &pipeline,
        &[
            (routed.buffer(), 0, 0),
            (x.0, 2, x.1),
            (acts.0, 3, acts.1),
            (groups.chunks.0, 7, groups.chunks.1),
            (groups.pairs.0, 8, groups.pairs.1),
        ],
        &[
            (&offsets.bytes(), 1),
            (u32_bytes(&d_dim), 4),
            (u32_bytes(&f_dim), 5),
            (u32_bytes(&top_k), 6),
            (u32_bytes(&groups.bound), 9),
        ],
        ((f_dim as u64).div_ceil(rows), groups.chunk_count as u64, 1),
        (threads, 1, 1),
    );
    Ok(())
}

/// Phase 2: `terms[pair * d_dim + d] = routing_w[pair] * down_d(acts[pair])`
/// as F32, for every pair of every chunk. `terms` holds `tokens * top_k *
/// d_dim` floats; every pair the reduce reads must be in some chunk.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_phase2_kquant(
    context: &mut MetalContext,
    pass: &PassEncoder,
    kind: KquantPrefillType,
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    routing_w: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    use_silu: bool,
) -> Result<(), GpuError> {
    kquant_check(kind, "grouped phase 2", "f_dim", f_dim, top_k)?;
    encode_phase2(
        context,
        pass,
        SOURCE,
        phase2_kernel(kind, groups.mma),
        grouped_shape(groups.mma),
        routed,
        offsets,
        acts,
        routing_w,
        terms,
        groups,
        (d_dim, f_dim, top_k),
        use_silu,
    )
}

/// The dispatch every phase-2 form shares.
#[allow(clippy::too_many_arguments)]
fn encode_phase2(
    context: &mut MetalContext,
    pass: &PassEncoder,
    source: &'static str,
    function: &'static str,
    (rows, threads): (u64, u64),
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    routing_w: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    (d_dim, f_dim, top_k): (u32, u32, u32),
    use_silu: bool,
) -> Result<(), GpuError> {
    if groups.chunk_count == 0 {
        return Ok(());
    }
    let pipeline = context.pipeline(
        source,
        function,
        &moe_function_constants(use_silu),
        &constants_key(use_silu),
    )?;
    pass.encode_threadgroups_3d(
        &pipeline,
        &[
            (routed.buffer(), 0, 0),
            (acts.0, 2, acts.1),
            (routing_w.0, 3, routing_w.1),
            (terms.0, 4, terms.1),
            (groups.chunks.0, 8, groups.chunks.1),
            (groups.pairs.0, 9, groups.pairs.1),
        ],
        &[
            (&offsets.bytes(), 1),
            (u32_bytes(&d_dim), 5),
            (u32_bytes(&f_dim), 6),
            (u32_bytes(&top_k), 7),
            (u32_bytes(&groups.bound), 10),
        ],
        ((d_dim as u64).div_ceil(rows), groups.chunk_count as u64, 1),
        (threads, 1, 1),
    );
    Ok(())
}

/// This module's compiled source, for a bench that appends candidate
/// instantiations of `MOE_PREFILL_GROUPED_MMA` to it (`tslab kernel --bench
/// moe_kquant`), so a candidate shares every line of the shipped kernel but
/// its weight read.
#[doc(hidden)]
pub fn moe_prefill_grouped_source() -> &'static str {
    SOURCE
}

/// The matrix-unit phase 1 through `function` of `source` instead of the
/// shipped kernel. Bench only: no block-type check, and the caller owns the
/// match between the blobs' layout and the function.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_phase1_candidate(
    context: &mut MetalContext,
    pass: &PassEncoder,
    (source, function): (&'static str, &'static str),
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    dims: (u32, u32, u32),
    use_silu: bool,
) -> Result<(), GpuError> {
    encode_phase1(
        context,
        pass,
        source,
        function,
        grouped_shape(true),
        routed,
        offsets,
        x,
        acts,
        groups,
        dims,
        use_silu,
    )
}

/// [`encode_moe_prefill_grouped_phase1_candidate`]'s phase 2.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_phase2_candidate(
    context: &mut MetalContext,
    pass: &PassEncoder,
    (source, function): (&'static str, &'static str),
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    routing_w: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    dims: (u32, u32, u32),
    use_silu: bool,
) -> Result<(), GpuError> {
    encode_phase2(
        context,
        pass,
        source,
        function,
        grouped_shape(true),
        routed,
        offsets,
        acts,
        routing_w,
        terms,
        groups,
        dims,
        use_silu,
    )
}

const TO_UNKNOWN: u8 = 0;
const TO_AVAILABLE: u8 = 1;
const TO_UNAVAILABLE: u8 = 2;
static TENSOROP_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(TO_UNKNOWN);

/// Whether the tensor-op grouped pair builds here (Metal 4, macOS 26+). The
/// first call compiles one kernel; the answer is cached for the process and
/// a failure is reported once on stderr.
pub fn grouped_tensorop_available(context: &mut MetalContext, use_silu: bool) -> bool {
    use std::sync::atomic::Ordering;
    match TENSOROP_STATE.load(Ordering::Acquire) {
        TO_AVAILABLE => return true,
        TO_UNAVAILABLE => return false,
        _ => {}
    }
    let ok = match context.pipeline(
        GROUPED_TENSOR_OPS_MSL,
        tensorop_kernels(KquantPrefillType::Q4K).0,
        &moe_function_constants(use_silu),
        &constants_key(use_silu),
    ) {
        Ok(_) => true,
        Err(err) => {
            eprintln!("tensor-op grouped MoE pair unavailable, keeping the current one: {err}");
            false
        }
    };
    TENSOROP_STATE.store(
        if ok { TO_AVAILABLE } else { TO_UNAVAILABLE },
        Ordering::Release,
    );
    ok
}

/// Phase 1 of the tensor-op grouped pair: the same outputs and bindings as
/// [`encode_moe_prefill_grouped_phase1_kquant`], FP16 operands on Metal 4
/// `matmul2d`, KL-bounded. Chunks must hold at most [`GROUPED_MMA_PAIRS`]
/// pairs ([`group_routes_with`]); `groups.mma` is not read.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_tensorop_phase1_kquant(
    context: &mut MetalContext,
    pass: &PassEncoder,
    kind: KquantPrefillType,
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    x: (&metal::Buffer, u64),
    acts: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    use_silu: bool,
) -> Result<(), GpuError> {
    kquant_check(kind, "tensor-op grouped phase 1", "d_dim", d_dim, top_k)?;
    encode_phase1(
        context,
        pass,
        GROUPED_TENSOR_OPS_MSL,
        tensorop_kernels(kind).0,
        (TENSOROP_ROWS_PER_THREADGROUP, MMA_THREADS_PER_GROUP),
        routed,
        offsets,
        x,
        acts,
        groups,
        (d_dim, f_dim, top_k),
        use_silu,
    )
}

/// Phase 2 of the tensor-op grouped pair: the same F32 `terms` as
/// [`encode_moe_prefill_grouped_phase2_kquant`], for the shared reduce.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_tensorop_phase2_kquant(
    context: &mut MetalContext,
    pass: &PassEncoder,
    kind: KquantPrefillType,
    routed: &RoutedBlobsGroupedBuffer,
    offsets: &MoeExpertOffsets,
    acts: (&metal::Buffer, u64),
    routing_w: (&metal::Buffer, u64),
    terms: (&metal::Buffer, u64),
    groups: GroupedRoutes<'_>,
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    use_silu: bool,
) -> Result<(), GpuError> {
    kquant_check(kind, "tensor-op grouped phase 2", "f_dim", f_dim, top_k)?;
    encode_phase2(
        context,
        pass,
        GROUPED_TENSOR_OPS_MSL,
        tensorop_kernels(kind).1,
        (TENSOROP_ROWS_PER_THREADGROUP, MMA_THREADS_PER_GROUP),
        routed,
        offsets,
        acts,
        routing_w,
        terms,
        groups,
        (d_dim, f_dim, top_k),
        use_silu,
    )
}

/// `y[t, d] = seed[t, d] + terms[t, 0, d] + ... + terms[t, top_k - 1, d]`,
/// seeded and then in rank order, the decode kernel's sequence.
#[allow(clippy::too_many_arguments)]
pub fn encode_moe_prefill_grouped_reduce(
    context: &mut MetalContext,
    pass: &PassEncoder,
    terms: (&metal::Buffer, u64),
    residual: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    d_dim: u32,
    top_k: u32,
    tokens: u32,
    use_silu: bool,
) -> Result<(), GpuError> {
    if top_k as usize > crate::moe_decode::MAX_STREAMED_EXPERTS {
        return Err(GpuError::InvalidInput(format!(
            "grouped reduce: top_k {top_k} is past {} ranks",
            crate::moe_decode::MAX_STREAMED_EXPERTS
        )));
    }
    if tokens == 0 {
        return Ok(());
    }
    let pipeline = context.pipeline(
        SOURCE,
        "moe_prefill_grouped_reduce",
        &moe_function_constants(use_silu),
        &constants_key(use_silu),
    )?;
    let total = tokens as u64 * d_dim as u64;
    pass.encode_threads_3d(
        &pipeline,
        &[
            (terms.0, 0, terms.1),
            (residual.0, 1, residual.1),
            (y.0, 2, y.1),
        ],
        &[
            (u32_bytes(&d_dim), 3),
            (u32_bytes(&top_k), 4),
            (u32_bytes(&tokens), 5),
        ],
        (total, 1, 1),
        (THREADS_PER_GROUP, 1, 1),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route(token: u32, rank: u32, slot: u32) -> MoePrefillRoute {
        MoePrefillRoute { token, rank, slot }
    }

    #[test]
    fn every_route_lands_in_exactly_one_chunk_of_its_binding() {
        let top_k = 3;
        let mut routes = Vec::new();
        for t in 0..7u32 {
            for r in 0..top_k {
                routes.push(route(t, r, (t * 2 + r * 5) % 4));
            }
        }
        // Eleven routes on one binding forces a split at GROUPED_PAIRS.
        for t in 7..18u32 {
            routes.push(route(t, 0, 9));
        }
        let (chunks, pairs) = group_routes(&routes, top_k);
        assert_eq!(pairs.len(), routes.len());
        let mut seen = vec![0u32; routes.len()];
        for c in &chunks {
            assert!((1..=GROUPED_PAIRS as u32).contains(&c.count));
            for &p in &pairs[c.start as usize..(c.start + c.count) as usize] {
                let r = routes
                    .iter()
                    .position(|r| r.token * top_k + r.rank == p)
                    .expect("pair names a route");
                assert_eq!(routes[r].slot, c.binding);
                seen[r] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n == 1), "{seen:?}");
        assert_eq!(chunks.iter().filter(|c| c.binding == 9).count(), 2);
    }
}
