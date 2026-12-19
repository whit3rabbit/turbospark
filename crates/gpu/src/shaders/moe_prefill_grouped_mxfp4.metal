// ============================================================================
// Expert-grouped routed pair for chunked prefill over GATELESS MXFP4 blobs
// (`mistral_large5`), and its INT8 router over many rows. PORT-LOCAL.
// Concatenated after `moe_prefill_grouped_gguf.metal`'s chain, whose
// `RoutedBlobsGrouped` and `MoeGroupChunk` it uses, never compiled alone.
//
// One SIMD group owns one (expert chunk, weight row): it decodes each weight
// once and multiplies it into one accumulator per routed pair. Per pair the
// walk is `dequant_mxfp4_row_simd`'s term for term, so both phases are
// BIT-IDENTICAL to the decode pair in `moe_gguf.metal`; the parity test
// (`tests/mistral5_prefill_parity.rs`) is the evidence, because fast-math
// makes equality a property of the toolchain.
//
// Unlike the K-quant pair, `acts` is addressed by position in the pair list,
// not by pair id: it is live only between the two phases, and one row of it
// is 8 KiB per pair at this family's width.
// ============================================================================

// `N` is the pairs a pipeline carries, fixed at compile time: the accumulators
// then live in registers and the pair loop unrolls. Over a runtime count they
// live in stack memory, and sharing a weight read across pairs buys nothing
// (measured: the cost per pair did not move from 1 pair to 16). A chunk of
// `count < N` pairs runs its first pair again in the spare places and writes
// none of them.
constant constexpr uint kGroupedMxfp4Pairs = 16;

template <uint N>
static inline void mxfp4_row_grouped(
    device const uint8_t* row,
    device const half* x,
    thread const uint (&xo)[N],
    uint n,
    uint lane,
    thread float (&acc)[N]
) {
    const uint n_blocks = n / kMxfp4BlockElems;
    const uint half_elems = kMxfp4BlockElems / 2;
    const uint byte_idx = (lane < half_elems) ? lane : (lane - half_elems);
    const bool high = lane >= half_elems;

    for (uint b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = row + b * kMxfp4BlockBytes;
        const float d = mxfp4_scale_msl(blk[0]);
        const uint8_t packed = blk[1 + byte_idx];
        const uint q = high ? uint(packed >> 4) : uint(packed & 0x0Fu);
        const float w = kMxfp4Values[q] * d;
        const uint at = b * kMxfp4BlockElems + lane;
        for (uint i = 0; i < N; ++i) {
            acc[i] = fma(w, float(x[xo[i] + at]), acc[i]);
        }
    }
}

// acts[at * F + f] = crelu2(half(up_f(x[pairs[at] / top_k]))) for every pair
// `at` of a chunk. Grid (ceil(F / 8), chunks). The activation is
// `moe_phase1_up_crelu2_mxfp4`'s, volatile for the reason given there.
template <uint N>
[[kernel, max_total_threads_per_threadgroup(256)]]
void moe_prefill_grouped_up_crelu2_mxfp4(
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],
    device const half*               x               [[buffer(2)]],
    device half*                     acts            [[buffer(3)]],
    constant uint&                   D               [[buffer(4)]],
    constant uint&                   F               [[buffer(5)]],
    constant uint&                   top_k           [[buffer(6)]],
    constant float&                  clamp_scale     [[buffer(7)]],
    device const MoeGroupChunk*      chunks          [[buffer(8)]],
    device const uint*               pairs           [[buffer(9)]],
    uint2                            tg              [[threadgroup_position_in_grid]],
    uint                             sg_idx          [[simdgroup_index_in_threadgroup]],
    uint                             lane            [[thread_index_in_simdgroup]]
) {
    const uint f = tg.x * 8 + sg_idx;
    if (f >= F) return;
    const MoeGroupChunk c = chunks[tg.y];
    const uint n = min(c.count, N);
    uint xo[N];
    float acc[N];
    for (uint i = 0; i < N; ++i) {
        xo[i] = (pairs[c.start + (i < n ? i : 0)] / top_k) * D;
        acc[i] = 0.0f;
    }
    mxfp4_row_grouped<N>(
        routed.blob[c.binding] + routed_offsets.up_W_off + f * mxfp4_row_bytes(D),
        x, xo, D, lane, acc);
    for (uint i = 0; i < N; ++i) {
        const float up = simd_sum(acc[i]);
        if (lane != 0 || i >= n) continue;
        volatile half u = half(up);
        volatile half s = half(clamp_scale * precise::tanh(float(u) / clamp_scale));
        const half r = max(half(s), half(0.0h));
        acts[(c.start + i) * F + f] = r * r;
    }
}

// terms[pair * D + d] = routing_w[pair] * down_d(acts[at]), the decode pair's
// `partial` value. Grid (ceil(D / 8), chunks).
template <uint N>
[[kernel, max_total_threads_per_threadgroup(256)]]
void moe_prefill_grouped_down_mxfp4(
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],
    device const half*               acts            [[buffer(2)]],
    device const half*               routing_w       [[buffer(3)]],
    device float*                    terms           [[buffer(4)]],
    constant uint&                   D               [[buffer(5)]],
    constant uint&                   F               [[buffer(6)]],
    device const MoeGroupChunk*      chunks          [[buffer(8)]],
    device const uint*               pairs           [[buffer(9)]],
    uint2                            tg              [[threadgroup_position_in_grid]],
    uint                             sg_idx          [[simdgroup_index_in_threadgroup]],
    uint                             lane            [[thread_index_in_simdgroup]]
) {
    const uint d = tg.x * 8 + sg_idx;
    if (d >= D) return;
    const MoeGroupChunk c = chunks[tg.y];
    const uint n = min(c.count, N);
    uint xo[N];
    float acc[N];
    for (uint i = 0; i < N; ++i) {
        xo[i] = (c.start + (i < n ? i : 0)) * F;
        acc[i] = 0.0f;
    }
    mxfp4_row_grouped<N>(
        routed.blob[c.binding] + routed_offsets.down_W_off + d * mxfp4_row_bytes(F),
        acts, xo, F, lane, acc);
    for (uint i = 0; i < N; ++i) {
        const float value = simd_sum(acc[i]);
        if (lane != 0 || i >= n) continue;
        const uint pair = pairs[c.start + i];
        terms[pair * D + d] = float(routing_w[pair]) * value;
    }
}

#define MXFP4_GROUPED(N)                                                        \
    template [[host_name("moe_prefill_grouped_up_crelu2_mxfp4_n" #N)]] [[kernel]] \
    decltype(moe_prefill_grouped_up_crelu2_mxfp4<N>)                            \
        moe_prefill_grouped_up_crelu2_mxfp4<N>;                                 \
    template [[host_name("moe_prefill_grouped_down_mxfp4_n" #N)]] [[kernel]]    \
    decltype(moe_prefill_grouped_down_mxfp4<N>) moe_prefill_grouped_down_mxfp4<N>;
MXFP4_GROUPED(1)
MXFP4_GROUPED(2)
MXFP4_GROUPED(4)
MXFP4_GROUPED(8)
MXFP4_GROUPED(16)
#undef MXFP4_GROUPED

// y[t * D + d] = sum over ranks, in rank order, of terms[(t * top_k + k) * D
// + d]: `moe_phase2_down_sum_mxfp4`'s closing loop. Rank order is the reason
// the terms are kept apart until here.
kernel void moe_prefill_grouped_sum(
    device const float*  terms  [[buffer(0)]],
    device half*         y      [[buffer(1)]],
    constant uint&       D      [[buffer(2)]],
    constant uint&       top_k  [[buffer(3)]],
    uint2                gid    [[thread_position_in_grid]]
) {
    float acc = 0.0f;
    for (uint k = 0; k < top_k; ++k) acc += terms[(gid.y * top_k + k) * D + gid.x];
    y[gid.y * D + gid.x] = half(acc);
}

// `router_gemv_gemma4_r4` with a unit effective scale, over `rows` rows: one
// SIMD group per expert reads its weights once. Bit-identical per row.
// `N` as in the pair above, spare rows included.
constant constexpr uint kRouterMaxRows = 16;

template <uint N>
[[kernel, max_total_threads_per_threadgroup(256)]]
void router_int8_rows(
    device const uint8_t* W           [[buffer(0)]],
    device const bfloat*  scales      [[buffer(1)]],
    device const bfloat*  biases      [[buffer(2)]],
    device const half*    hidden      [[buffer(3)]],
    device float*         out_logits  [[buffer(4)]],
    constant uint&        num_experts [[buffer(5)]],
    constant uint&        D           [[buffer(6)]],
    constant uint&        rows        [[buffer(7)]],
    uint                  tg_idx      [[threadgroup_position_in_grid]],
    uint                  sg_idx      [[simdgroup_index_in_threadgroup]],
    uint                  lane        [[thread_index_in_simdgroup]]
) {
    const uint e = tg_idx * 8 + sg_idx;
    if (e >= num_experts) return;
    const uint n_groups = D / kMoEGroupSize;
    device const uint8_t* W_row = W + e * D;
    device const bfloat* s_row = scales + e * n_groups;
    device const bfloat* b_row = biases + e * n_groups;

    uint xo[N];
    float acc[N];
    for (uint i = 0; i < N; ++i) {
        xo[i] = (i < rows ? i : 0) * D;
        acc[i] = 0.0f;
    }
    for (uint g = 0; g < n_groups; ++g) {
        const float s = float(s_row[g]);
        const float b = float(b_row[g]);
        const uint idx = g * kMoEGroupSize + lane * 2u;
        const float q0 = float(uint(W_row[idx]));
        const float q1 = float(uint(W_row[idx + 1u]));
        for (uint i = 0; i < N; ++i) {
            const float x0 = float(hidden[xo[i] + idx]);
            const float x1 = float(hidden[xo[i] + idx + 1u]);
            acc[i] = fma(s, q0 * x0 + q1 * x1, acc[i]);
            acc[i] = fma(b, x0 + x1, acc[i]);
        }
    }
    for (uint i = 0; i < N; ++i) {
        const float total = simd_sum(acc[i]);
        if (lane == 0 && i < rows) out_logits[i * num_experts + e] = total;
    }
}

#define ROUTER_INT8_ROWS(N)                                       \
    template [[host_name("router_int8_rows_n" #N)]] [[kernel]]   \
    decltype(router_int8_rows<N>) router_int8_rows<N>;
ROUTER_INT8_ROWS(1)
ROUTER_INT8_ROWS(2)
ROUTER_INT8_ROWS(4)
ROUTER_INT8_ROWS(8)
ROUTER_INT8_ROWS(16)
#undef ROUTER_INT8_ROWS
