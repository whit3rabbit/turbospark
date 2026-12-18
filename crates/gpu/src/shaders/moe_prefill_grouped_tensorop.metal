// ============================================================================
// Tensor-op form of the expert-grouped K-quant pair (docs/designs/
// tensor-ops.md, phase 2). Same chunks (up to kGroupedMmaPairs pairs of one
// expert), same F32 terms and the same rank-order reduce as the matrix-unit
// pair above, but each 64-wide K block runs as one Metal 4 `matmul2d`: the
// path M5-class GPUs execute on their per-core matrix units.
//
// Appended to the grouped pair's own composition, so it reuses its row
// decoders (`q*_k_mma_w`), bindings, chunk list and epilogues. NEEDS THE
// METAL 4 LANGUAGE: compiled from source at run time only, never by build.rs.
//
// Operands are FP16 (weights decoded in FP32 and rounded once, activations
// already FP16), accumulation FP32. The FP32-operand MMA pair keeps K-quant
// weights exact; this one rounds them like Steel rounds INT4 ones, which is
// what the matrix units accelerate. KL-bounded, not bit-exact. A pair's
// result reads only its own input row, so chunking cannot reach its bits
// (held by the parity test).
//
// One threadgroup (4 simdgroups) = 32 weight rows x one chunk's pairs.
// Each thread stages 16 consecutive elements of one tile row per K block.
// ============================================================================

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

constant constexpr uint kGtoRows = 32;   // weight rows per threadgroup
constant constexpr uint kGtoK = 64;      // one K block per matmul
constant constexpr uint kGtoPer = 16;    // elements a thread stages per row

// The default mode overwrites the destination each run; the K loop needs
// multiply_accumulate. C[pair, row] = X[pair, k] * W[row, k]^T.
constexpr constant auto kGtoDesc = mpp::tensor_ops::matmul2d_descriptor(
    kGroupedMmaPairs, kGtoRows, kGtoK,
    /* transpose_left */ false,
    /* transpose_right */ true,
    /* relaxed_precision */ false,
    mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);

using GtoTile = metal::tensor<threadgroup half, metal::dextents<int32_t, 2>, metal::tensor_inline>;

static inline GtoTile gto_tile(threadgroup half* p, uint rows) {
    return GtoTile(p, metal::dextents<int32_t, 2>(int(kGtoK), int(rows)));
}

// Decode 16 weights of `row` from element e0 into `dst`, or zeros.
#define GTO_STAGE_W(WFN, ROW, LIVE, E0, DST)                                              \
    do {                                                                                  \
        if (LIVE) {                                                                       \
            float w_[16];                                                                 \
            WFN(ROW, E0, w_);                                                             \
            for (uint t_ = 0; t_ < kGtoPer; ++t_) (DST)[t_] = half(w_[t_]);               \
        } else {                                                                          \
            for (uint t_ = 0; t_ < kGtoPer; ++t_) (DST)[t_] = half(0.0h);                 \
        }                                                                                 \
    } while (0)

#define MOE_PREFILL_GROUPED_TENSOROP(NAME, ROW_BYTES, WFN)                                \
[[kernel, max_total_threads_per_threadgroup(128)]]                                        \
kernel void moe_prefill_grouped_tensorop_phase1_##NAME(                                   \
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],                       \
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],                       \
    device const half*               x               [[buffer(2)]],                       \
    device half*                     acts            [[buffer(3)]],                       \
    constant uint&                   D               [[buffer(4)]],                       \
    constant uint&                   F               [[buffer(5)]],                       \
    constant uint&                   top_k           [[buffer(6)]],                       \
    device const MoeGroupChunk*      chunks          [[buffer(7)]],                       \
    device const uint*               pairs           [[buffer(8)]],                       \
    constant uint&                   bound           [[buffer(9)]],                       \
    uint2                            tg              [[threadgroup_position_in_grid]],    \
    uint                             lid             [[thread_index_in_threadgroup]]      \
) {                                                                                       \
    threadgroup half Xs[kGroupedMmaPairs * kGtoK];                                        \
    threadgroup half Wg[kGtoRows * kGtoK];                                                \
    threadgroup half Wu[kGtoRows * kGtoK];                                                \
    const uint DD = moe_fc_d(D);                                                          \
    const uint FF = moe_fc_f(F);                                                          \
    const uint KK = moe_fc_top_k(top_k);                                                  \
    const uint f0 = tg.x * kGtoRows;                                                      \
    const MoeGroupChunk c = chunks[tg.y];                                                 \
    /* S3: `c.binding` indexes a fixed-size argument-buffer array. Uniform per */         \
    /* threadgroup, so returning here keeps the matmul's scope whole. */                  \
    if (f0 >= FF || c.binding >= min(bound, kMaxGroupedBindings)) return;                 \
    const uint n = min(c.count, kGroupedMmaPairs);                                        \
    device const uint8_t* base = routed.blob[c.binding];                                  \
    const ExpertOffsets re = routed_offsets;                                              \
    const uint r = lid / (kGtoK / kGtoPer);                                               \
    const uint col = (lid % (kGtoK / kGtoPer)) * kGtoPer;                                 \
    const uint row_bytes = ROW_BYTES(DD);                                                 \
    const bool live_w = f0 + r < FF;                                                      \
    device const uint8_t* grow = base + re.gate_W_off + (live_w ? f0 + r : f0) * row_bytes; \
    device const uint8_t* urow = base + re.up_W_off + (live_w ? f0 + r : f0) * row_bytes;  \
    const bool live_x = r < n;                                                            \
    device const half* xrow = x + (live_x ? (pairs[c.start + r] / KK) * DD : 0u) + col;   \
    mpp::tensor_ops::matmul2d<kGtoDesc, metal::execution_simdgroups<4>> op;               \
    auto tX = gto_tile(Xs, kGroupedMmaPairs);                                             \
    auto tG = gto_tile(Wg, kGtoRows);                                                     \
    auto tU = gto_tile(Wu, kGtoRows);                                                     \
    auto ag = op.get_destination_cooperative_tensor<decltype(tX), decltype(tG), float>(); \
    auto au = op.get_destination_cooperative_tensor<decltype(tX), decltype(tU), float>(); \
    for (uint16_t i = 0; i < ag.get_capacity(); ++i) {                                    \
        if (ag.is_valid_element(i)) { ag[i] = 0.0f; au[i] = 0.0f; }                       \
    }                                                                                     \
    for (uint kb = 0; kb < DD; kb += kGtoK) {                                             \
        GTO_STAGE_W(WFN, grow, live_w, kb + col, &Wg[r * kGtoK + col]);                   \
        GTO_STAGE_W(WFN, urow, live_w, kb + col, &Wu[r * kGtoK + col]);                   \
        for (uint t = 0; t < kGtoPer; ++t) {                                              \
            Xs[r * kGtoK + col + t] = live_x ? xrow[kb + t] : half(0.0h);                 \
        }                                                                                 \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
        op.run(tX, tG, ag);                                                               \
        op.run(tX, tU, au);                                                               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    }                                                                                     \
    for (uint16_t i = 0; i < ag.get_capacity(); ++i) {                                    \
        if (!ag.is_valid_element(i)) continue;                                            \
        /* Destination extents are (rows, pairs): index 0 is the weight row. */           \
        auto idx = ag.get_multidimensional_index(i);                                      \
        const uint f = f0 + uint(idx[0]);                                                 \
        const uint pi = uint(idx[1]);                                                     \
        if (f >= FF || pi >= n) continue;                                                 \
        const uint p = pairs[c.start + pi];                                               \
        acts[p * FF + f] = half(moe_gguf_glu(ag[i], au[i], base, re));                    \
    }                                                                                     \
}                                                                                         \
                                                                                          \
[[kernel, max_total_threads_per_threadgroup(128)]]                                        \
kernel void moe_prefill_grouped_tensorop_phase2_##NAME(                                   \
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],                       \
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],                       \
    device const half*               acts            [[buffer(2)]],                       \
    device const half*               routing_w       [[buffer(3)]],                       \
    device float*                    terms           [[buffer(4)]],                       \
    constant uint&                   D               [[buffer(5)]],                       \
    constant uint&                   F               [[buffer(6)]],                       \
    constant uint&                   top_k           [[buffer(7)]],                       \
    device const MoeGroupChunk*      chunks          [[buffer(8)]],                       \
    device const uint*               pairs           [[buffer(9)]],                       \
    constant uint&                   bound           [[buffer(10)]],                      \
    uint2                            tg              [[threadgroup_position_in_grid]],    \
    uint                             lid             [[thread_index_in_threadgroup]]      \
) {                                                                                       \
    threadgroup half Xs[kGroupedMmaPairs * kGtoK];                                        \
    threadgroup half Wd[kGtoRows * kGtoK];                                                \
    const uint DD = moe_fc_d(D);                                                          \
    const uint FF = moe_fc_f(F);                                                          \
    const uint d0 = tg.x * kGtoRows;                                                      \
    if (d0 >= DD) return;                                                                 \
    const MoeGroupChunk c = chunks[tg.y];                                                 \
    const uint n = min(c.count, kGroupedMmaPairs);                                        \
    if (c.binding >= min(bound, kMaxGroupedBindings)) {                                   \
        /* Zero terms, so the reduce stays finite and the bad blob is never read. */      \
        for (uint i = lid; i < n * kGtoRows; i += 128u) {                                 \
            const uint d = d0 + i % kGtoRows;                                             \
            if (d < DD) terms[pairs[c.start + i / kGtoRows] * DD + d] = 0.0f;             \
        }                                                                                 \
        return;                                                                           \
    }                                                                                     \
    device const uint8_t* base = routed.blob[c.binding];                                  \
    const ExpertOffsets re = routed_offsets;                                              \
    const uint r = lid / (kGtoK / kGtoPer);                                               \
    const uint col = (lid % (kGtoK / kGtoPer)) * kGtoPer;                                 \
    const bool live_w = d0 + r < DD;                                                      \
    device const uint8_t* drow =                                                          \
        base + re.down_W_off + (live_w ? d0 + r : d0) * ROW_BYTES(FF);                    \
    const bool live_x = r < n;                                                            \
    device const half* arow = acts + (live_x ? pairs[c.start + r] * FF : 0u) + col;       \
    mpp::tensor_ops::matmul2d<kGtoDesc, metal::execution_simdgroups<4>> op;               \
    auto tX = gto_tile(Xs, kGroupedMmaPairs);                                             \
    auto tD = gto_tile(Wd, kGtoRows);                                                     \
    auto ac = op.get_destination_cooperative_tensor<decltype(tX), decltype(tD), float>(); \
    for (uint16_t i = 0; i < ac.get_capacity(); ++i) {                                    \
        if (ac.is_valid_element(i)) ac[i] = 0.0f;                                         \
    }                                                                                     \
    for (uint kb = 0; kb < FF; kb += kGtoK) {                                             \
        GTO_STAGE_W(WFN, drow, live_w, kb + col, &Wd[r * kGtoK + col]);                   \
        for (uint t = 0; t < kGtoPer; ++t) {                                              \
            Xs[r * kGtoK + col + t] = live_x ? arow[kb + t] : half(0.0h);                 \
        }                                                                                 \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
        op.run(tX, tD, ac);                                                               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                  \
    }                                                                                     \
    for (uint16_t i = 0; i < ac.get_capacity(); ++i) {                                    \
        if (!ac.is_valid_element(i)) continue;                                            \
        auto idx = ac.get_multidimensional_index(i);                                      \
        const uint d = d0 + uint(idx[0]);                                                 \
        const uint pi = uint(idx[1]);                                                     \
        if (d >= DD || pi >= n) continue;                                                 \
        const uint p = pairs[c.start + pi];                                               \
        terms[p * DD + d] = float(routing_w[p]) * moe_gguf_down(ac[i], base, re);         \
    }                                                                                     \
}

MOE_PREFILL_GROUPED_TENSOROP(q4_k, q4_k_row_bytes, q4_k_mma_w)
MOE_PREFILL_GROUPED_TENSOROP(q5_k, q5_k_row_bytes, q5_k_mma_w)
MOE_PREFILL_GROUPED_TENSOROP(q6_k, q6_k_row_bytes_msl, q6_k_mma_w)
