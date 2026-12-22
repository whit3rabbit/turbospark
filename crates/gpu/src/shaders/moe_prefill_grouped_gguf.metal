// ============================================================================
// Expert-grouped routed pair for chunked prefill, K-quant blobs (Q4_K, Q5_K,
// Q6_K). PORT-LOCAL. Concatenated after `moe_prefill_batch_gguf.metal`'s
// whole chain (it uses that chain's row constants, `moe_gguf_*` helpers and
// `moe_fc_*`), never compiled alone.
//
// WHY. The per-route pair (`MOE_PREFILL_KQUANT_PAIR`) gives every (route,
// row) its own SIMD group, so an expert routed by four tokens of a sub-batch
// has its weight rows read and dequantized four times. Here one SIMD group
// owns one (expert chunk, row): it decodes each weight element once and
// multiplies it into one accumulator per routed pair of that expert (up to
// `kGroupedPairs`). llama.cpp's `kernel_mul_mm_id` and Strata's `mm_gu`
// group the same way, with matrix units; this is the BIT-EXACT form
// (docs/QWEN4_EXP.md, "Expert-grouped routed pair"), after Inkling 2's
// scalar grouped pair (`moe_inkling2.metal`, `moe_inkling2_group`).
//
// BIT-IDENTICAL TO THE DECODE PAIR, and the parity test is the evidence
// (`crates/gpu/tests/moe_prefill_grouped_kquant_parity.rs`). Per pair, each
// walk below is `dequant_q*_k_row_simd`'s walk term for term: the same block
// header reads, the same weight expressions, the same fma sequence into ONE
// FP32 accumulator, the same 32-lane `simd_sum`. Only the innermost `i`
// loop over pairs is new, which is exactly how `dequant_kquant_batch.metal`
// batches the GEMVs. These libraries build with `-ffast-math`, so equality
// is a property of the toolchain compiling both to the same reduction: keep
// the expressions textually identical to the row helpers.
//
// The reduction across ranks is NOT done here. Phase 2 writes each pair's
// weighted F32 term (`routing_w * down`, the per-route kernel's `partial`
// value) to `terms`, and `moe_prefill_grouped_reduce` adds them to the seed
// in rank order, the decode kernel's sequence. Chunk order and pair order
// within a chunk therefore move no output bit.
//
// Host contract (`moe_prefill_grouped_gguf.rs`): `chunks` lists (binding,
// start, count) with count in 1..=kGroupedPairs; `pairs[start..start+count]`
// are `token * top_k + rank` within the sub-batch, every pair exactly once.
// ============================================================================

constant constexpr uint kMaxGroupedBindings = 512;
constant constexpr uint kGroupedPairs = 8;

struct RoutedBlobsGrouped {
    device const uint8_t* blob[kMaxGroupedBindings];
};

struct MoeGroupChunk {
    uint binding;   // argument-buffer index of the expert's blob
    uint start;     // first entry of this chunk in `pairs`
    uint count;     // pairs in this chunk, 1..=kGroupedPairs
    uint reserved;
};

// `dequant_q4_k_row_simd`'s walk, one accumulator per pair. `xo[i]` is pair
// i's element offset into `x`.
static inline void q4_k_row_grouped(
    device const uint8_t* W_row,
    device const half* x,
    thread const uint* xo,
    uint n,
    uint N,
    uint lane,
    thread float* acc
) {
    const uint n_blocks = N / kQ4_KBlockElems;
    for (uint b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = W_row + b * kQ4_KBlockBytes;
        ushort d_raw = ushort(blk[0]) | (ushort(blk[1]) << 8);
        ushort dmin_raw = ushort(blk[2]) | (ushort(blk[3]) << 8);
        const float d = float(as_type<half>(d_raw));
        const float dmin = float(as_type<half>(dmin_raw));
        device const uint8_t* packed = blk + kQ4_KScalesAt;
        device const uint8_t* qs = blk + kQ4_KQuantsAt;

        for (uint g = 0; g < kQ4_KBlockElems / (2 * kQ4_KSubElems); ++g) {
            float sc_lo, m_lo, sc_hi, m_hi;
            q4_k_scale_min(2 * g, packed, sc_lo, m_lo);
            q4_k_scale_min(2 * g + 1, packed, sc_hi, m_hi);

            const uint8_t byte = qs[g * kQ4_KSubElems + lane];
            const float w_lo = d * sc_lo * float(byte & 0xF) - dmin * m_lo;
            const float w_hi = d * sc_hi * float(byte >> 4) - dmin * m_hi;

            const uint at = b * kQ4_KBlockElems + g * 2 * kQ4_KSubElems + lane;
            for (uint i = 0; i < n; ++i) {
                device const half* x_i = x + xo[i];
                acc[i] = fma(w_lo, float(x_i[at]), acc[i]);
                acc[i] = fma(w_hi, float(x_i[at + kQ4_KSubElems]), acc[i]);
            }
        }
    }
}

// `dequant_q5_k_row_simd`'s walk, one accumulator per pair.
static inline void q5_k_row_grouped(
    device const uint8_t* W_row,
    device const half* x,
    thread const uint* xo,
    uint n,
    uint N,
    uint lane,
    thread float* acc
) {
    const uint n_blocks = N / kQ5_KBlockElems;
    for (uint b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = W_row + b * kQ5_KBlockBytes;
        const ushort d_raw = ushort(blk[0]) | (ushort(blk[1]) << 8);
        const ushort dmin_raw = ushort(blk[2]) | (ushort(blk[3]) << 8);
        const float d = float(as_type<half>(d_raw));
        const float dmin = float(as_type<half>(dmin_raw));
        device const uint8_t* packed = blk + kQ5_KScalesAt;
        device const uint8_t* qh = blk + kQ5_KQhAt;
        device const uint8_t* ql = blk + kQ5_KQuantsAt;

        const uint8_t bits = qh[lane];

        for (uint g = 0; g < kQ5_KBlockElems / (2 * kQ5_KSubElems); ++g) {
            float sc_lo, m_lo, sc_hi, m_hi;
            q4_k_scale_min(2 * g, packed, sc_lo, m_lo);
            q4_k_scale_min(2 * g + 1, packed, sc_hi, m_hi);

            const uint8_t byte = ql[g * kQ5_KSubElems + lane];
            const float q_lo = float((byte & 0xF) + (((bits >> (2 * g)) & 1) << 4));
            const float q_hi = float((byte >> 4) + (((bits >> (2 * g + 1)) & 1) << 4));
            const float w_lo = d * sc_lo * q_lo - dmin * m_lo;
            const float w_hi = d * sc_hi * q_hi - dmin * m_hi;

            const uint at = b * kQ5_KBlockElems + g * 2 * kQ5_KSubElems + lane;
            for (uint i = 0; i < n; ++i) {
                device const half* x_i = x + xo[i];
                acc[i] = fma(w_lo, float(x_i[at]), acc[i]);
                acc[i] = fma(w_hi, float(x_i[at + kQ5_KSubElems]), acc[i]);
            }
        }
    }
}

// `dequant_q6_k_row_simd`'s walk, one accumulator per pair.
static inline void q6_k_row_grouped(
    device const uint8_t* W_row,
    device const half* x,
    thread const uint* xo,
    uint n,
    uint N,
    uint lane,
    thread float* acc
) {
    const uint n_blocks = N / kQ6_KBlockElems;
    for (uint b = 0; b < n_blocks; ++b) {
        device const uint8_t* blk = W_row + b * kQ6_KBlockBytes;
        const ushort d_raw = ushort(blk[kQ6_KDAt]) | (ushort(blk[kQ6_KDAt + 1]) << 8);
        const float d = float(as_type<half>(d_raw));

        for (uint h = 0; h < kQ6_KBlockElems / kQ6_KHalfElems; ++h) {
            device const uint8_t* ql = blk + h * 64;
            device const uint8_t* qh = blk + kQ6_KQhAt + h * 32;
            device const uint8_t* sc = blk + kQ6_KScalesAt + h * 8;
            const uint is = lane / kQ6_KSubElems;

            const uint8_t lo = ql[lane];
            const uint8_t hi = ql[lane + 32];
            const uint8_t bits = qh[lane];
            const float q0 = float(int((lo & 0xF) | ((bits & 3) << 4)) - 32);
            const float q1 = float(int((hi & 0xF) | (((bits >> 2) & 3) << 4)) - 32);
            const float q2 = float(int((lo >> 4) | (((bits >> 4) & 3) << 4)) - 32);
            const float q3 = float(int((hi >> 4) | (((bits >> 6) & 3) << 4)) - 32);

            const uint at = b * kQ6_KBlockElems + h * kQ6_KHalfElems + lane;
            for (uint i = 0; i < n; ++i) {
                device const half* x_i = x + xo[i];
                acc[i] = fma(d * float(as_type<int8_t>(sc[is])) * q0, float(x_i[at]), acc[i]);
                acc[i] = fma(d * float(as_type<int8_t>(sc[is + 2])) * q1, float(x_i[at + 32]), acc[i]);
                acc[i] = fma(d * float(as_type<int8_t>(sc[is + 4])) * q2, float(x_i[at + 64]), acc[i]);
                acc[i] = fma(d * float(as_type<int8_t>(sc[is + 6])) * q3, float(x_i[at + 96]), acc[i]);
            }
        }
    }
}

// Phase 1: acts[pair * F + f] = glu(gate_f(x_token), up_f(x_token)) for every
// pair of a chunk. Grid (ceil(F / 8), chunks), 256 threads, one SIMD group
// per row f. A chunk whose binding is out of range writes nothing, like the
// per-route kernel's early return on an out-of-range slot.
//
// Phase 2: terms[pair * D + d] = routing_w[pair] * down_d(acts[pair]) for
// every pair of a chunk. Grid (ceil(D / 8), chunks). An out-of-range binding
// writes zero terms, the per-route kernel's masked zero partial.
#define MOE_PREFILL_GROUPED_KQUANT(NAME, ROW_BYTES, ROWFN)                               \
[[kernel, max_total_threads_per_threadgroup(256)]]                                       \
kernel void moe_prefill_grouped_phase1_##NAME(                                           \
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],                      \
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],                      \
    device const half*               x               [[buffer(2)]],                      \
    device half*                     acts            [[buffer(3)]],                      \
    constant uint&                   D               [[buffer(4)]],                      \
    constant uint&                   F               [[buffer(5)]],                      \
    constant uint&                   top_k           [[buffer(6)]],                      \
    device const MoeGroupChunk*      chunks          [[buffer(7)]],                      \
    device const uint*               pairs           [[buffer(8)]],                      \
    constant uint&                   bound           [[buffer(9)]],                      \
    uint2                            tg              [[threadgroup_position_in_grid]],   \
    uint                             sg_idx          [[simdgroup_index_in_threadgroup]], \
    uint                             lane            [[thread_index_in_simdgroup]]       \
) {                                                                                      \
    const uint DD = moe_fc_d(D);                                                         \
    const uint FF = moe_fc_f(F);                                                         \
    const uint KK = moe_fc_top_k(top_k);                                                 \
    const uint f = tg.x * 8 + sg_idx;                                                    \
    if (f >= FF) return;                                                                 \
    const MoeGroupChunk c = chunks[tg.y];                                                \
    /* S3: `c.binding` indexes a fixed-size argument-buffer array. */                    \
    if (c.binding >= min(bound, kMaxGroupedBindings)) return;                            \
    const uint n = min(c.count, kGroupedPairs);                                          \
    device const uint8_t* base = routed.blob[c.binding];                                 \
    const ExpertOffsets re = routed_offsets;                                             \
    uint p[kGroupedPairs];                                                               \
    uint xo[kGroupedPairs];                                                              \
    float g[kGroupedPairs];                                                              \
    float u[kGroupedPairs];                                                              \
    for (uint i = 0; i < n; ++i) {                                                       \
        p[i] = pairs[c.start + i];                                                       \
        xo[i] = (p[i] / KK) * DD;                                                        \
        g[i] = 0.0f;                                                                     \
        u[i] = 0.0f;                                                                     \
    }                                                                                    \
    const uint row_bytes = ROW_BYTES(DD);                                                \
    ROWFN(base + re.gate_W_off + f * row_bytes, x, xo, n, DD, lane, g);                  \
    ROWFN(base + re.up_W_off + f * row_bytes, x, xo, n, DD, lane, u);                    \
    for (uint i = 0; i < n; ++i) {                                                       \
        const float gate = simd_sum(g[i]);                                               \
        const float up = simd_sum(u[i]);                                                 \
        if (lane == 0) {                                                                 \
            acts[p[i] * FF + f] = half(moe_gguf_glu(gate, up, base, re));                \
        }                                                                                \
    }                                                                                    \
}                                                                                        \
                                                                                         \
[[kernel, max_total_threads_per_threadgroup(256)]]                                       \
kernel void moe_prefill_grouped_phase2_##NAME(                                           \
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],                      \
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],                      \
    device const half*               acts            [[buffer(2)]],                      \
    device const half*               routing_w       [[buffer(3)]],                      \
    device float*                    terms           [[buffer(4)]],                      \
    constant uint&                   D               [[buffer(5)]],                      \
    constant uint&                   F               [[buffer(6)]],                      \
    constant uint&                   top_k           [[buffer(7)]],                      \
    device const MoeGroupChunk*      chunks          [[buffer(8)]],                      \
    device const uint*               pairs           [[buffer(9)]],                      \
    constant uint&                   bound           [[buffer(10)]],                     \
    uint2                            tg              [[threadgroup_position_in_grid]],   \
    uint                             sg_idx          [[simdgroup_index_in_threadgroup]], \
    uint                             lane            [[thread_index_in_simdgroup]]       \
) {                                                                                      \
    const uint DD = moe_fc_d(D);                                                         \
    const uint FF = moe_fc_f(F);                                                         \
    const uint d = tg.x * 8 + sg_idx;                                                    \
    if (d >= DD) return;                                                                 \
    const MoeGroupChunk c = chunks[tg.y];                                                \
    const uint n = min(c.count, kGroupedPairs);                                          \
    if (c.binding >= min(bound, kMaxGroupedBindings)) {                                  \
        if (lane == 0) {                                                                 \
            for (uint i = 0; i < n; ++i) terms[pairs[c.start + i] * DD + d] = 0.0f;      \
        }                                                                                \
        return;                                                                          \
    }                                                                                    \
    device const uint8_t* base = routed.blob[c.binding];                                 \
    const ExpertOffsets re = routed_offsets;                                             \
    uint p[kGroupedPairs];                                                               \
    uint xo[kGroupedPairs];                                                              \
    float v[kGroupedPairs];                                                              \
    for (uint i = 0; i < n; ++i) {                                                       \
        p[i] = pairs[c.start + i];                                                       \
        xo[i] = p[i] * FF;                                                               \
        v[i] = 0.0f;                                                                     \
    }                                                                                    \
    ROWFN(base + re.down_W_off + d * ROW_BYTES(FF), acts, xo, n, FF, lane, v);           \
    for (uint i = 0; i < n; ++i) {                                                       \
        const float value = simd_sum(v[i]);                                              \
        if (lane == 0) {                                                                 \
            terms[p[i] * DD + d] = float(routing_w[p[i]]) * moe_gguf_down(value, base, re); \
        }                                                                                \
    }                                                                                    \
}

MOE_PREFILL_GROUPED_KQUANT(q4_k, q4_k_row_bytes, q4_k_row_grouped)
MOE_PREFILL_GROUPED_KQUANT(q5_k, q5_k_row_bytes, q5_k_row_grouped)
MOE_PREFILL_GROUPED_KQUANT(q6_k, q6_k_row_bytes_msl, q6_k_row_grouped)

// y[t * D + d] = seed + sum over rank of terms[(t * top_k + rank) * D + d],
// seeded and then in rank order: the per-route phase 2's final loop, and
// the decode kernel's sequence. One thread per output element.
[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void moe_prefill_grouped_reduce(
    device const float*  terms     [[buffer(0)]],
    device const half*   residual  [[buffer(1)]],
    device half*         y         [[buffer(2)]],
    constant uint&       D         [[buffer(3)]],
    constant uint&       top_k     [[buffer(4)]],
    constant uint&       tokens    [[buffer(5)]],
    uint                 gid       [[thread_position_in_grid]]
) {
    const uint DD = moe_fc_d(D);
    const uint KK = moe_fc_top_k(top_k);
    const uint t = gid / DD;
    const uint d = gid % DD;
    if (t >= tokens) return;
    float acc = moe_gguf_residual(residual + t * DD, d);
    for (uint rank = 0; rank < KK && rank < kMaxStreamedExperts; ++rank) {
        acc += terms[(t * KK + rank) * DD + d];
    }
    y[t * DD + d] = half(acc);
}

// ============================================================================
// Matrix-unit form of the expert-grouped pair (`TURBOSPARK_QWEN4_PREFILL_MMA`,
// KL-BOUNDED, NOT bit-exact). Same chunk and pair lists (up to
// `kGroupedMmaPairs` per chunk), same F32 terms and the same rank-order
// reduce as the exact pair above, but each expert's weight rows are
// multiplied with up to 32 of its pairs at a time on FP32 simdgroup_matrix
// with register operands. After Inkling 2's matrix-unit grouped pair
// (`moe_inkling2.metal`, `INK_PAIR_GROUPED_MMA`): the same lane layout and
// k order, with K-quant weight decode in place of NVFP4/MXFP8.
//
// K runs in blocks of 64 with k-slot kk of step s at physical column
// 8 kk + s. A lane's weight k-slots are fn and fn + 1, i.e. block columns
// 8 fn .. 8 fn + 15 (fn even): 16 consecutive elements, which always sit in
// one Q4_K/Q5_K 32-element sub-block and one Q6_K 16-element scale group, so
// a lane decodes one scale (and min) per block. Its input k-slot fm is
// columns 8 fm .. 8 fm + 7 of each pair's row. One simdgroup = 8 weight
// rows; 4 simdgroups per threadgroup; up to 4 pair tiles of 8 per chunk.
//
// K-quant weights (d * sc * q - dmin * m) are not exact in half, so the
// operands are FP32. Accumulation order differs from the decode walk, which
// is why this form is KL-bounded. A pair's result depends only on its own
// input row (C[i][j] reads weight row i and pair column j), not on which
// pairs share its chunk, so the prefill stays independent of chunking.
// ============================================================================

constant constexpr uint kGroupedMmaPairs = 32;
constant constexpr uint kGmmSG = 4;
constant constexpr uint kGmmRowsPerTG = 8 * kGmmSG;
constant constexpr uint kGmmTiles = kGroupedMmaPairs / 8;

// (row, first column) of a lane's two elements in an 8x8 simdgroup matrix.
inline uint2 gmm_coord(uint lane) {
    const uint q = lane >> 2;
    return uint2((q & 4u) | ((lane >> 1) & 3u), ((q & 2u) << 1) | ((lane & 1u) << 1));
}

static inline float gmm_f16_at(device const uint8_t* p) {
    const ushort raw = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(raw));
}

// 16 consecutive bytes at 2-byte alignment, which is all the blob offsets
// promise (`MoeExpertOffsets`). Reading a lane's 16 codes at once instead of a
// byte at a time is most of what a rearranged weight layout would buy
// (docs/QWEN4_EXP.md, "Weight layout for the matrix-unit expert pair").
static inline uint4 gmm_load16(device const uint8_t* p) {
    device const ushort* s = (device const ushort*)p;
    return uint4(uint(s[0]) | (uint(s[1]) << 16), uint(s[2]) | (uint(s[3]) << 16),
                 uint(s[4]) | (uint(s[5]) << 16), uint(s[6]) | (uint(s[7]) << 16));
}

// w[t] = a * q[t] - b over the 16 byte-wide codes of `q`.
static inline void gmm_affine16(uint4 q, float a, float b, thread float* w) {
    for (uint c = 0; c < 4u; ++c) {
        const float4 v = float4(as_type<uchar4>(q[c]));
        for (uint t = 0; t < 4u; ++t) w[4u * c + t] = a * v[t] - b;
    }
}

// w[t] = element e0 + t of a Q4_K row, t < 16; e0 % 16 == 0.
static inline void q4_k_mma_w(device const uint8_t* row, uint e0, thread float* w) {
    device const uint8_t* blk = row + (e0 / kQ4_KBlockElems) * kQ4_KBlockBytes;
    const uint o = e0 % kQ4_KBlockElems;
    const uint g = o / 64u, i = o % 64u, hi = i >= 32u ? 1u : 0u;
    float sc, m;
    q4_k_scale_min(2u * g + hi, blk + kQ4_KScalesAt, sc, m);
    const uint4 q = gmm_load16(blk + kQ4_KQuantsAt + g * 32u + (i % 32u)) >> (hi * 4u);
    gmm_affine16(q & 0x0F0F0F0Fu, gmm_f16_at(blk) * sc, gmm_f16_at(blk + 2) * m, w);
}

// Q5_K: Q4_K plus the fifth bit, bit 2g (+1 for the high half) of qh.
static inline void q5_k_mma_w(device const uint8_t* row, uint e0, thread float* w) {
    device const uint8_t* blk = row + (e0 / kQ5_KBlockElems) * kQ5_KBlockBytes;
    const uint o = e0 % kQ5_KBlockElems;
    const uint g = o / 64u, i = o % 64u, hi = i >= 32u ? 1u : 0u;
    float sc, m;
    q4_k_scale_min(2u * g + hi, blk + kQ5_KScalesAt, sc, m);
    const uint4 ql = gmm_load16(blk + kQ5_KQuantsAt + g * 32u + (i % 32u)) >> (hi * 4u);
    const uint4 qh = gmm_load16(blk + kQ5_KQhAt + (i % 32u)) >> (2u * g + hi);
    gmm_affine16((ql & 0x0F0F0F0Fu) | ((qh & 0x01010101u) << 4),
                 gmm_f16_at(blk) * sc, gmm_f16_at(blk + 2) * m, w);
}

// Q6_K: element p of half h has ql nibble (p < 64 low, else high) of
// ql[h * 64 + p % 64], two high bits (qh[h * 32 + p % 32] >> 2 (p / 32)),
// bias 32, and signed scale h * 8 + p / 16.
static inline void q6_k_mma_w(device const uint8_t* row, uint e0, thread float* w) {
    device const uint8_t* blk = row + (e0 / kQ6_KBlockElems) * kQ6_KBlockBytes;
    const uint o = e0 % kQ6_KBlockElems;
    const uint h = o / kQ6_KHalfElems, p = o % kQ6_KHalfElems;
    const float a = gmm_f16_at(blk + kQ6_KDAt)
        * float(as_type<int8_t>(blk[kQ6_KScalesAt + h * 8u + p / 16u]));
    const uint4 ql = gmm_load16(blk + h * 64u + (p % 64u)) >> (p >= 64u ? 4u : 0u);
    const uint4 qh = gmm_load16(blk + kQ6_KQhAt + h * 32u + (p % 32u)) >> (2u * (p / 32u));
    const uint4 q = (ql & 0x0F0F0F0Fu) | ((qh & 0x03030303u) << 4);
    for (uint c = 0; c < 4u; ++c) {
        const int4 v = int4(as_type<uchar4>(q[c])) - 32;
        for (uint t = 0; t < 4u; ++t) w[4u * c + t] = a * float(v[t]);
    }
}

static inline void gmm_mac(thread float2& c, float a0, float a1, float b0, float b1) {
    simdgroup_float8x8 A, B, C;
    A.thread_elements()[0] = a0;
    A.thread_elements()[1] = a1;
    B.thread_elements()[0] = b0;
    B.thread_elements()[1] = b1;
    C.thread_elements()[0] = c.x;
    C.thread_elements()[1] = c.y;
    simdgroup_multiply_accumulate(C, A, B, C);
    c = float2(C.thread_elements()[0], C.thread_elements()[1]);
}

// 8 contiguous halfs at `x`, or zeros for a column past the chunk.
static inline void gmm_x8(device const half* x, bool live, thread float* out) {
    if (!live) {
        for (uint i = 0; i < 8u; ++i) out[i] = 0.0f;
        return;
    }
    const half4 a = *(device const half4*)x;
    const half4 b = *(device const half4*)(x + 4);
    out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
}

#define MOE_PREFILL_GROUPED_MMA(NAME, ROW_BYTES, WFN)                                    \
[[kernel, max_total_threads_per_threadgroup(128)]]                                       \
kernel void moe_prefill_grouped_mma_phase1_##NAME(                                       \
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],                      \
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],                      \
    device const half*               x               [[buffer(2)]],                      \
    device half*                     acts            [[buffer(3)]],                      \
    constant uint&                   D               [[buffer(4)]],                      \
    constant uint&                   F               [[buffer(5)]],                      \
    constant uint&                   top_k           [[buffer(6)]],                      \
    device const MoeGroupChunk*      chunks          [[buffer(7)]],                      \
    device const uint*               pairs           [[buffer(8)]],                      \
    constant uint&                   bound           [[buffer(9)]],                      \
    uint2                            tg              [[threadgroup_position_in_grid]],   \
    uint                             sg_idx          [[simdgroup_index_in_threadgroup]], \
    uint                             lane            [[thread_index_in_simdgroup]]       \
) {                                                                                      \
    const uint DD = moe_fc_d(D);                                                         \
    const uint FF = moe_fc_f(F);                                                         \
    const uint KK = moe_fc_top_k(top_k);                                                 \
    const uint f0 = tg.x * kGmmRowsPerTG + sg_idx * 8u;                                  \
    if (f0 >= FF) return;                                                                \
    const MoeGroupChunk c = chunks[tg.y];                                                \
    /* S3: `c.binding` indexes a fixed-size argument-buffer array. */                    \
    if (c.binding >= min(bound, kMaxGroupedBindings)) return;                            \
    const uint n = min(c.count, kGroupedMmaPairs);                                       \
    const uint ntile = (n + 7u) / 8u;                                                    \
    device const uint8_t* base = routed.blob[c.binding];                                 \
    const ExpertOffsets re = routed_offsets;                                             \
    const uint2 co = gmm_coord(lane);                                                    \
    const uint fm = co.x, fn = co.y;                                                     \
    const uint f = f0 + fm;                                                              \
    const bool live_f = f < FF;                                                          \
    const uint row_bytes = ROW_BYTES(DD);                                                \
    device const uint8_t* grow = base + re.gate_W_off + (live_f ? f : f0) * row_bytes;   \
    device const uint8_t* urow = base + re.up_W_off + (live_f ? f : f0) * row_bytes;     \
    uint xa_off[kGmmTiles], xb_off[kGmmTiles];                                           \
    bool la[kGmmTiles], lb[kGmmTiles];                                                   \
    float2 ag[kGmmTiles], au[kGmmTiles];                                                 \
    for (uint tt = 0; tt < kGmmTiles; ++tt) {                                            \
        const uint pa = tt * 8u + fn, pb = pa + 1u;                                      \
        la[tt] = pa < n;                                                                 \
        lb[tt] = pb < n;                                                                 \
        xa_off[tt] = la[tt] ? (pairs[c.start + pa] / KK) * DD + 8u * fm : 0u;            \
        xb_off[tt] = lb[tt] ? (pairs[c.start + pb] / KK) * DD + 8u * fm : 0u;            \
        ag[tt] = float2(0.0f);                                                           \
        au[tt] = float2(0.0f);                                                           \
    }                                                                                    \
    for (uint kb = 0; kb < DD; kb += 64u) {                                              \
        float wg[16], wu[16];                                                            \
        WFN(grow, kb + 8u * fn, wg);                                                     \
        WFN(urow, kb + 8u * fn, wu);                                                     \
        for (uint tt = 0; tt < ntile; ++tt) {                                            \
            float xa[8], xb[8];                                                          \
            gmm_x8(x + xa_off[tt] + kb, la[tt], xa);                                     \
            gmm_x8(x + xb_off[tt] + kb, lb[tt], xb);                                     \
            for (uint st = 0; st < 8u; ++st) {                                           \
                gmm_mac(ag[tt], wg[st], wg[8u + st], xa[st], xb[st]);                    \
                gmm_mac(au[tt], wu[st], wu[8u + st], xa[st], xb[st]);                    \
            }                                                                            \
        }                                                                                \
    }                                                                                    \
    if (!live_f) return;                                                                 \
    for (uint tt = 0; tt < ntile; ++tt) {                                                \
        for (uint h = 0; h < 2u; ++h) {                                                  \
            const uint pi = tt * 8u + fn + h;                                            \
            if (pi >= n) continue;                                                       \
            const uint p = pairs[c.start + pi];                                          \
            const float g = h == 0u ? ag[tt].x : ag[tt].y;                               \
            const float u = h == 0u ? au[tt].x : au[tt].y;                               \
            acts[p * FF + f] = half(moe_gguf_glu(g, u, base, re));                       \
        }                                                                                \
    }                                                                                    \
}                                                                                        \
                                                                                         \
[[kernel, max_total_threads_per_threadgroup(128)]]                                       \
kernel void moe_prefill_grouped_mma_phase2_##NAME(                                       \
    device const RoutedBlobsGrouped& routed          [[buffer(0)]],                      \
    constant ExpertOffsets&          routed_offsets  [[buffer(1)]],                      \
    device const half*               acts            [[buffer(2)]],                      \
    device const half*               routing_w       [[buffer(3)]],                      \
    device float*                    terms           [[buffer(4)]],                      \
    constant uint&                   D               [[buffer(5)]],                      \
    constant uint&                   F               [[buffer(6)]],                      \
    constant uint&                   top_k           [[buffer(7)]],                      \
    device const MoeGroupChunk*      chunks          [[buffer(8)]],                      \
    device const uint*               pairs           [[buffer(9)]],                      \
    constant uint&                   bound           [[buffer(10)]],                     \
    uint2                            tg              [[threadgroup_position_in_grid]],   \
    uint                             sg_idx          [[simdgroup_index_in_threadgroup]], \
    uint                             lane            [[thread_index_in_simdgroup]]       \
) {                                                                                      \
    const uint DD = moe_fc_d(D);                                                         \
    const uint FF = moe_fc_f(F);                                                         \
    const uint d0 = tg.x * kGmmRowsPerTG + sg_idx * 8u;                                  \
    if (d0 >= DD) return;                                                                \
    const MoeGroupChunk c = chunks[tg.y];                                                \
    const uint n = min(c.count, kGroupedMmaPairs);                                       \
    if (c.binding >= min(bound, kMaxGroupedBindings)) {                                  \
        for (uint i = lane; i < n; i += 32u) {                                           \
            const uint p = pairs[c.start + i];                                           \
            for (uint r = 0; r < 8u && d0 + r < DD; ++r) terms[p * DD + d0 + r] = 0.0f;  \
        }                                                                                \
        return;                                                                          \
    }                                                                                    \
    const uint ntile = (n + 7u) / 8u;                                                    \
    device const uint8_t* base = routed.blob[c.binding];                                 \
    const ExpertOffsets re = routed_offsets;                                             \
    const uint2 co = gmm_coord(lane);                                                    \
    const uint fm = co.x, fn = co.y;                                                     \
    const uint d = d0 + fm;                                                              \
    const bool live_d = d < DD;                                                          \
    device const uint8_t* drow = base + re.down_W_off + (live_d ? d : d0) * ROW_BYTES(FF); \
    uint xa_off[kGmmTiles], xb_off[kGmmTiles];                                           \
    bool la[kGmmTiles], lb[kGmmTiles];                                                   \
    float2 ac[kGmmTiles];                                                                \
    for (uint tt = 0; tt < kGmmTiles; ++tt) {                                            \
        const uint pa = tt * 8u + fn, pb = pa + 1u;                                      \
        la[tt] = pa < n;                                                                 \
        lb[tt] = pb < n;                                                                 \
        xa_off[tt] = la[tt] ? pairs[c.start + pa] * FF + 8u * fm : 0u;                   \
        xb_off[tt] = lb[tt] ? pairs[c.start + pb] * FF + 8u * fm : 0u;                   \
        ac[tt] = float2(0.0f);                                                           \
    }                                                                                    \
    for (uint kb = 0; kb < FF; kb += 64u) {                                              \
        float w[16];                                                                     \
        WFN(drow, kb + 8u * fn, w);                                                      \
        for (uint tt = 0; tt < ntile; ++tt) {                                            \
            float xa[8], xb[8];                                                          \
            gmm_x8(acts + xa_off[tt] + kb, la[tt], xa);                                  \
            gmm_x8(acts + xb_off[tt] + kb, lb[tt], xb);                                  \
            for (uint st = 0; st < 8u; ++st) {                                           \
                gmm_mac(ac[tt], w[st], w[8u + st], xa[st], xb[st]);                      \
            }                                                                            \
        }                                                                                \
    }                                                                                    \
    if (!live_d) return;                                                                 \
    for (uint tt = 0; tt < ntile; ++tt) {                                                \
        for (uint h = 0; h < 2u; ++h) {                                                  \
            const uint pi = tt * 8u + fn + h;                                            \
            if (pi >= n) continue;                                                       \
            const uint p = pairs[c.start + pi];                                          \
            const float v = h == 0u ? ac[tt].x : ac[tt].y;                               \
            terms[p * DD + d] = float(routing_w[p]) * moe_gguf_down(v, base, re);        \
        }                                                                                \
    }                                                                                    \
}

MOE_PREFILL_GROUPED_MMA(q4_k, q4_k_row_bytes, q4_k_mma_w)
MOE_PREFILL_GROUPED_MMA(q5_k, q5_k_row_bytes, q5_k_mma_w)
MOE_PREFILL_GROUPED_MMA(q6_k, q6_k_row_bytes_msl, q6_k_mma_w)
