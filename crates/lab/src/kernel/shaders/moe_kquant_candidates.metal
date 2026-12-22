// ============================================================================
// Candidate weight reads for the matrix-unit grouped K-quant expert pair,
// timed by `tslab kernel --bench moe_kquant`. BENCH ONLY: no engine path
// dispatches these. Appended to the shipped pair's own source, they
// instantiate its `MOE_PREFILL_GROUPED_MMA` body with another way to read a
// lane's 16 weights, so nothing but the read differs. All of them compute
// `a * q - b` from the same integers, so the output bits must not move.
//
//   vec      today's block layout, the 16 code bytes in wide loads
//   blocks8  whole superblocks regrouped so 8 rows' blocks sit together;
//            the decode is the shipped one, so this isolates block order
//   strips   the 8-row tile's bytes in the order its lanes read them, with
//            the 6-bit scales unpacked to bytes (Q4_K +2.8%, Q5_K +2.3%,
//            Q6_K +0%). The layout of `docs/SPLASH_KERNELS.md` for K-quants
//
// A tiled read needs the row's place in its tile and the tile's base. `fm` is
// the shipped body's row-in-tile, and its row pointer is `tile + fm * stride`,
// so the base is recovered from it. The stride depends on the width, which is
// D in phase 1 and F in phase 2: each candidate is instantiated once per
// phase (`_p1` is only valid as phase 1, `_p2` as phase 2).
// ============================================================================

// 16 consecutive bytes. Q4_K and Q5_K blocks are multiples of 16 bytes and
// their code runs start on one, so the load is aligned.
static inline uint4 cand_load16(device const uint8_t* p) {
    return *(device const uint4*)p;
}
// The same at 2-byte alignment (a 210-byte Q6_K block).
static inline uint4 cand_load16_a2(device const uint8_t* p) {
    device const ushort* s = (device const ushort*)p;
    return uint4(uint(s[0]) | (uint(s[1]) << 16), uint(s[2]) | (uint(s[3]) << 16),
                 uint(s[4]) | (uint(s[5]) << 16), uint(s[6]) | (uint(s[7]) << 16));
}

static inline void q4_k_vec_w(device const uint8_t* row, uint e0, thread float* w) {
    device const uint8_t* blk = row + (e0 / kQ4_KBlockElems) * kQ4_KBlockBytes;
    const uint o = e0 % kQ4_KBlockElems;
    const uint g = o / 64u, i = o % 64u, hi = i >= 32u ? 1u : 0u;
    float sc, m;
    q4_k_scale_min(2u * g + hi, blk + kQ4_KScalesAt, sc, m);
    const half2 dd = *(device const half2*)blk;
    const float a = float(dd.x) * sc, b = float(dd.y) * m;
    const uint4 q = (cand_load16(blk + kQ4_KQuantsAt + g * 32u + (i % 32u)) >> (hi * 4u))
        & 0x0F0F0F0Fu;
    for (uint c = 0; c < 4u; ++c) {
        const float4 v = float4(as_type<uchar4>(q[c]));
        for (uint t = 0; t < 4u; ++t) w[4u * c + t] = a * v[t] - b;
    }
}

static inline void q5_k_vec_w(device const uint8_t* row, uint e0, thread float* w) {
    device const uint8_t* blk = row + (e0 / kQ5_KBlockElems) * kQ5_KBlockBytes;
    const uint o = e0 % kQ5_KBlockElems;
    const uint g = o / 64u, i = o % 64u, hi = i >= 32u ? 1u : 0u;
    float sc, m;
    q4_k_scale_min(2u * g + hi, blk + kQ5_KScalesAt, sc, m);
    const half2 dd = *(device const half2*)blk;
    const float a = float(dd.x) * sc, b = float(dd.y) * m;
    const uint4 ql = cand_load16(blk + kQ5_KQuantsAt + g * 32u + (i % 32u));
    const uint4 qh = cand_load16(blk + kQ5_KQhAt + (i % 32u));
    const uint4 q = ((ql >> (hi * 4u)) & 0x0F0F0F0Fu)
        | (((qh >> (2u * g + hi)) & 0x01010101u) << 4);
    for (uint c = 0; c < 4u; ++c) {
        const float4 v = float4(as_type<uchar4>(q[c]));
        for (uint t = 0; t < 4u; ++t) w[4u * c + t] = a * v[t] - b;
    }
}

static inline void q6_k_vec_w(device const uint8_t* row, uint e0, thread float* w) {
    device const uint8_t* blk = row + (e0 / kQ6_KBlockElems) * kQ6_KBlockBytes;
    const uint o = e0 % kQ6_KBlockElems;
    const uint h = o / kQ6_KHalfElems, p = o % kQ6_KHalfElems;
    const float a = float(*(device const half*)(blk + kQ6_KDAt))
        * float(as_type<int8_t>(blk[kQ6_KScalesAt + h * 8u + p / 16u]));
    const uint4 ql = cand_load16_a2(blk + h * 64u + (p % 64u));
    const uint4 qh = cand_load16_a2(blk + kQ6_KQhAt + h * 32u + (p % 32u));
    const uint4 q = ((ql >> (p >= 64u ? 4u : 0u)) & 0x0F0F0F0Fu)
        | (((qh >> (2u * (p / 32u))) & 0x03030303u) << 4);
    for (uint c = 0; c < 4u; ++c) {
        const int4 v = int4(as_type<uchar4>(q[c])) - 32;
        for (uint t = 0; t < 4u; ++t) w[4u * c + t] = a * float(v[t]);
    }
}

// --- blocks8: block b of tile row r at tile + (8 b + r) * block bytes -------

#define CAND_BLOCKS8(NAME, BLOCK_BYTES, ROW_BYTES)                                       \
static inline void NAME##_blocks8_w(                                                     \
    device const uint8_t* row, uint fm, uint n, uint e0, thread float* w) {              \
    device const uint8_t* tile = row - fm * ROW_BYTES(n);                                \
    const uint b = e0 / 256u;                                                            \
    NAME##_mma_w(tile + (8u * b + fm) * BLOCK_BYTES, e0 % 256u, w);                      \
}
CAND_BLOCKS8(q4_k, kQ4_KBlockBytes, q4_k_row_bytes)
CAND_BLOCKS8(q5_k, kQ5_KBlockBytes, q5_k_row_bytes)
CAND_BLOCKS8(q6_k, kQ6_KBlockBytes, q6_k_row_bytes_msl)

// --- strips: one record per 8 rows x 256 columns, `pack_strips` in
// `moe_kquant.rs`. Lane slot s = 4 * row + column run (16 columns each).
//   Q4_K  1184 B: (d, dmin) half2[8] | (sc, m) uchar2[4 g][8 row][2 half]
//                 | codes uint2[4 g][32 s]
//   Q5_K  1440 B: the same | fifth bits ushort[4 g][32 s]
//   Q6_K  1680 B: d half[8] | sc int8[4 g][32 s] | low nibbles uint2[4 g][32 s]
//                 | high pairs uint[4 g][32 s]

static inline uint q4_k_strip_row_bytes(uint n) { return n / 256u * 148u; }
static inline uint q5_k_strip_row_bytes(uint n) { return n / 256u * 180u; }
static inline uint q6_k_strip_row_bytes(uint n) { return n / 256u * 210u; }

static inline void q4_k_strips_w(
    device const uint8_t* row, uint fm, uint n, uint e0, thread float* w) {
    device const uint8_t* rec = row - fm * q4_k_strip_row_bytes(n) + (e0 / 256u) * 1184u;
    const uint g = (e0 % 256u) / 64u, run = (e0 % 64u) / 16u, s = 4u * fm + run;
    const half2 dd = ((device const half2*)rec)[fm];
    const uchar2 sm = ((device const uchar2*)(rec + 32))[16u * g + 2u * fm + run / 2u];
    const float a = float(dd.x) * float(sm.x), b = float(dd.y) * float(sm.y);
    const uint2 q = ((device const uint2*)(rec + 160))[32u * g + s];
    for (uint t = 0; t < 8u; ++t) {
        w[t] = a * float((q.x >> (4u * t)) & 0xFu) - b;
        w[8u + t] = a * float((q.y >> (4u * t)) & 0xFu) - b;
    }
}

static inline void q5_k_strips_w(
    device const uint8_t* row, uint fm, uint n, uint e0, thread float* w) {
    device const uint8_t* rec = row - fm * q5_k_strip_row_bytes(n) + (e0 / 256u) * 1440u;
    const uint g = (e0 % 256u) / 64u, run = (e0 % 64u) / 16u, s = 4u * fm + run;
    const half2 dd = ((device const half2*)rec)[fm];
    const uchar2 sm = ((device const uchar2*)(rec + 32))[16u * g + 2u * fm + run / 2u];
    const float a = float(dd.x) * float(sm.x), b = float(dd.y) * float(sm.y);
    const uint2 q = ((device const uint2*)(rec + 160))[32u * g + s];
    const uint h = ((device const ushort*)(rec + 1184))[32u * g + s];
    for (uint t = 0; t < 8u; ++t) {
        w[t] = a * float(((q.x >> (4u * t)) & 0xFu) | (((h >> t) & 1u) << 4)) - b;
        w[8u + t] = a * float(((q.y >> (4u * t)) & 0xFu) | (((h >> (8u + t)) & 1u) << 4)) - b;
    }
}

static inline void q6_k_strips_w(
    device const uint8_t* row, uint fm, uint n, uint e0, thread float* w) {
    device const uint8_t* rec = row - fm * q6_k_strip_row_bytes(n) + (e0 / 256u) * 1680u;
    const uint g = (e0 % 256u) / 64u, run = (e0 % 64u) / 16u, s = 4u * fm + run;
    const float a = float(((device const half*)rec)[fm])
        * float(((device const int8_t*)(rec + 16))[32u * g + s]);
    const uint2 q = ((device const uint2*)(rec + 144))[32u * g + s];
    const uint h = ((device const uint*)(rec + 1168))[32u * g + s];
    for (uint t = 0; t < 8u; ++t) {
        w[t] = a * float(int(((q.x >> (4u * t)) & 0xFu) | (((h >> (2u * t)) & 3u) << 4)) - 32);
        w[8u + t] =
            a * float(int(((q.y >> (4u * t)) & 0xFu) | (((h >> (16u + 2u * t)) & 3u) << 4)) - 32);
    }
}

// `DD`, `FF` and `fm` are locals of the shipped body these expand inside.
#define q4_k_blocks8_p1(R, E, W) q4_k_blocks8_w(R, fm, DD, E, W)
#define q4_k_blocks8_p2(R, E, W) q4_k_blocks8_w(R, fm, FF, E, W)
#define q5_k_blocks8_p1(R, E, W) q5_k_blocks8_w(R, fm, DD, E, W)
#define q5_k_blocks8_p2(R, E, W) q5_k_blocks8_w(R, fm, FF, E, W)
#define q6_k_blocks8_p1(R, E, W) q6_k_blocks8_w(R, fm, DD, E, W)
#define q6_k_blocks8_p2(R, E, W) q6_k_blocks8_w(R, fm, FF, E, W)
#define q4_k_strips_p1(R, E, W) q4_k_strips_w(R, fm, DD, E, W)
#define q4_k_strips_p2(R, E, W) q4_k_strips_w(R, fm, FF, E, W)
#define q5_k_strips_p1(R, E, W) q5_k_strips_w(R, fm, DD, E, W)
#define q5_k_strips_p2(R, E, W) q5_k_strips_w(R, fm, FF, E, W)
#define q6_k_strips_p1(R, E, W) q6_k_strips_w(R, fm, DD, E, W)
#define q6_k_strips_p2(R, E, W) q6_k_strips_w(R, fm, FF, E, W)

MOE_PREFILL_GROUPED_MMA(q4_k_vec, q4_k_row_bytes, q4_k_vec_w)
MOE_PREFILL_GROUPED_MMA(q5_k_vec, q5_k_row_bytes, q5_k_vec_w)
MOE_PREFILL_GROUPED_MMA(q6_k_vec, q6_k_row_bytes_msl, q6_k_vec_w)
MOE_PREFILL_GROUPED_MMA(q4_k_blocks8_p1, q4_k_row_bytes, q4_k_blocks8_p1)
MOE_PREFILL_GROUPED_MMA(q4_k_blocks8_p2, q4_k_row_bytes, q4_k_blocks8_p2)
MOE_PREFILL_GROUPED_MMA(q5_k_blocks8_p1, q5_k_row_bytes, q5_k_blocks8_p1)
MOE_PREFILL_GROUPED_MMA(q5_k_blocks8_p2, q5_k_row_bytes, q5_k_blocks8_p2)
MOE_PREFILL_GROUPED_MMA(q6_k_blocks8_p1, q6_k_row_bytes_msl, q6_k_blocks8_p1)
MOE_PREFILL_GROUPED_MMA(q6_k_blocks8_p2, q6_k_row_bytes_msl, q6_k_blocks8_p2)
MOE_PREFILL_GROUPED_MMA(q4_k_strips_p1, q4_k_strip_row_bytes, q4_k_strips_p1)
MOE_PREFILL_GROUPED_MMA(q4_k_strips_p2, q4_k_strip_row_bytes, q4_k_strips_p2)
MOE_PREFILL_GROUPED_MMA(q5_k_strips_p1, q5_k_strip_row_bytes, q5_k_strips_p1)
MOE_PREFILL_GROUPED_MMA(q5_k_strips_p2, q5_k_strip_row_bytes, q5_k_strips_p2)
MOE_PREFILL_GROUPED_MMA(q6_k_strips_p1, q6_k_strip_row_bytes, q6_k_strips_p1)
MOE_PREFILL_GROUPED_MMA(q6_k_strips_p2, q6_k_strip_row_bytes, q6_k_strips_p2)
