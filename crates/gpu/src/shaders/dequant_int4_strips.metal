// INT4 on weights stored in strips of 64 output rows. Appended to
// dequant_int4_mma8.metal, whose tile arithmetic, activation table and
// function constants 40..42 (N, K, KS) it reuses.
//
// Why: the row-major tile makes a simdgroup read eight rows that sit a whole
// row apart, and that, not the arithmetic, is what one row of it costs over
// the GEMV (docs/SPLASH_KERNELS.md). Here the same reads are one ascending
// run. Only addresses change: at one K split the tile's output is bit-equal
// to dequant_int4_mma8_gemm's.
//
// Codes, in 8-byte lane words: [strip][group][8-row tile][lane].
// Scale and bias, as one bf16 pair: [strip][group][row].
// Rows that pad the last strip are zero. NO INSTALL IS STORED THIS WAY: the
// runtime rearranges weights in memory (TURBOSPARK_INT4_STRIPS).

constant constexpr uint kStrip = 64;   // output rows per strip

struct StripRun {
    device const uint2*   w;    // this lane's word of group 0
    device const bfloat2* sb;   // this lane's scale and bias of group 0
};

inline StripRun strip_run(device const uint2* W, device const bfloat2* SB, uint block, uint row, uint lane) {
    const uint G = FC_MMA8_K / kG, tiles = kStrip / 8u;
    const uint strip = block / tiles, tile = block % tiles;
    return { W + strip * G * tiles * 32u + tile * 32u + lane,
             SB + strip * G * kStrip + tile * 8u + row };
}

kernel void dequant_int4_strips_mma8(
    device const uint2*   W     [[buffer(0)]],
    device const bfloat2* SB    [[buffer(1)]],
    device const half*    table [[buffer(3)]],
    device const float*   sums  [[buffer(4)]],
    device half*          y     [[buffer(5)]],
    constant uint&        R     [[buffer(6)]],
    uint tg     [[threadgroup_position_in_grid]],
    uint kslice [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float2 red[16 * 32];
    const uint N = FC_MMA8_N, KS = FC_MMA8_KS, G = FC_MMA8_K / kG;
    const uint2 c = mma8_frag_coord(lane);
    const uint fm = c.x, fn = c.y;
    const uint n = tg * 8u + fm;
    const uint g0 = kslice * G / KS, g1 = (kslice + 1u) * G / KS;
    const StripRun run = strip_run(W, SB, tg, fm, lane);

    float2 acc = float2(0.0f);
    for (uint g = g0; g < g1; ++g) {
        device const half4* tb = (device const half4*)(table + (g * 32u + lane) * 16u);
        const half4 x0 = tb[0], x1 = tb[1], x2 = tb[2], x3 = tb[3];
        const half2 b[8] = {x0.xy, x0.zw, x1.xy, x1.zw, x2.xy, x2.zw, x3.xy, x3.zw};
        const float2 sx = float2(sums[g * kRows + fn], sums[g * kRows + fn + 1u]);
        const uint2 w = run.w[g * kStrip * 4u];
        const float2 sb = float2(run.sb[g * kStrip]);
        float2 dot = float2(0.0f);
        for (uint f = 0; f < 8u; ++f) {
            const uint word = f < 4u ? w.x : w.y;
            mma8_mac(dot, as_type<half2>((word >> (4u * (f & 3u))) & 0x000F000Fu), b[f]);
        }
        acc = fma(dot, float2(sb.x * 16777216.0f), acc);
        acc = fma(sx, float2(sb.y), acc);
    }

    if (KS > 1u) {
        red[kslice * 32u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kslice != 0u) return;
        acc = float2(0.0f);
        for (uint k = 0; k < KS; ++k) acc += red[k * 32u + lane];
    }
    if (n >= N) return;
    if (fn < R) y[fn * N + n] = half(acc.x);
    if (fn + 1u < R) y[(fn + 1u) * N + n] = half(acc.y);
}

// One simdgroup owns 8 output rows over one K slice: the four lanes that
// share a row each hold 16 of a group's 64 inputs.
kernel void dequant_int4_strips_gemv(
    device const uint2*   W  [[buffer(0)]],
    device const bfloat2* SB [[buffer(1)]],
    device const half*    x  [[buffer(3)]],
    device half*          y  [[buffer(5)]],
    uint tg     [[threadgroup_position_in_grid]],
    uint kslice [[simdgroup_index_in_threadgroup]],
    uint lane   [[thread_index_in_simdgroup]]
) {
    threadgroup float red[16 * 32];
    const uint KS = FC_MMA8_KS, G = FC_MMA8_K / kG;
    const uint2 c = mma8_frag_coord(lane);
    const uint g0 = kslice * G / KS, g1 = (kslice + 1u) * G / KS;
    const StripRun run = strip_run(W, SB, tg, c.x, lane);
    device const half4* xc = (device const half4*)(x + (c.y >> 1) * 16u);

    float acc = 0.0f;
    for (uint g = g0; g < g1; ++g) {
        device const half4* xg = xc + g * (kG / 4u);
        const uint2 w = run.w[g * kStrip * 4u];
        const float2 sb = float2(run.sb[g * kStrip]);
        float dot4 = 0.0f, sum = 0.0f;
        for (uint q = 0; q < 4u; ++q) {
            const uint bits = (q < 2u ? w.x : w.y) >> (16u * (q & 1u));
            const float4 v = float4(xg[q]);
            const float4 code = float4(uint4(bits, bits >> 4, bits >> 8, bits >> 12) & 0xFu);
            dot4 += dot(code, v);
            sum += dot(v, float4(1.0f));
        }
        acc = fma(sb.x, dot4, acc);
        acc = fma(sb.y, sum, acc);
    }

    if (KS > 1u) {
        red[kslice * 32u + lane] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kslice != 0u) return;
        acc = 0.0f;
        for (uint k = 0; k < KS; ++k) acc += red[k * 32u + lane];
    }
    acc += simd_shuffle_xor(acc, 1u);   // fn bit 1
    acc += simd_shuffle_xor(acc, 8u);   // fn bit 2
    const uint n = tg * 8u + c.x;
    if (c.y == 0u && n < FC_MMA8_N) y[n] = half(acc);
}
