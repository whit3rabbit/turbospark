#include <metal_stdlib>
using namespace metal;

// ============================================================================
// dequant_affine_bits: MLX `affine` at 3, 5 or 6 bits, group 64 or 128, read
// at its own width. PORT-LOCAL, not vendored.
//
// Layout per weight row of N codes:
//   W      : one little-endian bitstream, code i at bit i * BITS. Eight codes
//            are BITS whole bytes, so a lane's run always starts on a byte.
//   scales : N / GROUP BF16.
//   biases : N / GROUP BF16.
//   value  : w[i] = float(q[i]) * scale[i / GROUP] + bias[i / GROUP].
//
// One kernel for decode and for M rows: `y[b, m] = sum_n W[m, n] * x[b, n]`.
// A row's sum walks the same blocks in the same order whatever BATCH and ROWS
// are, so a batched row is bit-identical to its one-row result. The walk is
// `dequant_int4_gemm_simd`'s (8 codes a lane, 256 a block); only the unpack
// and the group lookup differ.
//
// Loads are byte loads: a 5-bit run starts on any byte.
// ============================================================================

// Every shape is baked, and the host's pipeline key carries all of them.
constant uint FC_AFFB_BITS  [[function_constant(0)]];
constant uint FC_AFFB_GROUP [[function_constant(1)]];
constant uint FC_AFFB_M     [[function_constant(2)]];
constant uint FC_AFFB_N     [[function_constant(3)]];
constant uint FC_AFFB_BATCH [[function_constant(4)]];
// Contiguous output rows one SIMD group owns.
constant uint FC_AFFB_ROWS  [[function_constant(5)]];

constant constexpr uint kAffbMaxBatch = 16;
constant constexpr uint kAffbMaxRows = 4;

// Eight codes from BITS bytes.
static inline ulong affb_load8(device const uint8_t* p) {
    ulong v = 0ul;
    for (uint i = 0; i < FC_AFFB_BITS; ++i) {
        v |= ulong(p[i]) << (8u * i);
    }
    return v;
}

// Code `i` of a run. A byte is read only when the code reaches it, so the
// last code of a row never reads past the row.
static inline float affb_code(device const uint8_t* row, uint i) {
    const uint bit = i * FC_AFFB_BITS;
    const uint shift = bit & 7u;
    uint v = uint(row[bit >> 3]);
    if (shift + FC_AFFB_BITS > 8u) v |= uint(row[(bit >> 3) + 1u]) << 8;
    return float((v >> shift) & ((1u << FC_AFFB_BITS) - 1u));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dequant_affine_bits_simd(
    device const uint8_t* W      [[buffer(0)]],
    device const bfloat*  scales [[buffer(1)]],
    device const bfloat*  biases [[buffer(2)]],
    device const half*    x      [[buffer(3)]],
    device half*          y      [[buffer(4)]],
    uint                  tg_idx [[threadgroup_position_in_grid]],
    uint                  sg_idx [[simdgroup_index_in_threadgroup]],
    uint                  lane   [[thread_index_in_simdgroup]]
) {
    constexpr uint simdgroups_per_tg = 8;
    const uint M = FC_AFFB_M;
    const uint N = FC_AFFB_N;
    const uint row0 = (tg_idx * simdgroups_per_tg + sg_idx) * FC_AFFB_ROWS;
    if (row0 >= M) return;

    const uint groups = N / FC_AFFB_GROUP;
    const uint row_bytes = N / 8u * FC_AFFB_BITS;
    device const uint8_t* W_row = W + ulong(row0) * row_bytes;
    device const bfloat* s_row = scales + row0 * groups;
    device const bfloat* b_row = biases + row0 * groups;
    const uint mask = (1u << FC_AFFB_BITS) - 1u;

    float acc[kAffbMaxRows][kAffbMaxBatch];
    for (uint r = 0; r < FC_AFFB_ROWS; ++r) {
        for (uint bi = 0; bi < FC_AFFB_BATCH; ++bi) {
            acc[r][bi] = 0.0f;
        }
    }

    const uint full = N / 256u * 256u;
    for (uint base = 0; base < full; base += 256u) {
        const uint elem = base + lane * 8u;
        const uint g = elem / FC_AFFB_GROUP;
        float q[kAffbMaxRows][8];
        float sv[kAffbMaxRows];
        float bv[kAffbMaxRows];
        for (uint r = 0; r < FC_AFFB_ROWS; ++r) {
            // Past the last row, re-read this group's first one: in bounds,
            // and the store below drops it.
            const uint at = row0 + r < M ? r : 0u;
            const ulong v = affb_load8(W_row + at * row_bytes + elem / 8u * FC_AFFB_BITS);
            sv[r] = float(s_row[at * groups + g]);
            bv[r] = float(b_row[at * groups + g]);
            for (uint i = 0; i < 8u; ++i) {
                q[r][i] = float(uint(v >> (i * FC_AFFB_BITS)) & mask);
            }
        }
        // 4 for the INT4 kernel's reason: unrolling fully holds every row's
        // activations at once and spills.
        #pragma clang loop unroll_count(4)
        for (uint bi = 0; bi < FC_AFFB_BATCH; ++bi) {
            device const half* x_b = x + bi * N + elem;
            const float4 ea = float4(*((device const half4*)x_b));
            const float4 eb = float4(*((device const half4*)(x_b + 4u)));
            const float sum = ea.x + ea.y + ea.z + ea.w + eb.x + eb.y + eb.z + eb.w;
            for (uint r = 0; r < FC_AFFB_ROWS; ++r) {
                float dot = 0.0f;
                dot = fma(q[r][0], ea.x, dot); dot = fma(q[r][1], ea.y, dot);
                dot = fma(q[r][2], ea.z, dot); dot = fma(q[r][3], ea.w, dot);
                dot = fma(q[r][4], eb.x, dot); dot = fma(q[r][5], eb.y, dot);
                dot = fma(q[r][6], eb.z, dot); dot = fma(q[r][7], eb.w, dot);
                acc[r][bi] = fma(sv[r], dot, acc[r][bi]);
                acc[r][bi] = fma(bv[r], sum, acc[r][bi]);
            }
        }
    }

    // The last N % 256 codes, 64 at a time, two a lane.
    for (uint base = full; base < N; base += 64u) {
        const uint elem = base + lane * 2u;
        const uint g = elem / FC_AFFB_GROUP;
        for (uint r = 0; r < FC_AFFB_ROWS; ++r) {
            if (row0 + r >= M) { continue; }
            device const uint8_t* row = W_row + r * row_bytes;
            const float q0 = affb_code(row, elem);
            const float q1 = affb_code(row, elem + 1u);
            const float s = float(s_row[r * groups + g]);
            const float b = float(b_row[r * groups + g]);
            for (uint bi = 0; bi < FC_AFFB_BATCH; ++bi) {
                const float x0 = float(x[bi * N + elem]);
                const float x1 = float(x[bi * N + elem + 1u]);
                float dot = fma(q0, x0, 0.0f);
                dot = fma(q1, x1, dot);
                acc[r][bi] = fma(s, dot, acc[r][bi]);
                acc[r][bi] = fma(b, x0 + x1, acc[r][bi]);
            }
        }
    }

    for (uint r = 0; r < FC_AFFB_ROWS; ++r) {
        const uint row = row0 + r;
        if (row >= M) { continue; }
        for (uint bi = 0; bi < FC_AFFB_BATCH; ++bi) {
            const float total = simd_sum(acc[r][bi]);
            if (lane == 0) {
                y[bi * M + row] = half(total);
            }
        }
    }
}
