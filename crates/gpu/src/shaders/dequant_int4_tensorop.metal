// INT4 affine GEMM on Metal 4 tensor ops (MetalPerformancePrimitives
// `matmul2d`): y[M, N] = x[M, K] * dequant(w[N, K])^T.
//
// Layout is the resident INT4 one every other INT4 kernel reads: packed
// weights low nibble first, BF16 scale and bias planes per 64-wide group,
// FP16 x and y, row-major. Operand contract is Steel's (each weight
// dequantized in FP32, rounded once to FP16), with FP32 accumulation in a
// cooperative tensor. Reduction order is the tensor op's, so this is not
// bit-exact against Steel or the scalar kernels.
//
// NEEDS THE METAL 4 LANGUAGE (macOS 26+). It is compiled from source at run
// time only, never by build.rs (which builds `-std=metal3.1`): the Rust
// static holding it is deliberately not named `SOURCE`. See
// docs/designs/tensor-ops.md.
//
// Grid: (ceil(N / 32), ceil(M / 32)) threadgroups of 128 threads (4
// simdgroups). Any M and N; K must be a multiple of 64.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr int TS_TO_BM = 32;  // token rows per threadgroup
constant constexpr int TS_TO_BN = 32;  // output rows per threadgroup
constant constexpr int TS_TO_BK = 64;  // one quantization group per step
constant constexpr int TS_TO_THREADS = 128;
// Each thread stages 16 contiguous values of one tile row per step.
constant constexpr int TS_TO_PER_THREAD = TS_TO_BM * TS_TO_BK / TS_TO_THREADS;

[[kernel, max_total_threads_per_threadgroup(128)]]
void dequant_int4_tensorop_32_32(
    const device uint8_t* w [[buffer(0)]],
    const device bfloat* scales [[buffer(1)]],
    const device bfloat* biases [[buffer(2)]],
    const device half* x [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
    threadgroup half Ws[TS_TO_BN * TS_TO_BK];
    threadgroup half Xs[TS_TO_BM * TS_TO_BK];
    const int n0 = int(tid.x) * TS_TO_BN;
    const int m0 = int(tid.y) * TS_TO_BM;
    const int groups = K / TS_TO_BK;

    // The default mode is `multiply`, which overwrites the destination on
    // every run; the K loop needs `multiply_accumulate`.
    constexpr auto desc = matmul2d_descriptor(
        TS_TO_BM, TS_TO_BN, TS_TO_BK,
        /* transpose_left */ false,
        /* transpose_right */ true,
        /* relaxed_precision */ false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    // Extents are (inner, outer): (K, rows).
    auto tX = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        Xs, dextents<int32_t, 2>(TS_TO_BK, TS_TO_BM));
    auto tW = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        Ws, dextents<int32_t, 2>(TS_TO_BK, TS_TO_BN));
    auto acc = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            acc[i] = 0.0f;
        }
    }

    const int r = int(lid) / (TS_TO_BK / TS_TO_PER_THREAD);
    const int c = (int(lid) % (TS_TO_BK / TS_TO_PER_THREAD)) * TS_TO_PER_THREAD;
    const int n = n0 + r;
    const int m = m0 + r;
    for (int g = 0; g < groups; ++g) {
        if (n < N) {
            const float s = float(scales[n * groups + g]);
            const float b = float(biases[n * groups + g]);
            const device uint8_t* src = w + size_t(n) * size_t(K / 2) + g * (TS_TO_BK / 2) + c / 2;
            for (int i = 0; i < TS_TO_PER_THREAD / 2; ++i) {
                const uint8_t v = src[i];
                Ws[r * TS_TO_BK + c + 2 * i] = half(float(v & 15) * s + b);
                Ws[r * TS_TO_BK + c + 2 * i + 1] = half(float(v >> 4) * s + b);
            }
        } else {
            for (int i = 0; i < TS_TO_PER_THREAD; ++i) {
                Ws[r * TS_TO_BK + c + i] = half(0.0h);
            }
        }
        const device half* xs = x + size_t(m) * size_t(K) + g * TS_TO_BK + c;
        for (int i = 0; i < TS_TO_PER_THREAD; ++i) {
            Xs[r * TS_TO_BK + c + i] = m < M ? xs[i] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(tX, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        // Destination extents are (N, M): index 0 is the output column.
        auto idx = acc.get_multidimensional_index(i);
        const int on = n0 + int(idx[0]);
        const int om = m0 + int(idx[1]);
        if (on < N && om < M) {
            y[size_t(om) * size_t(N) + size_t(on)] = half(acc[i]);
        }
    }
}
