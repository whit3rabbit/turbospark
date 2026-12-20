#include <metal_stdlib>
using namespace metal;

// ============================================================================
// loop_boundary -- the state update in front of every visit of a looped
// layer range (ACE Music V1 Flash's language model, `orthoinj` injection).
//
//   first visit:   write = projected * scale;  state = initial
//   later visits:  state = x (write is the first visit's, unchanged)
//   retained = state * decay
//   retained -= (retained . write) / (write . write + eps) * write
//   x = retained + write
//
// One threadgroup per row. Everything is FP32 but the stream itself: the two
// dot products run over a whole hidden row, and `write` is kept in FP32 so
// every visit subtracts the same vector.
// ============================================================================

constant constexpr uint kLoopThreads = 256;

[[kernel, max_total_threads_per_threadgroup(256)]]
void loop_boundary(device half* x              [[buffer(0)]],  // [rows, D]
                   device const half* projected [[buffer(1)]],  // [rows, D]
                   device float* write          [[buffer(2)]],  // [rows, D]
                   device const float* initial  [[buffer(3)]],  // [rows, D]
                   device const float* scale    [[buffer(4)]],  // [D]
                   device const float* decay    [[buffer(5)]],  // [D]
                   constant uint& D             [[buffer(6)]],
                   constant uint& first         [[buffer(7)]],
                   constant float& eps          [[buffer(8)]],
                   uint row        [[threadgroup_position_in_grid]],
                   uint lid        [[thread_position_in_threadgroup]],
                   uint lsize      [[threads_per_threadgroup]],
                   uint lane       [[thread_index_in_simdgroup]],
                   uint simd       [[simdgroup_index_in_threadgroup]],
                   uint simdgroups [[simdgroups_per_threadgroup]]) {
    threadgroup float2 partial[kLoopThreads / 4];
    threadgroup float shared_coefficient;
    const ulong base = ulong(row) * D;

    // dots = (retained . write, write . write)
    float2 dots = float2(0.0f);
    for (uint i = lid; i < D; i += lsize) {
        const ulong at = base + i;
        float w;
        float state;
        if (first != 0) {
            w = float(projected[at]) * scale[i];
            write[at] = w;
            state = initial[at];
        } else {
            w = write[at];
            state = float(x[at]);
        }
        dots = fma(float2(state * decay[i], w), float2(w), dots);
    }
    dots = float2(simd_sum(dots.x), simd_sum(dots.y));
    if (lane == 0) partial[simd] = dots;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0) {
        float2 total = float2(0.0f);
        for (uint s = 0; s < simdgroups; ++s) total += partial[s];
        shared_coefficient = total.x / (total.y + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float coefficient = shared_coefficient;

    // Each thread reads back only the elements it wrote above.
    for (uint i = lid; i < D; i += lsize) {
        const ulong at = base + i;
        const float w = first != 0 ? float(projected[at]) * scale[i] : write[at];
        const float state = first != 0 ? initial[at] : float(x[at]);
        x[at] = half((state * decay[i] - coefficient * w) + w);
    }
}
