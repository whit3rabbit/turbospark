#include <metal_stdlib>
using namespace metal;

// The two FP16/FP32 edges of a runtime LoRA delta (lora.rs). The products
// between them are the FP32 Steel GEMMs of dense_bf16_steel.metal.

[[kernel, max_total_threads_per_threadgroup(256)]]
void lora_widen_fp16(
    device const half* x     [[buffer(0)]],
    device float*      out   [[buffer(1)]],
    constant uint&     count [[buffer(2)]],
    uint               tid   [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    out[tid] = float(x[tid]);
}

// y += scale * delta, rounded to half once, after the FP32 sum.
[[kernel, max_total_threads_per_threadgroup(256)]]
void lora_add_scaled(
    device half*        y     [[buffer(0)]],
    device const float* delta [[buffer(1)]],
    constant uint&      count [[buffer(2)]],
    constant float&     scale [[buffer(3)]],
    uint                tid   [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    y[tid] = half(fma(scale, delta[tid], float(y[tid])));
}
