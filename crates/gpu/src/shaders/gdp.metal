#include <metal_stdlib>
using namespace metal;

// ============================================================================
// gdp.metal -- gated DeltaProduct (GDP) linear attention, `mistral_large5`'s
// 32 linear layers (layer-mask code 7).
//
// PORT-LOCAL: no Swift original exists, so there is nothing to diff this
// file against. Its only contract is the CPU reference in
// `turbospark_compute::gdp` (`gdp_qk_l2_norm`, `gdp_gates`, `gdp_delta_step`,
// `rms_norm_gated_group`), transcribed from oMLX's pure-MLX fallbacks. GDN's
// `gdn.metal` kernels do not fit as they are: they assume one key vector per
// head, an RMS (not L2) q/k norm, BF16 gate parameters, a [Dv] output-norm
// weight, and the gate applied after the norm.
//
// Dataflow per layer (the conv is GDN's `gdn_conv_mix_*`, channel-generic):
//   conv_out  = silu(causal_depthwise_conv(wqkv_gate[:conv_dim]))
//   q, k_m    = L2 norm (+ Dk^-0.5 on q)          gdp_qk_l2_norm
//   y, S      = H-step gated delta recurrence     gdp_delta_step
//   out       = rms_group(y * silu(gate)) * w      gdp_gated_norm
//
// conv_out row layout: [q: Hv*Dk][k: Hv*H*Dk][v: Hv*H*Dv], each head's H key
// (value) vectors contiguous. decay_beta row: [decay: Hv][beta: Hv*H].
// ============================================================================

constant constexpr float kGdpL2Eps = 1e-6f;

// Same text as gdn.metal's helpers: the H = 1 recurrence is held bit-equal
// to `gdn_delta_step_decode`, so the gate arithmetic must compile the same.
static inline float gdp_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float gdp_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// L2 norm of every q head (then times Dk^-0.5) and every key vector, in place.
// One SIMD group per vector: threadgroups (Hv * (1 + H), rows), 32 threads.
// No threadgroup memory, so no partial-array bound ties the dispatch width.
// ----------------------------------------------------------------------------
kernel void gdp_qk_l2_norm(
    device half*   conv_out  [[buffer(0)]],   // [T, C]
    constant uint& heads     [[buffer(1)]],
    constant uint& keyDim    [[buffer(2)]],
    constant uint& hSteps    [[buffer(3)]],
    constant uint& rowStride [[buffer(4)]],   // C
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint Hv = heads;
    const uint Dk = keyDim;
    const uint vector = tg.x;                 // 0..<Hv: q heads, then Hv*H keys
    if (vector >= Hv * (1u + hSteps)) return;
    device half* x = conv_out + tg.y * rowStride + vector * Dk;

    float sumsq = 0.0f;
    for (uint i = lane; i < Dk; i += 32u) {
        const float v = float(x[i]);
        sumsq = fma(v, v, sumsq);
    }
    sumsq = simd_sum(sumsq);
    const float inv = rsqrt(sumsq + kGdpL2Eps);
    const bool isQ = vector < Hv;
    const float scale = rsqrt(float(Dk));
    for (uint i = lane; i < Dk; i += 32u) {
        const float v = float(x[i]);
        x[i] = isQ ? half(v * inv * scale) : half(v * inv);
    }
}

// ----------------------------------------------------------------------------
// H-step gated delta rule over `rows` tokens (rows = 1 is decode). Grid
// (Hv, Dv/4), threads (32, 4): thread (lane, dvSub) owns state row dv,
// elements [lane*Dk/32, (lane+1)*Dk/32). Dk/32 <= 8 (the `s` tile); the host
// refuses anything else. State is FP32 [Hv, Dv, Dk], read once and written
// once per dispatch; the token loop runs with it in registers.
//
// Operation order mirrors gdn_delta_step_decode exactly at H = 1: the decay
// is fused into the first projection's loop, and each rank-1 update is fused
// into the next projection's loop (the read `S q` for the last one).
// ----------------------------------------------------------------------------
kernel void gdp_delta_step(
    device const half*  conv_out   [[buffer(0)]],  // [T, C] normed q,k + raw v
    device const half*  decay_beta [[buffer(1)]],  // [T, Hv * (1 + H)]
    device const float* A_log      [[buffer(2)]],  // [Hv]
    device const float* dt_bias    [[buffer(3)]],  // [Hv]
    device float*       state      [[buffer(4)]],  // [Hv, Dv, Dk]
    device half*        y          [[buffer(5)]],  // [T, Hv * Dv]
    constant uint&      heads      [[buffer(6)]],
    constant uint&      keyDim     [[buffer(7)]],
    constant uint&      valueDim   [[buffer(8)]],
    constant uint&      hSteps     [[buffer(9)]],
    constant uint&      rows       [[buffer(10)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    const uint Hv = heads;
    const uint Dk = keyDim;
    const uint Dv = valueDim;
    const uint H = hSteps;
    const uint h = tg.x;
    const uint dv = tg.y * 4u + tpos.y;
    const uint lane = tpos.x;
    if (h >= Hv || dv >= Dv || H == 0u) return;

    const uint C = Hv * Dk + Hv * H * Dk + Hv * H * Dv;
    const uint gateStride = Hv * (1u + H);
    const uint nPerLane = Dk / 32u;
    device float* srow = state + (h * Dv + dv) * Dk;

    float s[8];
    for (uint i = 0; i < nPerLane; ++i) {
        s[i] = srow[lane * nPerLane + i];
    }

    for (uint t = 0; t < rows; ++t) {
        device const half* row = conv_out + t * C;
        device const half* q = row + h * Dk;
        device const half* keys = row + Hv * Dk + h * H * Dk;
        device const half* vals = row + Hv * Dk + Hv * H * Dk + h * H * Dv;
        device const half* gates = decay_beta + t * gateStride;

        const float g = exp(-exp(A_log[h]) * gdp_softplus(float(gates[h]) + dt_bias[h]));

        device const half* k = keys;
        float kv = 0.0f;
        for (uint i = 0; i < nPerLane; ++i) {
            const uint idx = lane * nPerLane + i;
            s[i] = s[i] * g;
            kv = fma(s[i], float(k[idx]), kv);
        }
        kv = simd_sum(kv);
        float beta = 1.0f / (1.0f + exp(-float(gates[Hv + h * H])));
        float delta = (float(vals[dv]) - kv) * beta;

        for (uint m = 1; m < H; ++m) {
            device const half* kn = keys + m * Dk;
            float pred = 0.0f;
            for (uint i = 0; i < nPerLane; ++i) {
                const uint idx = lane * nPerLane + i;
                s[i] = fma(float(k[idx]), delta, s[i]);
                pred = fma(s[i], float(kn[idx]), pred);
            }
            pred = simd_sum(pred);
            beta = 1.0f / (1.0f + exp(-float(gates[Hv + h * H + m])));
            delta = (float(vals[m * Dv + dv]) - pred) * beta;
            k = kn;
        }

        float out = 0.0f;
        for (uint i = 0; i < nPerLane; ++i) {
            const uint idx = lane * nPerLane + i;
            s[i] = fma(float(k[idx]), delta, s[i]);
            out = fma(s[i], float(q[idx]), out);
        }
        out = simd_sum(out);
        if (lane == 0) y[t * Hv * Dv + h * Dv + dv] = half(out);
    }

    for (uint i = 0; i < nPerLane; ++i) {
        srow[lane * nPerLane + i] = s[i];
    }
}

// ----------------------------------------------------------------------------
// Mamba2-order gated output norm: out = rms_group(y * silu(gate)) * w, the
// statistic over each `group` consecutive elements, w spanning the row
// ([Hv * Dv], as the checkpoint stores `o_norm.weight`). NOT gdn_gated_norm's
// rms(y) * w * silu(gate): the gate enters before the statistic.
// One SIMD group per group: threadgroups (rowWidth / group, rows), 32 threads.
// ----------------------------------------------------------------------------
kernel void gdp_gated_norm(
    device const half*   x        [[buffer(0)]],   // [T, W]
    device const half*   gate     [[buffer(1)]],   // [T, gateStride]
    device const bfloat* weight   [[buffer(2)]],   // [W]
    device half*         out      [[buffer(3)]],   // [T, W]
    constant uint&       rowWidth [[buffer(4)]],   // W
    constant uint&       group    [[buffer(5)]],
    constant float&      eps      [[buffer(6)]],
    constant uint&       gateStride [[buffer(7)]], // W, or the row the gate is a slice of
    uint2 tg   [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]]
) {
    const uint G = group;
    if (tg.x * G >= rowWidth) return;
    const uint base = tg.y * rowWidth + tg.x * G;
    const uint wBase = tg.x * G;
    const uint gBase = tg.y * gateStride + wBase;

    float sumsq = 0.0f;
    for (uint i = lane; i < G; i += 32u) {
        const float v = float(x[base + i]) * gdp_silu(float(gate[gBase + i]));
        sumsq = fma(v, v, sumsq);
    }
    sumsq = simd_sum(sumsq);
    const float inv = rsqrt(sumsq / float(G) + eps);
    for (uint i = lane; i < G; i += 32u) {
        const float v = float(x[base + i]) * gdp_silu(float(gate[gBase + i]));
        out[base + i] = half(v * inv * float(weight[wBase + i]));
    }
}
