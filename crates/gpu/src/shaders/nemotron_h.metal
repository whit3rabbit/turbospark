#include <metal_stdlib>
using namespace metal;

// ============================================================================
// nemotron_h.metal -- `nemotron_h`'s own kernels: the Mamba-2 mixer's conv and
// state step, and the gateless routed experts with a plain squared ReLU.
//
// PORT-LOCAL: no Swift original exists. The contract of the mixer half is
// `turbospark_compute::mamba2`; its gated output norm is `gdp_gated_norm`.
//
// EVERY KERNEL HERE TAKES A ROW COUNT, and decode is the one-row case of the
// same pipeline. Chunked prefill is then equal to the token walk by
// construction wherever a row's arithmetic does not depend on the others; the
// expert pair's compiled widths are the one place that needs a test
// (`tests/nemotron_h_parity.rs`).
// ============================================================================

static inline float nh_silu(float x) {
    return x / (1.0f + exp(-x));
}

static inline float nh_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

// ----------------------------------------------------------------------------
// Causal depthwise conv with a bias, then SiLU, over `rows` tokens, and the
// tail update. One thread owns one channel for the whole chunk, so the tail is
// read and then written by the same thread and needs no second dispatch.
// The bias is why `gdn_conv_mix_*` does not serve.
// ----------------------------------------------------------------------------
kernel void mamba2_conv(
    device half*         tail      [[buffer(0)]],   // [K - 1, C] raw rows, oldest first
    device const half*   u         [[buffer(1)]],   // [T, stride], the conv slice at 0
    device const bfloat* w         [[buffer(2)]],   // [C, K]
    device const bfloat* bias      [[buffer(3)]],   // [C]
    device half*         out       [[buffer(4)]],   // [T, C]
    constant uint&       channels  [[buffer(5)]],
    constant uint&       taps      [[buffer(6)]],
    constant uint&       stride    [[buffer(7)]],
    constant uint&       rows      [[buffer(8)]],
    uint c [[thread_position_in_grid]]
) {
    const uint C = channels;
    const uint history = taps - 1u;
    if (c >= C) return;
    for (uint t = 0; t < rows; ++t) {
        float acc = float(bias[c]);
        for (uint j = 0; j < taps; ++j) {
            const uint at = t + j;              // row in [tail | chunk]
            const float v = at < history ? float(tail[at * C + c])
                                         : float(u[(at - history) * stride + c]);
            acc = fma(v, float(w[c * taps + j]), acc);
        }
        out[t * C + c] = half(nh_silu(acc));
    }
    // Ascending order: every source row is past its destination.
    for (uint j = 0; j < history; ++j) {
        const uint at = rows + j;
        tail[j * C + c] = at < history ? tail[at * C + c] : u[(at - history) * stride + c];
    }
}

// ----------------------------------------------------------------------------
// The selective state step over `rows` tokens. Grid (heads, head_dim / 4),
// threads (32, 4): thread (lane, sub) owns `state_size / 32` states of inner
// channel `tg.y * 4 + sub`. The FP32 state is read once and written once per
// dispatch; the token loop runs with it in registers.
//
// `y` is stored times `y_scale`, a power of two: the real model's read-out
// comes within a factor of four of FP16's top (docs/NEMOTRON_H_PHASE0.md). The
// group norm after it is scale-free once its eps carries the scale squared.
// ----------------------------------------------------------------------------
constant constexpr uint kMamba2StatesPerLane = 8;

kernel void mamba2_state_step(
    device const half*  conv_out [[buffer(0)]],  // [T, X | B | C]
    device const half*  dt_raw   [[buffer(1)]],  // [T, stride], the dt slice at 0
    device const float* A_log    [[buffer(2)]],  // [heads]
    device const float* D        [[buffer(3)]],  // [heads]
    device const float* dt_bias  [[buffer(4)]],  // [heads]
    device float*       state    [[buffer(5)]],  // [heads, head_dim, state_size]
    device half*        y        [[buffer(6)]],  // [T, heads * head_dim]
    constant uint&      heads    [[buffer(7)]],
    constant uint&      head_dim [[buffer(8)]],
    constant uint&      states   [[buffer(9)]],
    constant uint&      groups   [[buffer(10)]],
    constant uint&      stride   [[buffer(11)]],
    constant uint&      rows     [[buffer(12)]],
    constant float&     y_scale  [[buffer(13)]],
    uint2 tg   [[threadgroup_position_in_grid]],
    uint2 tpos [[thread_position_in_threadgroup]]
) {
    const uint h = tg.x;
    const uint d = tg.y * 4u + tpos.y;
    if (h >= heads || d >= head_dim) return;
    const uint inner = heads * head_dim;
    const uint C = inner + 2u * groups * states;
    const uint group = h / (heads / groups);
    const uint per_lane = states / 32u;
    const uint first = tpos.x * per_lane;
    const uint channel = h * head_dim + d;
    device float* mine = state + channel * states + first;

    float s[kMamba2StatesPerLane];
    for (uint i = 0; i < per_lane; ++i) s[i] = mine[i];

    const float rate = -exp(A_log[h]);
    for (uint t = 0; t < rows; ++t) {
        device const half* row = conv_out + t * C;
        device const half* B = row + inner + group * states + first;
        device const half* Cv = B + groups * states;
        const float x = float(row[channel]);
        const float dt = nh_softplus(float(dt_raw[t * stride + h]) + dt_bias[h]);
        const float decay = exp(rate * dt);
        const float xdt = x * dt;
        float sum = 0.0f;
        for (uint i = 0; i < per_lane; ++i) {
            s[i] = fma(xdt, float(B[i]), s[i] * decay);
            sum = fma(s[i], float(Cv[i]), sum);
        }
        sum = simd_sum(sum);
        if (tpos.x == 0) y[t * inner + channel] = half(fma(x, D[h], sum) * y_scale);
    }
    for (uint i = 0; i < per_lane; ++i) mine[i] = s[i];
}

// ----------------------------------------------------------------------------
// The shared expert's activation, in place: max(x, 0) squared, after a
// power-of-two prescale. FP16 tops out at 65504, so an unscaled square is
// infinite from 256 up; `nemotron_h_moe_close` multiplies the square back.
// ----------------------------------------------------------------------------
kernel void nemotron_h_relu2(
    device half*    x     [[buffer(0)]],
    constant float& scale [[buffer(1)]],
    uint            i     [[thread_position_in_grid]]
) {
    const float r = max(float(x[i]), 0.0f) * scale;
    x[i] = half(r * r);
}

// ----------------------------------------------------------------------------
// The gateless routed experts: `down(relu(up x)^2)`.
//
// Routes are grouped by expert. One SIMD group owns one (expert chunk, weight
// row): it decodes each weight once and feeds one accumulator per routed pair.
// Activations stay FP32 between the two phases, which is what lets the square
// go unscaled here. `N`, the pairs a pipeline carries, is a compile-time
// constant so the accumulators live in registers
// (moe_prefill_grouped_mxfp4.metal has the measurement).
// ----------------------------------------------------------------------------
constant constexpr uint kNhMaxBindings = 512;    // MAX_GROUPED_BINDINGS
constant constexpr uint kNhAffineGroup = 64;

struct NhBlobs {
    device const uint8_t* blob[kNhMaxBindings];
};

struct NhChunk {
    uint binding;
    uint start;
    uint count;
    uint reserved;
};

struct NhPlane {
    uint weights;
    uint scales;
    uint biases;
};

// The ggml formats whose blocks hold 32 elements: one element per lane.
static inline uint nh_nibble(device const uint8_t* codes, uint lane) {
    const uint byte = uint(codes[lane & 15u]);
    return lane < 16u ? (byte & 15u) : (byte >> 4);
}
static inline uint nh_bit(device const uint8_t* bits, uint lane) {
    return (uint(bits[lane >> 3]) >> (lane & 7u)) & 1u;
}
static inline float nh_half(device const uint8_t* p) {
    return float(*(device const half*)p);
}

struct NhQ4_0 {
    static constant constexpr uint bytes = 18;
    static float weight(device const uint8_t* b, uint lane) {
        return nh_half(b) * (float(nh_nibble(b + 2, lane)) - 8.0f);
    }
};
struct NhQ4_1 {
    static constant constexpr uint bytes = 20;
    static float weight(device const uint8_t* b, uint lane) {
        return fma(nh_half(b), float(nh_nibble(b + 4, lane)), nh_half(b + 2));
    }
};
struct NhQ5_0 {
    static constant constexpr uint bytes = 22;
    static float weight(device const uint8_t* b, uint lane) {
        const uint q = nh_nibble(b + 6, lane) | (nh_bit(b + 2, lane) << 4);
        return nh_half(b) * (float(q) - 16.0f);
    }
};
struct NhQ5_1 {
    static constant constexpr uint bytes = 24;
    static float weight(device const uint8_t* b, uint lane) {
        const uint q = nh_nibble(b + 8, lane) | (nh_bit(b + 4, lane) << 4);
        return fma(nh_half(b), float(q), nh_half(b + 2));
    }
};
struct NhQ8_0 {
    static constant constexpr uint bytes = 34;
    static float weight(device const uint8_t* b, uint lane) {
        return nh_half(b) * float(as_type<char>(b[2 + lane]));
    }
};
constant float kNhIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};
struct NhIq4Nl {
    static constant constexpr uint bytes = 18;
    static float weight(device const uint8_t* b, uint lane) {
        return nh_half(b) * kNhIq4Nl[nh_nibble(b + 2, lane)];
    }
};
struct NhAffine4 {};

// acc[i] += this lane's share of `weight row . x[xo[i] ..]`.
template <typename Fmt>
struct NhRow {
    template <uint N, typename T>
    static void walk(
        device const uint8_t* blob, NhPlane p, uint row, device const T* x,
        thread const uint (&xo)[N], uint n, uint lane, thread float (&acc)[N]
    ) {
        const uint blocks = n / 32u;
        device const uint8_t* at = blob + p.weights + row * blocks * Fmt::bytes;
        for (uint b = 0; b < blocks; ++b) {
            const float w = Fmt::weight(at + b * Fmt::bytes, lane);
            for (uint i = 0; i < N; ++i) {
                acc[i] = fma(w, float(x[xo[i] + b * 32u + lane]), acc[i]);
            }
        }
    }
};

// MLX affine INT4, group 64, BF16 companions. Four adjacent groups are one
// 32-bit load per lane, as in `moe_int4_gemv_row_simd_dev_vec`; the rest take
// one byte per lane.
template <>
struct NhRow<NhAffine4> {
    template <uint N, typename T>
    static void walk(
        device const uint8_t* blob, NhPlane p, uint row, device const T* x,
        thread const uint (&xo)[N], uint n, uint lane, thread float (&acc)[N]
    ) {
        const uint groups = n / kNhAffineGroup;
        device const uint8_t* W = blob + p.weights + row * (n / 2u);
        device const bfloat* S = (device const bfloat*)(blob + p.scales) + row * groups;
        device const bfloat* B = (device const bfloat*)(blob + p.biases) + row * groups;
        const uint full = groups / 4u;
        for (uint blk = 0; blk < full; ++blk) {
            const uint byte_at = blk * 128u + lane * 4u;
            const uint g = blk * 4u + (lane >> 3);
            const float s = float(S[g]);
            const float b = float(B[g]);
            const uint codes = *(device const uint*)(W + byte_at);
            const float4 w0 = s * float4((uint4(codes) >> uint4(0, 4, 8, 12)) & 15u) + b;
            const float4 w1 = s * float4((uint4(codes) >> uint4(16, 20, 24, 28)) & 15u) + b;
            for (uint i = 0; i < N; ++i) {
                device const T* v = x + xo[i] + byte_at * 2u;
                acc[i] += dot(w0, float4(v[0], v[1], v[2], v[3]))
                        + dot(w1, float4(v[4], v[5], v[6], v[7]));
            }
        }
        for (uint g = full * 4u; g < groups; ++g) {
            const float s = float(S[g]);
            const float b = float(B[g]);
            const uint code = uint(W[g * 32u + lane]);
            const float w0 = fma(s, float(code & 15u), b);
            const float w1 = fma(s, float(code >> 4), b);
            for (uint i = 0; i < N; ++i) {
                device const T* v = x + xo[i] + g * kNhAffineGroup + lane * 2u;
                acc[i] = fma(w0, float(v[0]), acc[i]);
                acc[i] = fma(w1, float(v[1]), acc[i]);
            }
        }
    }
};

// acts[i * F + f] = relu(up_f(x[pairs[i] / top_k]))^2, by position `i` in the
// pair list. Grid (ceil(F / 8), chunks). A chunk of fewer than N pairs runs
// its first pair again in the spare places and writes none of them.
template <typename Fmt, uint N>
[[kernel, max_total_threads_per_threadgroup(256)]]
void nemotron_h_expert_up(
    device const NhBlobs&  routed [[buffer(0)]],
    constant NhPlane&      plane  [[buffer(1)]],
    device const half*     x      [[buffer(2)]],
    device float*          acts   [[buffer(3)]],
    constant uint&         D      [[buffer(4)]],
    constant uint&         F      [[buffer(5)]],
    constant uint&         top_k  [[buffer(6)]],
    device const NhChunk*  chunks [[buffer(7)]],
    device const uint*     pairs  [[buffer(8)]],
    uint2 tg     [[threadgroup_position_in_grid]],
    uint  sg_idx [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint f = tg.x * 8u + sg_idx;
    const NhChunk c = chunks[tg.y];
    if (f >= F || c.binding >= kNhMaxBindings) return;
    const uint n = min(c.count, N);
    uint xo[N];
    float acc[N];
    for (uint i = 0; i < N; ++i) {
        xo[i] = (pairs[c.start + (i < n ? i : 0u)] / top_k) * D;
        acc[i] = 0.0f;
    }
    NhRow<Fmt>::walk(routed.blob[c.binding], plane, f, x, xo, D, lane, acc);
    for (uint i = 0; i < N; ++i) {
        const float up = max(simd_sum(acc[i]), 0.0f);
        if (lane == 0 && i < n) acts[(c.start + i) * F + f] = up * up;
    }
}

// terms[pair * D + d] = route_w[pair] * down_d(acts[i]). Grid
// (ceil(D / 8), chunks).
template <typename Fmt, uint N>
[[kernel, max_total_threads_per_threadgroup(256)]]
void nemotron_h_expert_down(
    device const NhBlobs&  routed  [[buffer(0)]],
    constant NhPlane&      plane   [[buffer(1)]],
    device const float*    acts    [[buffer(2)]],
    device float*          terms   [[buffer(3)]],
    constant uint&         D       [[buffer(4)]],
    constant uint&         F       [[buffer(5)]],
    device const float*    route_w [[buffer(6)]],
    device const NhChunk*  chunks  [[buffer(7)]],
    device const uint*     pairs   [[buffer(8)]],
    uint2 tg     [[threadgroup_position_in_grid]],
    uint  sg_idx [[simdgroup_index_in_threadgroup]],
    uint  lane   [[thread_index_in_simdgroup]]
) {
    const uint d = tg.x * 8u + sg_idx;
    const NhChunk c = chunks[tg.y];
    if (d >= D || c.binding >= kNhMaxBindings) return;
    const uint n = min(c.count, N);
    uint xo[N];
    float acc[N];
    for (uint i = 0; i < N; ++i) {
        xo[i] = (c.start + (i < n ? i : 0u)) * F;
        acc[i] = 0.0f;
    }
    NhRow<Fmt>::walk(routed.blob[c.binding], plane, d, acts, xo, F, lane, acc);
    for (uint i = 0; i < N; ++i) {
        const float value = simd_sum(acc[i]);
        if (lane != 0 || i >= n) continue;
        const uint pair = pairs[c.start + i];
        terms[pair * D + d] = route_w[pair] * value;
    }
}

#define NH_EXPERT(FMT, TAG, N)                                                \
    template [[host_name("nemotron_h_expert_up_" TAG "_n" #N)]] [[kernel]]    \
    decltype(nemotron_h_expert_up<FMT, N>) nemotron_h_expert_up<FMT, N>;      \
    template [[host_name("nemotron_h_expert_down_" TAG "_n" #N)]] [[kernel]]  \
    decltype(nemotron_h_expert_down<FMT, N>) nemotron_h_expert_down<FMT, N>;
#define NH_EXPERT_WIDTHS(FMT, TAG) \
    NH_EXPERT(FMT, TAG, 1)         \
    NH_EXPERT(FMT, TAG, 2)         \
    NH_EXPERT(FMT, TAG, 4)         \
    NH_EXPERT(FMT, TAG, 8)         \
    NH_EXPERT(FMT, TAG, 16)
NH_EXPERT_WIDTHS(NhAffine4, "affine4")
NH_EXPERT_WIDTHS(NhQ4_0, "q4_0")
NH_EXPERT_WIDTHS(NhQ4_1, "q4_1")
NH_EXPERT_WIDTHS(NhQ5_0, "q5_0")
NH_EXPERT_WIDTHS(NhQ5_1, "q5_1")
NH_EXPERT_WIDTHS(NhQ8_0, "q8_0")
NH_EXPERT_WIDTHS(NhIq4Nl, "iq4_nl")
#undef NH_EXPERT_WIDTHS
#undef NH_EXPERT

// The MoE layer's closing sum, rounded to FP16 once:
//   x[t, d] += sum over ranks of terms + shared[t, d] * shared_scale
// Slot order is reduction order, so the ranks are added in rank order.
kernel void nemotron_h_moe_close(
    device half*        x            [[buffer(0)]],  // [T, D], the residual stream
    device const float* terms        [[buffer(1)]],  // [T * top_k, D]
    device const half*  shared       [[buffer(2)]],  // [T, D]
    constant uint&      D            [[buffer(3)]],
    constant uint&      top_k        [[buffer(4)]],
    constant float&     shared_scale [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint at = gid.y * D + gid.x;
    float acc = 0.0f;
    for (uint k = 0; k < top_k; ++k) acc += terms[(gid.y * top_k + k) * D + gid.x];
    acc = fma(float(shared[at]), shared_scale, acc);
    x[at] = half(float(x[at]) + acc);
}
