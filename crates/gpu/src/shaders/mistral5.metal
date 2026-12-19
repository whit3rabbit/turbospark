#include <metal_stdlib>
using namespace metal;

// ============================================================================
// mistral5.metal -- `mistral_large5`'s wide residual streams, its clamped
// squared ReLU, and its sparse-attention indexer (LayerNorm, key scores).
//
// PORT-LOCAL: no Swift original exists, so there is nothing to diff this
// file against. Its only contract is the CPU reference in
// `turbospark_compute::wide_residual` (`wide_read_rms`, `wide_read2_rms`,
// `wide_write`, `crelu2`), transcribed from oMLX's pure-MLX fallbacks.
// `hyper.metal` (qwen4_exp's hyper-connections) does not fit: it mixes with
// per-element low-rank gates and a mean, where this model mixes with one
// sigmoid factor per stream and norms the mix.
//
// Streams are [rows][S][D]. Every stream kernel exists twice, for half and
// float stream storage (suffix _f16 / _f32): FP32 streams are the fallback
// if the real model's streams near FP16's range.
//
//   read:   mix = io(sum_s sigmoid(logit_s) * streams_s)
//           out = half(mix * rsqrt(mean(mix^2) + eps) * w)
//   write:  streams_s = io(streams_s * (1 - max_forget * sigmoid(-ret_s))
//                          + update * 2 * sigmoid(write_s))
//   crelu2: c = half(clamp * tanh(x / clamp)); out = max(c, 0)^2
// ============================================================================

constant constexpr uint kWideMaxStreams = 8;

static inline float wide_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// The stream-typed rounding of the mix. A volatile local keeps fast-math
// from eliding the float -> half -> float round trip (it is the identity
// for float streams).
template <typename T>
static inline float wide_round(float x) {
    volatile T r = T(x);
    return float(r);
}

template <typename T>
static inline float wide_mix(device const T* row, uint i, uint D, uint S,
                             thread const float* factor) {
    float acc = 0.0f;
    for (uint s = 0; s < S; ++s) {
        acc = fma(float(row[s * D + i]), factor[s], acc);
    }
    return wide_round<T>(acc);
}

// Block sum over the whole threadgroup (at most 32 SIMD groups). Every
// thread gets the total.
static inline float wide_block_sum(float v, threadgroup float* partial,
                                   uint lane, uint simd, uint simdgroups) {
    v = simd_sum(v);
    if (lane == 0) partial[simd] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float p = (lane < simdgroups) ? partial[lane] : 0.0f;
        p = simd_sum(p);
        if (lane == 0) partial[0] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return partial[0];
}

// One threadgroup per row. The mix is recomputed in the second pass rather
// than held, so D has no register bound; recomputation is deterministic.
template <typename T>
static inline void wide_read_rms_body(
    device const T* streams, device const float* logit,
    device const bfloat* weight, device half* out,
    uint D, uint S, float eps, uint row,
    uint lid, uint lsize, uint lane, uint simd, uint simdgroups,
    threadgroup float* partial
) {
    float f[kWideMaxStreams];
    for (uint s = 0; s < S; ++s) f[s] = wide_sigmoid(logit[s]);
    device const T* r = streams + row * S * D;

    float sumsq = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        const float m = wide_mix<T>(r, i, D, S, f);
        sumsq = fma(m, m, sumsq);
    }
    const float inv = rsqrt(wide_block_sum(sumsq, partial, lane, simd, simdgroups)
                            / float(D) + eps);
    for (uint i = lid; i < D; i += lsize) {
        const float m = wide_mix<T>(r, i, D, S, f);
        out[row * D + i] = half(m * inv * float(weight[i]));
    }
}

// Two reads of one row in one pass: each output is computed by exactly the
// arithmetic `wide_read_rms_body` uses, so the fused kernel is bit-equal to
// two single reads.
template <typename T>
static inline void wide_read2_rms_body(
    device const T* streams,
    device const float* logit1, device const bfloat* weight1, device half* out1,
    device const float* logit2, device const bfloat* weight2, device half* out2,
    uint D, uint S, float eps, uint row,
    uint lid, uint lsize, uint lane, uint simd, uint simdgroups,
    threadgroup float* partial1, threadgroup float* partial2
) {
    float f1[kWideMaxStreams];
    float f2[kWideMaxStreams];
    for (uint s = 0; s < S; ++s) {
        f1[s] = wide_sigmoid(logit1[s]);
        f2[s] = wide_sigmoid(logit2[s]);
    }
    device const T* r = streams + row * S * D;

    float sumsq1 = 0.0f;
    float sumsq2 = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        const float m1 = wide_mix<T>(r, i, D, S, f1);
        const float m2 = wide_mix<T>(r, i, D, S, f2);
        sumsq1 = fma(m1, m1, sumsq1);
        sumsq2 = fma(m2, m2, sumsq2);
    }
    const float inv1 = rsqrt(wide_block_sum(sumsq1, partial1, lane, simd, simdgroups)
                             / float(D) + eps);
    const float inv2 = rsqrt(wide_block_sum(sumsq2, partial2, lane, simd, simdgroups)
                             / float(D) + eps);
    for (uint i = lid; i < D; i += lsize) {
        const float m1 = wide_mix<T>(r, i, D, S, f1);
        const float m2 = wide_mix<T>(r, i, D, S, f2);
        out1[row * D + i] = half(m1 * inv1 * float(weight1[i]));
        out2[row * D + i] = half(m2 * inv2 * float(weight2[i]));
    }
}

// In place; one thread per (i, row), covering all S streams.
template <typename T>
static inline void wide_write_body(
    device T* streams, device const half* update,
    device const float* writeLogit, device const float* retentionLogit,
    float maxForget, uint D, uint S, uint i, uint row
) {
    if (i >= D) return;
    const float u = float(update[row * D + i]);
    device T* r = streams + row * S * D;
    for (uint s = 0; s < S; ++s) {
        const float retention = 1.0f - maxForget * wide_sigmoid(-retentionLogit[s]);
        const float w = 2.0f * wide_sigmoid(writeLogit[s]);
        r[s * D + i] = T(float(r[s * D + i]) * retention + u * w);
    }
}

#define WIDE_READ_KERNEL(SUFFIX, T)                                            \
[[kernel, max_total_threads_per_threadgroup(1024)]]                            \
void wide_read_rms_##SUFFIX(                                                   \
    device const T*      streams [[buffer(0)]],  /* [rows, S, D] */            \
    device const float*  logit   [[buffer(1)]],  /* [S] */                     \
    device const bfloat* weight  [[buffer(2)]],  /* [D] */                     \
    device half*         out     [[buffer(3)]],  /* [rows, D] */               \
    constant uint&       D       [[buffer(4)]],                                \
    constant uint&       S       [[buffer(5)]],                                \
    constant float&      eps     [[buffer(6)]],                                \
    uint row        [[threadgroup_position_in_grid]],                          \
    uint lid        [[thread_position_in_threadgroup]],                        \
    uint lsize      [[threads_per_threadgroup]],                               \
    uint lane       [[thread_index_in_simdgroup]],                             \
    uint simd       [[simdgroup_index_in_threadgroup]],                        \
    uint simdgroups [[simdgroups_per_threadgroup]]                             \
) {                                                                            \
    threadgroup float partial[32];                                             \
    wide_read_rms_body<T>(streams, logit, weight, out, D, S, eps, row,         \
                          lid, lsize, lane, simd, simdgroups, partial);        \
}

#define WIDE_READ2_KERNEL(SUFFIX, T)                                           \
[[kernel, max_total_threads_per_threadgroup(1024)]]                            \
void wide_read2_rms_##SUFFIX(                                                  \
    device const T*      streams [[buffer(0)]],                                \
    device const float*  logit1  [[buffer(1)]],                                \
    device const bfloat* weight1 [[buffer(2)]],                                \
    device half*         out1    [[buffer(3)]],                                \
    device const float*  logit2  [[buffer(4)]],                                \
    device const bfloat* weight2 [[buffer(5)]],                                \
    device half*         out2    [[buffer(6)]],                                \
    constant uint&       D       [[buffer(7)]],                                \
    constant uint&       S       [[buffer(8)]],                                \
    constant float&      eps     [[buffer(9)]],                                \
    uint row        [[threadgroup_position_in_grid]],                          \
    uint lid        [[thread_position_in_threadgroup]],                        \
    uint lsize      [[threads_per_threadgroup]],                               \
    uint lane       [[thread_index_in_simdgroup]],                             \
    uint simd       [[simdgroup_index_in_threadgroup]],                        \
    uint simdgroups [[simdgroups_per_threadgroup]]                             \
) {                                                                            \
    threadgroup float partial1[32];                                            \
    threadgroup float partial2[32];                                            \
    wide_read2_rms_body<T>(streams, logit1, weight1, out1, logit2, weight2,    \
                           out2, D, S, eps, row, lid, lsize, lane, simd,       \
                           simdgroups, partial1, partial2);                    \
}

#define WIDE_WRITE_KERNEL(SUFFIX, T)                                           \
kernel void wide_write_##SUFFIX(                                               \
    device T*           streams        [[buffer(0)]],  /* [rows, S, D] */      \
    device const half*  update         [[buffer(1)]],  /* [rows, D] */         \
    device const float* writeLogit     [[buffer(2)]],  /* [S] */               \
    device const float* retentionLogit [[buffer(3)]],  /* [S] */               \
    constant float&     maxForget      [[buffer(4)]],                          \
    constant uint&      D              [[buffer(5)]],                          \
    constant uint&      S              [[buffer(6)]],                          \
    uint2 gid [[thread_position_in_grid]]                                      \
) {                                                                            \
    wide_write_body<T>(streams, update, writeLogit, retentionLogit,            \
                       maxForget, D, S, gid.x, gid.y);                         \
}

WIDE_READ_KERNEL(f16, half)
WIDE_READ_KERNEL(f32, float)
WIDE_READ2_KERNEL(f16, half)
WIDE_READ2_KERNEL(f32, float)
WIDE_WRITE_KERNEL(f16, half)
WIDE_WRITE_KERNEL(f32, float)

// Every stream of a row starts as that row's embedding.
#define WIDE_INIT_KERNEL(SUFFIX, T)                                            \
kernel void wide_init_##SUFFIX(                                                \
    device const half* x       [[buffer(0)]],  /* [rows, D] */                 \
    device T*          streams [[buffer(1)]],  /* [rows, S, D] */              \
    constant uint&     D       [[buffer(2)]],                                  \
    constant uint&     S       [[buffer(3)]],                                  \
    uint2 gid [[thread_position_in_grid]]                                      \
) {                                                                            \
    if (gid.x >= D) return;                                                    \
    const T v = T(x[gid.y * D + gid.x]);                                       \
    for (uint s = 0; s < S; ++s) streams[(gid.y * S + s) * D + gid.x] = v;     \
}

WIDE_INIT_KERNEL(f16, half)
WIDE_INIT_KERNEL(f32, float)

// ----------------------------------------------------------------------------
// Clamped squared ReLU over n halfs (in place when x == out). precise::tanh
// because the fast form is not specified out to |x / clamp| near FP16's
// range; the clamp is what keeps the square finite there.
// ----------------------------------------------------------------------------
kernel void crelu2_fp16(
    device const half* x     [[buffer(0)]],
    device half*       out   [[buffer(1)]],
    constant uint&     n     [[buffer(2)]],
    constant float&    clamp [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    volatile half c = half(clamp * precise::tanh(float(x[gid]) / clamp));
    const half r = max(half(c), half(0.0h));
    out[gid] = r * r;
}

// ----------------------------------------------------------------------------
// LayerNorm with BF16 weight and bias over rows of D halfs: the indexer's
// `q_input_norm` (D = 3072) and `k_norm` (D = 128). `vision_layer_norm_fp16`
// is the same formula but reads its weights as half. `out` may alias `x`.
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(1024)]]
kernel void layer_norm_bf16w_fp16(
    device const half*   x      [[buffer(0)]],  // [rows, D]
    device const bfloat* weight [[buffer(1)]],  // [D]
    device const bfloat* bias   [[buffer(2)]],  // [D]
    device half*         out    [[buffer(3)]],  // [rows, D]
    constant uint&       D      [[buffer(4)]],
    constant float&      eps    [[buffer(5)]],
    uint row        [[threadgroup_position_in_grid]],
    uint lid        [[thread_position_in_threadgroup]],
    uint lsize      [[threads_per_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]],
    uint simd       [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup float partial[32];
    device const half* r = x + row * D;

    float sum = 0.0f;
    for (uint i = lid; i < D; i += lsize) sum += float(r[i]);
    const float mean = wide_block_sum(sum, partial, lane, simd, simdgroups) / float(D);
    // The helper leaves partial[0] live for every thread's return; fence it
    // before the second reduction writes there.
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sumsq = 0.0f;
    for (uint i = lid; i < D; i += lsize) {
        const float c = float(r[i]) - mean;
        sumsq = fma(c, c, sumsq);
    }
    const float inv = rsqrt(wide_block_sum(sumsq, partial, lane, simd, simdgroups)
                            / float(D) + eps);
    for (uint i = lid; i < D; i += lsize) {
        out[row * D + i] =
            half((float(r[i]) - mean) * inv * float(weight[i]) + float(bias[i]));
    }
}

// ----------------------------------------------------------------------------
// One query row's indexer score for every cached key:
//
//   scores[t] = scale * sum_h relu(q[h] . k[t]) * w[h]
//
// One SIMD group per key, eight keys per threadgroup. `w` can be negative, so
// the relu belongs to the dot product and not to the product with `w`.
// `qsa_score_blocks_fp16` has no per-head weight and reads pooled blocks.
// ----------------------------------------------------------------------------
constant constexpr uint kDsaMaxHeads = 8;

[[kernel, max_total_threads_per_threadgroup(256)]]
kernel void dsa_score_keys_fp16(
    device const half* q      [[buffer(0)]],  // [H, D]
    device const half* k      [[buffer(1)]],  // [N, D]
    device const half* w      [[buffer(2)]],  // [H]
    device float*      scores [[buffer(3)]],  // [N]
    constant uint&     H      [[buffer(4)]],
    constant uint&     D      [[buffer(5)]],
    constant uint&     N      [[buffer(6)]],
    constant float&    scale  [[buffer(7)]],
    uint tg         [[threadgroup_position_in_grid]],
    uint simd       [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]]
) {
    const uint t = tg * simdgroups + simd;
    if (t >= N) return;
    device const half* key = k + ulong(t) * D;

    float dot[kDsaMaxHeads] = {};
    for (uint i = lane; i < D; i += 32) {
        const float kv = float(key[i]);
        for (uint h = 0; h < H; ++h) dot[h] = fma(float(q[h * D + i]), kv, dot[h]);
    }
    float total = 0.0f;
    for (uint h = 0; h < H; ++h) {
        total = fma(max(simd_sum(dot[h]), 0.0f), float(w[h]), total);
    }
    if (lane == 0) scores[t] = total * scale;
}
