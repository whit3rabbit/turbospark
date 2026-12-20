#include <metal_stdlib>
using namespace metal;

// ============================================================================
// kv_dequantize_tq -- decodes packed TurboQuant rows (the layout
// `kv_quantize_tq` writes) back to FP16 rows in model space, so the FP16
// attention kernels can read them. Mirrors
// `turbospark_compute::kv_quant::dequantize_row`.
//
// One simdgroup owns one (row, kv_head) at a time: element `i` lives in lane `i % 32`
// at slot `i / 32`, so the low five Hadamard stages are SIMD shuffles, the
// rest are register pairs inside a lane, and no stage needs a threadgroup
// barrier.
//
// FC_TQDEQ_BITS 16 reads plain FP16 rows instead (the cache's recent rows)
// and only places them, so both sources land in the scratch the same way.
//
// With FC_TQDEQ_KEY_BIAS the rows are Qwen2 K rows stored without the
// projection bias (`model_io::splits_key_bias`), and `R(p) b` is added back
// exactly from the position's angle row.
// ============================================================================

constant constexpr uint kTqDeqLanes = 32;
constant constexpr uint kTqDeqMaxSlots = 512 / kTqDeqLanes;
// (row, kv_head) pairs one simdgroup decodes. One per threadgroup was bound
// by threadgroup launches, not by the transform.
constant constexpr uint kTqDeqRun = 4;

constant uint FC_TQDEQ_HEAD_DIM [[function_constant(82)]];
constant uint FC_TQDEQ_BITS     [[function_constant(83)]];
constant bool FC_TQDEQ_KEY_BIAS [[function_constant(84)]];
constant bool FC_TQDEQ_PACKED = FC_TQDEQ_BITS < 16u;

[[kernel]]
void kv_dequantize_tq(
    device const uint*   source       [[buffer(0)]],  // [rows, num_kv_heads, 1 + packed_words], or FP16 [rows, num_kv_heads, head_dim]
    device       half*   dest         [[buffer(1)]],  // [seq, num_kv_heads, head_dim]
    device const float*  signs        [[buffer(2), function_constant(FC_TQDEQ_PACKED)]],  // [head_dim]
    constant     float*  codebook     [[buffer(3), function_constant(FC_TQDEQ_PACKED)]],  // [2^bits]
    constant     uint&   first_row    [[buffer(4)]],
    constant     uint&   num_kv_heads [[buffer(5)]],
    device const bfloat* key_bias     [[buffer(6), function_constant(FC_TQDEQ_KEY_BIAS)]],  // [num_kv_heads, head_dim]
    device const half*   key_angles   [[buffer(7), function_constant(FC_TQDEQ_KEY_BIAS)]],  // [seq, head_dim]: cos half, sin half
    constant     uint&   pairs        [[buffer(8)]],  // rows * num_kv_heads
    constant     uint&   source_first [[buffer(9)]],  // source row that holds `first_row`
    uint group      [[threadgroup_position_in_grid]],
    uint simdgroup  [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane       [[thread_index_in_simdgroup]]
) {
    const uint HD = FC_TQDEQ_HEAD_DIM;
    const uint bits = FC_TQDEQ_BITS;
    const uint slots = HD / kTqDeqLanes;
    const uint packed_words = (HD * bits + 31u) / 32u;
    const uint run_start = (group * simdgroups + simdgroup) * kTqDeqRun;
    const uint run_end = min(run_start + kTqDeqRun, pairs);
    for (uint pair_index = run_start; pair_index < run_end; ++pair_index) {
        const uint row = first_row + pair_index / num_kv_heads;
        const uint head = pair_index % num_kv_heads;

        const uint source_pair = source_first * num_kv_heads + pair_index;
        float x[kTqDeqMaxSlots];
        float scale = 1.0f;
        if (FC_TQDEQ_PACKED) {
            device const uint* src = source + source_pair * (1u + packed_words);
            scale = as_type<float>(src[0]) * rsqrt(float(HD));
            device const uint* words = src + 1;
            for (uint s = 0; s < slots; ++s) {
                const uint bit_offset = (s * kTqDeqLanes + lane) * bits;
                const uint word = bit_offset / 32u;
                const uint shift = bit_offset % 32u;
                uint index = words[word] >> shift;
                if (shift + bits > 32u) {
                    index |= words[word + 1u] << (32u - shift);
                }
                x[s] = codebook[index & ((1u << bits) - 1u)];
            }

            for (ushort step = 1; step < kTqDeqLanes; step <<= 1) {
                for (uint s = 0; s < slots; ++s) {
                    const float other = simd_shuffle_xor(x[s], step);
                    x[s] = (lane & step) ? other - x[s] : x[s] + other;
                }
            }
            for (uint step = 1; step < slots; step <<= 1) {
                for (uint s = 0; s < slots; ++s) {
                    if ((s & step) == 0u) {
                        const float a = x[s];
                        const float b = x[s + step];
                        x[s] = a + b;
                        x[s + step] = a - b;
                    }
                }
            }

            for (uint s = 0; s < slots; ++s) {
                x[s] *= signs[s * kTqDeqLanes + lane];
            }
        } else {
            device const half* src = (device const half*)source + source_pair * HD;
            for (uint s = 0; s < slots; ++s) {
                x[s] = float(src[s * kTqDeqLanes + lane]);
            }
        }

        device half* dst = dest + (row * num_kv_heads + head) * HD;
        for (uint s = 0; s < slots; ++s) {
            const uint i = s * kTqDeqLanes + lane;
            float value = x[s] * scale;
            if (FC_TQDEQ_KEY_BIAS) {
                const uint half_dim = HD / 2u;
                const uint pair = i % half_dim;
                device const bfloat* bias = key_bias + head * HD;
                device const half* angles = key_angles + row * HD;
                const float b0 = float(bias[pair]);
                const float b1 = float(bias[pair + half_dim]);
                const float c = float(angles[pair]);
                const float sn = float(angles[pair + half_dim]);
                value += (i < half_dim) ? b0 * c - b1 * sn : b0 * sn + b1 * c;
            }
            dst[i] = half(value);
        }
    }
}
