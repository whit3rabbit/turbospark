// turbospark: precise-math
// ACE Music V1 Flash: the gated-delta recurrence of its transformer and the
// channels-last convolutions of its audio decoder, all in float32.
// References: upstream acemusic/backend/mlx/{dit,audio_decoder}.py and
// mlx-lm's gated_delta.py.
#include <metal_stdlib>
using namespace metal;

constant uint SCAN_DIM = 256; // largest head dimension

struct ScanParams {
    uint rows;
    uint heads;
    uint dim;
};

// One SIMD group per (head, value row) owns that row of the state, spread
// over its lanes, and walks the sequence from a zero state:
//   S *= decay;  S += beta * (v - S k) k^T;  y = S q
[[max_total_threads_per_threadgroup(256)]]
kernel void ace_flash_gdn_scan(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* decay [[buffer(3)]],
    device const float* beta [[buffer(4)]],
    device float* y [[buffer(5)]],
    constant ScanParams& p [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint groups_of [[simdgroups_per_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint width [[threads_per_simdgroup]]) {
    const uint index = group * groups_of + simd;
    if (index >= p.heads * p.dim) {
        return;
    }
    const uint head = index / p.dim;
    const uint value = index % p.dim;
    float state[SCAN_DIM / 32];
    const uint cells = lane < p.dim ? (p.dim - lane + width - 1) / width : 0;
    for (uint c = 0; c < cells; ++c) {
        state[c] = 0.0f;
    }
    for (uint t = 0; t < p.rows; ++t) {
        const uint at = t * p.heads + head;
        const uint base = at * p.dim;
        float read = 0.0f;
        for (uint c = 0; c < cells; ++c) {
            state[c] *= decay[at];
            read += state[c] * k[base + lane + c * width];
        }
        const float delta = (v[base + value] - simd_sum(read)) * beta[at];
        float out = 0.0f;
        for (uint c = 0; c < cells; ++c) {
            const uint j = base + lane + c * width;
            state[c] += delta * k[j];
            out += state[c] * q[j];
        }
        out = simd_sum(out);
        if (lane == 0) {
            y[base + value] = out;
        }
    }
}

struct ConvParams {
    uint time;        // input rows
    uint bins;        // input frequency positions
    uint input;       // input channels
    uint output;      // output channels
    uint taps_time;
    uint taps_bins;
    uint low_time;    // zeros before the first row
    uint low_bins;
    uint stride_time; // spacing of this phase in the output map
    uint stride_bins;
    uint phase_time;
    uint phase_bins;
    uint shortcut;    // 1: `add` is a map at the input resolution, 0: a bias
};

// x [time, bins, input], w [output, taps_time, taps_bins, input] to one phase
// of y [time * stride_time, bins * stride_bins, output]. Each threadgroup
// computes 32 neighbouring bins of one row by 32 output channels as a GEMM
// over the unfolded taps, 32 of them at a time, on four SIMD groups.
constant uint TILE = 32;

[[max_total_threads_per_threadgroup(128)]]
kernel void ace_flash_conv2d(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* add [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant ConvParams& p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float a[TILE * TILE];      // [bin, tap]
    threadgroup float b[TILE * TILE];      // [tap, output]
    threadgroup float result[TILE * TILE]; // [bin, output]
    const uint o0 = group.x * TILE;
    const uint f0 = group.y * TILE;
    const uint t = group.z;
    const uint total = p.taps_time * p.taps_bins * p.input;
    const uint simd = tid / 32;
    const uint row8 = (simd / 2) * 16;
    const uint col8 = (simd % 2) * 16;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }
    for (uint k0 = 0; k0 < total; k0 += TILE) {
        for (uint cell = tid; cell < TILE * TILE; cell += 128) {
            const uint r = cell / TILE;
            const uint c = cell % TILE;
            // x side: bin f0 + r, tap k0 + c.
            const uint kx = k0 + c;
            const uint tap = kx / p.input;
            const int from_t = int(t + tap / p.taps_bins) - int(p.low_time);
            const int from_f = int(f0 + r + tap % p.taps_bins) - int(p.low_bins);
            const bool inside = kx < total && from_t >= 0 && from_t < int(p.time) &&
                                from_f >= 0 && from_f < int(p.bins);
            a[cell] = inside
                ? x[(ulong(from_t) * p.bins + uint(from_f)) * p.input + kx % p.input]
                : 0.0f;
            // w side: tap k0 + r, output o0 + c.
            const uint kw = k0 + r;
            b[cell] = kw < total && o0 + c < p.output ? w[ulong(o0 + c) * total + kw] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint block = 0; block < TILE; block += 8) {
            simdgroup_float8x8 left[2], right[2];
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(left[i], a + (row8 + i * 8) * TILE + block, TILE);
                simdgroup_load(right[i], b + block * TILE + col8 + i * 8, TILE);
            }
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], left[i], right[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], result + (row8 + i * 8) * TILE + col8 + j * 8, TILE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint bins_out = p.bins * p.stride_bins;
    const uint t_out = t * p.stride_time + p.phase_time;
    for (uint cell = tid; cell < TILE * TILE; cell += 128) {
        const uint f = f0 + cell / TILE;
        const uint o = o0 + cell % TILE;
        if (f >= p.bins || o >= p.output) {
            continue;
        }
        const ulong at = p.shortcut ? (ulong(t) * p.bins + f) * p.output + o : ulong(o);
        const ulong to =
            (ulong(t_out) * bins_out + f * p.stride_bins + p.phase_bins) * p.output + o;
        y[to] = result[cell] + add[at];
    }
}

// x += inverse_beta * sin(x * alpha)^2 in place, one pair of factors per
// frequency bin of x [time, bins, channels].
kernel void ace_flash_snake(
    device float* x [[buffer(0)]],
    device const float* alpha [[buffer(1)]],
    device const float* inverse_beta [[buffer(2)]],
    constant uint3& p [[buffer(3)]], // time, bins, channels
    uint3 at [[thread_position_in_grid]]) {
    const ulong index = (ulong(at.z) * p.y + at.y) * p.z + at.x;
    const float value = x[index];
    const float wave = precise::sin(value * alpha[at.y]);
    x[index] = value + inverse_beta[at.y] * wave * wave;
}

// One channel half of x [cells, 2 * half] as y [cells, half].
kernel void ace_flash_split(
    device const float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant uint2& p [[buffer(2)]], // half, side
    uint2 at [[thread_position_in_grid]]) {
    y[ulong(at.y) * p.x + at.x] = x[ulong(at.y) * 2 * p.x + p.y * p.x + at.x];
}
