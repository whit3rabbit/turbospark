#include <metal_stdlib>
using namespace metal;

// Exact ranks under compute::select_blocks' ordering: greater score first,
// then lower block index. A NaN writes a sentinel rank and sets the sticky
// status word; infinities remain valid ordered scores, like the CPU oracle.
constant constexpr uint kQsaTopKMaxSimdGroups = 8;

[[kernel, max_total_threads_per_threadgroup(256)]]
void qsa_topk_block_ranks_fp32(
    device const float* scores [[buffer(0)]],
    device uint* ranks [[buffer(1)]],
    device atomic_uint* status [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    uint block [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    if (block >= num_blocks) { return; }

    const float score = scores[block];
    if (isnan(score)) {
        if (lid == 0) {
            ranks[block] = ~0u;
            atomic_store_explicit(&status[0], 1u, memory_order_relaxed);
        }
        return;
    }

    threadgroup uint partial[kQsaTopKMaxSimdGroups];
    uint rank = 0;
    for (uint other = lid; other < num_blocks; other += lsize) {
        const float candidate = scores[other];
        if (!isnan(candidate) &&
            (candidate > score || (candidate == score && other < block))) {
            rank += 1u;
        }
    }

    const uint simd_rank = simd_sum(rank);
    if (simd_lane_id == 0) {
        partial[simd_group_id] = simd_rank;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group_id == 0) {
        const uint group_rank = simd_lane_id < simdgroups ? partial[simd_lane_id] : 0u;
        const uint total_rank = simd_sum(group_rank);
        if (simd_lane_id == 0) {
            ranks[block] = total_rank;
        }
    }
}

// One GPU thread walks the ranks in block order, emitting selected positions
// in ascending order. If any score was NaN, it writes one safe position so
// attention can finish; the caller reports the sticky status after its normal
// command-buffer wait.
[[kernel, max_total_threads_per_threadgroup(256)]]
void qsa_topk_write_positions(
    device const uint* ranks [[buffer(0)]],
    device uint* positions [[buffer(1)]],
    device uint* selected_count [[buffer(2)]],
    constant uint& num_blocks [[buffer(3)]],
    constant uint& visible [[buffer(4)]],
    constant uint& block_topk [[buffer(5)]],
    constant uint& compress_ratio [[buffer(6)]],
    uint block [[thread_position_in_grid]]
) {
    if (block != 0u) { return; }

    bool invalid = false;
    uint selected = 0;
    for (uint i = 0; i < num_blocks; ++i) {
        const uint rank = ranks[i];
        invalid = invalid || rank == ~0u;
        if (rank < block_topk) {
            const uint position_start = i * compress_ratio;
            const uint output_start = selected * compress_ratio;
            for (uint j = 0; j < compress_ratio; ++j) {
                positions[output_start + j] = position_start + j;
            }
            selected += 1u;
        }
    }

    if (invalid) {
        positions[0] = 0u;
        selected_count[0] = 1u;
    } else {
        const uint tail = visible % compress_ratio;
        const uint tail_start = num_blocks * compress_ratio;
        for (uint i = 0; i < tail; ++i) {
            positions[selected * compress_ratio + i] = tail_start + i;
        }
        selected_count[0] = selected * compress_ratio + tail;
    }
}

// Order-preserving float -> u32 key: descending score, with -0.0f normalized
// to +0.0f so both tie by block index, matching `==` in the rank kernel and
// `compute::select_blocks`. Caller handles NaN separately.
inline uint qsa_float_to_sortable_u32(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) == 0u) {
        u = 0u;
    }
    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Parallel ascending-order compaction across 1 threadgroup (256 threads).
// Every block `idx` with `(key & threshold_mask) > threshold` is selected;
// blocks with `(key & threshold_mask) == threshold` take the first
// `tie_budget` in ascending block-index order.
inline void qsa_emit_selected_positions(
    device const float* scores,
    device uint* positions,
    device uint* selected_count,
    uint num_blocks,
    uint visible,
    uint compress_ratio,
    bool select_all,
    uint threshold,
    uint threshold_mask,
    uint tie_budget,
    uint lid,
    uint lsize,
    uint simd_lane_id,
    uint simd_group_id,
    uint simdgroups,
    threadgroup uint* sg_totals,
    threadgroup uint& shared_out_base,
    threadgroup uint& shared_rem_ties
) {
    if (lid == 0u) {
        shared_out_base = 0u;
        shared_rem_ties = tie_budget;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint base = 0u; base < num_blocks; base += lsize) {
        const uint idx = base + lid;
        const bool in_bounds = (idx < num_blocks);
        bool is_gt = false;
        bool is_eq = false;
        if (in_bounds) {
            if (select_all) {
                is_gt = true;
            } else {
                const uint mk = qsa_float_to_sortable_u32(scores[idx]) & threshold_mask;
                is_gt = (mk > threshold);
                is_eq = (mk == threshold);
            }
        }

        const uint eq_val = is_eq ? 1u : 0u;
        const uint eq_simd_prefix = simd_prefix_exclusive_sum(eq_val);
        const uint eq_simd_total = simd_sum(eq_val);
        if (simd_lane_id == 0u) {
            sg_totals[simd_group_id] = eq_simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_eq_offset = 0u;
        for (uint g = 0u; g < simd_group_id; ++g) {
            sg_eq_offset += sg_totals[g];
        }
        uint chunk_eq_total = 0u;
        for (uint g = 0u; g < simdgroups; ++g) {
            chunk_eq_total += sg_totals[g];
        }
        const uint rem_ties = shared_rem_ties;
        const uint eq_rank = sg_eq_offset + eq_simd_prefix;
        const bool picked = is_gt || (is_eq && (eq_rank < rem_ties));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint p_val = picked ? 1u : 0u;
        const uint p_simd_prefix = simd_prefix_exclusive_sum(p_val);
        const uint p_simd_total = simd_sum(p_val);
        if (simd_lane_id == 0u) {
            sg_totals[simd_group_id] = p_simd_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sg_p_offset = 0u;
        for (uint g = 0u; g < simd_group_id; ++g) {
            sg_p_offset += sg_totals[g];
        }
        uint chunk_p_total = 0u;
        for (uint g = 0u; g < simdgroups; ++g) {
            chunk_p_total += sg_totals[g];
        }
        const uint out_block_idx = shared_out_base + sg_p_offset + p_simd_prefix;
        if (picked) {
            const uint position_start = idx * compress_ratio;
            const uint output_start = out_block_idx * compress_ratio;
            for (uint j = 0u; j < compress_ratio; ++j) {
                positions[output_start + j] = position_start + j;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            shared_out_base += chunk_p_total;
            shared_rem_ties = (rem_ties > chunk_eq_total) ? (rem_ties - chunk_eq_total) : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0u) {
        const uint selected = shared_out_base;
        const uint tail = visible % compress_ratio;
        const uint tail_start = num_blocks * compress_ratio;
        for (uint i = 0u; i < tail; ++i) {
            positions[selected * compress_ratio + i] = tail_start + i;
        }
        selected_count[0] = selected * compress_ratio + tail;
    }
}

// Single-TG 4x8-bit MSB radix select + ascending compaction (KERN-25).
[[kernel, max_total_threads_per_threadgroup(256)]]
void qsa_topk_radix_select_positions(
    device const float* scores [[buffer(0)]],
    device uint* positions [[buffer(1)]],
    device uint* selected_count [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant uint& num_blocks [[buffer(4)]],
    constant uint& visible [[buffer(5)]],
    constant uint& block_topk [[buffer(6)]],
    constant uint& compress_ratio [[buffer(7)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup atomic_uint hist[256];
    threadgroup atomic_uint any_nan;
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem;
    threadgroup uint sg_totals[kQsaTopKMaxSimdGroups];
    threadgroup uint shared_out_base;
    threadgroup uint shared_rem_ties;

    if (num_blocks == 0u) {
        if (lid == 0u) {
            const uint tail = visible % compress_ratio;
            for (uint i = 0u; i < tail; ++i) {
                positions[i] = i;
            }
            selected_count[0] = tail;
        }
        return;
    }

    if (lid == 0u) {
        atomic_store_explicit(&any_nan, 0u, memory_order_relaxed);
        tg_prefix = 0u;
        tg_rem = block_topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (block_topk == 0u || block_topk >= num_blocks) {
        for (uint i = lid; i < num_blocks; i += lsize) {
            if (isnan(scores[i])) {
                atomic_store_explicit(&any_nan, 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&any_nan, memory_order_relaxed) != 0u) {
            if (lid == 0u) {
                atomic_store_explicit(&status[0], 1u, memory_order_relaxed);
                positions[0] = 0u;
                selected_count[0] = 1u;
            }
            return;
        }
        if (block_topk == 0u) {
            if (lid == 0u) {
                const uint tail = visible % compress_ratio;
                const uint tail_start = num_blocks * compress_ratio;
                for (uint i = 0u; i < tail; ++i) {
                    positions[i] = tail_start + i;
                }
                selected_count[0] = tail;
            }
            return;
        }
        qsa_emit_selected_positions(
            scores, positions, selected_count, num_blocks, visible, compress_ratio,
            true, 0u, 0xFFFFFFFFu, 0u,
            lid, lsize, simd_lane_id, simd_group_id, simdgroups,
            sg_totals, shared_out_base, shared_rem_ties
        );
        return;
    }

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        const uint prefix = tg_prefix;
        const uint prefix_mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        for (uint b = lid; b < 256u; b += lsize) {
            atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lid; i < num_blocks; i += lsize) {
            const float s = scores[i];
            if (pass == 0u && isnan(s)) {
                atomic_store_explicit(&any_nan, 1u, memory_order_relaxed);
            } else {
                const uint key = qsa_float_to_sortable_u32(s);
                if (pass == 0u || ((key & prefix_mask) == prefix)) {
                    const uint bucket = (key >> shift) & 0xFFu;
                    atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pass == 0u && atomic_load_explicit(&any_nan, memory_order_relaxed) != 0u) {
            if (lid == 0u) {
                atomic_store_explicit(&status[0], 1u, memory_order_relaxed);
                positions[0] = 0u;
                selected_count[0] = 1u;
            }
            return;
        }

        if (lid == 0u) {
            const uint rem = tg_rem;
            uint cum = 0u;
            uint b_cut = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (cum + c >= rem) {
                    b_cut = uint(b);
                    break;
                }
                cum += c;
            }
            tg_rem = rem - cum;
            tg_prefix = prefix | (b_cut << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    qsa_emit_selected_positions(
        scores, positions, selected_count, num_blocks, visible, compress_ratio,
        false, tg_prefix, 0xFFFFFFFFu, tg_rem,
        lid, lsize, simd_lane_id, simd_group_id, simdgroups,
        sg_totals, shared_out_base, shared_rem_ties
    );
}

// Coarse 2048-bin histogram + boundary refine (KERN-25).
// `hist_scratch` holds 2048 bin counts in [0..2048) plus the per-call NaN flag at [2048].
[[kernel, max_total_threads_per_threadgroup(256)]]
void qsa_topk_hist2048_clear(
    device uint* hist_scratch [[buffer(0)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]]
) {
    for (uint i = lid; i < 2049u; i += lsize) {
        hist_scratch[i] = 0u;
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void qsa_topk_hist2048_count(
    device const float* scores [[buffer(0)]],
    device atomic_uint* hist_scratch [[buffer(1)]],
    constant uint& num_blocks [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint num_tgs [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]]
) {
    threadgroup atomic_uint local_hist[2048];
    for (uint b = lid; b < 2048u; b += lsize) {
        atomic_store_explicit(&local_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint stride = num_tgs * lsize;
    for (uint i = tg_id * lsize + lid; i < num_blocks; i += stride) {
        const float s = scores[i];
        if (isnan(s)) {
            atomic_store_explicit(&hist_scratch[2048], 1u, memory_order_relaxed);
        } else {
            const uint bin = qsa_float_to_sortable_u32(s) >> 21u;
            atomic_fetch_add_explicit(&local_hist[bin], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = lid; b < 2048u; b += lsize) {
        const uint c = atomic_load_explicit(&local_hist[b], memory_order_relaxed);
        if (c > 0u) {
            atomic_fetch_add_explicit(&hist_scratch[b], c, memory_order_relaxed);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void qsa_topk_hist2048_refine_positions(
    device const float* scores [[buffer(0)]],
    device const uint* hist_scratch [[buffer(1)]],
    device uint* positions [[buffer(2)]],
    device uint* selected_count [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    constant uint& num_blocks [[buffer(5)]],
    constant uint& visible [[buffer(6)]],
    constant uint& block_topk [[buffer(7)]],
    constant uint& compress_ratio [[buffer(8)]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]]
) {
    threadgroup atomic_uint sub_hist[128];
    threadgroup uint tg_prefix;
    threadgroup uint tg_rem;
    threadgroup uint tg_exact_cut;
    threadgroup uint sg_totals[kQsaTopKMaxSimdGroups];
    threadgroup uint shared_out_base;
    threadgroup uint shared_rem_ties;

    if (num_blocks == 0u) {
        if (lid == 0u) {
            const uint tail = visible % compress_ratio;
            for (uint i = 0u; i < tail; ++i) {
                positions[i] = i;
            }
            selected_count[0] = tail;
        }
        return;
    }

    if (hist_scratch[2048] != 0u) {
        if (lid == 0u) {
            atomic_store_explicit(&status[0], 1u, memory_order_relaxed);
            positions[0] = 0u;
            selected_count[0] = 1u;
        }
        return;
    }

    if (block_topk == 0u) {
        if (lid == 0u) {
            const uint tail = visible % compress_ratio;
            const uint tail_start = num_blocks * compress_ratio;
            for (uint i = 0u; i < tail; ++i) {
                positions[i] = tail_start + i;
            }
            selected_count[0] = tail;
        }
        return;
    }

    if (block_topk >= num_blocks) {
        qsa_emit_selected_positions(
            scores, positions, selected_count, num_blocks, visible, compress_ratio,
            true, 0u, 0xFFFFFFFFu, 0u,
            lid, lsize, simd_lane_id, simd_group_id, simdgroups,
            sg_totals, shared_out_base, shared_rem_ties
        );
        return;
    }

    if (lid == 0u) {
        uint cum = 0u;
        uint b_cut = 0u;
        uint b_count = 0u;
        for (int b = 2047; b >= 0; --b) {
            const uint c = hist_scratch[b];
            if (cum + c >= block_topk) {
                b_cut = uint(b);
                b_count = c;
                break;
            }
            cum += c;
        }
        const uint rem = block_topk - cum;
        tg_rem = rem;
        tg_prefix = b_cut << 21u;
        tg_exact_cut = (rem == b_count) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tg_exact_cut != 0u) {
        qsa_emit_selected_positions(
            scores, positions, selected_count, num_blocks, visible, compress_ratio,
            false, tg_prefix, 0xFFE00000u, tg_rem,
            lid, lsize, simd_lane_id, simd_group_id, simdgroups,
            sg_totals, shared_out_base, shared_rem_ties
        );
        return;
    }

    // Refine the remaining 21 bits inside `b_cut` via 3 passes of 7 bits.
    for (uint pass = 0u; pass < 3u; ++pass) {
        const uint shift = 14u - pass * 7u;
        const uint prefix = tg_prefix;
        const uint prefix_mask = 0xFFFFFFFFu << (shift + 7u);
        if (lid < 128u) {
            atomic_store_explicit(&sub_hist[lid], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = lid; i < num_blocks; i += lsize) {
            const uint key = qsa_float_to_sortable_u32(scores[i]);
            if ((key & prefix_mask) == prefix) {
                const uint bucket = (key >> shift) & 0x7Fu;
                atomic_fetch_add_explicit(&sub_hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (lid == 0u) {
            const uint rem = tg_rem;
            uint cum = 0u;
            uint b_cut = 0u;
            for (int b = 127; b >= 0; --b) {
                const uint c = atomic_load_explicit(&sub_hist[b], memory_order_relaxed);
                if (cum + c >= rem) {
                    b_cut = uint(b);
                    break;
                }
                cum += c;
            }
            tg_rem = rem - cum;
            tg_prefix = prefix | (b_cut << shift);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    qsa_emit_selected_positions(
        scores, positions, selected_count, num_blocks, visible, compress_ratio,
        false, tg_prefix, 0xFFFFFFFFu, tg_rem,
        lid, lsize, simd_lane_id, simd_group_id, simdgroups,
        sg_totals, shared_out_base, shared_rem_ties
    );
}
