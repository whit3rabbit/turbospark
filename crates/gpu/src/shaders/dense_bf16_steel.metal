// ---- turbospark dense entries (not upstream) ------------------------------
// Appended to dequant_int4_steel.metal, whose vendored MLX Steel GEMM
// (`steel::GEMMKernel`) these instantiate. Grids are (tiles_n, tiles_m, z)
// threadgroups of WM * WN * 32 threads, swizzle 0.
//
// Measured on an M4 Max at the ACE Flash DiT's shapes (1,024 rows): FP32 x
// against BF16 w here runs at about 10.5 TFLOP/s, against 2.8 for
// `music3_linear_tiled_32x32`. BF16 x (11.9) and FP32 w (10.5) tiles were
// tried and are not kept: the first would round the activations, the second
// doubles the weight bytes for no gain.

// ---- FP32 activations against BF16 weights ---------------------------------
// y[M, N] = x[M, K] * w[N, K]^T with FP32 x and y and BF16 w. The weight tile
// is widened to FP32 as it is staged (exact: every BF16 value is an FP32
// value), so the products and the FP32 accumulation are those of an FP32
// GEMM over the same numbers; only the summation order is the matrix
// units'. The x loader and the MMA are `GEMMKernel<float, ...>`'s own.

// `BlockLoader` reading BF16 from device memory and writing FP32 to the
// threadgroup tile, same thread layout and strides.
template <
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short n_reads = (BCOLS * BROWS) / (tgp_size),
    short TCOLS = BCOLS / n_reads,
    short TROWS = tgp_size / TCOLS>
struct TsWidenLoader {
  STEEL_CONST short vec_size = n_reads;
  const int src_ld;
  const int tile_stride;
  const short thread_idx;
  const short bi;
  const short bj;
  threadgroup float* dst;
  const device bfloat16_t* src;

  METAL_FUNC TsWidenLoader(
      const device bfloat16_t* src_,
      const int src_ld_,
      threadgroup float* dst_,
      ushort simd_group_id,
      ushort simd_lane_id)
      : src_ld(src_ld_),
        tile_stride(reduction_dim ? BCOLS : BROWS * src_ld),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(thread_idx / TCOLS),
        bj(vec_size * (thread_idx % TCOLS)),
        dst(dst_ + bi * dst_ld + bj),
        src(src_ + bi * src_ld + bj) {}

  METAL_FUNC void load_unsafe() const {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        dst[i * dst_ld + j] = float(src[i * src_ld + j]);
      }
    }
  }

  METAL_FUNC void load_safe(short2 src_tile_dim) const {
    src_tile_dim = src_tile_dim - short2(bj, bi);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < BROWS; i += TROWS) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < vec_size; j++) {
        bool ok = (i < src_tile_dim.y) && (j < src_tile_dim.x);
        dst[i * dst_ld + j] = ok ? float(src[i * src_ld + j]) : 0.0f;
      }
    }
  }

  METAL_FUNC void next() {
    src += tile_stride;
  }
};

template <int BM, int BN, int BK, int WM, int WN>
METAL_FUNC void ts_dense_mixed(
    const device float* A,
    const device bfloat16_t* B,
    device float* D,
    const constant mlx::steel::GEMMParams* params,
    threadgroup float* As,
    threadgroup float* Bs,
    uint simd_lane_id,
    uint simd_group_id,
    uint3 tid) {
  using gemm = mlx::steel::GEMMKernel<float, float, BM, BN, BK, WM, WN,
      false, true, false, true, float>;
  using loader_b_t = TsWidenLoader<BN, BK, BK + gemm::tgp_padding_b, 1,
      gemm::tgp_size>;
  const int tid_y = tid.y;
  const int tid_x = tid.x;
  if (params->tiles_n <= tid_x || params->tiles_m <= tid_y) {
    return;
  }
  const int c_row = tid_y * BM;
  const int c_col = tid_x * BN;
  A += size_t(c_row) * params->lda;
  B += size_t(c_col) * params->ldb;
  D += size_t(c_row) * params->ldd + size_t(c_col);
  thread typename gemm::loader_a_t loader_a(A, params->lda, As, simd_group_id, simd_lane_id);
  thread loader_b_t loader_b(B, params->ldb, Bs, simd_group_id, simd_lane_id);
  thread typename gemm::mma_t mma_op(simd_group_id, simd_lane_id);
  const short tgp_bm = min(BM, params->M - c_row);
  const short tgp_bn = min(BN, params->N - c_col);
  const int iterations = params->gemm_k_iterations_aligned;
  if (tgp_bm == BM && tgp_bn == BN) {
    for (int k = 0; k < iterations; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_unsafe();
      loader_b.load_unsafe();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    mma_op.store_result(D, params->ldd);
  } else {
    for (int k = 0; k < iterations; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_a.load_safe(short2(BK, tgp_bm));
      loader_b.load_safe(short2(BK, tgp_bn));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(As, Bs);
      loader_a.next();
      loader_b.next();
    }
    mma_op.store_result_safe(D, params->ldd, short2(tgp_bn, tgp_bm));
  }
}

#define TS_DENSE_MIXED(NAME, BM, BN, BK, WM, WN)                                  \
[[kernel, max_total_threads_per_threadgroup(WM * WN * 32)]]                       \
void NAME(                                                                        \
    const device float* x [[buffer(0)]],                                          \
    const device bfloat16_t* w [[buffer(1)]],                                     \
    device float* y [[buffer(2)]],                                                \
    const constant mlx::steel::GEMMParams* params [[buffer(3)]],                  \
    uint simd_lid [[thread_index_in_simdgroup]],                                  \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                             \
    uint3 tid [[threadgroup_position_in_grid]]) {                                 \
    using gemm = mlx::steel::GEMMKernel<float, float, BM, BN, BK, WM, WN,         \
        false, true, false, true, float>;                                         \
    threadgroup float As[gemm::tgp_mem_size_a];                                   \
    threadgroup float Bs[gemm::tgp_mem_size_b];                                   \
    ts_dense_mixed<BM, BN, BK, WM, WN>(x, w, y, params, As, Bs, simd_lid,         \
        simd_gid, tid);                                                           \
}
TS_DENSE_MIXED(dense_mixed_steel_64_64_16, 64, 64, 16, 2, 2)
TS_DENSE_MIXED(dense_mixed_steel_64_32_16, 64, 32, 16, 2, 2)
TS_DENSE_MIXED(dense_mixed_steel_32_32_16, 32, 32, 16, 2, 2)

// ---- FP32 attention as two GEMMs ---------------------------------------------
// Per head z (threadgroup z): scores = Q_z K_g^T, a row softmax, then
// out_z = P_z V_g, with g = z / group (grouped-query heads). `heads` holds
// (group, A elements per head, B elements per KV head, D elements per head).

template <bool TRANSPOSE_B, bool K_ALIGNED>
METAL_FUNC void ts_heads_gemm(
    const device float* a,
    const device float* b,
    device float* d,
    const constant mlx::steel::GEMMParams* params,
    const constant int4& heads,
    threadgroup float* As,
    threadgroup float* Bs,
    uint simd_lid,
    uint simd_gid,
    uint3 tid,
    uint3 lid) {
  using gemm = mlx::steel::GEMMKernel<float, float, 64, 64, 16, 2, 2, false,
      TRANSPOSE_B, false, K_ALIGNED, float>;
  const int z = int(tid.z);
  a += size_t(z) * size_t(heads.y);
  b += size_t(z / heads.x) * size_t(heads.z);
  d += size_t(z) * size_t(heads.w);
  gemm::run(a, b, d, params, As, Bs, simd_lid, simd_gid, tid, lid);
}

#define TS_HEADS_GEMM(NAME, TRANSPOSE_B, K_ALIGNED)                               \
[[kernel, max_total_threads_per_threadgroup(128)]]                                \
void NAME(                                                                        \
    const device float* a [[buffer(0)]],                                          \
    const device float* b [[buffer(1)]],                                          \
    device float* d [[buffer(2)]],                                                \
    const constant mlx::steel::GEMMParams* params [[buffer(3)]],                  \
    const constant int4& heads [[buffer(4)]],                                     \
    uint simd_lid [[thread_index_in_simdgroup]],                                  \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                             \
    uint3 tid [[threadgroup_position_in_grid]],                                   \
    uint3 lid [[thread_position_in_threadgroup]]) {                               \
  using gemm = mlx::steel::GEMMKernel<float, float, 64, 64, 16, 2, 2, false,     \
      TRANSPOSE_B, false, K_ALIGNED, float>;                                      \
  threadgroup float As[gemm::tgp_mem_size_a];                                     \
  threadgroup float Bs[gemm::tgp_mem_size_b];                                     \
  ts_heads_gemm<TRANSPOSE_B, K_ALIGNED>(a, b, d, params, heads, As, Bs,           \
      simd_lid, simd_gid, tid, lid);                                              \
}
// Scores: K is the head dimension (a multiple of 16).
TS_HEADS_GEMM(ts_attention_scores_f32, true, true)
// Output: K is the key count, any length.
TS_HEADS_GEMM(ts_attention_values_f32, false, false)

// Softmax of `scale * row` over each `[keys]` row of `[heads, queries, keys]`,
// in place. Causal rows keep keys up to their own position. One threadgroup
// of 256 threads per row.
[[kernel, max_total_threads_per_threadgroup(256)]]
void ts_attention_softmax_f32(
    device float* s [[buffer(0)]],
    constant uint4& shape [[buffer(1)]], // queries, keys, causal, scale bits
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  threadgroup float shared[8];
  const uint queries = shape.x, keys = shape.y;
  const float scale = as_type<float>(shape.w);
  const uint live = shape.z != 0 ? min(keys, row % queries + 1) : keys;
  device float* x = s + size_t(row) * keys;
  float peak = -INFINITY;
  for (uint j = lane; j < live; j += 256) {
    peak = max(peak, x[j] * scale);
  }
  peak = simd_max(peak);
  if (simd_lid == 0) shared[simd_gid] = peak;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  peak = shared[0];
  for (uint i = 1; i < 8; i++) peak = max(peak, shared[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint j = lane; j < live; j += 256) {
    float e = exp(x[j] * scale - peak);
    x[j] = e;
    total += e;
  }
  total = simd_sum(total);
  if (simd_lid == 0) shared[simd_gid] = total;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  total = 0.0f;
  for (uint i = 0; i < 8; i++) total += shared[i];
  const float inv = 1.0f / total;
  for (uint j = lane; j < keys; j += 256) {
    x[j] = j < live ? x[j] * inv : 0.0f;
  }
}
