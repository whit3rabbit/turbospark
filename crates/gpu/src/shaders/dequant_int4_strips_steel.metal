// ---- turbospark strip entries (not upstream) ------------------------------
// Appended to dequant_int4_steel.metal: its qmm_t tile on weights stored in
// 64-row strips (dequant_int4_strips.metal has the layout). Each thread stages
// the codes it stages there, with ts_dequant4's arithmetic, into the same
// threadgroup slots, so the output is bit-equal to the row-major entries'.
// Only the loader's addresses differ.
//
// N must be a multiple of BN. NO INSTALL IS STORED THIS WAY.

template <short BN, short BK, short dst_ld>
struct TsStripLoader {
  static_assert(BK == 32 && (BN == 32 || BN == 64), "two steps per group");
  MLX_MTL_CONST short BYTES = BK / 2;               // one row of a K step
  MLX_MTL_CONST short n_reads = BYTES * BN / 128;   // bytes per thread
  MLX_MTL_CONST int GROUP_BYTES = 64 * 32;          // a strip's codes, one group
  MLX_MTL_CONST int STEP_BYTES = 8 * 8;             // second half of a group

  threadgroup half* dst;
  const device uint8_t* src;
  const device bfloat16_t* pair;
  bool second = false;

  // `row0` is this tile's first row in its strip; `src` and `pair` start at
  // the strip.
  TsStripLoader(
      const device uint8_t* src_,
      const device bfloat16_t* pair_,
      int row0,
      threadgroup half* dst_,
      uint thread_idx) {
    const int row = int(n_reads * thread_idx) / BYTES;
    const int byte = int(n_reads * thread_idx) % BYTES;
    const int r = row0 + row, fm = r & 7;
    // The lane that holds row fm and 8-byte chunk 0 or 1. Chunks 2 and 3, the
    // second step of the group, sit eight lanes on.
    const int lane = ((fm & 4) << 2) | ((fm & 3) << 1) | (byte >> 3);
    dst = dst_ + row * dst_ld + byte * 2;
    src = src_ + ((r >> 3) * 32 + lane) * 8 + (byte & 7);
    pair = pair_ + r * 2;
  }

  void load() const {
    const float scale = float(pair[0]);
    const float bias = float(pair[1]);
    // Strips keep every read aligned, which row-major offsets do not. The
    // arithmetic per code is ts_dequant4's.
    const device uint* words = (const device uint*)src;
    STEEL_PRAGMA_UNROLL
    for (int i = 0; i < n_reads / 4; i++) {
      const uint v = words[i];
      STEEL_PRAGMA_UNROLL
      for (int j = 0; j < 8; j++) {
        dst[8 * i + j] = half(float((v >> (4 * j)) & 15) * scale + bias);
      }
    }
  }

  void next() {
    src += second ? GROUP_BYTES - STEP_BYTES : STEP_BYTES;
    pair += second ? 64 * 2 : 0;
    second = !second;
  }
};

template <int BM, int BK, int BN>
METAL_FUNC void ts_strips_qmm_t(
    const device uint8_t* w,
    const device bfloat16_t* pairs,
    const device half* x,
    device half* y,
    threadgroup half* Xs,
    threadgroup half* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid,
    uint simd_gid,
    uint simd_lid) {
  constexpr int LD = BK + 8;
  using mma_t = mlx::steel::BlockMMA<half, half, BM, BN, BK, 2, 2, false, true, LD, LD>;
  using loader_x_t = mlx::steel::BlockLoader<half, BM, BK, LD, 1, 128>;

  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  const int strip = y_col / 64;
  x += y_row * static_cast<int64_t>(K);
  y += y_row * static_cast<int64_t>(N) + y_col;
  w += strip * static_cast<int64_t>(K) * 32;
  pairs += strip * static_cast<int64_t>(K) * 2;

  const short num_els = min(BM, M - y_row);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  TsStripLoader<BN, BK, LD> loader_w(w, pairs, y_col % 64, Ws, simd_gid * 32 + simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  if (num_els < BM) {
    for (int k = 0; k < K; k += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(BK, num_els));
      loader_w.load();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
      loader_x.next();
      loader_w.next();
    }
  } else {
    for (int k = 0; k < K; k += BK) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_unsafe();
      loader_w.load();
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
      loader_x.next();
      loader_w.next();
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM) {
    mma_op.store_result_safe(y, N, short2(BN, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

#define TS_STRIPS_STEEL(NAME, BM, BK, BN)                                         \
[[kernel, max_total_threads_per_threadgroup(128)]]                                \
void NAME(                                                                        \
    const device uint8_t* w [[buffer(0)]],                                        \
    const device bfloat16_t* pairs [[buffer(1)]],                                 \
    const device half* x [[buffer(3)]],                                           \
    device half* y [[buffer(4)]],                                                 \
    constant int& K [[buffer(5)]],                                                \
    constant int& N [[buffer(6)]],                                                \
    constant int& M [[buffer(7)]],                                                \
    uint3 tid [[threadgroup_position_in_grid]],                                   \
    uint simd_gid [[simdgroup_index_in_threadgroup]],                             \
    uint simd_lid [[thread_index_in_simdgroup]]) {                                \
    threadgroup half Xs[BM * (BK + 8)];                                           \
    threadgroup half Ws[BN * (BK + 8)];                                           \
    ts_strips_qmm_t<BM, BK, BN>(                                                  \
        w, pairs, x, y, Xs, Ws, K, N, M, tid, simd_gid, simd_lid);                \
}
TS_STRIPS_STEEL(dequant_int4_strips_steel_32_32_32, 32, 32, 32)
TS_STRIPS_STEEL(dequant_int4_strips_steel_64_32_64, 64, 32, 64)
