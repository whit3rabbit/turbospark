// ---- turbospark 5-, 6-, 8-bit and Q4_1 entry (not upstream) ---------------
// Appended to dequant_int4_steel.metal: its 32 x 32 x 32 qmm_t tile over the
// other widths an OptiQ install stores. Only the weight loader is new. It
// stages `half(float(q) * scale + bias)`, the INT4 entry's arithmetic.
//
// A tile's weight block is 32 rows x 32 codes over 128 threads, so a thread
// owns eight codes: BITS whole bytes of an MLX run at any width, or eight
// nibbles of one Q4_1 block (32 codes, which is one K step).
//
// N must be a multiple of 32, and K a whole number of groups.

// 5, 6 or 8, or 0 for GGUF Q4_1 blocks.
constant uint FC_TS_STEEL_BITS  [[function_constant(0)]];
// Codes per scale, 64 or 128. Unused by Q4_1.
constant uint FC_TS_STEEL_GROUP [[function_constant(1)]];

MLX_MTL_CONST int kTsQ41Bytes = 20;

struct TsAffineLoader {
  threadgroup half* dst;
  const device uint8_t* src;
  const device bfloat16_t* scales;
  const device bfloat16_t* biases;
  short chunk;
  short step = 0;

  // `src`, `scales` and `biases` start at the tile's first row.
  TsAffineLoader(
      const device uint8_t* src_,
      const device bfloat16_t* scales_,
      const device bfloat16_t* biases_,
      int K,
      threadgroup half* dst_,
      short dst_ld,
      uint thread_idx)
      : chunk(thread_idx & 3) {
    const int row = int(thread_idx >> 2);
    dst = dst_ + row * dst_ld + chunk * 8;
    if (FC_TS_STEEL_BITS == 0) {
      src = src_ + row * (K / 32 * kTsQ41Bytes);
      scales = scales_;
      biases = biases_;
    } else {
      src = src_ + row * (K / 8 * int(FC_TS_STEEL_BITS)) + chunk * int(FC_TS_STEEL_BITS);
      scales = scales_ + row * (K / int(FC_TS_STEEL_GROUP));
      biases = biases_ + row * (K / int(FC_TS_STEEL_GROUP));
    }
  }

  void load() const {
    if (FC_TS_STEEL_BITS == 0) {
      const device half* head = (const device half*)src;
      const float scale = float(head[0]);
      const float bias = float(head[1]);
      // Byte i holds code i in its low nibble and code i + 16 in its high one.
      const device uint8_t* codes = src + 4 + (chunk & 1) * 8;
      const uint shift = (chunk & 2) * 2;
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 8; i++) {
        dst[i] = half(float((uint(codes[i]) >> shift) & 15u) * scale + bias);
      }
      return;
    }
    const float scale = float(*scales);
    const float bias = float(*biases);
    if (FC_TS_STEEL_BITS == 8) {
      STEEL_PRAGMA_UNROLL
      for (int i = 0; i < 8; i++) {
        dst[i] = half(float(src[i]) * scale + bias);
      }
      return;
    }
    ulong v = 0;
    for (uint i = 0; i < FC_TS_STEEL_BITS; i++) {
      v |= ulong(src[i]) << (8 * i);
    }
    const uint mask = (1u << FC_TS_STEEL_BITS) - 1u;
    STEEL_PRAGMA_UNROLL
    for (uint i = 0; i < 8; i++) {
      dst[i] = half(float(uint(v >> (i * FC_TS_STEEL_BITS)) & mask) * scale + bias);
    }
  }

  void next() {
    if (FC_TS_STEEL_BITS == 0) {
      src += kTsQ41Bytes;
      return;
    }
    src += 4 * FC_TS_STEEL_BITS;
    if (++step == short(FC_TS_STEEL_GROUP / 32)) {
      step = 0;
      scales++;
      biases++;
    }
  }
};

[[kernel, max_total_threads_per_threadgroup(128)]]
void dequant_affine_steel_32_32_32(
    const device uint8_t* w [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    const device half* x [[buffer(3)]],
    device half* y [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& M [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int T = 32;
  constexpr int LD = T + 8;
  using mma_t = mlx::steel::BlockMMA<half, half, T, T, T, 2, 2, false, true, LD, LD>;
  using loader_x_t = mlx::steel::BlockLoader<half, T, T, LD, 1, 128>;
  threadgroup half Xs[T * LD];
  threadgroup half Ws[T * LD];

  const int y_row = tid.y * T;
  const int64_t y_col = tid.x * T;
  x += y_row * static_cast<int64_t>(K);
  y += y_row * static_cast<int64_t>(N) + y_col;
  if (FC_TS_STEEL_BITS == 0) {
    w += y_col * (K / 32 * kTsQ41Bytes);
  } else {
    w += y_col * (K / 8 * int(FC_TS_STEEL_BITS));
    scales += y_col * (K / int(FC_TS_STEEL_GROUP));
    biases += y_col * (K / int(FC_TS_STEEL_GROUP));
  }

  const short num_els = min(T, M - y_row);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  TsAffineLoader loader_w(w, scales, biases, K, Ws, LD, simd_gid * 32 + simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  for (int k = 0; k < K; k += T) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (num_els < T) {
      loader_x.load_safe(short2(T, num_els));
    } else {
      loader_x.load_unsafe();
    }
    loader_w.load();
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mma_op.mma(Xs, Ws);
    loader_x.next();
    loader_w.next();
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < T) {
    mma_op.store_result_safe(y, N, short2(T, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}
