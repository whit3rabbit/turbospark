//! Dense GEMMs on MLX's Steel machinery, all FP32 accumulation and output:
//! `y = x * w^T` with FP32 activations against BF16 weights (widened exactly
//! as they are staged), and FP32 softmax attention as two batched GEMMs. The
//! kernels instantiate the vendored `steel::GEMMKernel`
//! (`shaders/dequant_int4_steel.metal`) from `shaders/dense_bf16_steel.metal`,
//! which is appended to that source.

use metal::FunctionConstantValues;

use crate::context::{GpuError, MetalContext, PassEncoder};

static SOURCE: &str = concat!(
    include_str!("shaders/dequant_int4_steel.metal"),
    include_str!("shaders/dense_bf16_steel.metal")
);

/// An instantiated FP32-by-BF16 tile: rows of x (`bm`), rows of w (`bn`),
/// reduction depth 16, with a 2 x 2 simdgroup layout (128 threads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseTile {
    M64N64,
    M64N32,
    M32N32,
}

impl DenseTile {
    pub const ALL: [DenseTile; 3] = [Self::M64N64, Self::M64N32, Self::M32N32];
    fn dims(self) -> (usize, usize, usize) {
        match self {
            Self::M64N64 => (64, 64, 16),
            Self::M64N32 => (64, 32, 16),
            Self::M32N32 => (32, 32, 16),
        }
    }
    fn function(self) -> &'static str {
        match self {
            Self::M64N64 => "dense_mixed_steel_64_64_16",
            Self::M64N32 => "dense_mixed_steel_64_32_16",
            Self::M32N32 => "dense_mixed_steel_32_32_16",
        }
    }
    /// Whether the tile serves a reduction depth of `k` (the kernels are
    /// instantiated `K_aligned`).
    pub fn supports(self, k: usize) -> bool {
        k > 0 && k % self.dims().2 == 0 && i32::try_from(k).is_ok()
    }
}

/// `y[m, n] = sum_k x[m, k] * w[n, k]`: `x` FP32 `[m, k]`, `w` BF16 `[n, k]`,
/// `y` FP32 `[m, n]`, all row-major `(buffer, byte offset)` views.
#[allow(clippy::too_many_arguments)]
pub fn encode_dense_bf16_steel(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: (&metal::Buffer, u64),
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    m: usize,
    n: usize,
    k: usize,
    tile: DenseTile,
) -> Result<(), GpuError> {
    assert!(m > 0 && n > 0, "an empty product has nothing to multiply");
    assert!(tile.supports(k), "K {k} does not fit {tile:?}");
    assert!(x.0.length() >= x.1 + (m * k * 4) as u64, "x is short");
    assert!(w.0.length() >= w.1 + (n * k * 2) as u64, "w is short");
    assert!(y.0.length() >= y.1 + (m * n * 4) as u64, "y is short");
    let (bm, bn, bk) = tile.dims();
    let (params, tiles_n, tiles_m) = gemm_params([m, n, k], [k, k, n], [bm, bn, bk]);
    let pipeline =
        context.pipeline(SOURCE, tile.function(), &FunctionConstantValues::new(), &[])?;
    pass.encode_threadgroups_3d(
        &pipeline,
        &[(x.0, 0, x.1), (w.0, 1, w.1), (y.0, 2, y.1)],
        &[(&params, 3)],
        (tiles_n, tiles_m, 1),
        (128, 1, 1),
    );
    Ok(())
}

/// `steel::GEMMParams` for an `[m, n, k]` product with leading dimensions
/// `[lda, ldb, ldd]` and a `[bm, bn, bk]` tile: eight ints, three int64
/// batch strides (unused, one batch), three ints, padded to the struct's
/// 8-byte alignment. Also returns the tile counts along N and M.
fn gemm_params(
    [m, n, k]: [usize; 3],
    [lda, ldb, ldd]: [usize; 3],
    [bm, bn, bk]: [usize; 3],
) -> (Vec<u8>, u64, u64) {
    let int = |v: usize| i32::try_from(v).expect("GEMM dimension fits i32");
    let (tiles_n, tiles_m) = (n.div_ceil(bn), m.div_ceil(bm));
    let mut params = Vec::with_capacity(72);
    for v in [m, n, k, lda, ldb, ldd, tiles_n, tiles_m] {
        params.extend_from_slice(&int(v).to_le_bytes());
    }
    for _ in 0..3 {
        params.extend_from_slice(&0i64.to_le_bytes());
    }
    for v in [0, k / bk, 1] {
        params.extend_from_slice(&int(v).to_le_bytes());
    }
    params.resize(72, 0);
    (params, tiles_n as u64, tiles_m as u64)
}

/// Attention shape for [`encode_attention_f32`]: one batch, row-major
/// `q [queries, heads, dim]`, `k` and `v [keys, kv_heads, dim]`.
#[derive(Clone, Copy, Debug)]
pub struct HeadsShape {
    pub queries: usize,
    pub keys: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
    /// Each query sees keys up to its own row.
    pub causal: bool,
}

impl HeadsShape {
    /// Whether [`encode_attention_f32`] runs this shape: the score GEMM
    /// steps the head dimension 16 at a time.
    pub fn supported(&self) -> bool {
        self.queries > 0
            && self.keys > 0
            && self.kv_heads > 0
            && self.heads % self.kv_heads == 0
            && self.dim > 0
            && self.dim % 16 == 0
            && i32::try_from(self.heads * self.queries * self.keys).is_ok()
            && i32::try_from(self.heads.max(self.kv_heads) * self.dim * self.queries.max(self.keys))
                .is_ok()
    }
    /// Bytes of the `[heads, queries, keys]` score scratch.
    pub fn scratch_bytes(&self) -> u64 {
        (self.heads * self.queries * self.keys * 4) as u64
    }
}

/// FP32 softmax attention as two Steel GEMMs and a row softmax, scaled by
/// `1/sqrt(dim)`: `scores = q k^T` per head into `scratch`, softmax in
/// place, then `out = scores v` into `out [queries, heads, dim]`. Float32
/// throughout; the products accumulate on the matrix units.
#[allow(clippy::too_many_arguments)]
pub fn encode_attention_f32(
    context: &mut MetalContext,
    pass: &PassEncoder,
    q: (&metal::Buffer, u64),
    k: (&metal::Buffer, u64),
    v: (&metal::Buffer, u64),
    scratch: &metal::Buffer,
    out: (&metal::Buffer, u64),
    s: HeadsShape,
) -> Result<(), GpuError> {
    assert!(s.supported(), "attention shape {s:?} is not supported");
    let (qn, kn) = (s.queries * s.heads * s.dim, s.keys * s.kv_heads * s.dim);
    assert!(q.0.length() >= q.1 + (qn * 4) as u64, "q is short");
    assert!(k.0.length() >= k.1 + (kn * 4) as u64, "k is short");
    assert!(v.0.length() >= v.1 + (kn * 4) as u64, "v is short");
    assert!(out.0.length() >= out.1 + (qn * 4) as u64, "out is short");
    assert!(scratch.length() >= s.scratch_bytes(), "scratch is short");
    let i = |v: usize| v as i32;
    let group = s.heads / s.kv_heads;
    let tile = [64, 64, 16];
    let constants = FunctionConstantValues::new();
    let (params, tn, tm) = gemm_params(
        [s.queries, s.keys, s.dim],
        [s.heads * s.dim, s.kv_heads * s.dim, s.keys],
        tile,
    );
    let heads: Vec<u8> = [i(group), i(s.dim), i(s.dim), i(s.queries * s.keys)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let pipeline = context.pipeline(SOURCE, "ts_attention_scores_f32", &constants, &[])?;
    pass.encode_threadgroups_3d(
        &pipeline,
        &[(q.0, 0, q.1), (k.0, 1, k.1), (scratch, 2, 0)],
        &[(&params, 3), (&heads, 4)],
        (tn, tm, s.heads as u64),
        (128, 1, 1),
    );
    let scale = (1.0 / (s.dim as f64).sqrt()) as f32;
    let shape: Vec<u8> = [
        s.queries as u32,
        s.keys as u32,
        s.causal as u32,
        scale.to_bits(),
    ]
    .iter()
    .flat_map(|v| v.to_le_bytes())
    .collect();
    let pipeline = context.pipeline(SOURCE, "ts_attention_softmax_f32", &constants, &[])?;
    pass.encode_threadgroups(
        &pipeline,
        &[(scratch, 0, 0)],
        &[(&shape, 1)],
        (s.heads * s.queries) as u64,
        256,
    );
    let (params, tn, tm) = gemm_params(
        [s.queries, s.dim, s.keys],
        [s.keys, s.kv_heads * s.dim, s.heads * s.dim],
        tile,
    );
    let heads: Vec<u8> = [i(group), i(s.queries * s.keys), i(s.dim), i(s.dim)]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let pipeline = context.pipeline(SOURCE, "ts_attention_values_f32", &constants, &[])?;
    pass.encode_threadgroups_3d(
        &pipeline,
        &[(scratch, 0, 0), (v.0, 1, v.1), (out.0, 2, out.1)],
        &[(&params, 3), (&heads, 4)],
        (tn, tm, s.heads as u64),
        (128, 1, 1),
    );
    Ok(())
}
