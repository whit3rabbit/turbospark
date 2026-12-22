//! Host-side dispatch for `shaders/dequant_int4_strips.metal`: the 8-row
//! INT4 tile and a one-row GEMV over weights stored in 64-row strips
//! (`docs/SPLASH_KERNELS.md`, section 1).
//!
//! **No install is stored this way and no model path calls this.** It exists
//! so that `tslab` prices the layout with the code a strip install would run.

use metal::{FunctionConstantValues, MTLDataType};

use crate::bytes::u32_bytes;
use crate::context::{GpuError, MetalContext, PassEncoder};
use crate::dequant_int4_mma8::{encode_int4_mma8_table, INT4_MMA8_MAX_ROWS};

static SOURCE: &str = concat!(
    include_str!("shaders/dequant_int4_mma8.metal"),
    include_str!("shaders/dequant_int4_strips.metal")
);

/// Output rows per strip. Matches `kStrip` in the shader.
pub const INT4_STRIP_ROWS: usize = 64;

/// One INT4 matrix in strip order, as [`pack_int4_strips`] lays it out.
pub struct Int4StripMatrix<'a> {
    pub buffer: &'a metal::Buffer,
    /// 8-aligned.
    pub codes_offset: u64,
    /// 4-aligned.
    pub pairs_offset: u64,
    pub rows: usize,
    pub cols: usize,
}

/// The K split on strips. A function of the shape alone, like
/// [`crate::int4_mma8_k_split`], and equal to it below 1024 row blocks. Above
/// that strips want 8 slices where the row-major tile wants 4 (about 2% on
/// gate/up, `interleaved_layout_sweep`), so those shapes sum in another order.
pub fn int4_strips_k_split(n: usize, k: usize) -> usize {
    let ks = if n.div_ceil(8) >= 64 { 8 } else { 16 };
    ks.min(k / 64).max(1)
}

/// Rearrange a row-major matrix (`n * k / 2` code bytes, one little-endian
/// BF16 scale and bias per 64-wide group) into strips. Returns the codes and
/// the scale and bias pairs, both padded with zero rows to a whole strip.
pub fn pack_int4_strips(
    codes: &[u8],
    scales: &[u8],
    biases: &[u8],
    n: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>) {
    let groups = k / 64;
    assert!(n > 0 && k > 0 && k % 64 == 0, "{n}x{k} is not whole groups");
    assert_eq!(codes.len(), n * k / 2, "codes");
    assert_eq!(scales.len(), n * groups * 2, "scales");
    assert_eq!(biases.len(), n * groups * 2, "biases");
    let padded = n.next_multiple_of(INT4_STRIP_ROWS);
    let mut out = vec![0u8; padded * k / 2];
    let mut pairs = vec![0u8; padded * groups * 4];
    for row in 0..n {
        let (strip, in_strip) = (row / INT4_STRIP_ROWS, row % INT4_STRIP_ROWS);
        let (tile, fm) = (in_strip / 8, in_strip % 8);
        for g in 0..groups {
            let from = row * groups + g;
            let run = (strip * groups + g) * INT4_STRIP_ROWS;
            let pair = (run + in_strip) * 4;
            pairs[pair..pair + 2].copy_from_slice(&scales[from * 2..from * 2 + 2]);
            pairs[pair + 2..pair + 4].copy_from_slice(&biases[from * 2..from * 2 + 2]);
            for chunk in 0..4 {
                // The lane `mma8_frag_coord` maps to (fm, 2 * chunk).
                let lane = (((fm & 4) | (chunk & 2)) << 2) | ((fm & 3) << 1) | (chunk & 1);
                let to = run * 32 + (tile * 32 + lane) * 8;
                let word = from * 32 + chunk * 8;
                out[to..to + 8].copy_from_slice(&codes[word..word + 8]);
            }
        }
    }
    (out, pairs)
}

/// [`crate::encode_dequant_int4_mma8_resident`] on strips: `rows` in `1..=8`,
/// x and y token-major, and a row's bits independent of `rows`.
pub fn encode_dequant_int4_strips_mma8(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &Int4StripMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    rows: usize,
) -> Result<(), GpuError> {
    if !(1..=INT4_MMA8_MAX_ROWS).contains(&rows) {
        return Err(GpuError::PipelineCreate(format!(
            "int4 strips: {rows} rows outside 1..={INT4_MMA8_MAX_ROWS}"
        )));
    }
    let tile = pipeline(context, w, "dequant_int4_strips_mma8", x.1, y.1)?;
    let (table, sums) = encode_int4_mma8_table(context, pass, x, w.cols, rows)?;
    let r32 = rows as u32;
    pass.encode_threadgroups(
        &tile,
        &[
            (w.buffer, 0, w.codes_offset),
            (w.buffer, 1, w.pairs_offset),
            (&table, 3, 0),
            (&sums, 4, 0),
            (y.0, 5, y.1),
        ],
        &[(u32_bytes(&r32), 6)],
        w.rows.div_ceil(8) as u64,
        (int4_strips_k_split(w.rows, w.cols) * 32) as u64,
    );
    Ok(())
}

/// One token row on strips without the tile's activation table. Not
/// bit-identical to the tile or to the row-major GEMV.
pub fn encode_dequant_int4_strips_gemv(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &Int4StripMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
) -> Result<(), GpuError> {
    let gemv = pipeline(context, w, "dequant_int4_strips_gemv", x.1, y.1)?;
    pass.encode_threadgroups(
        &gemv,
        &[
            (w.buffer, 0, w.codes_offset),
            (w.buffer, 1, w.pairs_offset),
            (x.0, 3, x.1),
            (y.0, 5, y.1),
        ],
        &[],
        w.rows.div_ceil(8) as u64,
        (int4_strips_k_split(w.rows, w.cols) * 32) as u64,
    );
    Ok(())
}

fn pipeline(
    context: &mut MetalContext,
    w: &Int4StripMatrix<'_>,
    function: &'static str,
    x_offset: u64,
    y_offset: u64,
) -> Result<metal::ComputePipelineState, GpuError> {
    let (n, k) = (w.rows, w.cols);
    if k == 0 || k % 64 != 0 || n == 0 {
        return Err(GpuError::PipelineCreate(format!(
            "int4 strips: {n}x{k} needs K a multiple of 64 and N > 0"
        )));
    }
    for (what, offset, align) in [
        ("codes", w.codes_offset, 8),
        ("pairs", w.pairs_offset, 4),
        // The GEMV reads x four halfs at a time.
        ("x", x_offset, 8),
        ("y", y_offset, 2),
    ] {
        if offset % align != 0 {
            return Err(GpuError::PipelineCreate(format!(
                "int4 strips needs a {align}-aligned {what} offset, got {offset}"
            )));
        }
    }
    let shape = [n as u32, k as u32, int4_strips_k_split(n, k) as u32];
    let values = FunctionConstantValues::new();
    let mut key = Vec::with_capacity(12);
    for (i, v) in shape.iter().enumerate() {
        values.set_constant_value_at_index(
            (v as *const u32).cast(),
            MTLDataType::UInt,
            40 + i as u64,
        );
        key.extend_from_slice(&v.to_le_bytes());
    }
    context.pipeline(SOURCE, function, &values, &key)
}
