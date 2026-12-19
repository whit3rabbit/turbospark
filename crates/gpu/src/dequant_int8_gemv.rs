//! Host-side dispatch for the `dequant_int8_gemv_simd` kernel in
//! `shaders/dequant_int8.metal` (vendored verbatim from
//! `Metal/Quant/dequant_int8.metal`). Matches
//! `turbospark_compute::dequant_int8_gemv` exactly: `y[m] = sum_n W[m,n] *
//! x[n]` over affine-INT8-packed rows with a group size of 64. Mirrors
//! `dequant_int4_gemv_simd`'s dispatch shape (8 rows/threadgroup, 32
//! lanes/row) with one byte per element instead of a packed nibble.
//!
//! `dequant_int8.metal` also ships `shared_int8_gate_up_act_simd` (a fused
//! gate+up projection plus activation kernel); it is not dispatched here.

use half::f16;
use metal::{FunctionConstantValues, MTLDataType};

use crate::bytes::{half_slice_to_le_bytes, read_half_buffer, u16_slice_to_le_bytes, u32_bytes};
use crate::context::{
    dispatch_one_threadgroup_per_row, dispatch_one_threadgroup_per_row_offsets, GpuError,
    MetalContext, PassEncoder,
};

pub(crate) static SOURCE: &str = include_str!("shaders/dequant_int8.metal");
const THREADS_PER_GROUP: u64 = 256; // 8 rows/threadgroup * 32 lanes/SIMD group.
const ROWS_PER_THREADGROUP: u64 = 8;

/// `dequant_int8_gemv_simd` declares function constants `FC_INT8_M` (70,
/// uint), `FC_INT8_N` (71, uint), and `FC_INT8_USE_FC` (72, bool); setting
/// `FC_INT8_USE_FC = false` keeps the kernel on its runtime M/N arguments.
/// The sibling `shared_int8_gate_up_act_simd` kernel's own constants
/// (73, 74) are not referenced by this one and need no specialization here.
pub(crate) fn unused_function_constants() -> FunctionConstantValues {
    let values = FunctionConstantValues::new();
    let zero: u32 = 0;
    let use_fc = false;
    values.set_constant_value_at_index((&zero as *const u32).cast(), MTLDataType::UInt, 70);
    values.set_constant_value_at_index((&zero as *const u32).cast(), MTLDataType::UInt, 71);
    values.set_constant_value_at_index((&use_fc as *const bool).cast(), MTLDataType::Bool, 72);
    values
}

/// One row of affine-INT8-packed weights, laid out exactly as
/// `turbospark_compute::Int8AffineRow`: `N` unsigned bytes, `N/64` BF16 scale
/// bit patterns, `N/64` BF16 bias bit patterns.
pub struct Int8AffineRowGpu<'a> {
    pub packed: &'a [u8],
    pub scales: &'a [u16],
    pub biases: &'a [u16],
}

/// `y[m] = sum_n W[m, n] * x[n]`, dispatched on the GPU via
/// `dequant_int8_gemv_simd`. Every row must share the same `n` (a multiple
/// of 64).
pub fn dequant_int8_gemv(
    context: &mut MetalContext,
    weight_rows: &[Int8AffineRowGpu<'_>],
    x: &[f16],
    n: usize,
) -> Result<Vec<f16>, GpuError> {
    assert!(!weight_rows.is_empty());
    assert_eq!(x.len(), n);
    assert_eq!(n % 64, 0, "N must be a multiple of 64");

    let m = weight_rows.len();
    let mut w_bytes = Vec::with_capacity(m * n);
    let mut scale_bits = Vec::with_capacity(m * n / 64);
    let mut bias_bits = Vec::with_capacity(m * n / 64);
    for row in weight_rows {
        assert_eq!(row.packed.len(), n);
        assert_eq!(row.scales.len(), n / 64);
        assert_eq!(row.biases.len(), n / 64);
        w_bytes.extend_from_slice(row.packed);
        scale_bits.extend_from_slice(row.scales);
        bias_bits.extend_from_slice(row.biases);
    }

    let w_buffer = context.new_buffer_with_data(&w_bytes);
    let scales_buffer = context.new_buffer_with_data(&u16_slice_to_le_bytes(&scale_bits));
    let biases_buffer = context.new_buffer_with_data(&u16_slice_to_le_bytes(&bias_bits));
    let x_buffer = context.new_buffer_with_data(&half_slice_to_le_bytes(x));
    let y_buffer = context.new_output_buffer((m * std::mem::size_of::<u16>()) as u64);

    let m_u32 = m as u32;
    let n_u32 = n as u32;
    let pipeline = context.pipeline(
        SOURCE,
        "dequant_int8_gemv_simd",
        &unused_function_constants(),
        b"",
    )?;
    let threadgroups = m.div_ceil(ROWS_PER_THREADGROUP as usize) as u64;
    dispatch_one_threadgroup_per_row(
        context,
        &pipeline,
        &[
            (&w_buffer, 0),
            (&scales_buffer, 1),
            (&biases_buffer, 2),
            (&x_buffer, 3),
            (&y_buffer, 4),
        ],
        &[(u32_bytes(&m_u32), 5), (u32_bytes(&n_u32), 6)],
        threadgroups,
        THREADS_PER_GROUP,
    );

    Ok(read_half_buffer(&y_buffer, m))
}

/// A whole INT8-affine weight matrix addressed IN PLACE inside one shared
/// `MTLBuffer` (normally `ResidentGpuWeights::buffer`): `rows * cols`
/// weight bytes at `weights_offset`, `rows * cols/64` BF16 scale bit
/// patterns at `scales_offset`, same-shaped biases at `biases_offset` —
/// the INT8 sibling of `Int4ResidentMatrix`, for real Gemma 4's INT8
/// shared-expert projections.
pub struct Int8ResidentMatrix<'a> {
    pub buffer: &'a metal::Buffer,
    pub weights_offset: u64,
    pub scales_offset: u64,
    pub biases_offset: u64,
    pub rows: usize,
    pub cols: usize,
}

/// Encoder-level offset-bound INT8 GEMV: same kernel and math as
/// [`dequant_int8_gemv`], weights bound as offsets into `w.buffer`.
pub fn encode_dequant_int8_gemv_resident(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &Int8ResidentMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
) -> Result<(), GpuError> {
    assert_eq!(w.cols % 64, 0, "N must be a multiple of 64");
    assert!(w.rows > 0);
    let m_u32 = w.rows as u32;
    let n_u32 = w.cols as u32;
    let pipeline = context.pipeline(
        SOURCE,
        "dequant_int8_gemv_simd",
        &unused_function_constants(),
        b"",
    )?;
    let threadgroups = w.rows.div_ceil(ROWS_PER_THREADGROUP as usize) as u64;
    pass.encode_threadgroups(
        &pipeline,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, w.scales_offset),
            (w.buffer, 2, w.biases_offset),
            (x.0, 3, x.1),
            (y.0, 4, y.1),
        ],
        &[(u32_bytes(&m_u32), 5), (u32_bytes(&n_u32), 6)],
        threadgroups,
        THREADS_PER_GROUP,
    );
    Ok(())
}

/// [`encode_dequant_int8_gemv_resident`] storing `y` as `w.rows` FP32 values
/// instead of halfs: `mistral_large5`'s output head.
pub fn encode_dequant_int8_gemv_f32_resident(
    context: &mut MetalContext,
    pass: &PassEncoder,
    w: &Int8ResidentMatrix<'_>,
    x: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
) -> Result<(), GpuError> {
    if w.rows == 0 || w.cols == 0 || w.cols % 64 != 0 {
        return Err(GpuError::InvalidInput(format!(
            "INT8 head {}x{}: rows must be positive and cols a positive multiple of 64",
            w.rows, w.cols
        )));
    }
    let m_u32 = w.rows as u32;
    let n_u32 = w.cols as u32;
    let pipeline = context.pipeline(
        SOURCE,
        "dequant_int8_gemv_f32_simd",
        &unused_function_constants(),
        b"",
    )?;
    pass.encode_threadgroups(
        &pipeline,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, w.scales_offset),
            (w.buffer, 2, w.biases_offset),
            (x.0, 3, x.1),
            (y.0, 4, y.1),
        ],
        &[(u32_bytes(&m_u32), 5), (u32_bytes(&n_u32), 6)],
        w.rows.div_ceil(ROWS_PER_THREADGROUP as usize) as u64,
        THREADS_PER_GROUP,
    );
    Ok(())
}

/// One-shot [`encode_dequant_int8_gemv_resident`] for the parity tests.
pub fn dequant_int8_gemv_resident(
    context: &mut MetalContext,
    w: &Int8ResidentMatrix<'_>,
    x: &[f16],
) -> Result<Vec<f16>, GpuError> {
    assert_eq!(x.len(), w.cols);
    // AGENTS.md/CLAUDE.md S4: this file's other two dispatches (`n % 64`
    // at line 60, `w.cols % 64` at line 132) both assert this; a non-
    // multiple-of-64 `cols` truncates the shader's `N/64` group count and
    // silently drops the row tail.
    assert_eq!(w.cols % 64, 0, "N must be a multiple of 64");
    let x_buffer = context.new_buffer_with_data(&half_slice_to_le_bytes(x));
    let y_buffer = context.new_output_buffer((w.rows * std::mem::size_of::<u16>()) as u64);

    let m_u32 = w.rows as u32;
    let n_u32 = w.cols as u32;
    let pipeline = context.pipeline(
        SOURCE,
        "dequant_int8_gemv_simd",
        &unused_function_constants(),
        b"",
    )?;
    let threadgroups = w.rows.div_ceil(ROWS_PER_THREADGROUP as usize) as u64;
    dispatch_one_threadgroup_per_row_offsets(
        context,
        &pipeline,
        &[
            (w.buffer, 0, w.weights_offset),
            (w.buffer, 1, w.scales_offset),
            (w.buffer, 2, w.biases_offset),
            (&x_buffer, 3, 0),
            (&y_buffer, 4, 0),
        ],
        &[(u32_bytes(&m_u32), 5), (u32_bytes(&n_u32), 6)],
        threadgroups,
        THREADS_PER_GROUP,
    );

    Ok(read_half_buffer(&y_buffer, w.rows))
}

/// Encoder-level `embed_lookup_int8`: dequantizes one row of the INT8-affine
/// embedding table (bound in place, normally offsets into the resident
/// buffer) into `out` (`d` halfs), scaled by `out_scale` (pass `sqrt(hidden)`
/// for Gemma's scaled embeddings, `1.0` otherwise).
///
/// PORT-LOCAL kernel (see the shader's own comment): the CPU reference is
/// `turbospark_compute::quant::embed_lookup_int8`, which returns the RAW
/// dequant -- `out_scale` is applied by this kernel and by the caller's math
/// alike, never by the reference.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_lookup_int8(
    context: &mut MetalContext,
    pass: &PassEncoder,
    table: (&metal::Buffer, u64),
    scales: (&metal::Buffer, u64),
    biases: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    token_id: u32,
    d: u32,
    out_scale: f32,
) -> Result<(), GpuError> {
    assert_eq!(d % 64, 0);
    let pipeline = context.pipeline(
        SOURCE,
        "embed_lookup_int8",
        &unused_function_constants(),
        b"",
    )?;
    pass.encode_threads_3d(
        &pipeline,
        &[
            (table.0, 0, table.1),
            (scales.0, 1, scales.1),
            (biases.0, 2, biases.1),
            (out.0, 3, out.1),
        ],
        &[
            (u32_bytes(&token_id), 4),
            (u32_bytes(&d), 5),
            (crate::bytes::f32_bytes(&out_scale), 6),
        ],
        (d as u64, 1, 1),
        (64, 1, 1),
    );
    Ok(())
}
