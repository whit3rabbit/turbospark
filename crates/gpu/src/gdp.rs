//! Host-side dispatch for `shaders/gdp.metal`: `mistral_large5`'s gated
//! DeltaProduct linear attention (q/k L2 norm, the H-step delta recurrence,
//! the Mamba2-order gated output norm). PORT-LOCAL, contract
//! `turbospark_compute::gdp`.
//!
//! The causal conv kernel is GDN's (`[q | k | v]` channels, no head
//! structure); [`encode_gdp_conv_decode`] passes it this shape's width, which
//! no `GdnShape` describes once there is more than one Householder step.
//!
//! No function constants: every shape is a runtime argument, so every
//! pipeline's constants key is empty and no specialization can be reused
//! at the wrong shape.

use metal::FunctionConstantValues;

use crate::bytes::{f32_bytes, u32_bytes};
use crate::context::{GpuError, MetalContext, PassEncoder};

static SOURCE: &str = include_str!("shaders/gdp.metal");

/// One SIMD group covers a row of `S`; four `dv` rows share a threadgroup.
const DELTA_THREADS: (u64, u64, u64) = (32, 4, 1);
/// The norm kernels reduce with one `simd_sum`: exactly one SIMD group.
const SIMD_THREADS: (u64, u64, u64) = (32, 1, 1);

/// GDP head geometry, the dispatch-side mirror of
/// `turbospark_compute::GdpDims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdpShape {
    /// Head count (key and value head counts are equal).
    pub num_heads: u32,
    /// `Dk`.
    pub key_head_dim: u32,
    /// `Dv`.
    pub value_head_dim: u32,
    /// `H`, Householder steps per token.
    pub householder: u32,
}

impl GdpShape {
    /// `conv_out` row width: `Hv*Dk + Hv*H*Dk + Hv*H*Dv`.
    pub fn qkv_dim(&self) -> u32 {
        let n = self.num_heads;
        n * self.key_head_dim
            + n * self.householder * self.key_head_dim
            + n * self.householder * self.value_head_dim
    }

    /// `decay_beta` row width: `Hv * (1 + H)`.
    pub fn gate_dim(&self) -> u32 {
        self.num_heads * (1 + self.householder)
    }

    /// `Hv * Dv`.
    pub fn value_dim(&self) -> u32 {
        self.num_heads * self.value_head_dim
    }

    /// The delta kernel's structural preconditions. Each is a silent wrong
    /// answer, not a crash: it tiles `Dk` into 32 lanes of `float s[8]`, and
    /// its `dv` grid steps by 4.
    pub fn validate(&self) -> Result<(), GpuError> {
        let bad = |detail: String| Err(GpuError::PipelineCreate(detail));
        if self.num_heads == 0 {
            return bad("num_heads must be positive".to_string());
        }
        if self.key_head_dim == 0 || self.key_head_dim % 32 != 0 || self.key_head_dim / 32 > 8 {
            return bad(format!(
                "key_head_dim {} must be a positive multiple of 32, at most 256",
                self.key_head_dim
            ));
        }
        if self.value_head_dim == 0 || self.value_head_dim % 4 != 0 {
            return bad(format!(
                "value_head_dim {} must be a positive multiple of 4",
                self.value_head_dim
            ));
        }
        if self.householder == 0 {
            return bad("householder must be at least 1".to_string());
        }
        Ok(())
    }
}

fn pipeline(
    context: &mut MetalContext,
    name: &'static str,
) -> Result<metal::ComputePipelineState, GpuError> {
    context.pipeline(SOURCE, name, &FunctionConstantValues::new(), b"")
}

/// One token of the causal depthwise conv plus SiLU over `[q | k | v]`.
/// `tail` is FP16 `[taps - 1, qkv_dim]` raw rows, shifted in place;
/// `conv_weight` is BF16 `[qkv_dim, taps]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdp_conv_decode(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: GdpShape,
    taps: u32,
    tail: (&metal::Buffer, u64),
    qkv: (&metal::Buffer, u64),
    conv_weight: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
) -> Result<(), GpuError> {
    shape.validate()?;
    if taps < 2 {
        return Err(GpuError::PipelineCreate(format!(
            "conv taps {taps} must be at least 2"
        )));
    }
    crate::gdn::encode_conv_decode_channels(
        context,
        pass,
        (shape.qkv_dim(), taps),
        tail,
        qkv,
        conv_weight,
        out,
        1,
    )
}

/// [`encode_gdp_conv_decode`] over `rows` tokens, bit for bit: `qkv` and
/// `out` hold `[rows, qkv_dim]`, and `tail` advances past all of them.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdp_conv_rows(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: GdpShape,
    taps: u32,
    tail: (&metal::Buffer, u64),
    qkv: (&metal::Buffer, u64),
    conv_weight: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if taps < 2 {
        return Err(GpuError::PipelineCreate(format!(
            "conv taps {taps} must be at least 2"
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    let dims = (shape.qkv_dim(), taps);
    crate::gdn::encode_conv_prefill_channels(
        context,
        pass,
        dims,
        tail,
        qkv,
        conv_weight,
        out,
        rows,
        1,
    )?;
    crate::gdn::encode_conv_tail_update_channels(context, pass, dims, tail, qkv, rows, 1)
}

/// In place on `rows` rows of `conv_out`: L2-normalizes every q head (then
/// times `Dk^-0.5`) and every key vector. The value slice is untouched.
pub fn encode_gdp_qk_l2_norm(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: GdpShape,
    conv_out: (&metal::Buffer, u64),
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "gdp_qk_l2_norm")?;
    let row_stride = shape.qkv_dim();
    pass.encode_threadgroups_3d(
        &p,
        &[(conv_out.0, 0, conv_out.1)],
        &[
            (u32_bytes(&shape.num_heads), 1),
            (u32_bytes(&shape.key_head_dim), 2),
            (u32_bytes(&shape.householder), 3),
            (u32_bytes(&row_stride), 4),
        ],
        (
            u64::from(shape.num_heads * (1 + shape.householder)),
            u64::from(rows),
            1,
        ),
        SIMD_THREADS,
    );
    Ok(())
}

/// `rows` tokens of the H-step gated delta rule (`rows = 1` is decode).
/// `conv_out` holds normed q/k and raw v (`[rows, qkv_dim]`), `decay_beta`
/// is `[rows, gate_dim]` halfs, `a_log`/`dt_bias` are FP32 `[Hv]`. `state`
/// is FP32 `[Hv, Dv, Dk]`, advanced in place; `y` receives
/// `[rows, Hv * Dv]` halfs.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdp_delta_step(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: GdpShape,
    conv_out: (&metal::Buffer, u64),
    decay_beta: (&metal::Buffer, u64),
    a_log: (&metal::Buffer, u64),
    dt_bias: (&metal::Buffer, u64),
    state: (&metal::Buffer, u64),
    y: (&metal::Buffer, u64),
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "gdp_delta_step")?;
    pass.encode_threadgroups_3d(
        &p,
        &[
            (conv_out.0, 0, conv_out.1),
            (decay_beta.0, 1, decay_beta.1),
            (a_log.0, 2, a_log.1),
            (dt_bias.0, 3, dt_bias.1),
            (state.0, 4, state.1),
            (y.0, 5, y.1),
        ],
        &[
            (u32_bytes(&shape.num_heads), 6),
            (u32_bytes(&shape.key_head_dim), 7),
            (u32_bytes(&shape.value_head_dim), 8),
            (u32_bytes(&shape.householder), 9),
            (u32_bytes(&rows), 10),
        ],
        (
            u64::from(shape.num_heads),
            u64::from(shape.value_head_dim / 4),
            1,
        ),
        DELTA_THREADS,
    );
    Ok(())
}

/// Mamba2-order gated norm over `rows` rows of `row_width` halfs:
/// `out = rms_group(x * silu(gate)) * weight`, statistics per `group`
/// elements, `weight` a BF16 `[row_width]` vector.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdp_gated_norm(
    context: &mut MetalContext,
    pass: &PassEncoder,
    x: (&metal::Buffer, u64),
    gate: (&metal::Buffer, u64),
    weight: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    row_width: u32,
    group: u32,
    eps: f32,
    rows: u32,
) -> Result<(), GpuError> {
    encode_gdp_gated_norm_strided(
        context,
        pass,
        x,
        (gate.0, gate.1, row_width),
        weight,
        out,
        row_width,
        group,
        eps,
        rows,
    )
}

/// [`encode_gdp_gated_norm`] with the gate a slice of a wider row: the third
/// field of `gate` is that row's width in halfs.
#[allow(clippy::too_many_arguments)]
pub fn encode_gdp_gated_norm_strided(
    context: &mut MetalContext,
    pass: &PassEncoder,
    x: (&metal::Buffer, u64),
    gate: (&metal::Buffer, u64, u32),
    weight: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    row_width: u32,
    group: u32,
    eps: f32,
    rows: u32,
) -> Result<(), GpuError> {
    if group == 0 || row_width % group != 0 {
        return Err(GpuError::PipelineCreate(format!(
            "group {group} must be positive and divide row_width {row_width}"
        )));
    }
    if rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "gdp_gated_norm")?;
    pass.encode_threadgroups_3d(
        &p,
        &[
            (x.0, 0, x.1),
            (gate.0, 1, gate.1),
            (weight.0, 2, weight.1),
            (out.0, 3, out.1),
        ],
        &[
            (u32_bytes(&row_width), 4),
            (u32_bytes(&group), 5),
            (f32_bytes(&eps), 6),
            (u32_bytes(&gate.2), 7),
        ],
        (u64::from(row_width / group), u64::from(rows), 1),
        SIMD_THREADS,
    );
    Ok(())
}
