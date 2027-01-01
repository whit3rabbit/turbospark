//! The two mixers. Each reads the block's rows of `carry.normed` and leaves
//! its output in the state's `delta`.

use super::state::{RMS_EPS, Y_SCALE};
use super::LayerEncoder;
use crate::kv_write::encode_attention_any;
use crate::real_forward::RealForwardError;

/// Mamba-2. The output gate multiplies BEFORE the group norm; gated DeltaNet
/// does it after.
pub(super) fn encode_mamba2(enc: &mut LayerEncoder<'_>) -> Result<(), RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let state = enc.state;
    let shape = state.mamba2;
    let heads = shape.num_heads as usize;
    let inner = shape.inner_size() as usize;
    let channels = shape.conv_channels() as usize;
    let rows = enc.rows as u32;
    let (ssm, tail) = state.recurrent[enc.layer]
        .as_ref()
        .expect("a Mamba-2 layer has a recurrent state");

    // One projection, three pieces a row: [gate | conv input | dt].
    let width = shape.in_proj_rows();
    let proj = &state.proj;
    let conv_in = (inner * 2) as u64;
    let dt = ((inner + channels) * 2) as u64;
    let normed = enc.at(&enc.carry.normed);
    enc.project(
        "mamba.in_proj.weight",
        (width as usize, enc.hidden),
        normed,
        (proj, 0),
    )?;
    let weight = enc.bf16("mamba.conv1d.weight", channels * shape.taps as usize)?;
    let bias = enc.bf16("mamba.conv1d.bias", channels)?;
    gpu::encode_mamba2_conv(
        enc.context,
        enc.pass,
        shape,
        (tail, 0),
        (proj, conv_in),
        weight,
        bias,
        (&state.conv_out, 0),
        rows,
    )
    .map_err(gpu_err)?;
    let a_log = enc.fp32("mamba.A_log", heads)?;
    let d = enc.fp32("mamba.D", heads)?;
    let dt_bias = enc.fp32("mamba.dt_bias", heads)?;
    gpu::encode_mamba2_state_step(
        enc.context,
        enc.pass,
        shape,
        (&state.conv_out, 0),
        (proj, dt),
        a_log,
        d,
        dt_bias,
        (ssm, 0),
        (&state.y, 0),
        Y_SCALE,
        rows,
    )
    .map_err(gpu_err)?;
    let norm = enc.bf16("mamba.norm.weight", inner)?;
    gpu::encode_gdp_gated_norm_strided(
        enc.context,
        enc.pass,
        (&state.y, 0),
        (proj, 0, width),
        norm,
        (&state.y, 0),
        inner as u32,
        inner as u32 / shape.num_groups,
        // `y` is scaled, so the mean square is by the square.
        RMS_EPS * Y_SCALE * Y_SCALE,
        rows,
    )
    .map_err(gpu_err)?;
    enc.project(
        "mamba.out_proj.weight",
        (enc.hidden, inner),
        (&state.y, 0),
        (&state.delta, 0),
    )
}

/// Grouped-query attention with no positional encoding, no q/k norm and no
/// biases. A rope here is fluent and wrong.
pub(super) fn encode_attention(
    enc: &mut LayerEncoder<'_>,
    position: usize,
) -> Result<(), RealForwardError> {
    let (kv, state, arch, layer) = (enc.kv, enc.state, enc.arch, enc.layer);
    let (heads, kv_heads) = (arch.num_heads as u32, arch.num_full_kv_heads as u32);
    let head_dim = arch.full_head_dim as u32;
    let q_dim = (heads * head_dim) as usize;
    let kv_dim = (kv_heads * head_dim) as usize;

    // K and V rows are projected straight into their cache slots. A row
    // attends to the cache up to itself, so the rows after it being there
    // already changes nothing.
    let last = position + enc.rows - 1;
    let (k_buf, k_off) = kv.k_slot(layer, position);
    let (v_buf, v_off) = kv.v_slot(layer, position);
    let span = (enc.rows - 1) * kv_dim * 2;
    if kv.k_slot(layer, last).1 != k_off + span || kv.v_slot(layer, last).1 != v_off + span {
        return Err(RealForwardError::Unsupported(format!(
            "nemotron_h layer {layer}: cache rows {position}..={last} are not contiguous"
        )));
    }
    let normed = enc.at(&enc.carry.normed);
    for (suffix, width, out) in [
        ("self_attn.q_proj.weight", q_dim, (&state.attn_q, 0)),
        ("self_attn.k_proj.weight", kv_dim, (k_buf, k_off as u64)),
        ("self_attn.v_proj.weight", kv_dim, (v_buf, v_off as u64)),
    ] {
        enc.project(suffix, (width, enc.hidden), normed, out)?;
    }
    for row in 0..enc.rows {
        let at = (row * q_dim * 2) as u64;
        encode_attention_any(
            enc.context,
            enc.pass,
            (&state.attn_q, at),
            kv,
            enc.scratch,
            (&state.attn_out, at),
            layer,
            position + row,
            head_dim,
            heads,
            kv_heads,
            (position + row + 1) as u32,
            0,
            0,
            arch.attention_scale as f32,
            None,
        )?;
    }
    enc.project(
        "self_attn.o_proj.weight",
        (enc.hidden, q_dim),
        (&state.attn_out, 0),
        (&state.delta, 0),
    )
}
