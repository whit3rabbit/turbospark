//! Host-side dispatch for `shaders/mistral5.metal`: `mistral_large5`'s wide
//! residual streams (read + RMSNorm, the fused double read, the
//! retention-discounted write), its clamped squared ReLU, and its sparse
//! attention indexer. PORT-LOCAL, contracts `turbospark_compute::wide_residual`
//! and `turbospark_compute::dsa_indexer`.
//!
//! No function constants: the stream type picks a kernel by NAME (`_f16` or
//! `_f32`), and every shape is a runtime argument, so every pipeline's
//! constants key is empty.

use metal::FunctionConstantValues;

use crate::bytes::{f32_bytes, u32_bytes};
use crate::context::{GpuError, MetalContext, PassEncoder};

static SOURCE: &str = include_str!("shaders/mistral5.metal");

/// Threads per row for the reads; the block sum handles any count up to
/// the kernel's 1024 ceiling.
const READ_THREADS: u64 = 256;
const ELEMENTWISE_THREADS: u64 = 256;
/// `kWideMaxStreams` in the shader: the per-stream factor arrays.
pub const WIDE_MAX_STREAMS: u32 = 8;

/// Storage type of the wide residual streams (the dispatch-side mirror of
/// `turbospark_compute::StreamDtype`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideStreamType {
    /// `half` streams.
    F16,
    /// `float` streams.
    F32,
}

impl WideStreamType {
    fn pick(self, f16: &'static str, f32: &'static str) -> &'static str {
        match self {
            Self::F16 => f16,
            Self::F32 => f32,
        }
    }
}

/// Wide residual geometry: `num_streams` streams of `hidden` elements per
/// row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WideShape {
    /// `S`, `num_residual_streams`.
    pub num_streams: u32,
    /// `D`, the model width.
    pub hidden: u32,
    /// Stream storage type.
    pub stream_type: WideStreamType,
}

impl WideShape {
    fn validate(&self) -> Result<(), GpuError> {
        if self.num_streams == 0 || self.num_streams > WIDE_MAX_STREAMS {
            return Err(GpuError::PipelineCreate(format!(
                "num_streams {} must be in 1..={WIDE_MAX_STREAMS}",
                self.num_streams
            )));
        }
        if self.hidden == 0 {
            return Err(GpuError::PipelineCreate("hidden must be positive".into()));
        }
        Ok(())
    }

    fn read_threads(&self) -> u64 {
        READ_THREADS.min(u64::from(self.hidden).div_ceil(32) * 32)
    }
}

fn pipeline(
    context: &mut MetalContext,
    name: &'static str,
) -> Result<metal::ComputePipelineState, GpuError> {
    context.pipeline(SOURCE, name, &FunctionConstantValues::new(), b"")
}

/// Sets every stream of each row to that row of `x` (`[rows, D]` halfs): the
/// three streams all start as the token embedding. Exact in both stream types.
pub fn encode_wide_init(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: WideShape,
    x: (&metal::Buffer, u64),
    streams: (&metal::Buffer, u64),
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let name = shape.stream_type.pick("wide_init_f16", "wide_init_f32");
    let p = pipeline(context, name)?;
    pass.encode_threads_3d(
        &p,
        &[(x.0, 0, x.1), (streams.0, 1, streams.1)],
        &[
            (u32_bytes(&shape.hidden), 2),
            (u32_bytes(&shape.num_streams), 3),
        ],
        (u64::from(shape.hidden), u64::from(rows), 1),
        (ELEMENTWISE_THREADS.min(u64::from(shape.hidden)), 1, 1),
    );
    Ok(())
}

/// `out[row] = half(mix * rsqrt(mean(mix^2) + eps) * weight)` with
/// `mix = io(sum_s sigmoid(read_logit[s]) * streams[row][s])`. `read_logit`
/// is FP32 `[S]`, `weight` BF16 `[D]`, `out` `[rows, D]` halfs.
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_read_rms(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: WideShape,
    streams: (&metal::Buffer, u64),
    read_logit: (&metal::Buffer, u64),
    weight: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    eps: f32,
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let name = shape
        .stream_type
        .pick("wide_read_rms_f16", "wide_read_rms_f32");
    let p = pipeline(context, name)?;
    pass.encode_threadgroups_3d(
        &p,
        &[
            (streams.0, 0, streams.1),
            (read_logit.0, 1, read_logit.1),
            (weight.0, 2, weight.1),
            (out.0, 3, out.1),
        ],
        &[
            (u32_bytes(&shape.hidden), 4),
            (u32_bytes(&shape.num_streams), 5),
            (f32_bytes(&eps), 6),
        ],
        (u64::from(rows), 1, 1),
        (shape.read_threads(), 1, 1),
    );
    Ok(())
}

/// Two reads of the same streams in one pass (the mixer read and the MoE
/// shortcut read). Bit-equal to two [`encode_wide_read_rms`] dispatches.
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_read2_rms(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: WideShape,
    streams: (&metal::Buffer, u64),
    read_logit1: (&metal::Buffer, u64),
    weight1: (&metal::Buffer, u64),
    out1: (&metal::Buffer, u64),
    read_logit2: (&metal::Buffer, u64),
    weight2: (&metal::Buffer, u64),
    out2: (&metal::Buffer, u64),
    eps: f32,
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let name = shape
        .stream_type
        .pick("wide_read2_rms_f16", "wide_read2_rms_f32");
    let p = pipeline(context, name)?;
    pass.encode_threadgroups_3d(
        &p,
        &[
            (streams.0, 0, streams.1),
            (read_logit1.0, 1, read_logit1.1),
            (weight1.0, 2, weight1.1),
            (out1.0, 3, out1.1),
            (read_logit2.0, 4, read_logit2.1),
            (weight2.0, 5, weight2.1),
            (out2.0, 6, out2.1),
        ],
        &[
            (u32_bytes(&shape.hidden), 7),
            (u32_bytes(&shape.num_streams), 8),
            (f32_bytes(&eps), 9),
        ],
        (u64::from(rows), 1, 1),
        (shape.read_threads(), 1, 1),
    );
    Ok(())
}

/// In place: `streams[row][s] = io(streams[row][s] * (1 - max_forget *
/// sigmoid(-retention_logit[s])) + update[row] * 2 * sigmoid(write_logit[s]))`.
/// `update` is `[rows, D]` halfs; both logits FP32 `[S]`.
#[allow(clippy::too_many_arguments)]
pub fn encode_wide_write(
    context: &mut MetalContext,
    pass: &PassEncoder,
    shape: WideShape,
    streams: (&metal::Buffer, u64),
    update: (&metal::Buffer, u64),
    write_logit: (&metal::Buffer, u64),
    retention_logit: (&metal::Buffer, u64),
    max_forget: f32,
    rows: u32,
) -> Result<(), GpuError> {
    shape.validate()?;
    if rows == 0 {
        return Ok(());
    }
    let name = shape.stream_type.pick("wide_write_f16", "wide_write_f32");
    let p = pipeline(context, name)?;
    pass.encode_threads_3d(
        &p,
        &[
            (streams.0, 0, streams.1),
            (update.0, 1, update.1),
            (write_logit.0, 2, write_logit.1),
            (retention_logit.0, 3, retention_logit.1),
        ],
        &[
            (f32_bytes(&max_forget), 4),
            (u32_bytes(&shape.hidden), 5),
            (u32_bytes(&shape.num_streams), 6),
        ],
        (u64::from(shape.hidden), u64::from(rows), 1),
        (ELEMENTWISE_THREADS.min(u64::from(shape.hidden)), 1, 1),
    );
    Ok(())
}

/// `out[i] = max(half(clamp * tanh(x[i] / clamp)), 0)^2` over `n` halfs.
/// `x` and `out` may be the same buffer range.
pub fn encode_crelu2(
    context: &mut MetalContext,
    pass: &PassEncoder,
    x: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    n: u32,
    clamp: f32,
) -> Result<(), GpuError> {
    if !(clamp.is_finite() && clamp > 0.0) {
        return Err(GpuError::PipelineCreate(format!(
            "crelu2 clamp {clamp} must be positive and finite"
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let p = pipeline(context, "crelu2_fp16")?;
    pass.encode_threads_3d(
        &p,
        &[(x.0, 0, x.1), (out.0, 1, out.1)],
        &[(u32_bytes(&n), 2), (f32_bytes(&clamp), 3)],
        (u64::from(n), 1, 1),
        (ELEMENTWISE_THREADS.min(u64::from(n)), 1, 1),
    );
    Ok(())
}

/// `kDsaMaxHeads` in the shader.
pub const DSA_MAX_HEADS: u32 = 8;
/// Keys per threadgroup in `dsa_score_keys_fp16`, one SIMD group each.
const DSA_KEYS_PER_THREADGROUP: u64 = 8;

/// LayerNorm over `rows` rows of `d` halfs with BF16 `weight` and `bias`.
/// `out` may be `x`'s own range.
#[allow(clippy::too_many_arguments)]
pub fn encode_layer_norm_bf16w(
    context: &mut MetalContext,
    pass: &PassEncoder,
    x: (&metal::Buffer, u64),
    weight: (&metal::Buffer, u64),
    bias: (&metal::Buffer, u64),
    out: (&metal::Buffer, u64),
    rows: u32,
    d: u32,
    eps: f32,
) -> Result<(), GpuError> {
    if d == 0 {
        return Err(GpuError::InvalidInput(
            "layer norm width must be positive".into(),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let p = pipeline(context, "layer_norm_bf16w_fp16")?;
    pass.encode_threadgroups(
        &p,
        &[
            (x.0, 0, x.1),
            (weight.0, 1, weight.1),
            (bias.0, 2, bias.1),
            (out.0, 3, out.1),
        ],
        &[(u32_bytes(&d), 4), (f32_bytes(&eps), 5)],
        u64::from(rows),
        READ_THREADS.min(u64::from(d).div_ceil(32) * 32),
    );
    Ok(())
}

/// `scores[t] = scale * sum_h relu(q[h] . k[t]) * w[h]` for one query row
/// over `num_keys` cached keys. `q` is `[heads, head_dim]`, `k` `[num_keys,
/// head_dim]`, `w` `[heads]`, all halfs; `scores` is `[num_keys]` FP32.
///
/// Selection is [`crate::encode_qsa_topk_positions_radix`] at
/// `compress_ratio` 1, where a block is one token and the ragged tail is
/// empty. `turbospark_compute::dsa_select` is the reference for the chain.
#[allow(clippy::too_many_arguments)]
pub fn encode_dsa_score_keys(
    context: &mut MetalContext,
    pass: &PassEncoder,
    q: (&metal::Buffer, u64),
    k: (&metal::Buffer, u64),
    w: (&metal::Buffer, u64),
    scores: (&metal::Buffer, u64),
    heads: u32,
    head_dim: u32,
    num_keys: u32,
    scale: f32,
) -> Result<(), GpuError> {
    if heads == 0 || heads > DSA_MAX_HEADS || head_dim == 0 {
        return Err(GpuError::InvalidInput(format!(
            "indexer shape {heads}x{head_dim}: heads must be in 1..={DSA_MAX_HEADS} \
             and head_dim positive"
        )));
    }
    if num_keys == 0 {
        return Ok(());
    }
    let p = pipeline(context, "dsa_score_keys_fp16")?;
    pass.encode_threadgroups(
        &p,
        &[
            (q.0, 0, q.1),
            (k.0, 1, k.1),
            (w.0, 2, w.1),
            (scores.0, 3, scores.1),
        ],
        &[
            (u32_bytes(&heads), 4),
            (u32_bytes(&head_dim), 5),
            (u32_bytes(&num_keys), 6),
            (f32_bytes(&scale), 7),
        ],
        u64::from(num_keys).div_ceil(DSA_KEYS_PER_THREADGROUP),
        DSA_KEYS_PER_THREADGROUP * 32,
    );
    Ok(())
}
