//! `RealNemotronHState`: everything [`crate::real_forward::RealForwardRunner`]
//! allocates once when it opens a `nemotron_h` install, and the open-time
//! proof that every tensor the flow reads is present and the right shape.

use std::path::Path;

use model_io::{ArchConfig, ModelFamily, ResidentIndex};

use super::{layer_tensor, EMBED, FINAL_NORM, LM_HEAD};
use crate::real_forward::{RealForwardError, PACKED_LAYOUT_MAX_BYTES};
use crate::real_forward_utils::{entry, norm_view, read_f32_host};

const DTYPE_FP32: u8 = 3;

/// `layer_norm_epsilon`, shared by every norm. Intake refuses another value
/// (`crates/repack/src/nemotron_h_config.rs`), so it is not a manifest field.
pub(super) const RMS_EPS: f32 = 1e-5;

/// The shared expert squares `x * 2^-SHARED_SHIFT`, which keeps the square in
/// FP16 up to 256 * 2^SHARED_SHIFT = 1024. The real model's largest `x` in
/// `docs/NEMOTRON_H_PHASE0.md` is under 30.
pub(super) const SHARED_SHIFT: i32 = 2;

/// What the Mamba-2 read-out is stored times, on its way to a norm that is
/// told (`mixer.rs`). Unscaled, the real model's reaches 20,608 of FP16's
/// 65,504 (`docs/NEMOTRON_H_PHASE0.md`).
pub(super) const Y_SCALE: f32 = 1.0 / 16.0;

/// Rows the scratch below holds, so the most one dispatch of this flow spans:
/// the batched GEMM's own cap.
pub(super) const BLOCK_ROWS: usize = gpu::MAX_BATCH_ROWS;

/// Row-expert pairs one grouped dispatch covers: what `acts` is sized for, at
/// four bytes per expert hidden unit (7.3 MiB at the published width).
pub(super) const PAIRS_PER_DISPATCH: usize = 1024;

/// What has to survive from one command buffer to the next, one row per token
/// in flight: one for decode (held by the state), a whole chunk for prefill
/// (allocated for the chunk).
pub(crate) struct Carry {
    /// `[rows][hidden]` residual stream.
    pub(super) x: gpu::MetalBuffer,
    /// The layer's normed input, which the experts read two passes later.
    pub(super) normed: gpu::MetalBuffer,
    /// The shared expert's output, scaled down by `2^(2 * SHARED_SHIFT)`.
    pub(super) shared: gpu::MetalBuffer,
    /// FP32 `[rows][num_experts]`.
    pub(super) router_logits: gpu::MetalBuffer,
    /// FP32 `[rows][top_k]` routing weights, and each pair's FP32 term.
    pub(super) route_w: gpu::MetalBuffer,
    pub(super) terms: gpu::MetalBuffer,
    /// FP32 expert activations of one dispatch.
    pub(super) acts: gpu::MetalBuffer,
    pub(super) chunks: gpu::MetalBuffer,
    pub(super) pairs: gpu::MetalBuffer,
}

impl Carry {
    pub(super) fn new(context: &gpu::MetalContext, arch: &ArchConfig, rows: usize) -> Self {
        let hidden = arch.hidden_size as usize;
        let pairs = rows * arch.top_k_experts as usize;
        let acts = pairs.min(PAIRS_PER_DISPATCH) * arch.moe_intermediate_size as usize;
        let halfs = |n: usize| context.new_output_buffer((n * 2) as u64);
        let words = |n: usize| context.new_output_buffer((n * 4) as u64);
        Self {
            x: halfs(rows * hidden),
            normed: halfs(rows * hidden),
            shared: halfs(rows * hidden),
            router_logits: words(rows * arch.num_experts as usize),
            route_w: words(pairs),
            terms: words(pairs * hidden),
            acts: words(acts),
            chunks: context.new_output_buffer((pairs * gpu::MoeGroupChunk::STRIDE_BYTES) as u64),
            pairs: words(pairs),
        }
    }
}

/// How one routed layer's blobs are laid out. A GGUF mixes block types across
/// layers and between `up` and `down`, so both are per layer.
pub(super) struct ExpertBlobs {
    pub(super) up: gpu::GatelessExpertFormat,
    pub(super) down: gpu::GatelessExpertFormat,
    pub(super) offsets: gpu::MoeExpertOffsets,
}

/// Scratch buffers hold [`BLOCK_ROWS`] rows and no pass reads one that an
/// earlier pass wrote; what a later pass needs is in [`Carry`].
pub(crate) struct RealNemotronHState {
    pub(super) mamba2: gpu::Mamba2Shape,
    /// The decode token's row.
    pub(super) carry: Carry,
    /// Per Mamba-2 layer: FP32 `[heads, head_dim, states]` and the FP16
    /// `[taps - 1, channels]` conv tail. Both advance in place.
    pub(super) recurrent: Vec<Option<(gpu::MetalBuffer, gpu::MetalBuffer)>>,

    /// `in_proj`'s rows, `[gate | conv input | dt]` each.
    pub(super) proj: gpu::MetalBuffer,
    pub(super) conv_out: gpu::MetalBuffer,
    /// The recurrence's read-out, gated and normed in place.
    pub(super) y: gpu::MetalBuffer,
    pub(super) attn_q: gpu::MetalBuffer,
    pub(super) attn_out: gpu::MetalBuffer,
    /// A mixer's output on its way into the residual.
    pub(super) delta: gpu::MetalBuffer,
    /// The shared expert's activations.
    pub(super) ffn_act: gpu::MetalBuffer,

    /// By blob position, as `router_biases`.
    pub(super) experts: Vec<ExpertBlobs>,
    /// Score-space selection bias, on the host where the choice is made.
    pub(super) router_biases: Vec<Vec<f32>>,
    pub(super) blobs: gpu::RoutedBlobsGroupedBuffer,

    /// True from the first commit of a token until its last succeeds. A token
    /// that failed half way advanced some layers' recurrent state and not
    /// others', so retrying it would decode fluently from a state no prompt
    /// produces. Only [`Self::reset`] clears it.
    pub(super) mid_token: bool,
}

fn unsupported<T>(detail: String) -> Result<T, RealForwardError> {
    Err(RealForwardError::Unsupported(detail))
}

/// A resident FP32 tensor as a `(buffer, offset)` view, checked by dtype and
/// length: read as BF16 it would be in range and wrong.
pub(super) fn fp32_view<'a>(
    weights: &'a gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    name: &str,
    len: usize,
) -> Result<(&'a gpu::MetalBuffer, u64), RealForwardError> {
    let e = entry(index, name)?;
    if e.dtype != DTYPE_FP32 || e.size_bytes as usize != len * 4 {
        return unsupported(format!(
            "tensor {name}: expected FP32 [{len}], got dtype {} with {} bytes",
            e.dtype, e.size_bytes
        ));
    }
    let base = index.header.index_size;
    Ok((weights.buffer(), weights.gpu_offset(e.file_offset - base)))
}

/// Every routed layer's blob layout, by blob position. Expert 0 speaks for
/// its layer: the layout loader refuses a layer whose experts differ.
fn expert_blobs(
    layout: &model_io::PackedExpertsLayout,
    arch: &ArchConfig,
) -> Result<Vec<ExpertBlobs>, RealForwardError> {
    let routed = arch.routed_layers().len();
    if layout.layers.len() != routed {
        return unsupported(format!(
            "nemotron_h has {routed} MoE layers but {} packed expert layers",
            layout.layers.len()
        ));
    }
    let hidden = arch.hidden_size as u64;
    let inter = arch.moe_intermediate_size as u64;
    let read = |(position, layer): (usize, &model_io::LayerLayout)| {
        if layer.layer != position || layer.experts.len() != arch.num_experts as usize {
            return unsupported(format!(
                "packed expert layer {position} is numbered {} with {} experts; expected {}",
                layer.layer,
                layer.experts.len(),
                arch.num_experts
            ));
        }
        let expert = &layer.experts[0];
        let (up, [up_w, up_s, up_b]) = projection(expert, "up", inter, hidden)?;
        let (down, [down_w, down_s, down_b]) = projection(expert, "down", hidden, inter)?;
        Ok(ExpertBlobs {
            up,
            down,
            offsets: gpu::MoeExpertOffsets {
                up_w,
                up_s,
                up_b,
                down_w,
                down_s,
                down_b,
                ..Default::default()
            },
        })
    };
    layout.layers.iter().enumerate().map(read).collect()
}

/// One projection's format and the offsets of its weights, scales and biases
/// (the last two 0 for a block format, which carries its own).
fn projection(
    expert: &model_io::ExpertEntry,
    role: &str,
    rows: u64,
    cols: u64,
) -> Result<(gpu::GatelessExpertFormat, [u32; 3]), RealForwardError> {
    use gpu::GatelessExpertFormat as F;
    let plane = |suffix: &str| {
        let role = format!("{role}{suffix}");
        let sub = expert.sub_tensors.get(&role);
        sub.ok_or_else(|| RealForwardError::MissingTensor(format!("expert blob {role}")))
    };
    let weights = plane("")?;
    // Bytes per 32-element block.
    let (format, block_bytes) = match weights.dtype.as_str() {
        "u32" => (F::Affine4, 16),
        "q4_0" => (F::Q4_0, 18),
        "q4_1" => (F::Q4_1, 20),
        "q5_0" => (F::Q5_0, 22),
        "q5_1" => (F::Q5_1, 24),
        "q8_0" => (F::Q8_0, 34),
        "iq4_nl" => (F::Iq4Nl, 18),
        other => {
            return unsupported(format!(
                "nemotron_h expert {role} is {other}, which has no gateless expert kernel"
            ))
        }
    };
    let mut planes = vec![(weights, rows * (cols / 32) * block_bytes)];
    if format == F::Affine4 {
        for suffix in ["_scales", "_biases"] {
            planes.push((plane(suffix)?, rows * (cols / 64) * 2));
        }
    }
    let mut offsets = [0u32; 3];
    for (at, (sub, size)) in offsets.iter_mut().zip(planes) {
        if sub.size != size {
            return unsupported(format!(
                "nemotron_h expert {role}: {} bytes of {}, expected {size}",
                sub.size, sub.dtype
            ));
        }
        *at = u32::try_from(sub.offset)
            .or_else(|_| unsupported(format!("expert blob {role} offset overflows")))?;
    }
    Ok((format, offsets))
}

impl RealNemotronHState {
    pub(crate) fn build(
        context: &mut gpu::MetalContext,
        weights: &gpu::ResidentGpuWeights,
        index: &ResidentIndex,
        arch: &ArchConfig,
        install_dir: &Path,
        slots: usize,
    ) -> Result<Self, RealForwardError> {
        validate_arch(arch)?;
        if slots > gpu::MAX_GROUPED_BINDINGS {
            return unsupported(format!(
                "nemotron_h binds at most {} expert cache slots, not {slots}",
                gpu::MAX_GROUPED_BINDINGS
            ));
        }
        let m = &arch.mamba2;
        let mamba2 = gpu::Mamba2Shape {
            num_heads: m.num_heads as u32,
            head_dim: m.head_dim as u32,
            state_size: m.state_size as u32,
            num_groups: m.num_groups as u32,
            taps: m.conv_kernel_size as u32,
        };
        mamba2.validate().map_err(RealForwardError::Gpu)?;
        validate_tensors(weights, index, arch, mamba2)?;

        let layout = model_io::load_packed_experts_layout(install_dir, PACKED_LAYOUT_MAX_BYTES)
            .map_err(RealForwardError::Model)?;
        let experts = expert_blobs(&layout, arch)?;
        let router_biases = arch
            .routed_layers()
            .iter()
            .map(|&l| {
                let name = layer_tensor(l, "mlp.e_score_correction_bias");
                let bias = read_f32_host(weights, index, &name)?;
                if bias.iter().any(|b| !b.is_finite()) {
                    return unsupported(format!("{name} holds a non-finite value"));
                }
                Ok(bias)
            })
            .collect::<Result<Vec<_>, _>>()?;

        let blobs =
            gpu::RoutedBlobsGroupedBuffer::new(context, false).map_err(RealForwardError::Gpu)?;
        let block = |n: usize| context.new_output_buffer((BLOCK_ROWS * n * 2) as u64);
        let attn_dim = (arch.num_heads * arch.full_head_dim) as usize;
        let channels = mamba2.conv_channels() as usize;
        let inner = mamba2.inner_size() as usize;
        let ssm_bytes = (inner * mamba2.state_size as usize * 4) as u64;
        let tail_bytes = ((mamba2.taps as usize - 1) * channels * 2) as u64;
        let mut state = Self {
            mamba2,
            carry: Carry::new(context, arch, 1),
            recurrent: (0..arch.num_layers as usize)
                .map(|l| {
                    arch.layer_is_mamba2(l).then(|| {
                        (
                            context.new_output_buffer(ssm_bytes),
                            context.new_output_buffer(tail_bytes),
                        )
                    })
                })
                .collect(),
            proj: block(mamba2.in_proj_rows() as usize),
            conv_out: block(channels),
            y: block(inner),
            attn_q: block(attn_dim),
            attn_out: block(attn_dim),
            delta: block(arch.hidden_size as usize),
            ffn_act: block(arch.intermediate_size as usize),
            experts,
            router_biases,
            blobs,
            mid_token: false,
        };
        state.reset();
        Ok(state)
    }

    /// Zeroes everything that outlives a token and is not addressed by
    /// position.
    pub(crate) fn reset(&mut self) {
        for (ssm, tail) in self.recurrent.iter().flatten() {
            for buffer in [ssm, tail] {
                gpu::write_buffer_bytes(buffer, 0, &vec![0u8; buffer.length() as usize]);
            }
        }
        self.mid_token = false;
    }
}

/// Everything this flow fixes in code that a manifest states. Each is a field
/// whose other value is another family's behaviour, fluent here and wrong.
fn validate_arch(arch: &ArchConfig) -> Result<(), RealForwardError> {
    if arch.family != ModelFamily::NemotronH {
        return unsupported(format!(
            "the nemotron_h flow refuses family {:?}; flow selection keys on the family, never \
             on tensor naming",
            arch.family
        ));
    }
    for (bad, what) in [
        (arch.ffn_sandwich_norms, "sandwich norms"),
        (arch.router_scaled, "a router scale"),
        (
            arch.embedding_scaled_by_sqrt_hidden,
            "an embedding scale of sqrt(hidden)",
        ),
        (arch.attn_output_gate, "an attention output gate"),
        (arch.shared_expert_gated, "a gated shared expert"),
        (arch.attention_k_eq_v, "shared K and V"),
        (arch.final_logit_softcap != 0.0, "a final logit softcap"),
        (arch.tie_word_embeddings, "tied embeddings"),
        (
            arch.rope_theta != 0.0 || arch.full_rope_theta != 0.0,
            "a rope theta (attention has no positional encoding)",
        ),
        (
            arch.hidden_activation != "relu2",
            "an activation other than relu2",
        ),
        (
            arch.router_scoring_func != "sigmoid",
            "a router score other than sigmoid",
        ),
    ] {
        if bad {
            return unsupported(format!("the nemotron_h flow has no path for {what}"));
        }
    }
    if arch.top_k_experts <= 0 || arch.top_k_experts > arch.num_experts {
        return unsupported(format!(
            "nemotron_h cannot route {} of {} experts",
            arch.top_k_experts, arch.num_experts
        ));
    }
    let m = &arch.mamba2;
    for (value, what) in [
        (m.num_heads, "heads"),
        (m.head_dim, "head dim"),
        (m.state_size, "state size"),
        (m.num_groups, "groups"),
        (m.conv_kernel_size, "conv taps"),
    ] {
        // Before anything multiplies them in 32 bits.
        if !(1..=1024).contains(&value) {
            return unsupported(format!("nemotron_h cannot run {value} Mamba-2 {what}"));
        }
    }
    // The manifest floats reach the kernels as gains.
    for (value, what) in [
        (arch.routed_scaling_factor, "routed scale"),
        (arch.attention_scale, "attention scale"),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return unsupported(format!("nemotron_h needs a positive {what}, not {value}"));
        }
    }
    Ok(())
}

/// Fails at open, not at the first token.
fn validate_tensors(
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    mamba2: gpu::Mamba2Shape,
) -> Result<(), RealForwardError> {
    let hidden = arch.hidden_size as usize;
    let vocab = arch.vocab_size as usize;
    let matrix = |name: &str, rows: usize, cols: usize| {
        let e = entry(index, name)?;
        if (e.shape.0 as usize, e.shape.1 as usize) != (rows, cols) {
            return unsupported(format!(
                "tensor {name}: shape {}x{}, expected {rows}x{cols}",
                e.shape.0, e.shape.1
            ));
        }
        Ok(())
    };
    matrix(EMBED, vocab, hidden)?;
    matrix(LM_HEAD, vocab, hidden)?;
    norm_view(weights, index, FINAL_NORM, hidden)?;

    for l in 0..arch.num_layers as usize {
        let n = |suffix: &str| layer_tensor(l, suffix);
        let bf16 = |suffix: &str, len| norm_view(weights, index, &n(suffix), len).map(drop);
        let fp32 = |suffix: &str, len| fp32_view(weights, index, &n(suffix), len).map(drop);
        bf16("input_layernorm.weight", hidden)?;
        if arch.layer_is_mamba2(l) {
            let inner = mamba2.inner_size() as usize;
            let channels = mamba2.conv_channels() as usize;
            let heads = mamba2.num_heads as usize;
            matrix(
                &n("mamba.in_proj.weight"),
                mamba2.in_proj_rows() as usize,
                hidden,
            )?;
            matrix(&n("mamba.out_proj.weight"), hidden, inner)?;
            bf16("mamba.conv1d.weight", channels * mamba2.taps as usize)?;
            bf16("mamba.conv1d.bias", channels)?;
            bf16("mamba.norm.weight", inner)?;
            for scalar in ["mamba.A_log", "mamba.D", "mamba.dt_bias"] {
                fp32(scalar, heads)?;
            }
        } else if arch.layer_is_ffn_only(l) {
            let experts = arch.num_experts as usize;
            let shared = arch.intermediate_size as usize;
            fp32("mlp.gate.weight", experts * hidden)?;
            fp32("mlp.e_score_correction_bias", experts)?;
            matrix(&n("mlp.shared_expert.up_proj.weight"), shared, hidden)?;
            matrix(&n("mlp.shared_expert.down_proj.weight"), hidden, shared)?;
        } else if arch.layer_is_full(l) {
            let head = arch.full_head_dim as usize;
            let (q, kv) = (
                arch.num_heads as usize * head,
                arch.num_full_kv_heads as usize * head,
            );
            matrix(&n("self_attn.q_proj.weight"), q, hidden)?;
            matrix(&n("self_attn.k_proj.weight"), kv, hidden)?;
            matrix(&n("self_attn.v_proj.weight"), kv, hidden)?;
            matrix(&n("self_attn.o_proj.weight"), hidden, q)?;
        } else {
            return unsupported(format!(
                "nemotron_h layer {l} is mask {}, not Mamba-2 (8), attention (1) or MoE (9)",
                arch.full_attention_layer_mask[l]
            ));
        }
    }
    Ok(())
}
