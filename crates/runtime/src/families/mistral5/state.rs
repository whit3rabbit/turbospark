//! `RealMistral5State`: everything [`crate::real_forward::RealForwardRunner`]
//! allocates once when it opens a `mistral_large5` install, and the open-time
//! proof that every tensor the flow reads is present and the right shape.

use model_io::{ArchConfig, ModelFamily, ResidentIndex, ML5_FFN_DENSE, ML5_FFN_MOE, ML5_FFN_NONE};

use super::layer_tensor;
use crate::real_forward::RealForwardError;
use crate::real_forward_utils::{entry, norm_view, read_f32_host};

const DTYPE_FP32: u8 = 3;
const DTYPE_INT8: u8 = 5;

/// RMSNorm epsilon (`rms_norm_eps`), shared by every trunk norm, the routed
/// expert norm and the GDP output norm. Not an `ArchConfig` field.
const RMS_EPS: f32 = 1e-5;
/// LayerNorm epsilon of the sparse-attention indexer (`indexer_norm_eps`).
pub(super) const INDEXER_NORM_EPS: f32 = 1e-6;

/// Rows the scratch below holds, so the most one dispatch of this flow spans.
/// The batched INT8 GEMM's and router's own cap.
pub(super) const BLOCK_ROWS: usize = 16;

/// What has to survive from one command buffer to the next, one row per token
/// in flight: one for decode (held by the state), a whole chunk for prefill
/// (allocated for the pass).
pub(crate) struct Carry {
    /// `[rows][S][hidden]` residual streams, FP32 (see [`STREAM_TYPE`]).
    pub(super) streams: gpu::MetalBuffer,
    /// A sublayer's output on its way into the streams.
    pub(super) update: gpu::MetalBuffer,
    /// FP32 `[rows][num_experts]`.
    pub(super) router_logits: gpu::MetalBuffer,
    pub(super) latent_in: gpu::MetalBuffer,
}

impl Carry {
    pub(super) fn new(context: &gpu::MetalContext, arch: &ArchConfig, rows: usize) -> Self {
        let m = &arch.mistral5;
        let hidden = rows * arch.hidden_size as usize;
        let halfs = |n: usize| context.new_output_buffer((n.max(1) * 2) as u64);
        let words = |n: usize| context.new_output_buffer((n.max(1) * 4) as u64);
        Self {
            streams: words(hidden * m.num_residual_streams as usize),
            update: halfs(hidden),
            router_logits: words(rows * arch.num_experts as usize),
            latent_in: halfs(rows * m.moe_latent_size as usize),
        }
    }
}

/// Scratch buffers hold [`BLOCK_ROWS`] rows and no pass reads one that an
/// earlier pass wrote; what a later pass needs is in [`Carry`].
pub(crate) struct RealMistral5State {
    pub(super) rms_eps: f32,
    /// Off (`TURBOSPARK_MISTRAL5_CHUNKED_PREFILL=0`), prompts take the
    /// token-at-a-time path.
    pub(super) chunked_prefill: bool,
    /// Off (`TURBOSPARK_MISTRAL5_DECODE_OVERLAP=0`), a decode step runs each
    /// layer's mixer before its router and reads experts on an idle GPU.
    pub(super) decode_overlap: bool,
    pub(super) wide: gpu::WideShape,
    pub(super) gdp: gpu::GdpShape,
    /// Causal conv taps (`linear_conv_kernel`, 4).
    pub(super) conv_taps: u32,
    /// The decode token's row.
    pub(super) carry: Carry,
    /// The mixer's input, read before it runs.
    pub(super) mixer_x: gpu::MetalBuffer,
    /// The router's and routed experts' input. Read from the streams BEFORE
    /// the mixer writes to them, so it needs its own row until the MoE half.
    pub(super) shortcut_x: gpu::MetalBuffer,
    /// The FFN's input, read after the mixer's write.
    pub(super) ffn_x: gpu::MetalBuffer,

    /// `wqkv_gate`'s output: every row's `[q | k | v]`, then every row's gate.
    pub(super) qkv_gate: gpu::MetalBuffer,
    pub(super) conv_out: gpu::MetalBuffer,
    pub(super) decay_beta: gpu::MetalBuffer,
    /// The recurrence's read-out, normed in place.
    pub(super) gdp_y: gpu::MetalBuffer,
    /// Per GDP layer: FP32 `S[Hv, Dv, Dk]` and the FP16 `[taps - 1, channels]`
    /// conv tail. Both advance in place every token.
    pub(super) gdp_state: Vec<Option<(gpu::MetalBuffer, gpu::MetalBuffer)>>,

    /// Full attention's queries and its output before `o_proj`.
    pub(super) attn_q: gpu::MetalBuffer,
    pub(super) attn_out: gpu::MetalBuffer,

    pub(super) index_x: gpu::MetalBuffer,
    pub(super) index_q: gpu::MetalBuffer,
    pub(super) index_w: gpu::MetalBuffer,
    /// Per full-attention layer: FP16 `[max_context, index_head_dim]` keys,
    /// one row per token from position 0, below the budget too: the first
    /// sparse step scores every earlier token.
    pub(super) index_keys: Vec<Option<gpu::MetalBuffer>>,
    pub(super) index_scores: gpu::MetalBuffer,
    pub(super) index_positions: gpu::MetalBuffer,
    pub(super) index_count: gpu::MetalBuffer,
    /// Set by the selection when a score is NaN. Sticky.
    pub(super) index_status: gpu::MetalBuffer,

    /// The dense FFN's or the shared expert's activations; no layer has both.
    pub(super) ffn_act: gpu::MetalBuffer,
    /// Score-space selection bias per routed layer, by blob position.
    pub(super) router_biases: Vec<Vec<f32>>,
    pub(super) latent_out: gpu::MetalBuffer,
    pub(super) routed_out: gpu::MetalBuffer,

    /// True from the first commit of a token until its last succeeds. A token
    /// that failed half way advanced some layers' recurrent state and not
    /// others', so retrying it would decode fluently from a state no prompt
    /// produces. Only [`Self::reset`] clears it.
    pub(super) mid_token: bool,
}

/// FP32, although the reference keeps its streams in BF16. BF16 has FP32's
/// range and FP16 does not: nothing bounds a stream below FP16's 65504 on the
/// real model, and an overflow would not be an error. A stream row costs
/// 36 KiB, so the width is not worth risking.
const STREAM_TYPE: gpu::WideStreamType = gpu::WideStreamType::F32;

/// A resident FP32 vector as a `(buffer, offset)` view, checked by dtype and
/// length: read as BF16 it would be in range and wrong.
pub(super) fn fp32_view<'a>(
    weights: &'a gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    name: &str,
    len: usize,
) -> Result<(&'a gpu::MetalBuffer, u64), RealForwardError> {
    let e = entry(index, name)?;
    if e.dtype != DTYPE_FP32 || e.size_bytes as usize != len * 4 {
        return Err(RealForwardError::Unsupported(format!(
            "tensor {name}: expected FP32 [{len}], got dtype {} with {} bytes",
            e.dtype, e.size_bytes
        )));
    }
    let base = index.header.index_size;
    Ok((weights.buffer(), weights.gpu_offset(e.file_offset - base)))
}

/// Rows `first..first + count` of an INT8 matrix as a matrix of their own, so
/// one packed projection can write its pieces to different buffers.
pub(super) fn int8_rows<'a>(
    weights: &'a gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    name: &str,
    (rows, cols): (usize, usize),
    (first, count): (usize, usize),
) -> Result<gpu::Int8ResidentMatrix<'a>, RealForwardError> {
    let e = entry(index, name)?;
    let group = if e.dtype == DTYPE_INT8 {
        crate::real_forward_utils::affine_group_size(e, name, rows, cols, 8)?
    } else {
        0
    };
    if group != 64 || first + count > rows {
        return Err(RealForwardError::Unsupported(format!(
            "tensor {name}: rows {first}..{} of a {rows}x{cols} INT8 group-64 matrix; this one \
             is dtype {} at group {group}",
            first + count,
            e.dtype
        )));
    }
    let base = index.header.index_size;
    let companion_row = (cols / group * 2) as u64;
    let at =
        |offset: u64, row_bytes: u64| weights.gpu_offset(offset - base) + first as u64 * row_bytes;
    Ok(gpu::Int8ResidentMatrix {
        buffer: weights.buffer(),
        weights_offset: at(e.file_offset, cols as u64),
        scales_offset: at(e.scale_offset, companion_row),
        biases_offset: at(e.bias_offset, companion_row),
        rows: count,
        cols,
    })
}

/// The `up`/`down` offsets of each routed layer's gateless MXFP4 blobs, by
/// blob position. The generic reader wants a `gate` plane. Expert 0 speaks for
/// its layer: the layout loader refuses a layer whose experts differ.
pub(crate) fn expert_offsets(
    layout: &model_io::PackedExpertsLayout,
    arch: &ArchConfig,
) -> Result<Vec<gpu::MoeExpertOffsets>, RealForwardError> {
    let inter = arch.moe_intermediate_size as usize;
    let latent = arch.mistral5.moe_latent_size as usize;
    let up_bytes = (inter * gpu::mxfp4_row_bytes(latent)) as u64;
    let down_bytes = (latent * gpu::mxfp4_row_bytes(inter)) as u64;
    let unsupported = |detail: String| RealForwardError::Unsupported(detail);
    let routed = arch.routed_layers().len();
    if layout.layers.len() != routed {
        return Err(unsupported(format!(
            "mistral_large5 has {routed} MoE layers but {} packed expert layers",
            layout.layers.len()
        )));
    }
    let mut out = Vec::with_capacity(routed);
    for (position, layer) in layout.layers.iter().enumerate() {
        if layer.layer != position || layer.experts.len() != arch.num_experts as usize {
            return Err(unsupported(format!(
                "packed expert layer {position} is numbered {} with {} experts; expected {}",
                layer.layer,
                layer.experts.len(),
                arch.num_experts
            )));
        }
        let expert = &layer.experts[0];
        let plane = |role: &str, size: u64| -> Result<u32, RealForwardError> {
            let sub = expert
                .sub_tensors
                .get(role)
                .ok_or_else(|| RealForwardError::MissingTensor(format!("expert blob {role}")))?;
            if sub.dtype != "mxfp4" || sub.size != size {
                return Err(unsupported(format!(
                    "packed expert layer {position} {role}: {} bytes of {}, expected {size} of \
                     mxfp4",
                    sub.size, sub.dtype
                )));
            }
            u32::try_from(sub.offset)
                .map_err(|_| unsupported(format!("expert blob {role} offset overflows")))
        };
        let (up_w, down_w) = (plane("up", up_bytes)?, plane("down", down_bytes)?);
        out.push(gpu::MoeExpertOffsets {
            gate_w: 0,
            gate_s: 0,
            gate_b: 0,
            up_w,
            up_s: 0,
            up_b: 0,
            down_w,
            down_s: 0,
            down_b: 0,
        });
    }
    Ok(out)
}

impl RealMistral5State {
    pub(crate) fn chunked_prefill(&self) -> bool {
        self.chunked_prefill
    }

    /// `last` is the last position the finished pass ran.
    pub(super) fn refuse_nan_index_score(&self, last: usize) -> Result<(), RealForwardError> {
        // Any nonzero bit, so the float read cannot hide a status word.
        if gpu::read_f32_buffer_at(&self.index_status, 0, 1)[0].to_bits() == 0 {
            return Ok(());
        }
        Err(RealForwardError::Unsupported(format!(
            "the sparse-attention indexer scored a key as NaN at or before position {last}"
        )))
    }

    pub(crate) fn build(
        context: &mut gpu::MetalContext,
        weights: &gpu::ResidentGpuWeights,
        index: &ResidentIndex,
        arch: &ArchConfig,
        max_context: usize,
    ) -> Result<Self, RealForwardError> {
        validate_arch(arch)?;
        let m = &arch.mistral5;
        let la = &arch.linear_attention;
        let hidden = arch.hidden_size as usize;
        let wide = gpu::WideShape {
            num_streams: m.num_residual_streams as u32,
            hidden: hidden as u32,
            stream_type: STREAM_TYPE,
        };
        let gdp = gpu::GdpShape {
            num_heads: la.num_v_heads as u32,
            key_head_dim: la.key_head_dim as u32,
            value_head_dim: la.value_head_dim as u32,
            householder: m.num_householder as u32,
        };
        gdp.validate().map_err(RealForwardError::Gpu)?;
        let conv_taps = la.conv_kernel_size as u32;
        validate_tensors(weights, index, arch, gdp)?;

        let router_biases = arch
            .routed_layers()
            .iter()
            .map(|&l| read_f32_host(weights, index, &layer_tensor(l, "mlp.router_biases")))
            .collect::<Result<Vec<_>, _>>()?;
        if router_biases.iter().flatten().any(|b| !b.is_finite()) {
            return Err(RealForwardError::Unsupported(
                "mistral_large5 router_biases holds a non-finite value".to_string(),
            ));
        }

        let halfs = |n: usize| context.new_output_buffer((n.max(1) * 2) as u64);
        let words = |n: usize| context.new_output_buffer((n.max(1) * 4) as u64);
        let block = |n: usize| halfs(BLOCK_ROWS * n);
        let attn_dim = (arch.num_heads * arch.full_head_dim) as usize;
        let channels = gdp.qkv_dim() as usize;
        let value_dim = gdp.value_dim() as usize;
        let state_len = value_dim * gdp.key_head_dim as usize;
        let (index_heads, index_dim) = (m.index_n_heads as usize, m.index_head_dim as usize);
        let layers = arch.num_layers as usize;
        let latent = m.moe_latent_size as usize;

        let mut state = Self {
            rms_eps: RMS_EPS,
            wide,
            gdp,
            conv_taps,
            chunked_prefill: std::env::var("TURBOSPARK_MISTRAL5_CHUNKED_PREFILL").as_deref()
                != Ok("0"),
            decode_overlap: std::env::var("TURBOSPARK_MISTRAL5_DECODE_OVERLAP").as_deref()
                != Ok("0"),
            carry: Carry::new(context, arch, 1),
            mixer_x: block(hidden),
            shortcut_x: block(hidden),
            ffn_x: block(hidden),
            qkv_gate: block(channels + value_dim),
            conv_out: block(channels),
            decay_beta: block(gdp.gate_dim() as usize),
            gdp_y: block(value_dim),
            gdp_state: (0..layers)
                .map(|l| {
                    arch.layer_is_gdp(l)
                        .then(|| (words(state_len), halfs((conv_taps as usize - 1) * channels)))
                })
                .collect(),
            attn_q: block(attn_dim),
            attn_out: block(attn_dim),
            index_x: block(hidden),
            index_q: block(index_heads * index_dim),
            index_w: block(index_heads),
            index_keys: (0..layers)
                .map(|l| {
                    arch.layer_is_full(l)
                        .then(|| halfs(max_context * index_dim))
                })
                .collect(),
            index_scores: words(max_context),
            index_positions: words(max_context.min(m.index_top_k as usize)),
            index_count: words(1),
            index_status: words(1),
            ffn_act: block(arch.intermediate_size.max(m.dense_intermediate_size) as usize),
            router_biases,
            latent_out: block(latent),
            routed_out: block(hidden),
            mid_token: false,
        };
        state.reset();
        Ok(state)
    }

    /// Zeroes everything that outlives a token and is not addressed by
    /// position. The indexer keys are not here: like KV rows, a generation
    /// rewrites each one before it reads it.
    pub(crate) fn reset(&mut self) {
        for (s, tail) in self.gdp_state.iter().flatten() {
            for buffer in [s, tail] {
                gpu::write_buffer_bytes(buffer, 0, &vec![0u8; buffer.length() as usize]);
            }
        }
        gpu::write_buffer_bytes(&self.index_status, 0, &[0u8; 4]);
        self.mid_token = false;
    }
}

/// Everything this flow fixes in code that a manifest states. Each is a field
/// whose other value is another family's behaviour, fluent here and wrong.
fn validate_arch(arch: &ArchConfig) -> Result<(), RealForwardError> {
    let unsupported = |detail: String| Err(RealForwardError::Unsupported(detail));
    if arch.family != ModelFamily::MistralLarge5 {
        return unsupported(format!(
            "the mistral_large5 flow refuses family {:?}; flow selection keys on the family, \
             never on tensor naming",
            arch.family
        ));
    }
    let m = &arch.mistral5;
    let la = &arch.linear_attention;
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
            "a rope theta (every attention layer is NoPE)",
        ),
        (
            la.num_k_heads != la.num_v_heads,
            "unequal linear key and value heads",
        ),
        (la.conv_kernel_size < 2, "a causal conv under two taps"),
        (
            arch.hidden_activation != "clamped_relu2",
            "an activation other than clamped_relu2",
        ),
        (
            arch.router_scoring_func != "sigmoid",
            "a router score other than sigmoid",
        ),
    ] {
        if bad {
            return unsupported(format!("the mistral_large5 flow has no path for {what}"));
        }
    }
    if arch.top_k_experts <= 0
        || arch.top_k_experts > arch.num_experts
        || arch.top_k_experts as usize > gpu::MAX_STREAMED_EXPERTS
    {
        return unsupported(format!(
            "top_k {} of {} experts does not fit the {}-slot MoE kernels",
            arch.top_k_experts,
            arch.num_experts,
            gpu::MAX_STREAMED_EXPERTS
        ));
    }
    if m.index_n_heads > i64::from(gpu::DSA_MAX_HEADS) {
        return unsupported(format!("{} indexer heads", m.index_n_heads));
    }
    // The manifest floats reach the kernels as divisors and gains.
    if !(m.activation_clamp.is_finite() && m.activation_clamp > 0.0)
        || !(0.0..=1.0).contains(&m.wide_residual_max_forget)
        || !(arch.routed_scaling_factor.is_finite() && arch.routed_scaling_factor > 0.0)
        || !(arch.attention_scale.is_finite() && arch.attention_scale > 0.0)
    {
        return unsupported(
            "mistral_large5 needs a positive activation clamp, routed scale and attention \
             scale, and a max_forget in 0..=1"
                .to_string(),
        );
    }
    Ok(())
}

/// Fails at open, not at token 1 (or at token 2049, for the indexer).
fn validate_tensors(
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
    gdp: gpu::GdpShape,
) -> Result<(), RealForwardError> {
    let m = &arch.mistral5;
    let hidden = arch.hidden_size as usize;
    let streams = m.num_residual_streams as usize;
    let matrix = |name: &str, rows: usize, cols: usize| -> Result<(), RealForwardError> {
        let e = entry(index, name)?;
        if (e.shape.0 as usize, e.shape.1 as usize) != (rows, cols) {
            return Err(RealForwardError::Unsupported(format!(
                "tensor {name}: shape {}x{}, expected {rows}x{cols}",
                e.shape.0, e.shape.1
            )));
        }
        Ok(())
    };
    let bf16 = |name: &str, len: usize| norm_view(weights, index, name, len).map(drop);
    let fp32 = |name: &str, len: usize| fp32_view(weights, index, name, len).map(drop);

    let vocab = arch.vocab_size as usize;
    matrix("language_model.model.embed_tokens.weight", vocab, hidden)?;
    matrix("language_model.lm_head.weight", vocab, hidden)?;
    bf16("language_model.model.norm.weight", hidden)?;
    fp32(super::READOUT_LOGIT, streams)?;

    let channels = gdp.qkv_dim() as usize;
    let value_dim = gdp.value_dim() as usize;
    let (heads, head_dim) = (arch.num_heads as usize, arch.full_head_dim as usize);
    let kv_dim = arch.num_full_kv_heads as usize * head_dim;
    for l in 0..arch.num_layers as usize {
        let n = |suffix: &str| layer_tensor(l, suffix);
        bf16(&n("input_layernorm.weight"), hidden)?;
        for logit in ["read_logit", "write_logit", "retention_logit"] {
            fp32(&n(&format!("attention_wide_residual.{logit}")), streams)?;
        }
        if arch.layer_is_gdp(l) {
            matrix(
                &n("self_attn.wqkv_gate.weight"),
                channels + value_dim,
                hidden,
            )?;
            matrix(
                &n("self_attn.w_decay_beta.weight"),
                gdp.gate_dim() as usize,
                hidden,
            )?;
            bf16(
                &n("self_attn.conv1d.weight"),
                channels * arch.linear_attention.conv_kernel_size as usize,
            )?;
            fp32(&n("self_attn.A_log"), gdp.num_heads as usize)?;
            fp32(&n("self_attn.dt_bias"), gdp.num_heads as usize)?;
            bf16(&n("self_attn.o_norm.weight"), value_dim)?;
            matrix(&n("self_attn.o_proj.weight"), hidden, value_dim)?;
        } else {
            let rows = heads * head_dim + 2 * kv_dim;
            int8_rows(
                weights,
                index,
                &n("self_attn.qkv_proj.weight"),
                (rows, hidden),
                (0, rows),
            )?;
            matrix(&n("self_attn.o_proj.weight"), hidden, heads * head_dim)?;
            let (ih, id) = (m.index_n_heads as usize, m.index_head_dim as usize);
            matrix(&n("self_attn.indexer.wq_b.weight"), ih * id, hidden)?;
            matrix(&n("self_attn.indexer.wk.weight"), id, hidden)?;
            matrix(&n("self_attn.indexer.weights_proj.weight"), ih, hidden)?;
            for (norm, width) in [("q_input_norm", hidden), ("k_norm", id)] {
                for part in ["weight", "bias"] {
                    bf16(&n(&format!("self_attn.indexer.{norm}.{part}")), width)?;
                }
            }
        }

        let kind = m.ffn_layer_kinds[l];
        if kind == ML5_FFN_NONE {
            continue;
        }
        bf16(&n("post_attention_layernorm.weight"), hidden)?;
        for logit in ["read_logit", "write_logit", "retention_logit"] {
            fp32(&n(&format!("ffn_wide_residual.{logit}")), streams)?;
        }
        if kind == ML5_FFN_DENSE {
            let inter = m.dense_intermediate_size as usize;
            matrix(&n("mlp.w1.weight"), inter, hidden)?;
            matrix(&n("mlp.w2.weight"), hidden, inter)?;
            continue;
        }
        debug_assert_eq!(kind, ML5_FFN_MOE);
        let experts = arch.num_experts as usize;
        let latent = m.moe_latent_size as usize;
        let shared = arch.intermediate_size as usize;
        int8_rows(
            weights,
            index,
            &n("mlp.gate.weight"),
            (experts, hidden),
            (0, experts),
        )?;
        fp32(&n("mlp.router_biases"), experts)?;
        bf16(&n("mlp.shortcut_norm.weight"), hidden)?;
        fp32(&n("mlp.shortcut_wide_residual.read_logit"), streams)?;
        matrix(&n("mlp.routed_expert_down_proj.weight"), latent, hidden)?;
        matrix(&n("mlp.routed_expert_up_proj.weight"), hidden, latent)?;
        bf16(&n("mlp.routed_expert_norm.weight"), latent)?;
        matrix(&n("mlp.shared_experts.w1.weight"), shared, hidden)?;
        matrix(&n("mlp.shared_experts.w2.weight"), hidden, shared)?;
    }
    Ok(())
}
