//! The FFN half: the ungated clamped-ReLU2 MLP (the dense layers, and every
//! MoE layer's shared expert) and the latent MoE's routed experts.

use std::collections::HashSet;

use half::f16;

use super::{layer_tensor, LayerEncoder};
use crate::families::llama::router::sigmoid_topk;
use crate::real_forward::RealForwardError;
use crate::real_forward_types::{DecodeScratch, PhaseCounters};
use crate::real_forward_utils::{entry, f16_slice_to_le_bytes};

/// `w2(crelu2(w1 ffn_x))` into `state.update`. No gate.
pub(super) fn encode_crelu2_mlp(
    enc: &mut LayerEncoder<'_>,
    prefix: &str,
    inter: usize,
) -> Result<(), RealForwardError> {
    let state = enc.state;
    let layer = enc.layer;
    let name = |suffix: &str| layer_tensor(layer, &format!("{prefix}.{suffix}"));
    enc.gemv(
        &name("w1.weight"),
        (inter, enc.hidden),
        &state.ffn_x,
        &state.ffn_act,
    )?;
    gpu::encode_crelu2(
        enc.context,
        enc.pass,
        (&state.ffn_act, 0),
        (&state.ffn_act, 0),
        inter as u32,
        enc.arch.mistral5.activation_clamp as f32,
    )
    .map_err(RealForwardError::Gpu)?;
    enc.gemv(
        &name("w2.weight"),
        (enc.hidden, inter),
        &state.ffn_act,
        &state.update,
    )
}

/// What the host must wait for: the router logits, and the latent projection
/// of the same row. Both read the SHORTCUT row, taken from the streams before
/// this layer's mixer wrote to them, not the FFN's input.
pub(super) fn encode_router(enc: &mut LayerEncoder<'_>) -> Result<(), RealForwardError> {
    let state = enc.state;
    let router = entry(enc.index, &layer_tensor(enc.layer, "mlp.gate.weight"))?;
    let base = enc.index.header.index_size;
    let view = |offset: u64| (enc.weights.buffer(), enc.weights.gpu_offset(offset - base));
    gpu::encode_router_gemv_gemma4(
        enc.context,
        enc.pass,
        view(router.file_offset),
        view(router.scale_offset),
        view(router.bias_offset),
        (&state.shortcut_x, 0),
        (&state.router_ones, 0),
        (&state.router_logits, 0),
        enc.arch.num_experts as u32,
        enc.hidden as u32,
    )
    .map_err(RealForwardError::Gpu)?;
    // "down" is the way IN: hidden to the latent width the experts run at.
    enc.gemv(
        &layer_tensor(enc.layer, "mlp.routed_expert_down_proj.weight"),
        (enc.arch.mistral5.moe_latent_size as usize, enc.hidden),
        &state.shortcut_x,
        &state.latent_in,
    )
}

/// Picks and loads the routed experts for the router logits in `state`, on the
/// host between two passes. Returns the cache slot of each expert, in router
/// rank order: the reduce sums in slot order and FP addition does not commute
/// with reordering.
pub(super) fn select_experts(
    state: &super::RealMistral5State,
    arch: &model_io::ArchConfig,
    streamer: &mut streaming::PreadExpertStreamer,
    router_hist: &mut Option<crate::router_hist::RouterHistogram>,
    phases: &mut PhaseCounters,
    scratch: &DecodeScratch,
    blob_layer: usize,
) -> Result<Vec<usize>, RealForwardError> {
    let logits = gpu::read_f32_buffer_at(&state.router_logits, 0, arch.num_experts as usize);
    if logits.iter().any(|l| !l.is_finite()) {
        return Err(RealForwardError::Unsupported(format!(
            "mistral_large5 routed layer {blob_layer} has a non-finite router logit"
        )));
    }
    let (selected, weights) = sigmoid_topk(
        &logits,
        &state.router_biases[blob_layer],
        arch.top_k_experts as usize,
        arch.routed_scaling_factor as f32,
    );
    if let Some(hist) = router_hist.as_mut() {
        hist.record(blob_layer, &selected, &weights);
    }
    let plan = streamer.plan_experts_cached(&selected, &HashSet::new());
    phases.expert_requests += plan.experts.len() as u64;
    phases.expert_hits += plan.hits as u64;
    let started = std::time::Instant::now();
    let slots = streamer
        .execute_expert_cache_plan(&plan)
        .map_err(|e| RealForwardError::Unsupported(format!("expert stream: {e}")))?;
    phases.expert_io_nanos += started.elapsed().as_nanos() as u64;

    let mut routing = vec![f16::from_f32(0.0); gpu::MAX_STREAMED_EXPERTS];
    for (slot, &w) in routing.iter_mut().zip(&weights) {
        *slot = f16::from_f32(w);
    }
    gpu::write_buffer_bytes(&scratch.routing_w, 0, &f16_slice_to_le_bytes(&routing));
    Ok(slots)
}

/// ```text
/// r      = sum_k w_k * down_k(crelu2(up_k latent_in))
/// update = shared(ffn_x) + up_proj(rms(r) * routed_expert_norm)
/// ```
pub(super) fn encode_moe(
    enc: &mut LayerEncoder<'_>,
    scratch: &DecodeScratch,
    routed: &gpu::RoutedBlobsBuffer,
    offsets: &gpu::MoeExpertOffsets,
    blobs: &[(&gpu::MetalBuffer, u64)],
) -> Result<(), RealForwardError> {
    let state = enc.state;
    let arch = enc.arch;
    let latent = arch.mistral5.moe_latent_size as usize;
    let inter = arch.moe_intermediate_size as u32;
    let top_k = blobs.len() as u32;
    encode_crelu2_mlp(enc, "mlp.shared_experts", arch.intermediate_size as usize)?;

    let (source, function) = BLOB_ENCODER;
    routed
        .bind_for(enc.context, source(), function, false, blobs)
        .map_err(RealForwardError::Gpu)?;
    for &(buffer, _) in blobs {
        enc.pass.use_read_buffer(buffer);
    }
    gpu::encode_moe_phase1_mxfp4_crelu2(
        enc.context,
        enc.pass,
        routed,
        offsets,
        (&state.latent_in, 0),
        (&scratch.moe_acts, 0),
        latent as u32,
        inter,
        top_k,
        arch.mistral5.activation_clamp as f32,
    )
    .map_err(RealForwardError::Gpu)?;
    gpu::encode_moe_phase2_mxfp4_sum(
        enc.context,
        enc.pass,
        routed,
        offsets,
        (&scratch.moe_acts, 0),
        (&scratch.routing_w, 0),
        (&state.latent_out, 0),
        latent as u32,
        inter,
        top_k,
    )
    .map_err(RealForwardError::Gpu)?;

    let norm = enc.bf16(
        &layer_tensor(enc.layer, "mlp.routed_expert_norm.weight"),
        latent,
    )?;
    gpu::encode_rms_norm_bf16w(
        enc.context,
        enc.pass,
        (&state.latent_out, 0),
        norm,
        (&state.latent_out, 0),
        latent as u32,
        state.rms_eps,
    )
    .map_err(RealForwardError::Gpu)?;
    enc.gemv(
        &layer_tensor(enc.layer, "mlp.routed_expert_up_proj.weight"),
        (enc.hidden, latent),
        &state.latent_out,
        &state.routed_out,
    )?;
    gpu::encode_residual_add(
        enc.context,
        enc.pass,
        (&state.update, 0),
        (&state.routed_out, 0),
        enc.hidden as u32,
    )
    .map_err(RealForwardError::Gpu)
}

/// The argument buffer the gateless pair reads its blobs through. It is the
/// GGUF pair's layout, so its encoder comes from that kernel.
pub(super) const BLOB_ENCODER: (fn() -> &'static str, &str) =
    (gpu::moe_gguf_source, "moe_phase1_gate_up_act_mxfp4");
