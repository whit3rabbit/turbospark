//! The batched routed half of one `qwen4_exp` layer for a chunked-prefill
//! micro-batch (`TURBOSPARK_ROUTED_BATCH`, `docs/BATCHED_PREFILL.md`):
//! the M-row sibling of `moe::encode_moe_layer`, and
//! `families/qwen/moe_batch.rs`'s `encode_qwen_layer_routed_prefill` with
//! three differences, each forced by this family:
//!
//! - **Top-10, past the eight-wide reduce.** The pair is
//!   `encode_moe_prefill_phase1_wide` / `encode_moe_prefill_phase2_fused_wide`,
//!   whose phase 2 reduces exactly `top_k` ranks after the seed, the decode
//!   kernel's loop. The eight-wide pair asserts on top-10 rather than
//!   truncating.
//! - **The shared expert joins AFTER the routed sum is rounded.** Decode
//!   seeds phase 2 with `moe_zero` and adds the gated shared expert to the
//!   FP16 result (`moe.rs`'s header). So phase 2 here seeds from zero rows,
//!   and each token's shared branch is added to its `y` row afterwards, the
//!   same two FP16 operands in the same addition. Seeding with the shared
//!   expert instead, as `qwen3_5` does, would be a different model.
//! - **No residual add; a hyper-connection inject instead.** Each token's
//!   `y` row goes into its `wide_x` row through `encode_hc_inject_add` with
//!   its own `hc_inject` row, which `cb1` wrote.
//!
//! - **K-quant experts take their own pair.** unsloth's Qwen4-35B-A3B
//!   UD-Q4_K_XL routes Q4_K or Q5_K gate/up over Q5_K or Q6_K down, mixed
//!   by layer, so each layer picks `gpu::encode_moe_prefill_phase1_kquant`
//!   and `..._phase2_fused_wide_kquant` from its own [`RoutedLayerLayout`]
//!   ([`kquant_pair`]). That pair is bit-identical to the decode pair only
//!   at top-8 (and top-10 for Q5_K), which the gpu crate enforces.
//!
//! Each sub-batch binds only its own expert union (at most
//! [`gpu::MAX_PREFILL_EXPERT_BINDINGS`]), so the CLI's `auto` slot count is
//! not refused. At top-10 that cap keeps at least three tokens per
//! sub-batch, more when routes overlap.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use model_io::ResidentIndex;

use crate::families::qwen4::batched::encode_rows_gemm;
use crate::families::qwen4::layer_tensor;
use crate::families::qwen4::state::RealQwen4State;
use crate::moe_prefill_pipeline::{
    encode_routes, next_routed_sub_batch, plan_and_stream_union, try_plan_and_stream_union,
};
use crate::real_forward_dispatch::router_topk_gemma4;
use crate::real_forward_init::MappedResidency;
use crate::real_forward_layout::{RoutedBlobLayout, RoutedLayerLayout};

/// The grouped pair's phase-1 and phase-2 encoders, so the exact or MMA
/// form and the tensor-op form share one call site.
type GroupedPhase1 = fn(
    &mut gpu::MetalContext,
    &gpu::PassEncoder,
    gpu::KquantPrefillType,
    &gpu::RoutedBlobsGroupedBuffer,
    &gpu::MoeExpertOffsets,
    (&gpu::MetalBuffer, u64),
    (&gpu::MetalBuffer, u64),
    gpu::GroupedRoutes<'_>,
    u32,
    u32,
    u32,
    bool,
) -> Result<(), gpu::GpuError>;
type GroupedPhase2 = fn(
    &mut gpu::MetalContext,
    &gpu::PassEncoder,
    gpu::KquantPrefillType,
    &gpu::RoutedBlobsGroupedBuffer,
    &gpu::MoeExpertOffsets,
    (&gpu::MetalBuffer, u64),
    (&gpu::MetalBuffer, u64),
    (&gpu::MetalBuffer, u64),
    gpu::GroupedRoutes<'_>,
    u32,
    u32,
    u32,
    bool,
) -> Result<(), gpu::GpuError>;
use crate::real_forward_types::{PhaseCounters, RealForwardError, MAX_PREFILL_BATCH};
use crate::real_forward_utils::f16_slice_to_le_bytes;

/// The batched pair's own buffers, allocated on the first batched layer
/// rather than at open: an install that never sets the seam pays nothing.
pub(crate) struct RoutedBatchScratch {
    /// `[M * top_k, moe_inter]` FP16, phase 1's output over the route list.
    acts: gpu::MetalBuffer,
    /// `[M, hidden]` FP16, phase 2's output, then routed plus shared.
    y: gpu::MetalBuffer,
    /// `[M, hidden]` FP16 zeros, phase 2's seed (`moe_zero`, M rows).
    zeros: gpu::MetalBuffer,
    /// `[M * top_k]` FP16 routing weights in pair order.
    routing_w: gpu::MetalBuffer,
    /// The encoded route list, `MoePrefillRoute::STRIDE_BYTES` per route.
    routes: gpu::MetalBuffer,
    wide_blobs: gpu::RoutedBlobsWideBuffer,
    /// The read-ahead's second argument buffer
    /// (`TURBOSPARK_ROUTED_BATCH_OVERLAP`).
    wide_blobs_alt: gpu::RoutedBlobsWideBuffer,
    /// The same two argument buffers encoded from the K-quant library, which
    /// is a different compilation from the INT4 pair's: the encoder is taken
    /// from the function that reads the buffer. `None` unless the install
    /// has a K-quant routed layer, so an INT4 install never compiles it.
    kquant_blobs: Option<[gpu::RoutedBlobsWideBuffer; 2]>,
    /// The expert-grouped pair's buffers (`TURBOSPARK_QWEN4_GROUPED_MOE`),
    /// `None` unless that switch is on for a K-quant install.
    grouped: Option<GroupedScratch>,
    /// The shared expert's rows, token-major like `y`: gate, up and the
    /// activation `[M, inter]`, the down projection `[M, hidden]`, and one
    /// gate logit per token.
    shared_gate: gpu::MetalBuffer,
    shared_up: gpu::MetalBuffer,
    shared_act: gpu::MetalBuffer,
    shared_out: gpu::MetalBuffer,
    shared_logit: gpu::MetalBuffer,
}

/// Buffers only the expert-grouped pair reads. Every sub-batch writes its
/// own region of each (offset by its first token, like `routes`), so a
/// host write never lands under a still-running sub-batch.
pub(crate) struct GroupedScratch {
    /// The wide binding table, two for the read-ahead's alternation.
    blobs: [gpu::RoutedBlobsGroupedBuffer; 2],
    /// `[M * top_k, hidden]` F32, each pair's weighted down term.
    terms: gpu::MetalBuffer,
    /// Chunk list, at most one chunk per pair.
    chunks: gpu::MetalBuffer,
    /// `[M * top_k]` u32 pair ids, grouped by binding.
    pairs: gpu::MetalBuffer,
}

/// The K-quant block types of a layer's two routed phases, or `None` when
/// either phase is not one the batched K-quant pair serves.
pub(crate) fn kquant_pair(
    layout: RoutedLayerLayout,
) -> Option<(gpu::KquantPrefillType, gpu::KquantPrefillType)> {
    use gpu::KquantPrefillType as K;
    let phase1 = match layout.phase1 {
        RoutedBlobLayout::GgufQ4K => K::Q4K,
        RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5K) => K::Q5K,
        _ => return None,
    };
    let phase2 = match layout.phase2 {
        RoutedBlobLayout::GgufQ4K => K::Q4K,
        RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5K) => K::Q5K,
        RoutedBlobLayout::GgufQ6K => K::Q6K,
        _ => return None,
    };
    Some((phase1, phase2))
}

impl RoutedBatchScratch {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: &mut gpu::MetalContext,
        hidden: usize,
        inter: usize,
        moe_inter: usize,
        top_k: usize,
        use_silu: bool,
        kquant: bool,
        grouped: bool,
    ) -> Result<Self, gpu::GpuError> {
        let wide_blobs = gpu::RoutedBlobsWideBuffer::new(context, use_silu)?;
        let wide_blobs_alt = gpu::RoutedBlobsWideBuffer::new(context, use_silu)?;
        let kquant_blobs = if kquant {
            Some([
                gpu::new_routed_blobs_wide_kquant(context, use_silu)?,
                gpu::new_routed_blobs_wide_kquant(context, use_silu)?,
            ])
        } else {
            None
        };
        let m = MAX_PREFILL_BATCH;
        let grouped = if kquant && grouped {
            Some(GroupedScratch {
                blobs: [
                    gpu::RoutedBlobsGroupedBuffer::new(context, use_silu)?,
                    gpu::RoutedBlobsGroupedBuffer::new(context, use_silu)?,
                ],
                terms: context.new_output_buffer((m * top_k * hidden * 4) as u64),
                chunks: context
                    .new_output_buffer((m * top_k * gpu::MoeGroupChunk::STRIDE_BYTES) as u64),
                pairs: context.new_output_buffer((m * top_k * 4) as u64),
            })
        } else {
            None
        };
        let zeros = context.new_output_buffer((m * hidden * 2) as u64);
        gpu::write_buffer_bytes(&zeros, 0, &vec![0u8; m * hidden * 2]);
        Ok(Self {
            acts: context.new_output_buffer((m * top_k * moe_inter * 2) as u64),
            y: context.new_output_buffer((m * hidden * 2) as u64),
            zeros,
            routing_w: context.new_output_buffer((m * top_k * 2) as u64),
            routes: context
                .new_output_buffer((m * top_k * gpu::MoePrefillRoute::STRIDE_BYTES) as u64),
            wide_blobs,
            wide_blobs_alt,
            kquant_blobs,
            grouped,
            shared_gate: context.new_output_buffer((m * inter * 2) as u64),
            shared_up: context.new_output_buffer((m * inter * 2) as u64),
            shared_act: context.new_output_buffer((m * inter * 2) as u64),
            shared_out: context.new_output_buffer((m * hidden * 2) as u64),
            shared_logit: context.new_output_buffer((m * 2) as u64),
        })
    }

    /// True when the grouped pair is wanted on a K-quant install but this
    /// scratch was built without its buffers: `set_qwen4_grouped_moe(true)`
    /// after a prefill that ran with it off. The caller rebuilds.
    pub(crate) fn lacks_grouped(&self, grouped: bool) -> bool {
        grouped && self.kquant_blobs.is_some() && self.grouped.is_none()
    }
}

/// One layer's routed half for all `batch` rows of a micro-batch. The
/// caller has committed and waited on the layer's `cb1`, so every row of
/// `qwen4.router_logits_f32`, `qwen4.moe_x` and `qwen4.hc_inject` is
/// readable, and has retired the previous layer's last routed buffer.
/// Returns the last committed routed buffer for the caller to retire after
/// the next layer's router wait, as the per-token loop does with its last
/// token.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_qwen4_layer_routed_prefill(
    context: &mut gpu::MetalContext,
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    qwen4: &RealQwen4State,
    batch_scratch: &RoutedBatchScratch,
    streamers: &mut [Option<streaming::PreadExpertStreamer>],
    slot_buffers: &[Vec<gpu::MetalBuffer>],
    mapped: &MappedResidency,
    moe_offsets: &[gpu::MoeExpertOffsets],
    routed_layouts: &[RoutedLayerLayout],
    router_hist: &mut Option<crate::router_hist::RouterHistogram>,
    phases: &mut PhaseCounters,
    expert_cache_slots: usize,
    overlap: bool,
    grouped: bool,
    mma: bool,
    q8_mma: bool,
    layer: usize,
    hidden: usize,
    inter: usize,
    moe_inter: u32,
    num_experts: usize,
    top_k: usize,
    use_silu: bool,
    batch: usize,
) -> Result<gpu::CommittedPass, RealForwardError> {
    let gpu_err = RealForwardError::Gpu;
    let layout = routed_layouts[layer];
    let affine =
        layout.phase1 == RoutedBlobLayout::Affine && layout.phase2 == RoutedBlobLayout::Affine;
    let kquant = kquant_pair(layout);
    if !affine && kquant.is_none() {
        return Err(RealForwardError::Unsupported(format!(
            "TURBOSPARK_ROUTED_BATCH is wired for INT4-affine and Q4_K/Q5_K/Q6_K routed experts \
             only on the qwen4_exp chunked driver; layer {layer} phase1 {:?} phase2 {:?}",
            layout.phase1, layout.phase2
        )));
    }
    let kquant_blobs = match (kquant, &batch_scratch.kquant_blobs) {
        (Some(_), None) => {
            return Err(RealForwardError::Unsupported(format!(
                "TURBOSPARK_ROUTED_BATCH: layer {layer} is K-quant but the batched scratch was \
                 allocated without the K-quant argument buffers"
            )))
        }
        (Some(_), Some(bufs)) => Some(bufs),
        (None, _) => None,
    };
    if top_k > gpu::MAX_STREAMED_EXPERTS {
        return Err(RealForwardError::Unsupported(format!(
            "TURBOSPARK_ROUTED_BATCH: top-{top_k} is past the batched pair's {} ranks",
            gpu::MAX_STREAMED_EXPERTS
        )));
    }
    // Mapped residency has no slot cache to bind from. Refused here, not
    // at open, because `set_routed_batch_prefill` can flip the seam later.
    if mapped.buffers.get(layer).is_some_and(Option::is_some) {
        return Err(RealForwardError::Unsupported(format!(
            "TURBOSPARK_ROUTED_BATCH and mapped expert residency cannot be combined: the \
             batched routed pair binds cache slots and mapped residency has none (layer {layer})"
        )));
    }
    if router_hist
        .as_ref()
        .is_some_and(crate::router_hist::RouterHistogram::pilot_enabled)
    {
        return Err(RealForwardError::Unsupported(format!(
            "TURBOSPARK_ROUTED_BATCH and the router pilot probe (TURBOSPARK_PILOT_PROBE) \
             cannot be combined (layer {layer})"
        )));
    }

    // One readback for the whole micro-batch, then the per-token loop's
    // top-k, weights and histogram records, in the same token order.
    let t_router = Instant::now();
    let router_logits = gpu::read_f32_buffer_at(&qwen4.router_logits_f32, 0, batch * num_experts);
    let mut selected_all = Vec::with_capacity(batch);
    let mut weights_all = Vec::with_capacity(batch);
    for t in 0..batch {
        let row = &router_logits[t * num_experts..(t + 1) * num_experts];
        let (selected, route_weights) = router_topk_gemma4(row, top_k, &qwen4.per_expert_ones);
        if let Some(hist) = router_hist.as_mut() {
            hist.record_router_logits(layer, row);
            hist.record(layer, &selected, &route_weights);
        }
        selected_all.push(selected);
        weights_all.push(route_weights);
    }
    phases.router_nanos += t_router.elapsed().as_nanos() as u64;

    // The grouped pair binds up to the whole slot cache; the per-route pair
    // stops at its 32-entry table.
    let grouped_scratch = match (grouped, kquant, &batch_scratch.grouped) {
        (false, ..) => None,
        (true, Some(_), Some(g)) => Some(g),
        (true, None, _) => {
            return Err(RealForwardError::Unsupported(format!(
                "TURBOSPARK_QWEN4_GROUPED_MOE serves Q4_K/Q5_K/Q6_K routed layers only; layer \
                 {layer} phase1 {:?} phase2 {:?}",
                layout.phase1, layout.phase2
            )))
        }
        (true, Some(_), None) => {
            return Err(RealForwardError::Unsupported(format!(
                "TURBOSPARK_QWEN4_GROUPED_MOE: layer {layer} has no grouped scratch"
            )))
        }
    };
    let cap = if grouped_scratch.is_some() {
        expert_cache_slots.min(gpu::MAX_GROUPED_BINDINGS)
    } else {
        expert_cache_slots.min(gpu::MAX_PREFILL_EXPERT_BINDINGS)
    };
    let moe_inter_us = moe_inter as usize;
    let hc_count = qwen4.hc_count;
    let wide_dim = hidden * hc_count;
    let offsets = &moe_offsets[layer];
    let layer_slots = &slot_buffers[layer];
    let mut committed: Option<gpu::CommittedPass> = None;
    let mut in_flight: HashSet<usize> = HashSet::new();
    let mut alt = false;
    let retire = |prev: gpu::CommittedPass, phases: &mut PhaseCounters| {
        let t_wait = Instant::now();
        phases.routed_cb_gpu_nanos += (prev.wait_with_gpu_time() * 1e9) as u64;
        phases.pipeline_wait_nanos += t_wait.elapsed().as_nanos() as u64;
    };
    let mut sub_start = 0usize;
    while sub_start < batch {
        let sub = next_routed_sub_batch(&selected_all, sub_start, cap, layer, top_k)?;
        let streamer = streamers[layer].as_mut().ok_or_else(|| {
            RealForwardError::Unsupported(format!(
                "real qwen4_exp layer {layer} has no packed-expert streamer"
            ))
        })?;
        // A `pread` is host work the queue knows nothing about: nothing this
        // sub-batch evicts may still be read by the previous one.
        let ahead = match (&committed, overlap) {
            (Some(_), true) => try_plan_and_stream_union(streamer, phases, &sub.union, &in_flight)?,
            _ => None,
        };
        let slot_of = match ahead {
            Some(slot_of) => {
                foundation::engaged!("routed_batch_overlap");
                phases.routed_read_aheads += 1;
                slot_of
            }
            None => {
                if let Some(prev) = committed.take() {
                    retire(prev, phases);
                }
                plan_and_stream_union(streamer, phases, &sub.union)?
            }
        };
        let blobs = match (kquant_blobs, alt) {
            (Some(bufs), alt) => &bufs[usize::from(alt)],
            (None, true) => &batch_scratch.wide_blobs_alt,
            (None, false) => &batch_scratch.wide_blobs,
        };

        // Bind the union in union order; routes name binding indices. The
        // reduce runs over ranks, never bindings, so the remap moves no bit.
        let t_bind = Instant::now();
        let bound: Vec<&gpu::MetalBuffer> =
            sub.union.iter().map(|e| &layer_slots[slot_of[e]]).collect();
        let binding_of: HashMap<usize, usize> =
            sub.union.iter().enumerate().map(|(i, &e)| (e, i)).collect();
        let bind_refs: Vec<(&gpu::MetalBuffer, u64)> = bound.iter().map(|&b| (b, 0u64)).collect();
        if let Some(g) = grouped_scratch {
            g.blobs[usize::from(alt)].bind(context, use_silu, &bind_refs)
        } else if kquant.is_some() {
            gpu::bind_routed_blobs_wide_kquant(blobs, context, use_silu, &bind_refs)
        } else {
            blobs.bind(context, use_silu, &bind_refs)
        }
        .map_err(gpu_err)?;
        phases.bind_nanos += t_bind.elapsed().as_nanos() as u64;

        let (routes, routing16) =
            encode_routes(&selected_all, &weights_all, &sub, &binding_of, top_k);
        let sub_len = sub.sub_len;
        let x_off = (sub_start * hidden * 2) as u64;
        let acts_off = (sub_start * top_k * moe_inter_us * 2) as u64;
        let rw_off = (sub_start * top_k * 2) as u64;
        let routes_off = (sub_start * top_k * gpu::MoePrefillRoute::STRIDE_BYTES) as u64;
        gpu::write_buffer_bytes(
            &batch_scratch.routing_w,
            rw_off as usize,
            &f16_slice_to_le_bytes(&routing16),
        );
        gpu::write_buffer_bytes(
            &batch_scratch.routes,
            routes_off as usize,
            &gpu::MoePrefillRoute::bytes(&routes),
        );

        let pass = context.begin_pass_labeled("routed cb (batched prefill)");
        for &blob in &bound {
            pass.use_read_buffer(blob);
        }
        // Zero seed either way: decode's `moe_zero`, so the routed sum is
        // rounded to FP16 before the shared expert joins.
        let seed = (&batch_scratch.zeros, x_off);
        if let (Some(g), Some((phase1, phase2))) = (grouped_scratch, kquant) {
            foundation::engaged!("qwen4_grouped_moe");
            phases.grouped_sub_batches += 1;
            // The matrix-unit pair takes up to 32 pairs per chunk; the chunk
            // and pair regions are sized for one chunk per pair either way.
            let (chunks, pairs) = if mma {
                foundation::engaged!("qwen4_prefill_mma");
                gpu::group_routes_with(&routes, top_k as u32, gpu::GROUPED_MMA_PAIRS)
            } else {
                gpu::group_routes(&routes, top_k as u32)
            };
            let chunks_off = (sub_start * top_k * gpu::MoeGroupChunk::STRIDE_BYTES) as u64;
            let pairs_off = (sub_start * top_k * 4) as u64;
            let terms_off = (sub_start * top_k * hidden * 4) as u64;
            gpu::write_buffer_bytes(
                &g.chunks,
                chunks_off as usize,
                &gpu::MoeGroupChunk::bytes(&chunks),
            );
            let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
            gpu::write_buffer_bytes(&g.pairs, pairs_off as usize, &pair_bytes);
            let groups = gpu::GroupedRoutes {
                chunks: (&g.chunks, chunks_off),
                pairs: (&g.pairs, pairs_off),
                chunk_count: chunks.len() as u32,
                bound: bound.len() as u32,
                mma,
            };
            let routed = &g.blobs[usize::from(alt)];
            // TURBOSPARK_TENSOR_OPS=1 swaps the matrix-unit pair for its Metal
            // 4 tensor-op form (FP16 operands, same chunks and terms; the M5
            // matrix-unit path, docs/designs/tensor-ops.md). Only where the
            // KL-bounded MMA pair already runs, which includes speculative
            // verify while TURBOSPARK_QWEN4_VERIFY_MMA is on.
            let tensorop = mma
                && crate::real_forward_dispatch::tensor_ops()
                && gpu::grouped_tensorop_available(context, use_silu);
            let (encode_phase1, encode_phase2) = if tensorop {
                foundation::engaged!("tensor_ops");
                foundation::engaged!("qwen4_prefill_tensorop");
                (
                    gpu::encode_moe_prefill_grouped_tensorop_phase1_kquant as GroupedPhase1,
                    gpu::encode_moe_prefill_grouped_tensorop_phase2_kquant as GroupedPhase2,
                )
            } else {
                (
                    gpu::encode_moe_prefill_grouped_phase1_kquant as GroupedPhase1,
                    gpu::encode_moe_prefill_grouped_phase2_kquant as GroupedPhase2,
                )
            };
            encode_phase1(
                context,
                &pass,
                phase1,
                routed,
                offsets,
                (&qwen4.moe_x, x_off),
                (&batch_scratch.acts, acts_off),
                groups,
                hidden as u32,
                moe_inter,
                top_k as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
            encode_phase2(
                context,
                &pass,
                phase2,
                routed,
                offsets,
                (&batch_scratch.acts, acts_off),
                (&batch_scratch.routing_w, rw_off),
                (&g.terms, terms_off),
                groups,
                hidden as u32,
                moe_inter,
                top_k as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
            gpu::encode_moe_prefill_grouped_reduce(
                context,
                &pass,
                (&g.terms, terms_off),
                seed,
                (&batch_scratch.y, x_off),
                hidden as u32,
                top_k as u32,
                sub_len as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
        } else if let Some((phase1, phase2)) = kquant {
            foundation::engaged!("routed_batch_kquant");
            gpu::encode_moe_prefill_phase1_kquant(
                context,
                &pass,
                phase1,
                blobs,
                offsets,
                (&qwen4.moe_x, x_off),
                (&batch_scratch.acts, acts_off),
                (&batch_scratch.routes, routes_off),
                hidden as u32,
                moe_inter,
                top_k as u32,
                (sub_len * top_k) as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
            gpu::encode_moe_prefill_phase2_fused_wide_kquant(
                context,
                &pass,
                phase2,
                blobs,
                offsets,
                (&batch_scratch.acts, acts_off),
                (&batch_scratch.routing_w, rw_off),
                (&batch_scratch.routes, routes_off),
                seed,
                (&batch_scratch.y, x_off),
                hidden as u32,
                moe_inter,
                top_k as u32,
                sub_len as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
        } else {
            gpu::encode_moe_prefill_phase1_wide(
                context,
                &pass,
                blobs,
                offsets,
                (&qwen4.moe_x, x_off),
                (&batch_scratch.acts, acts_off),
                (&batch_scratch.routes, routes_off),
                hidden as u32,
                moe_inter,
                top_k as u32,
                (sub_len * top_k) as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
            gpu::encode_moe_prefill_phase2_fused_wide(
                context,
                &pass,
                blobs,
                offsets,
                (&batch_scratch.acts, acts_off),
                (&batch_scratch.routing_w, rw_off),
                (&batch_scratch.routes, routes_off),
                seed,
                (&batch_scratch.y, x_off),
                hidden as u32,
                moe_inter,
                top_k as u32,
                sub_len as u32,
                use_silu,
            )
            .map_err(gpu_err)?;
        }

        // The gated shared expert over the sub-batch's rows as GEMMs
        // (`encode_gemm_any`, bit-exact against the per-token GEMVs, unless
        // `q8_mma` puts Q8_0 on matrix units), each
        // token's row offset by its position like `y`, joined to its routed
        // row, then the hyper-connection inject per token.
        let row_of = |t: usize, width: usize| (t * width * 2) as u64;
        let shared_rows = |name: &str,
                           context: &mut gpu::MetalContext,
                           rows: usize,
                           cols: usize,
                           x: (&gpu::MetalBuffer, u64),
                           y: (&gpu::MetalBuffer, u64)| {
            encode_rows_gemm(
                context,
                &pass,
                weights,
                index,
                q8_mma,
                &layer_tensor(layer, name),
                rows,
                cols,
                x,
                y,
                sub_len,
            )
        };
        let mixed = (&qwen4.moe_x, row_of(sub_start, hidden));
        let gate = (&batch_scratch.shared_gate, row_of(sub_start, inter));
        let up = (&batch_scratch.shared_up, row_of(sub_start, inter));
        let act_rows = (&batch_scratch.shared_act, row_of(sub_start, inter));
        let out = (&batch_scratch.shared_out, row_of(sub_start, hidden));
        let logit = (&batch_scratch.shared_logit, row_of(sub_start, 1));
        shared_rows(
            "mlp.shared_expert.gate_proj.weight",
            context,
            inter,
            hidden,
            mixed,
            gate,
        )?;
        shared_rows(
            "mlp.shared_expert.up_proj.weight",
            context,
            inter,
            hidden,
            mixed,
            up,
        )?;
        let act = if use_silu {
            gpu::encode_silu_mul
        } else {
            gpu::encode_gelu_mul
        };
        act(context, &pass, gate, up, act_rows, (sub_len * inter) as u32).map_err(gpu_err)?;
        shared_rows(
            "mlp.shared_expert.down_proj.weight",
            context,
            hidden,
            inter,
            act_rows,
            out,
        )?;
        shared_rows(
            "mlp.shared_expert_gate.weight",
            context,
            1,
            hidden,
            mixed,
            logit,
        )?;
        for i in 0..sub_len {
            let t = sub_start + i;
            let row = row_of(t, hidden);
            let out_row = (&batch_scratch.shared_out, row);
            gpu::encode_sigmoid_scalar_mul(
                context,
                &pass,
                out_row,
                (&batch_scratch.shared_logit, row_of(t, 1)),
                hidden as u32,
            )
            .map_err(gpu_err)?;
            gpu::encode_residual_add(
                context,
                &pass,
                (&batch_scratch.y, row),
                out_row,
                hidden as u32,
            )
            .map_err(gpu_err)?;
            gpu::encode_hc_inject_add(
                context,
                &pass,
                (&qwen4.wide_x, (t * wide_dim * 2) as u64),
                (&batch_scratch.y, row),
                (&qwen4.hc_inject, (t * hc_count * 2) as u64),
                hc_count as u32,
                hidden as u32,
            )
            .map_err(gpu_err)?;
        }

        sub_start += sub_len;
        // At most one routed buffer is in flight when this returns.
        if let Some(prev) = committed.take() {
            retire(prev, phases);
        }
        in_flight = slot_of.values().copied().collect();
        alt = overlap && !alt;
        // Waits on drop: a later read's error must not free the expert slots
        // under it.
        committed = Some(
            pass.commit_checked()
                .map_err(RealForwardError::Gpu)?
                .waiting_on_drop(),
        );
    }

    Ok(committed.expect("batch >= 1 guarantees at least one sub-batch"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::real_forward_layout::Mxfp4Swiglu;
    use gpu::KquantPrefillType as K;

    fn layout(phase1: RoutedBlobLayout, phase2: RoutedBlobLayout) -> RoutedLayerLayout {
        RoutedLayerLayout {
            phase1,
            phase2,
            mxfp4_activation: Mxfp4Swiglu::Plain,
        }
    }

    /// The three layer kinds of unsloth's Qwen4-35B-A3B UD-Q4_K_XL map to
    /// their own block types, phase by phase.
    #[test]
    fn the_35b_install_layer_kinds_map_to_their_kquant_types() {
        let q5 = RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5K);
        assert_eq!(
            kquant_pair(layout(RoutedBlobLayout::GgufQ4K, q5)),
            Some((K::Q4K, K::Q5K))
        );
        assert_eq!(
            kquant_pair(layout(q5, RoutedBlobLayout::GgufQ6K)),
            Some((K::Q5K, K::Q6K))
        );
        assert_eq!(
            kquant_pair(layout(RoutedBlobLayout::GgufQ4K, RoutedBlobLayout::GgufQ6K)),
            Some((K::Q4K, K::Q6K))
        );
    }

    /// Anything else stays refused by name: affine is its own pair, a Q6_K
    /// phase 1 has no decode kernel to match, and other GGUF types have no
    /// batched kernel.
    #[test]
    fn other_layouts_have_no_kquant_pair() {
        let q5 = RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5K);
        for (p1, p2) in [
            (RoutedBlobLayout::Affine, RoutedBlobLayout::Affine),
            (RoutedBlobLayout::GgufQ6K, RoutedBlobLayout::GgufQ6K),
            (RoutedBlobLayout::GgufQ8_0, RoutedBlobLayout::GgufQ8_0),
            (RoutedBlobLayout::GgufQ4K, RoutedBlobLayout::GgufQ8_0),
            (RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q4_0), q5),
            (RoutedBlobLayout::Affine, q5),
        ] {
            assert_eq!(kquant_pair(layout(p1, p2)), None, "{p1:?} / {p2:?}");
        }
    }
}
