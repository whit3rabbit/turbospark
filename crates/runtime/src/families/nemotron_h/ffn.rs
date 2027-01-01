//! The MoE mixer: a sigmoid router, gateless relu-squared experts read from
//! disk, and one shared expert over the same normed input.
//!
//! Rows are grouped by expert, and experts are read a bank at a time. A bank
//! is at most half the cache slots: one is read while the GPU runs the one
//! before it. Decode is the same path at one row, where the experts fit one
//! bank.
//!
//! Every pair's term is kept and the terms are added in router rank order, so
//! neither the bank split nor the slot an expert lands in reaches the output.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use super::state::{Carry, RealNemotronHState, PAIRS_PER_DISPATCH, SHARED_SHIFT};
use super::{blocks, LayerEncoder};
use crate::families::llama::router::sigmoid_topk;
use crate::moe_prefill_pipeline::try_plan_and_stream_union;
use crate::real_forward::{RealForwardError, RealForwardRunner};

/// FP32 logits for the block's rows.
pub(super) fn encode_router(enc: &mut LayerEncoder<'_>) -> Result<(), RealForwardError> {
    let experts = enc.arch.num_experts as usize;
    let gate = enc.fp32("mlp.gate.weight", experts * enc.hidden)?;
    for row in enc.first..enc.first + enc.rows {
        gpu::encode_minimax_router(
            enc.context,
            enc.pass,
            gate,
            (&enc.carry.normed, (row * enc.hidden * 2) as u64),
            (&enc.carry.router_logits, (row * experts * 4) as u64),
            experts as u32,
            enc.hidden as u32,
        )
        .map_err(RealForwardError::Gpu)?;
    }
    Ok(())
}

/// `shared = down((relu(up x) 2^-a)^2)`. Nothing clamps `up x`, and its plain
/// square leaves FP16 past 256; the closing sum puts the scale back.
fn encode_shared_expert(enc: &mut LayerEncoder<'_>) -> Result<(), RealForwardError> {
    let inter = enc.arch.intermediate_size as usize;
    let act = (&enc.state.ffn_act, 0);
    let (normed, shared) = (enc.at(&enc.carry.normed), enc.at(&enc.carry.shared));
    enc.project(
        "mlp.shared_expert.up_proj.weight",
        (inter, enc.hidden),
        normed,
        act,
    )?;
    gpu::encode_nemotron_h_relu2(
        enc.context,
        enc.pass,
        act,
        (enc.rows * inter) as u32,
        (-SHARED_SHIFT as f32).exp2(),
    )
    .map_err(RealForwardError::Gpu)?;
    enc.project(
        "mlp.shared_expert.down_proj.weight",
        (enc.hidden, inter),
        act,
        shared,
    )
}

impl RealForwardRunner {
    /// A MoE layer past its router, for every row. Returns the open pass its
    /// closing sum was encoded in; earlier passes are added to `running`.
    ///
    /// Nothing may be in flight on entry: this writes buffers the previous
    /// layer's passes read.
    pub(super) fn encode_nemotron_h_moe(
        &mut self,
        state: &RealNemotronHState,
        carry: &Carry,
        (layer, blob_layer): (usize, usize),
        rows: usize,
        running: &mut Vec<gpu::CommittedPass>,
    ) -> Result<gpu::PassEncoder, RealForwardError> {
        let top_k = self.arch.top_k_experts as usize;
        let routes = self.route_nemotron_h(state, carry, blob_layer, rows)?;

        // It needs nothing from the disk, so it runs while the host reads.
        let pass = self.context.begin_pass_labeled("shared expert");
        for block in blocks(rows) {
            encode_shared_expert(&mut self.nemotron_h_encoder(state, carry, &pass, layer, block))?;
        }
        let committed = pass.commit_checked().map_err(RealForwardError::Gpu)?;
        running.push(committed.waiting_on_drop());

        // Every slot is bound once for the layer, so a binding is a slot.
        let slots: Vec<(&gpu::MetalBuffer, u64)> =
            self.slot_buffers[layer].iter().map(|b| (b, 0)).collect();
        state
            .blobs
            .bind(&mut self.context, false, &slots)
            .map_err(RealForwardError::Gpu)?;
        // One row needs no second bank to overlap with.
        let bank_experts = if routes.len() <= slots.len() && rows == 1 {
            slots.len()
        } else {
            (slots.len() / 2).max(1)
        };

        let ids: Vec<usize> = routes.keys().copied().collect();
        let mut busy: HashSet<usize> = HashSet::new();
        let (mut chunks_at, mut pairs_at) = (0usize, 0usize);
        let mut open: Option<gpu::PassEncoder> = None;
        for bank in ids.chunks(bank_experts) {
            if let Some(pass) = open.take() {
                let committed = pass.commit_checked().map_err(RealForwardError::Gpu)?;
                // The one before it: its slots are what this read may replace.
                self.retire_nemotron_h(running);
                running.push(committed.waiting_on_drop());
            }
            let slot_of = match self.read_nemotron_h_bank(layer, bank, &busy)? {
                Some(slot_of) => slot_of,
                // Too few slots to read beside the running bank.
                None => {
                    self.retire_nemotron_h(running);
                    self.read_nemotron_h_bank(layer, bank, &HashSet::new())?
                        .ok_or_else(|| {
                            RealForwardError::Unsupported(format!(
                                "nemotron_h layer {layer}: {} experts do not fit its cache",
                                bank.len()
                            ))
                        })?
                }
            };
            let mut bank_routes: Vec<gpu::MoePrefillRoute> = Vec::new();
            for expert in bank {
                let slot = slot_of[expert] as u32;
                bank_routes.extend(
                    routes[expert]
                        .iter()
                        .map(|&(token, rank)| gpu::MoePrefillRoute { token, rank, slot }),
                );
            }

            let pass = self.context.begin_pass_labeled("routed cb");
            for &slot in slot_of.values() {
                pass.use_read_buffer(&self.slot_buffers[layer][slot]);
            }
            for piece in bank_routes.chunks(PAIRS_PER_DISPATCH) {
                let (chunks, pairs) = gpu::group_gateless_routes(piece, top_k as u32);
                let chunk_bytes = gpu::MoeGroupChunk::bytes(&chunks);
                let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
                // Each piece writes its own region of these two, so the host
                // never writes what a bank in flight is reading.
                gpu::write_buffer_bytes(&carry.chunks, chunks_at, &chunk_bytes);
                gpu::write_buffer_bytes(&carry.pairs, pairs_at, &pair_bytes);
                let groups = gpu::GatelessGroups {
                    routed: &state.blobs,
                    chunks: &chunks,
                    chunk_buffer: (&carry.chunks, chunks_at as u64),
                    pairs: (&carry.pairs, pairs_at as u64),
                    top_k: top_k as u32,
                };
                chunks_at += chunk_bytes.len();
                pairs_at += pair_bytes.len();
                self.encode_nemotron_h_pairs(&pass, groups, state, carry, blob_layer)?;
            }
            busy = slot_of.into_values().collect();
            open = Some(pass);
        }

        let pass = open.expect("every row routes to at least one expert");
        gpu::encode_nemotron_h_moe_close(
            &mut self.context,
            &pass,
            (&carry.x, 0),
            (&carry.terms, 0),
            (&carry.shared, 0),
            self.arch.hidden_size as u32,
            top_k as u32,
            (2.0 * SHARED_SHIFT as f32).exp2(),
            rows as u32,
        )
        .map_err(RealForwardError::Gpu)?;
        Ok(pass)
    }

    /// The host's routing: `(row, rank)` of every pair, by expert, with the
    /// pairs' weights written to `carry.route_w`.
    fn route_nemotron_h(
        &mut self,
        state: &RealNemotronHState,
        carry: &Carry,
        blob_layer: usize,
        rows: usize,
    ) -> Result<BTreeMap<usize, Vec<(u32, u32)>>, RealForwardError> {
        let started = Instant::now();
        let experts = self.arch.num_experts as usize;
        let top_k = self.arch.top_k_experts as usize;
        let scores = gpu::read_f32_buffer_at(&carry.router_logits, 0, rows * experts);
        let mut weight_bytes = Vec::with_capacity(rows * top_k * 4);
        let mut routes: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
        for (row, logits) in scores.chunks_exact(experts).enumerate() {
            if logits.iter().any(|l| !l.is_finite()) {
                return Err(RealForwardError::Unsupported(format!(
                    "nemotron_h routed layer {blob_layer} has a non-finite router logit"
                )));
            }
            let (selected, weights) = sigmoid_topk(
                logits,
                &state.router_biases[blob_layer],
                top_k,
                self.arch.routed_scaling_factor as f32,
            );
            if let Some(hist) = self.router_hist.as_mut() {
                hist.record(blob_layer, &selected, &weights);
            }
            weight_bytes.extend(weights.iter().flat_map(|w| w.to_le_bytes()));
            for (rank, expert) in selected.into_iter().enumerate() {
                let pair = (row as u32, rank as u32);
                routes.entry(expert).or_default().push(pair);
            }
        }
        gpu::write_buffer_bytes(&carry.route_w, 0, &weight_bytes);
        self.phases.router_nanos += started.elapsed().as_nanos() as u64;
        Ok(routes)
    }

    /// `None` when the slots outside `busy` cannot hold `bank`.
    fn read_nemotron_h_bank(
        &mut self,
        layer: usize,
        bank: &[usize],
        busy: &HashSet<usize>,
    ) -> Result<Option<HashMap<usize, usize>>, RealForwardError> {
        let streamer = self.streamers[layer].as_mut().ok_or_else(|| {
            RealForwardError::Unsupported(format!(
                "nemotron_h layer {layer} has no packed-expert streamer"
            ))
        })?;
        try_plan_and_stream_union(streamer, &mut self.phases, bank, busy)
    }

    fn encode_nemotron_h_pairs(
        &mut self,
        pass: &gpu::PassEncoder,
        groups: gpu::GatelessGroups<'_>,
        state: &RealNemotronHState,
        carry: &Carry,
        blob_layer: usize,
    ) -> Result<(), RealForwardError> {
        let blob = &state.experts[blob_layer];
        let dims = (
            self.arch.hidden_size as u32,
            self.arch.moe_intermediate_size as u32,
        );
        gpu::encode_gateless_expert_up(
            &mut self.context,
            pass,
            groups,
            blob.up,
            &blob.offsets,
            (&carry.normed, 0),
            (&carry.acts, 0),
            dims,
        )
        .map_err(RealForwardError::Gpu)?;
        gpu::encode_gateless_expert_down(
            &mut self.context,
            pass,
            groups,
            blob.down,
            &blob.offsets,
            (&carry.acts, 0),
            (&carry.route_w, 0),
            (&carry.terms, 0),
            dims,
        )
        .map_err(RealForwardError::Gpu)
    }
}
