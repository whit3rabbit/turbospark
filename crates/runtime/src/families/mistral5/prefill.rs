//! Chunked prefill for `mistral_large5`: every layer takes the whole chunk
//! before the next one starts, so each routed expert is read once per layer
//! and chunk instead of once per token that picks it. That read is about half
//! of a decode token's time, which is why this family wants long chunks
//! ([`DEFAULT_CHUNK_TOKENS`]).
//!
//! ```text
//! per MoE layer, over all rows of the chunk:
//!     previous layer's routed tail, router                        commit, wait
//!     host: top-k per row, rows grouped by expert, experts cut into banks
//!     per bank: a share of the rows' mixer and shared expert      commit
//!               pread into free cache slots, grouped pair         commit
//! ```
//!
//! The router reads the streams the layer began with, so the experts are
//! known before the mixer runs and the GPU mixes while the host reads. **A row's
//! router input is read before that row's mixer writes its streams.** Layers without experts keep the decode order, in the next router's pass.
//!
//! **Byte-identical to the token walk**, which is what every multi-row kernel
//! here is held to (`crates/gpu/tests/mistral5_prefill_parity.rs`) and what
//! `tests/real_forward_mistral5.rs` checks end to end.
//!
//! Banks go into the layer's own expert cache slots, so a chunk needs no
//! expert memory decode does not. A bank is half the slots: one is read while
//! the GPU runs the one before it.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use foundation::LogitValue;
use half::f16;
use model_io::{ArchConfig, ML5_FFN_MOE};

use crate::moe_prefill_pipeline::try_plan_and_stream_union;
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::encode_embed_any;
use crate::real_forward_types::RealForwardError;
use crate::real_forward_utils::f16_slice_to_le_bytes;

use super::mtp::Owed;
use super::state::{Carry, RealMistral5State, BLOCK_ROWS};
use super::{ffn, EMBED};

/// Rows per chunk when the caller does not choose.
pub(crate) const DEFAULT_CHUNK_TOKENS: usize = 1024;

/// Row-expert pairs one grouped dispatch covers: what `acts` is sized for, at
/// two bytes per expert hidden unit (8 MiB at the published width).
const PAIRS_PER_DISPATCH: usize = 1024;

/// A chunk's routed-half buffers, alive for the chunk.
struct Routed {
    blobs: gpu::RoutedBlobsGroupedBuffer,
    /// Each pair's routing weight and its FP32 term of the reduce, by pair id.
    weights: gpu::MetalBuffer,
    terms: gpu::MetalBuffer,
    acts: gpu::MetalBuffer,
    /// Every bank of a layer writes its own region of these two, so the host
    /// never writes what a bank in flight is reading.
    chunks: gpu::MetalBuffer,
    pairs: gpu::MetalBuffer,
}

impl Routed {
    fn new(
        context: &mut gpu::MetalContext,
        arch: &ArchConfig,
        rows: usize,
    ) -> Result<Self, RealForwardError> {
        let pairs = rows * arch.top_k_experts as usize;
        let acts = pairs.min(PAIRS_PER_DISPATCH) * arch.moe_intermediate_size as usize;
        let latent = arch.mistral5.moe_latent_size as usize;
        Ok(Self {
            blobs: gpu::RoutedBlobsGroupedBuffer::new(context, false)
                .map_err(RealForwardError::Gpu)?,
            weights: context.new_output_buffer((pairs * 2) as u64),
            terms: context.new_output_buffer((pairs * latent * 4) as u64),
            acts: context.new_output_buffer((acts * 2) as u64),
            chunks: context.new_output_buffer((pairs * gpu::MoeGroupChunk::STRIDE_BYTES) as u64),
            pairs: context.new_output_buffer((pairs * 4) as u64),
        })
    }
}

/// `(first row, rows)` of each block. A short tail is cut into powers of two:
/// the batched GEMM compiles one pipeline per row count.
pub(super) fn blocks(rows: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut first = 0;
    std::iter::from_fn(move || {
        let left = rows - first;
        if left == 0 {
            return None;
        }
        let take = 1 << left.min(BLOCK_ROWS).ilog2();
        first += take;
        Some((first - take, take))
    })
}

/// A layer's passes still on the GPU. Each waits when dropped: after an error
/// the caller may reset the recurrent state a mixer is still writing, or load
/// experts over the ones a bank is reading.
#[derive(Default)]
struct Running {
    bank: Option<gpu::CommittedPass>,
    mixers: Vec<gpu::CommittedPass>,
}

impl RealForwardRunner {
    /// Runs a whole prefill chunk, writing the logits for the position after
    /// its last token when this is the prompt's last chunk.
    pub(crate) fn prefill_chunk_real_mistral5(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let refuse = |what: &str| Err(RealForwardError::Unsupported(what.to_string()));
        if tokens.is_empty() {
            return refuse("prefill_chunk called with an empty chunk");
        }
        if self.batched_gemv_prefill {
            return refuse(
                "TURBOSPARK_BATCHED_GEMV is not wired for mistral_large5: its prefill is \
                 always batched",
            );
        }
        if self.routed_batch_prefill {
            return refuse(
                "TURBOSPARK_ROUTED_BATCH is not wired for mistral_large5: its prefill already \
                 groups by expert",
            );
        }
        let chunked = self
            .real_mistral5
            .as_ref()
            .is_some_and(|s| s.chunked_prefill());
        let outer_skip = self.skip_head;
        self.skip_head |= !self.prefill_chunk_is_final;
        let result = if chunked {
            foundation::engaged!("mistral5_chunked_prefill");
            self.run_mistral5_chunk(tokens, start_position, logits, false)
        } else {
            self.prefill_chunk_mistral5_walk(tokens, start_position, logits)
        };
        self.skip_head = outer_skip;
        result
    }

    /// One `produce` per token, the head on the last alone: the arm
    /// `TURBOSPARK_MISTRAL5_CHUNKED_PREFILL=0` takes.
    fn prefill_chunk_mistral5_walk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let skip_last = self.skip_head;
        for (i, &token) in tokens.iter().enumerate() {
            self.skip_head = skip_last || i + 1 < tokens.len();
            // A pool per token: the chunk's outer one would hold every
            // token's command buffers until the chunk ends.
            gpu::autorelease_pool(|| {
                self.produce_real_mistral5(token, start_position + i, logits)
            })?;
        }
        Ok(())
    }

    /// One pass over `tokens`. A prompt chunk writes the last row's logits,
    /// unless the head is skipped; a verify of drafted tokens writes every
    /// row's, and leaves each row droppable until it settles (`mtp.rs`).
    pub(super) fn run_mistral5_chunk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
        verify: bool,
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let rows = tokens.len();
        let logit_rows = if verify { rows } else { 1 };
        self.refuse_mistral5_call(tokens, start_position, logits.len(), logit_rows)?;

        let mut state = self.real_mistral5.take().expect("mistral5 state present");
        state.mid_token = true;
        let mtp = state.mtp.as_ref();
        let owed = mtp.and_then(|m| m.owed_before(tokens[0], start_position));
        // Every prompt row but the last has its next token here, so the head
        // caches them in the same pass. A verify's rows may yet be dropped.
        let prime = !verify && mtp.is_some_and(|m| m.level_at(owed.as_ref(), start_position));
        let result = self.prefill_chunk_mistral5_inner(
            &state,
            tokens,
            start_position,
            owed.as_ref(),
            (verify, prime),
        );
        state.mid_token = result.is_err();
        if let Some(mtp) = state.mtp.as_mut().filter(|_| result.is_ok()) {
            if verify {
                mtp.verify_ran(owed, start_position, tokens);
                gpu::read_buffer_f16_into(&mtp.verify_logits, 0, logits);
            } else {
                let (first, _) = blocks(rows).last().expect("a chunk has rows");
                let primed = if prime { rows - 1 } else { 0 };
                let next = tokens[first + 1..].to_vec();
                mtp.trunk_ran(owed, primed, start_position + first, next);
            }
        }
        self.real_mistral5 = Some(state);
        result?;
        self.kv.advance_by(rows);
        if !self.skip_head && !verify {
            gpu::read_buffer_f16_into(&self.scratch.logits, 0, logits);
        }
        self.phases.calls += tokens.len() as u64;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    fn prefill_chunk_mistral5_inner(
        &mut self,
        state: &RealMistral5State,
        tokens: &[i32],
        start_position: usize,
        owed: Option<&Owed>,
        (verify, prime): (bool, bool),
    ) -> Result<(), RealForwardError> {
        let rows = tokens.len();
        let hidden = self.arch.hidden_size as usize;
        let layers = self.arch.num_layers as usize;
        let mut carry = Carry::new(&self.context, &self.arch, rows);
        if verify {
            carry.capture_rows = rows - 1;
        }
        let routed = Routed::new(&mut self.context, &self.arch, rows)?;

        let mut pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");
        self.encode_mistral5_owed(state, &pass, owed)?;
        // `update` is free until the first sublayer writes it.
        for (row, &token) in tokens.iter().enumerate() {
            encode_embed_any(
                &mut self.context,
                &pass,
                &self.weights,
                &self.index,
                EMBED,
                (&carry.update, (row * hidden * 2) as u64),
                token as u32,
                hidden as u32,
                self.arch.vocab_size as usize,
                1.0,
            )?;
        }
        gpu::encode_wide_init(
            &mut self.context,
            &pass,
            state.wide,
            (&carry.update, 0),
            (&carry.streams, 0),
            rows as u32,
        )
        .map_err(RealForwardError::Gpu)?;

        let mut blob_layer = 0;
        for layer in 0..layers {
            let moe = self.arch.mistral5.ffn_layer_kinds[layer] == ML5_FFN_MOE;
            for (first, count) in blocks(rows) {
                let mut enc = self.mistral5_encoder(state, &carry, &pass, layer, first, count);
                if moe {
                    enc.router_first()?;
                } else {
                    enc.until_router(start_position)?;
                }
            }
            if !moe {
                continue;
            }
            let waited = Instant::now();
            let seconds = pass
                .commit_checked()
                .map_err(RealForwardError::Gpu)?
                .wait_with_gpu_time();
            self.phases.cb1_gpu_nanos += (seconds * 1e9) as u64;
            self.phases.gpu_wait_nanos += waited.elapsed().as_nanos() as u64;

            let mut running = self.encode_mistral5_banks(
                state,
                &carry,
                &routed,
                (layer, blob_layer),
                (start_position, rows),
            )?;

            pass = self.context.begin_pass_labeled("chunk cb1 (attn+router)");
            let top_k = self.arch.top_k_experts as usize;
            let latent = self.arch.mistral5.moe_latent_size as usize;
            for (first, count) in blocks(rows) {
                let mut enc = self.mistral5_encoder(state, &carry, &pass, layer, first, count);
                gpu::encode_moe_prefill_grouped_sum(
                    enc.context,
                    enc.pass,
                    (&routed.terms, (first * top_k * latent * 4) as u64),
                    (&state.latent_out, 0),
                    latent as u32,
                    top_k as u32,
                    count as u32,
                )
                .map_err(RealForwardError::Gpu)?;
                ffn::encode_routed_tail(&mut enc)?;
            }
            // The next layer's host writes land in buffers these read.
            self.retire_routed(&mut running.bank);
            for mixer in running.mixers {
                self.phases.cb1_gpu_nanos += (mixer.wait_with_gpu_time() * 1e9) as u64;
            }
            blob_layer += 1;
        }

        if state.mtp.is_some() {
            self.encode_mistral5_chunk_end(
                state,
                &carry,
                &mut pass,
                (tokens, start_position),
                (verify, prime),
            )?;
        } else {
            self.encode_mistral5_last_row(state, &carry, &mut pass, rows - 1)?;
        }
        let waited = Instant::now();
        let seconds = pass
            .commit_checked()
            .map_err(RealForwardError::Gpu)?
            .wait_with_gpu_time();
        self.phases.final_cb_gpu_nanos += (seconds * 1e9) as u64;
        self.phases.final_wait_nanos += waited.elapsed().as_nanos() as u64;
        state.refuse_nan_index_score(start_position + rows - 1)
    }

    /// The chunk's end with an MTP head open: the hidden rows it reads, and
    /// the logits. A prompt leaves its last block's rows in `h`, each earlier
    /// block's having been cached (`prime`) before the next overwrites it.
    fn encode_mistral5_chunk_end(
        &mut self,
        state: &RealMistral5State,
        carry: &Carry,
        pass: &mut gpu::PassEncoder,
        (tokens, start_position): (&[i32], usize),
        (verify, prime): (bool, bool),
    ) -> Result<(), RealForwardError> {
        let mtp = state.mtp.as_deref().expect("checked by the caller");
        let rows = tokens.len();
        let row_bytes = self.arch.hidden_size as usize * 2;
        let vocab_bytes = self.arch.vocab_size as usize * 2;
        let logits = verify || !self.skip_head;
        pass.relabel(if logits {
            "final cb (head)"
        } else {
            "final cb (prefill, no head)"
        });
        for (first, count) in blocks(rows) {
            let mut enc = self.mistral5_encoder(state, carry, pass, 0, first, count);
            if verify {
                let h = (&mtp.h, (first * row_bytes) as u64);
                enc.readout(h)?;
                enc.lm_head(h, (&mtp.verify_logits, (first * vocab_bytes) as u64))?;
                continue;
            }
            enc.readout((&mtp.h, 0))?;
            if first + count == rows && logits {
                let last = (&mtp.h, ((count - 1) * row_bytes) as u64);
                let scratch = enc.scratch;
                enc.rows = 1;
                enc.lm_head(last, (&scratch.logits, 0))?;
            }
            if prime {
                let next = &tokens[first + 1..rows.min(first + count + 1)];
                let at = (start_position + first, 0);
                self.encode_mistral5_head_rows(state, mtp, pass, at, next)?;
            }
        }
        Ok(())
    }

    /// One MoE layer past its router, for every row: the host's routing, the
    /// mixer, and the experts. Leaves the pairs' terms in `routed.terms` and
    /// the shared expert in `carry.update`, and returns what is still running.
    ///
    /// Nothing may be in flight on entry: this writes buffers the previous
    /// layer's passes read.
    fn encode_mistral5_banks(
        &mut self,
        state: &RealMistral5State,
        carry: &Carry,
        routed: &Routed,
        (layer, blob_layer): (usize, usize),
        (start_position, rows): (usize, usize),
    ) -> Result<Running, RealForwardError> {
        let experts = self.arch.num_experts as usize;
        let top_k = self.arch.top_k_experts as usize;

        let routing = Instant::now();
        let scores = gpu::read_f32_buffer_at(&carry.router_logits, 0, rows * experts);
        let mut weights = Vec::with_capacity(rows * top_k);
        let mut routes: BTreeMap<usize, Vec<(u32, u32)>> = BTreeMap::new();
        for (row, scores) in scores.chunks_exact(experts).enumerate() {
            let (selected, w) =
                ffn::route(state, &self.arch, &mut self.router_hist, blob_layer, scores)?;
            weights.extend(w.into_iter().map(f16::from_f32));
            for (rank, expert) in selected.into_iter().enumerate() {
                let pair = (row as u32, rank as u32);
                routes.entry(expert).or_default().push(pair);
            }
        }
        gpu::write_buffer_bytes(&routed.weights, 0, &f16_slice_to_le_bytes(&weights));
        self.phases.router_nanos += routing.elapsed().as_nanos() as u64;

        // Every slot is bound once for the layer, so a binding is a slot.
        let slots: Vec<(&gpu::MetalBuffer, u64)> =
            self.slot_buffers[layer].iter().map(|b| (b, 0)).collect();
        routed
            .blobs
            .bind(&mut self.context, false, &slots)
            .map_err(RealForwardError::Gpu)?;
        let bank_experts = (slots.len() / 2).max(1);

        let ids: Vec<usize> = routes.keys().copied().collect();
        let blocks: Vec<(usize, usize)> = blocks(rows).collect();
        let banks = ids.len().div_ceil(bank_experts);
        let mut running = Running::default();
        let mut busy: HashSet<usize> = HashSet::new();
        let (mut chunks_at, mut pairs_at) = (0usize, 0usize);
        for (i, bank) in ids.chunks(bank_experts).enumerate() {
            // Spread over the banks, not all before the first: a bank's slots
            // are free only once it ran, and it would queue behind them all.
            let share = &blocks[i * blocks.len() / banks..(i + 1) * blocks.len() / banks];
            if !share.is_empty() {
                let pass = self.context.begin_pass_labeled("chunk mixer");
                for &(first, count) in share {
                    self.mistral5_encoder(state, carry, &pass, layer, first, count)
                        .after_router_first(start_position)?;
                }
                let committed = pass.commit_checked().map_err(RealForwardError::Gpu)?;
                running.mixers.push(committed.waiting_on_drop());
            }
            let slot_of = match self.read_mistral5_bank(layer, bank, &busy)? {
                Some(slot_of) => {
                    // A race on the GPU, so no output shows it reliably.
                    debug_assert!(slot_of.values().all(|slot| !busy.contains(slot)));
                    slot_of
                }
                // Too few slots to read beside the running bank.
                None => {
                    self.retire_routed(&mut running.bank);
                    self.read_mistral5_bank(layer, bank, &HashSet::new())?
                        .ok_or_else(|| {
                            RealForwardError::Unsupported(format!(
                                "mistral_large5 layer {layer}: {} experts do not fit its cache",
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

            let pass = self.context.begin_pass_labeled("chunk routed bank");
            for &slot in slot_of.values() {
                pass.use_read_buffer(&self.slot_buffers[layer][slot]);
            }
            for piece in bank_routes.chunks(PAIRS_PER_DISPATCH) {
                let (chunks, pairs) = gpu::group_mxfp4_routes(piece, top_k as u32);
                let chunk_bytes = gpu::MoeGroupChunk::bytes(&chunks);
                let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
                gpu::write_buffer_bytes(&routed.chunks, chunks_at, &chunk_bytes);
                gpu::write_buffer_bytes(&routed.pairs, pairs_at, &pair_bytes);
                let groups = gpu::Mxfp4Groups {
                    routed: &routed.blobs,
                    chunks: &chunks,
                    chunk_buffer: (&routed.chunks, chunks_at as u64),
                    pairs: (&routed.pairs, pairs_at as u64),
                    top_k: top_k as u32,
                };
                chunks_at += chunk_bytes.len();
                pairs_at += pair_bytes.len();
                self.encode_mistral5_grouped(&pass, groups, carry, routed, blob_layer)?;
            }
            let committed = pass.commit_checked().map_err(RealForwardError::Gpu)?;
            // The one before: its slots are what the next read may replace.
            self.retire_routed(&mut running.bank);
            running.bank = Some(committed.waiting_on_drop());
            busy = slot_of.into_values().collect();
        }
        Ok(running)
    }

    /// `None` when the slots outside `busy` cannot hold `bank`.
    fn read_mistral5_bank(
        &mut self,
        layer: usize,
        bank: &[usize],
        busy: &HashSet<usize>,
    ) -> Result<Option<HashMap<usize, usize>>, RealForwardError> {
        let streamer = self.streamers[layer].as_mut().ok_or_else(|| {
            RealForwardError::Unsupported(format!(
                "mistral_large5 layer {layer} has no packed-expert streamer"
            ))
        })?;
        try_plan_and_stream_union(streamer, &mut self.phases, bank, busy)
    }

    fn encode_mistral5_grouped(
        &mut self,
        pass: &gpu::PassEncoder,
        groups: gpu::Mxfp4Groups<'_>,
        carry: &Carry,
        routed: &Routed,
        blob_layer: usize,
    ) -> Result<(), RealForwardError> {
        let offsets = &self.moe_offsets[blob_layer];
        let latent = self.arch.mistral5.moe_latent_size as u32;
        let inter = self.arch.moe_intermediate_size as u32;
        gpu::encode_moe_prefill_grouped_phase1_mxfp4_crelu2(
            &mut self.context,
            pass,
            groups,
            offsets,
            (&carry.latent_in, 0),
            (&routed.acts, 0),
            latent,
            inter,
            self.arch.mistral5.activation_clamp as f32,
        )
        .map_err(RealForwardError::Gpu)?;
        gpu::encode_moe_prefill_grouped_phase2_mxfp4(
            &mut self.context,
            pass,
            groups,
            offsets,
            (&routed.acts, 0),
            (&routed.weights, 0),
            (&routed.terms, 0),
            latent,
            inter,
        )
        .map_err(RealForwardError::Gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_cover_every_row_once_in_powers_of_two() {
        for rows in 1..=70 {
            let mut next = 0;
            for (first, count) in blocks(rows) {
                assert_eq!(first, next);
                assert!(count.is_power_of_two() && count <= BLOCK_ROWS);
                next += count;
            }
            assert_eq!(next, rows);
        }
    }
}
