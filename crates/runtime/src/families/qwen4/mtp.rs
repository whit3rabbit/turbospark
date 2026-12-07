//! The `qwen4_exp` multi-token-prediction head as a drafter.
//!
//! Dataflow (llama.cpp `src/models/qwen4exp.cpp` `graph_mtp` at 321f8bba,
//! `scripts/qwen4_mtp_reference.py` is the numpy oracle):
//!
//! ```text
//! h      = the trunk's WIDE residual [hc][hidden] after the last layer,
//!          BEFORE the final hyper_connection_mixer (a chained step: the
//!          head's own output residual)
//! e      = embed_tokens(token)
//! h_n    = rms(h over all hc*hidden) * pre_fc_norm_hidden      // one RMS
//! e_n    = rms(e) * pre_fc_norm_embedding
//! wide_s = fc @ [e_n ; h_n[s]]           for each stream s   // 2H -> H
//! wide   = one full trunk-shaped QSA layer at index num_layers
//! logits = lm_head(mtp.hyper_connection_mixer(wide))         // no inject
//! ```
//!
//! # Position convention
//!
//! As `families/qwen/mtp.rs`: a step at `position = i` pairs `h_i` with the
//! token at `i + 1` and writes the head's KV and QSA row `i`. llama.cpp
//! stores that pair at cell `i + 1`; rope and QSA block grouping depend only
//! on position differences and cell order, so the shift is exact.
//!
//! # State
//!
//! The head is run as trunk layer `num_layers` (its tensors are
//! `language_model.model.layers.<num_layers>.*`), so the trunk encoders run
//! it unchanged. What it must not share with the trunk is its own:
//! - KV: a manager built from an arch clone whose only full-attention layer
//!   is `num_layers` (the trunk layers are placeholders),
//! - QSA indexer state, swapped into `RealQwen4State::qsa` for the step,
//! - routed experts: `packed_experts/layout.json`'s `mtpLayers` entry,
//!   appended to the runner's per-layer expert vectors at index
//!   `num_layers`, which no trunk loop reaches.
//!
//! `h` is read from row `h_row` of the trunk's `wide_x`, where `produce`
//! and the verify leave the last row's pre-mixer residual. The step writes
//! its output residual back to row 0 there, which is what a chained step
//! reads, and the next trunk pass re-embeds every row it uses.
//!
//! Opened only under an explicit `TURBOSPARK_MTP_DRAFT=<depth>`: `Auto`
//! builds nothing for this family, so an install with a head is
//! byte-identical to one without until asked.

use foundation::LogitValue;

use super::attn::encode_full_attention_block;
use super::hc::encode_hyper_connection;
use super::moe;
use super::{layer_tensor, rms_norm_grouped, RMS_EPS};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemv_any};
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_BATCH};
use crate::real_forward_utils::{entry, norm_view};
use crate::vision::RopePosition;

pub(crate) const FC: &str = "mtp.fc.weight";
const NORM_EMBEDDING: &str = "mtp.pre_fc_norm_embedding.weight";
const NORM_HIDDEN: &str = "mtp.pre_fc_norm_hidden.weight";
const MIXER: &str = "mtp.hyper_connection_mixer";

/// Whether the resident index carries a qwen4_exp MTP head.
pub(crate) fn install_has_qwen4_mtp_head(index: &model_io::ResidentIndex) -> bool {
    index.entries.contains_key(FC)
}

pub(crate) struct Qwen4MtpHead {
    /// The head's layer index: the trunk's `num_layers`.
    pub(crate) layer: usize,
    pub(crate) depth: usize,
    kv: gpu::KvCacheManager,
    /// Swapped with `RealQwen4State::qsa` around the head's attention.
    qsa: Option<gpu::QsaIndexerCacheManager>,
    /// `[hc][2 * hidden]`: per stream, `[e_n ; h_n[s]]`.
    concat: gpu::MetalBuffer,
    /// `[hc * hidden]`: `h_n`, then reused for `e` and `e_n`.
    h_norm: gpu::MetalBuffer,
    e_raw: gpu::MetalBuffer,
    e_norm: gpu::MetalBuffer,
    /// `[hc * hidden]`: the head's residual stream for one step.
    wide: gpu::MetalBuffer,
}

impl Qwen4MtpHead {
    /// Back to position 0 with the trunk's `reset`.
    pub(crate) fn reset(&mut self) {
        self.kv.reset();
        self.qsa
            .as_mut()
            .expect("the head's QSA state is home between steps")
            .reset();
    }

    /// The head's KV cursor: rows `[0, cursor)` are written.
    pub(crate) fn kv_position(&self) -> usize {
        self.kv.position()
    }

    /// `None` unless a depth was named. Errors when one was named and the
    /// install has no head, or a partial one.
    pub(crate) fn build(
        context: &mut gpu::MetalContext,
        index: &model_io::ResidentIndex,
        arch: &model_io::ArchConfig,
        max_context: usize,
        policy: crate::families::qwen::MtpDraftPolicy,
    ) -> Result<Option<Self>, RealForwardError> {
        use crate::families::qwen::MtpDraftPolicy;
        let depth = match policy {
            MtpDraftPolicy::Off | MtpDraftPolicy::Auto => return Ok(None),
            MtpDraftPolicy::Fixed(depth) => depth,
        };
        if !install_has_qwen4_mtp_head(index) {
            return Err(RealForwardError::Unsupported(format!(
                "TURBOSPARK_MTP_DRAFT={depth} asks for speculative drafting, but this qwen4_exp \
                 install carries no multi-token-prediction head ({FC} is not in the resident \
                 index); graft one with `turbospark repack graft-mtp` (docs/QWEN4_EXP.md)"
            )));
        }
        let layer = arch.num_layers as usize;
        for name in [
            FC.to_string(),
            NORM_EMBEDDING.to_string(),
            NORM_HIDDEN.to_string(),
            format!("{MIXER}.hc_norm.weight"),
            format!("{MIXER}.input_mix_weight_down.weight"),
            format!("{MIXER}.input_mix_weight_up.weight"),
            layer_tensor(layer, "self_attn.q_proj.weight"),
            layer_tensor(layer, "self_attn.indexer.index_qk_proj.weight"),
            layer_tensor(layer, "mlp.gate.weight"),
        ] {
            entry(index, &name)?;
        }

        // The trunk's layers as placeholders (mask 2 costs one shared page
        // in the KV manager and nothing in the QSA one), the head's as the
        // only full-attention layer.
        let mut head_arch = arch.clone();
        head_arch.num_layers = layer as i64 + 1;
        head_arch.full_attention_layer_mask = vec![2; layer];
        head_arch.full_attention_layer_mask.push(1);
        let kv = gpu::KvCacheManager::new(
            context.device(),
            &head_arch,
            max_context,
            false,
            None,
            1,
            None,
        )
        .map_err(RealForwardError::Gpu)?;
        let qsa = gpu::QsaIndexerCacheManager::new(context.device(), &head_arch, max_context);

        let hidden = arch.hidden_size as usize;
        let hc = arch.hyper_connections.mult as usize;
        let halfs = |n: usize| context.new_output_buffer((n.max(1) * 2) as u64);
        Ok(Some(Self {
            layer,
            depth,
            kv,
            qsa: Some(qsa),
            concat: halfs(hc * 2 * hidden),
            h_norm: halfs(hc * hidden),
            e_raw: halfs(hidden),
            e_norm: halfs(hidden),
            wide: halfs(hc * hidden),
        }))
    }
}

impl RealForwardRunner {
    pub(crate) fn qwen4_mtp_open(&self) -> bool {
        self.real_qwen4.as_ref().is_some_and(|q| q.mtp.is_some())
    }

    pub(crate) fn qwen4_mtp_depth(&self) -> usize {
        self.real_qwen4
            .as_ref()
            .and_then(|q| q.mtp.as_ref())
            .map_or(0, |m| m.depth)
    }

    pub(crate) fn qwen4_mtp_kv_position(&self) -> usize {
        self.real_qwen4
            .as_ref()
            .and_then(|q| q.mtp.as_ref())
            .map_or(0, |m| m.kv_position())
    }

    /// Drops head rows at `[position, cursor)`: its KV cursor and its QSA
    /// pooled blocks, as the trunk's rollback does.
    pub(crate) fn qwen4_mtp_rewind_to(&mut self, position: usize) -> Result<(), RealForwardError> {
        let head = self
            .real_qwen4
            .as_mut()
            .and_then(|q| q.mtp.as_mut())
            .ok_or_else(|| RealForwardError::Unsupported("no MTP head to rewind".to_string()))?;
        let cursor = head.kv.position();
        if position > cursor {
            return Err(RealForwardError::Unsupported(format!(
                "MTP rewind target {position} is ahead of the head's cursor {cursor}"
            )));
        }
        head.kv.rewind_by(cursor - position);
        head.qsa
            .as_mut()
            .expect("the head's QSA state is home between steps")
            .rewind_to_position(position);
        Ok(())
    }

    /// One head step at `position` (where `h` came from), embedding
    /// `next_token` (the token at `position + 1`). `h` is row `h_row` of
    /// the trunk's `wide_x`. With `logits`, the head's full-vocab output is
    /// read back; without, only its KV and QSA row is written.
    pub(crate) fn qwen4_mtp_step(
        &mut self,
        next_token: i32,
        position: usize,
        h_row: usize,
        logits: Option<&mut [LogitValue]>,
    ) -> Result<(), RealForwardError> {
        let vocab = self.arch.vocab_size as usize;
        let qwen4 = self
            .real_qwen4
            .as_mut()
            .ok_or_else(|| RealForwardError::Unsupported("not a qwen4_exp install".to_string()))?;
        let mut head = qwen4.mtp.take().ok_or_else(|| {
            RealForwardError::Unsupported(
                "no MTP head state; set TURBOSPARK_MTP_DRAFT=<depth> before opening the model"
                    .to_string(),
            )
        })?;
        if (next_token as usize) >= vocab {
            qwen4.mtp = Some(head);
            return Err(RealForwardError::Unsupported(format!(
                "draft token id {next_token} outside vocab {vocab}"
            )));
        }
        if h_row >= MAX_PREFILL_BATCH {
            qwen4.mtp = Some(head);
            return Err(RealForwardError::Unsupported(format!(
                "MTP hidden row {h_row} is past wide_x's {MAX_PREFILL_BATCH} rows"
            )));
        }
        if let Some(out) = logits.as_ref() {
            if out.len() != vocab {
                qwen4.mtp = Some(head);
                return Err(RealForwardError::Unsupported(format!(
                    "vocab mismatch: model has {vocab}, caller expected {}",
                    out.len()
                )));
            }
        }
        // Off by either sign the step still runs and returns finite logits:
        // it just drafts from the wrong context.
        let cursor = head.kv.position();
        if position != cursor {
            qwen4.mtp = Some(head);
            return Err(RealForwardError::Unsupported(format!(
                "MTP step at position {position} but the head's KV covers [0, {cursor}): prime \
                 the head over the prompt and rewind it after a rejected draft"
            )));
        }
        // The head's QSA state stands in for the trunk's for this step.
        let mut head_qsa = head.qsa.take().expect("the head's QSA state is home");
        std::mem::swap(&mut qwen4.qsa, &mut head_qsa);
        qwen4.qsa.clear_selection_errors();
        let result = self.qwen4_mtp_encode(&head, next_token, position, h_row, logits.is_some());
        let qwen4 = self.real_qwen4.as_mut().expect("checked above");
        std::mem::swap(&mut qwen4.qsa, &mut head_qsa);
        head.qsa = Some(head_qsa);
        if result.is_ok() {
            head.kv.advance();
        }
        qwen4.mtp = Some(head);
        result?;
        if let Some(out) = logits {
            gpu::read_buffer_f16_into(&self.scratch.logits, 0, out);
        }
        Ok(())
    }

    /// The encode half of [`Self::qwen4_mtp_step`], run while the head's
    /// QSA state is swapped in. Waits for the GPU before returning.
    fn qwen4_mtp_encode(
        &mut self,
        head: &Qwen4MtpHead,
        next_token: i32,
        position: usize,
        h_row: usize,
        with_logits: bool,
    ) -> Result<(), RealForwardError> {
        let arch = self.arch.clone();
        let hidden = arch.hidden_size as usize;
        let inter = arch.intermediate_size as usize;
        let moe_inter = arch.moe_intermediate_size as u32;
        let vocab = arch.vocab_size as usize;
        let num_experts = arch.num_experts as usize;
        let top_k = arch.top_k_experts as usize;
        let use_silu = arch.hidden_activation.contains("silu");
        let gpu_err = RealForwardError::Gpu;
        let layer = head.layer;
        let embed_name = "language_model.model.embed_tokens.weight";

        let mut pass = self.context.begin_pass_labeled("mtp head cb1");
        let (
            context,
            weights,
            index,
            scratch,
            qwen4,
            streamers,
            slot_buffers,
            mapped,
            routed_blobs,
            routed_blobs_banks,
            moe_offsets,
            routed_layouts,
            phases,
        ) = (
            &mut self.context,
            &self.weights,
            &self.index,
            &self.scratch,
            self.real_qwen4.as_mut().expect("checked by the caller"),
            &mut self.streamers,
            &self.slot_buffers,
            &self.mapped,
            &self.routed_blobs,
            &self.routed_blobs_banks,
            &self.moe_offsets,
            &self.routed_layouts,
            &mut self.phases,
        );
        let hc = qwen4.hc_count;
        let wide_dim = hc * hidden;
        let centered = qwen4.norms_centered;

        // 1. h_n: ONE RMS over every stream of h, then the [hc*hidden] scale.
        let h_src = (&qwen4.wide_x, (h_row * wide_dim * 2) as u64);
        let w = norm_view(weights, index, NORM_HIDDEN, wide_dim)?;
        rms_norm_grouped(
            centered,
            context,
            &pass,
            h_src,
            w,
            (&head.h_norm, 0),
            1,
            wide_dim as u32,
            RMS_EPS,
        )
        .map_err(gpu_err)?;
        // 2. e_n.
        encode_embed_any(
            context,
            &pass,
            weights,
            index,
            embed_name,
            (&head.e_raw, 0),
            next_token as u32,
            hidden as u32,
            vocab,
            1.0,
        )?;
        let w = norm_view(weights, index, NORM_EMBEDDING, hidden)?;
        rms_norm_grouped(
            centered,
            context,
            &pass,
            (&head.e_raw, 0),
            w,
            (&head.e_norm, 0),
            1,
            hidden as u32,
            RMS_EPS,
        )
        .map_err(gpu_err)?;
        // 3. Per stream: [e_n ; h_n[s]] (embedding FIRST), then fc.
        gpu::encode_copy_rows_fp16_strided(
            context,
            &pass,
            (&head.e_norm, 0),
            (&head.concat, 0),
            hc as u32,
            hidden as u32,
            0,
            2 * hidden as u32,
        )
        .map_err(gpu_err)?;
        gpu::encode_copy_rows_fp16_strided(
            context,
            &pass,
            (&head.h_norm, 0),
            (&head.concat, (hidden * 2) as u64),
            hc as u32,
            hidden as u32,
            hidden as u32,
            2 * hidden as u32,
        )
        .map_err(gpu_err)?;
        for s in 0..hc {
            encode_gemv_any(
                context,
                &pass,
                weights,
                index,
                FC,
                hidden,
                2 * hidden,
                (&head.concat, (s * 2 * hidden * 2) as u64),
                (&head.wide, (s * hidden * 2) as u64),
            )?;
        }

        // 4. The head layer, as `produce`'s layer body on a full-attention
        //    layer, over the head's own wide stream and KV.
        encode_hyper_connection(
            context,
            &pass,
            weights,
            index,
            &*qwen4,
            (&head.wide, 0),
            &layer_tensor(layer, "attn_hyper_connection"),
            hidden,
            (&scratch.normed, 0),
            true,
            0,
        )?;
        encode_full_attention_block(
            context,
            &pass,
            weights,
            index,
            &arch,
            qwen4,
            (&scratch.normed, 0),
            scratch,
            &head.kv,
            layer,
            position,
            RopePosition::Sequential,
            None,
        )?;
        gpu::encode_hc_inject_add(
            context,
            &pass,
            (&head.wide, 0),
            (&scratch.o, 0),
            (&qwen4.hc_inject, 0),
            hc as u32,
            hidden as u32,
        )
        .map_err(gpu_err)?;
        encode_hyper_connection(
            context,
            &pass,
            weights,
            index,
            &*qwen4,
            (&head.wide, 0),
            &layer_tensor(layer, "mlp_hyper_connection"),
            hidden,
            (&scratch.normed, 0),
            true,
            0,
        )?;
        moe::encode_moe_router(
            context,
            &pass,
            weights,
            index,
            &*qwen4,
            (&scratch.normed, 0),
            layer,
            hidden,
            num_experts,
            0,
        )?;
        pass.commit_checked().map_err(gpu_err)?.wait();

        pass = context.begin_pass_labeled("mtp head routed");
        // No router histogram: it is sized for the trunk's layers.
        let mut no_hist = None;
        moe::encode_moe_layer(
            context,
            &pass,
            weights,
            index,
            scratch,
            &*qwen4,
            (&scratch.normed, 0),
            streamers,
            slot_buffers,
            mapped,
            routed_blobs.as_ref(),
            routed_blobs_banks,
            moe_offsets,
            routed_layouts,
            &mut no_hist,
            phases,
            layer,
            hidden,
            inter,
            moe_inter,
            num_experts,
            top_k,
            use_silu,
            &moe::RoutedSlot::sequential(),
            None,
            false,
        )?;
        gpu::encode_hc_inject_add(
            context,
            &pass,
            (&head.wide, 0),
            (&qwen4.h2, 0),
            (&qwen4.hc_inject, 0),
            hc as u32,
            hidden as u32,
        )
        .map_err(gpu_err)?;
        // The chained step's h: row 0 of `wide_x`, where it reads.
        gpu::encode_dflash_copy_rows(
            context,
            &pass,
            (&head.wide, 0),
            (&qwen4.wide_x, 0),
            1,
            wide_dim as u32,
            wide_dim as u32,
        )
        .map_err(gpu_err)?;
        if with_logits {
            encode_hyper_connection(
                context,
                &pass,
                weights,
                index,
                &*qwen4,
                (&head.wide, 0),
                MIXER,
                hidden,
                (&scratch.normed, 0),
                false,
                0,
            )?;
            encode_gemv_any(
                context,
                &pass,
                weights,
                index,
                "language_model.lm_head.weight",
                vocab,
                hidden,
                (&scratch.normed, 0),
                (&scratch.logits, 0),
            )?;
        }
        pass.commit_checked().map_err(gpu_err)?.wait();
        if let Some(l) = qwen4.qsa.first_nan_score_layer() {
            return Err(RealForwardError::Unsupported(format!(
                "MTP head (layer {l}): QSA indexer produced a NaN block score"
            )));
        }
        Ok(())
    }
}

impl RealForwardRunner {
    /// Appends the head's routed experts (`layout.json`'s `mtpLayers`) to
    /// the runner's per-layer expert vectors at index `num_layers`. Streamed
    /// residency only: the mapped and resident modes size their buffers at
    /// open for the trunk's layers.
    pub(crate) fn qwen4_attach_mtp_experts(
        &mut self,
        dir: &std::path::Path,
        max_bytes: u64,
    ) -> Result<(), RealForwardError> {
        let layer = self.arch.num_layers as usize;
        if self.resolved_residency != model_io::ResolvedExpertResidency::Streamed {
            return Err(RealForwardError::Unsupported(format!(
                "the qwen4_exp MTP head streams its experts; this runner resolved {} expert \
                 residency (open with --residency streamed)",
                self.resolved_residency.as_str()
            )));
        }
        if self.streamers.len() != layer
            || self.slot_buffers.len() != layer
            || self.moe_offsets.len() != layer
            || self.routed_layouts.len() != layer
        {
            return Err(RealForwardError::Unsupported(format!(
                "the MTP head's experts go at layer {layer}, but the runner's expert vectors \
                 are not sized to the trunk"
            )));
        }
        let entries = model_io::load_packed_experts_mtp_layers(dir, max_bytes)
            .map_err(RealForwardError::Model)?;
        let [entry] = entries.as_slice() else {
            return Err(RealForwardError::Unsupported(format!(
                "a qwen4_exp MTP head needs exactly one mtpLayers entry in \
                 packed_experts/layout.json, found {}",
                entries.len()
            )));
        };
        if entry.layer != layer {
            return Err(RealForwardError::Unsupported(format!(
                "mtpLayers entry is layer {}, expected {layer}",
                entry.layer
            )));
        }
        let one = model_io::PackedExpertsLayout {
            expert_stride: entry.expert_stride,
            num_layers: 1,
            experts_per_layer: self.arch.num_experts as usize,
            layers: vec![entry.clone()],
        };
        let offsets = crate::real_forward_layout::moe_offsets_from_layout(&one)?;
        let layouts =
            crate::real_forward_layout::routed_layouts_from_layout(&one, self.arch.family)?;
        crate::real_forward_layout::validate_routed_layouts_for_top_k(
            &layouts,
            self.arch.top_k_experts,
        )?;
        // The trunk's routed-blob buffers were built for the trunk's
        // encoders; the head must use one of them.
        let trunk = self
            .routed_layouts
            .first()
            .map(|l| l.phase1.source_function());
        let head = layouts[0].phase1.source_function();
        if trunk.map(|t| t.1) != Some(head.1) {
            return Err(RealForwardError::Unsupported(format!(
                "the MTP head's routed experts need the {} encoder, which this install's trunk \
                 does not use",
                head.1
            )));
        }
        let slots = self.expert_cache_slots;
        let cache_policy =
            streaming::ExpertCachePolicy::from_env().map_err(RealForwardError::Unsupported)?;
        let streamer = streaming::PreadExpertStreamer::open(
            streaming::StreamLayout::from_packed_experts_layer(entry, dir),
            slots,
            cache_policy,
        )
        .map_err(|e| RealForwardError::Unsupported(format!("MTP head expert streamer: {e}")))?;
        let mut wrapped = Vec::with_capacity(slots);
        for slot in 0..slots {
            let (ptr, len) = streamer.slot_allocation(slot);
            wrapped.push(
                gpu::wrap_page_aligned_no_copy(self.context.device(), ptr, len)
                    .map_err(RealForwardError::Gpu)?,
            );
        }
        self.streamers.push(Some(streamer));
        self.slot_buffers.push(wrapped);
        self.moe_offsets.extend(offsets);
        self.routed_layouts.extend(layouts);
        Ok(())
    }
}

/// What the last head step left in its buffers, as f32, for parity against
/// `scripts/qwen4_mtp_reference.py`.
pub struct Qwen4MtpProbe {
    /// The embedding row the step read (`e`).
    pub embedding: Vec<f32>,
    /// The head's output residual (`out_res`), `[hc * hidden]`.
    pub residual: Vec<f32>,
    /// The head mixer's output (`out_norm`), `[hidden]`; valid only after a
    /// step that produced logits.
    pub mixed: Vec<f32>,
}

fn f16_buffer_to_f32(buffer: &gpu::MetalBuffer, offset: usize, len: usize) -> Vec<f32> {
    gpu::read_buffer_bytes(buffer, offset, len * 2)
        .chunks_exact(2)
        .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

impl RealForwardRunner {
    /// Row `row` of the qwen4_exp trunk's wide residual buffer, as f32:
    /// after `produce` or a verify, the pre-mixer residual the MTP head
    /// reads as `h`. `None` on another family.
    pub fn qwen4_wide_row(&self, row: usize) -> Option<Vec<f32>> {
        let qwen4 = self.real_qwen4.as_ref()?;
        let wide = qwen4.hc_count * self.arch.hidden_size as usize;
        (row < MAX_PREFILL_BATCH).then(|| f16_buffer_to_f32(&qwen4.wide_x, row * wide * 2, wide))
    }

    /// The last head step's buffers; `None` without an open head.
    pub fn qwen4_mtp_probe(&self) -> Option<Qwen4MtpProbe> {
        let qwen4 = self.real_qwen4.as_ref()?;
        let head = qwen4.mtp.as_ref()?;
        let hidden = self.arch.hidden_size as usize;
        Some(Qwen4MtpProbe {
            embedding: f16_buffer_to_f32(&head.e_raw, 0, hidden),
            residual: f16_buffer_to_f32(&head.wide, 0, qwen4.hc_count * hidden),
            mixed: f16_buffer_to_f32(&self.scratch.normed, 0, hidden),
        })
    }
}
