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
//! and the verify leave the last row's pre-mixer residual. A drafting step
//! writes its output residual back to row 0 there, which is what a chained
//! step reads, and the next trunk pass re-embeds every row it uses. A
//! priming step (no logits) runs only as far as the attention block: the KV
//! and QSA row is all it is for.
//!
//! A chunked prompt prefill primes a whole micro-batch at once
//! ([`RealForwardRunner::qwen4_mtp_prime_rows`]): the same per-row kernels
//! with the projections as M-row GEMMs, bit-exact against the per-row step.
//!
//! # Plain rounds (adaptive depth 0)
//!
//! An adaptive run (`EstimatedDepth`, priced by [`qwen4_depth_costs`]) may
//! decode a round with no draft: the trunk's `produce` alone. The head must
//! still write its row at `base - 1`, pairing the trunk's `h` there (row 0
//! of `wide_x` at the round's start, which that `produce` overwrites) with
//! the token the round decodes, or the next drafting round steps off its
//! cursor. By default the row is DEFERRED: the plain round copies `h` to
//! the host (one 16 KiB read on the 35B-A3B) beside the token, and the
//! rows are primed together in one batched pass
//! ([`RealForwardRunner::qwen4_mtp_catch_up`], the chunked prefill's
//! `qwen4_mtp_prime_rows`, bit-exact against the per-row step) before the
//! next drafting round, when 16 are pending, or when the run ends. A plain
//! round therefore costs one `produce` plus a host copy, and the catch-up
//! one command buffer per 16 rows. `TURBOSPARK_QWEN4_MTP_DEFER=0` primes the
//! row in its own step instead, before the `produce`: a separate command
//! buffer and wait per plain round. The gate holds both to the token walk
//! (`a_forced_depth_schedule_keeps_the_head_on_the_walk`).
//!
//! # Sequential turns (the head follows the trunk)
//!
//! A turn the speculative loop does not run (a rate-controlled turn, a
//! caller that decodes plainly with the head open) still keeps the head
//! level, so the next turn can reuse the prefix instead of re-prefilling the
//! conversation. `produce` owes the head row at `position - 1` whenever the
//! head covers exactly `[0, position - 1)`, and takes it the way a plain
//! round does ([`RealForwardRunner::qwen4_mtp_follow`], before the trunk
//! pass): deferred by default, eager under `TURBOSPARK_QWEN4_MTP_DEFER=0`.
//! The speculative loop's own `produce` calls find the head already level
//! (its prefill walk primes after each token, a plain round records first),
//! so they record nothing. A sequential chunked prefill primes each
//! micro-batch as the speculative prefill does, after taking the row at the
//! chunk's start ([`RealForwardRunner::qwen4_mtp_follow_chunk`]). Rows still
//! pending at the turn's end are written by `try_reuse_prefix` before it
//! reads the head's cursor (or dropped by `reset`). A head that fell further
//! behind (a pass that cannot prime it: a tapped run, a prefill experiment,
//! a verify outside the loop) stays behind and the next turn re-prefills.
//! The head follows only with prefix reuse on (`set_prefix_reuse`), since
//! without it every turn resets the head. `TURBOSPARK_QWEN4_MTP_FOLLOW=0`
//! turns the following off (the head is left behind, as before 2026-12-09).
//!
//! Opened at a named depth (`--speculative N`, `speculation` on the C ABI,
//! or `TURBOSPARK_MTP_DRAFT=N`), and under `Auto` (no depth named, the
//! default) at [`MtpDraftPolicy::AUTO_DEPTH`] when the install carries a
//! head: on by default by user decision (docs/QWEN4_EXP.md, 2026-12-09).
//! A headless install opens as before. Refused by name at a named depth,
//! and declined with the reason under `Auto`
//! ([`RealForwardRunner::qwen4_open_mtp_head`]): a vision tower (the verify
//! is vision-blind), mapped or resident expert residency (the head's experts
//! stream), and a head that does not build. Prefix reuse across turns writes
//! the pending rows, then heals at most the one row the head lags
//! (`try_reuse_prefix`).
//!
//! [`MtpDraftPolicy::AUTO_DEPTH`]: crate::families::qwen::MtpDraftPolicy::AUTO_DEPTH

use foundation::LogitValue;

use super::attn::encode_full_attention_block;
use super::batched::{encode_attention_in_proj_batched, BatchedGemvScratch, PreProjected};
use super::hc::{encode_hyper_connection, encode_hyper_connection_rows, HcRows};
use super::moe;
use super::{layer_tensor, rms_norm_grouped, RMS_EPS};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemm_any, encode_gemv_any};
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_BATCH};
use crate::real_forward_utils::{entry, norm_view};
use crate::vision::RopePosition;

pub(crate) const FC: &str = "mtp.fc.weight";
const NORM_EMBEDDING: &str = "mtp.pre_fc_norm_embedding.weight";
const NORM_HIDDEN: &str = "mtp.pre_fc_norm_hidden.weight";
const MIXER: &str = "mtp.hyper_connection_mixer";

/// Round costs for the adaptive controller, in plain decode steps, by
/// depth (`[d - 1]`). **UNMEASURED per round**: derived from the
/// 2026-12-07 five-prompt sweep verdicts and acceptance (64 slots streamed,
/// M4 Max, `docs/QWEN4_EXP.md`), solving `committed / cost = 1 + gain` per
/// workload. Exact: depth 2 about 2.3 (chat lost 10.5% at 2.02 committed,
/// reasoning won 12.2% at 2.61, code 16.0% at 2.70); depth 1 about 2.1
/// (code at 1.98 committed was noise, -6.3%); depth 3 from the profile's
/// 101 to 106 ms 4-row verify plus three draft steps (about 3.2). Matrix-unit
/// verify: depth 1 about 1.6, depth 2 about 1.8, depth 3 about 2.3.
/// `TURBOSPARK_QWEN4_DEPTH_COSTS` overrides the drafting rounds.
const DEPTH_COSTS_EXACT: [f64; 3] = [2.1, 2.3, 3.2];
const DEPTH_COSTS_MMA: [f64; 3] = [1.6, 1.8, 2.3];
/// A plain round: one `produce`, plus the head's row. Deferred, that row is
/// a host copy and a sixteenth of a batched prime (counted as nothing here);
/// eager, it is its own priming step and wait, about 0.08 of a decode step
/// on the round profile (block 1 and block 3 draft times), unmeasured.
const PLAIN_COST_DEFERRED: f64 = 1.0;
const PLAIN_COST_EAGER: f64 = 1.08;

/// `TURBOSPARK_QWEN4_DEPTH_COSTS=C1,C2,...`: the drafting rounds' costs in
/// plain decode steps, read once; an unparseable value says so once and
/// keeps the defaults.
fn depth_costs_override() -> Option<&'static [f64]> {
    static COSTS: std::sync::OnceLock<Option<Vec<f64>>> = std::sync::OnceLock::new();
    COSTS
        .get_or_init(|| {
            let v = std::env::var("TURBOSPARK_QWEN4_DEPTH_COSTS").ok()?;
            let parsed: Option<Vec<f64>> = v
                .split(',')
                .map(|c| {
                    c.trim()
                        .parse::<f64>()
                        .ok()
                        .filter(|c| c.is_finite() && *c > 0.0)
                })
                .collect();
            if parsed.is_none() {
                eprintln!(
                    "TURBOSPARK_QWEN4_DEPTH_COSTS={v:?} is not C1,C2,... (each a positive \
                     number of plain decode steps); using the default costs"
                );
            }
            parsed
        })
        .as_deref()
}

/// A plain round's deferred head row: the trunk's `h` at the row's position
/// (`wide_x` row 0 before that round's `produce`) and the token after it.
struct DeferredRow {
    h: Vec<u8>,
    token: i32,
}

/// Whether the resident index carries a qwen4_exp MTP head.
pub(crate) fn install_has_qwen4_mtp_head(index: &model_io::ResidentIndex) -> bool {
    index.entries.contains_key(FC)
}

/// Why `Auto` leaves a present head closed for expert residency: the head
/// streams its experts, so anything but streamed declines.
pub(crate) fn qwen4_auto_residency_blocker(
    resolved: model_io::ResolvedExpertResidency,
) -> Option<String> {
    (resolved != model_io::ResolvedExpertResidency::Streamed).then(|| {
        format!(
            "the qwen4_exp multi-token-prediction head streams its experts, and this open \
             resolved {} expert residency, so auto left it closed; open with \
             --expert-residency streamed (`expertResidency` on the C ABI) to draft",
            resolved.as_str()
        )
    })
}

/// Why a headless qwen4_exp install does not speculate: the one sentence
/// the open's blocker and the install-only preflight both report.
pub(crate) const QWEN4_HEADLESS_BLOCKER: &str =
    "this qwen4_exp install carries no multi-token-prediction head; graft one with \
     `turbospark-model graft-mtp`, or pull a catalog row that names an mtp head \
     (docs/QWEN4_EXP.md)";

pub(crate) struct Qwen4MtpHead {
    /// The head's layer index: the trunk's `num_layers`.
    pub(crate) layer: usize,
    pub(crate) depth: usize,
    kv: gpu::KvCacheManager,
    /// Swapped with `RealQwen4State::qsa` around the head's attention.
    qsa: Option<gpu::QsaIndexerCacheManager>,
    /// `[rows][hc][2 * hidden]`: per stream, `[e_n ; h_n[s]]`.
    concat: gpu::MetalBuffer,
    /// `[rows][hc * hidden]`: `h_n`.
    h_norm: gpu::MetalBuffer,
    /// `[rows][hidden]`: `e`, then `e_n`.
    e_raw: gpu::MetalBuffer,
    e_norm: gpu::MetalBuffer,
    /// `[rows][hc * hidden]`: the head's residual stream. A step uses row 0.
    wide: gpu::MetalBuffer,
    /// Rows plain rounds deferred, in position order from the KV cursor.
    deferred: Vec<DeferredRow>,
    /// `TURBOSPARK_QWEN4_MTP_DEFER` (unset or anything but `0`: on), seeded
    /// at open; `set_qwen4_mtp_defer` flips it.
    defer: bool,
    /// `TURBOSPARK_QWEN4_MTP_FOLLOW` (unset or anything but `0`: on), seeded
    /// at open; `set_qwen4_mtp_follow` flips it. On, sequential trunk passes
    /// keep the head level (module doc).
    follow: bool,
}

impl Qwen4MtpHead {
    /// Back to position 0 with the trunk's `reset`.
    pub(crate) fn reset(&mut self) {
        self.deferred.clear();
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

    /// `None` unless a depth is given: `Auto` resolves to
    /// `MtpDraftPolicy::AUTO_DEPTH` before this, in
    /// `RealForwardRunner::qwen4_open_mtp_head`. Errors when a depth is given
    /// and the install has no head, or a partial one.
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
                "a draft depth of {depth} (--speculative, `speculation` or \
                 TURBOSPARK_MTP_DRAFT) asks for speculative drafting, but this qwen4_exp \
                 install carries no multi-token-prediction head ({FC} is not in the resident \
                 index); graft one with `turbospark-model graft-mtp` (docs/QWEN4_EXP.md)"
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
        // `MAX_PREFILL_BATCH` rows each, for the batched prime
        // (`qwen4_mtp_prime_rows`); a single step uses row 0. About 1 MiB.
        let rows = |n: usize| context.new_output_buffer((MAX_PREFILL_BATCH * n.max(1) * 2) as u64);
        Ok(Some(Self {
            layer,
            depth,
            kv,
            qsa: Some(qsa),
            concat: rows(hc * 2 * hidden),
            h_norm: rows(hc * hidden),
            e_raw: rows(hidden),
            e_norm: rows(hidden),
            wide: rows(hc * hidden),
            deferred: Vec::new(),
            defer: std::env::var("TURBOSPARK_QWEN4_MTP_DEFER").as_deref() != Ok("0"),
            follow: std::env::var("TURBOSPARK_QWEN4_MTP_FOLLOW").as_deref() != Ok("0"),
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

    /// Drops head rows at `[position, covered)`, where `covered` counts the
    /// deferred rows past the KV cursor: deferred rows at or past `position`
    /// first, then the KV cursor and the QSA pooled blocks, as the trunk's
    /// rollback does. Deferred rows below `position` are kept, still owed.
    pub(crate) fn qwen4_mtp_rewind_to(&mut self, position: usize) -> Result<(), RealForwardError> {
        let head = self
            .real_qwen4
            .as_mut()
            .and_then(|q| q.mtp.as_mut())
            .ok_or_else(|| RealForwardError::Unsupported("no MTP head to rewind".to_string()))?;
        let cursor = head.kv.position();
        let covered = cursor + head.deferred.len();
        if position > covered {
            return Err(RealForwardError::Unsupported(format!(
                "MTP rewind target {position} is ahead of the head's cursor {cursor} ({} rows \
                 deferred)",
                head.deferred.len()
            )));
        }
        // Deferred rows sit at `cursor + i`, so only the tail past
        // `position` goes; none of them is in the KV yet.
        if position >= cursor {
            head.deferred.truncate(position - cursor);
            return Ok(());
        }
        head.deferred.clear();
        head.kv.rewind_by(cursor - position);
        head.qsa
            .as_mut()
            .expect("the head's QSA state is home between steps")
            .rewind_to_position(position);
        Ok(())
    }

    /// The round costs [`crate::EstimatedDepth`] weighs on this head: the
    /// matrix-unit table when the verify takes that pair (the default;
    /// `TURBOSPARK_QWEN4_VERIFY_MMA=0` is exact), the exact one otherwise,
    /// and the
    /// plain round by how this head keeps level through it.
    pub(crate) fn qwen4_depth_costs(&self) -> Option<crate::DepthCosts> {
        let qwen4 = self.real_qwen4.as_ref()?;
        let head = qwen4.mtp.as_ref()?;
        let plain = if head.defer {
            PLAIN_COST_DEFERRED
        } else {
            PLAIN_COST_EAGER
        };
        let round = match depth_costs_override() {
            Some(costs) => {
                foundation::engaged!("qwen4_depth_costs_tuned");
                costs.to_vec()
            }
            None if qwen4.verify_mma => DEPTH_COSTS_MMA.to_vec(),
            None => DEPTH_COSTS_EXACT.to_vec(),
        };
        crate::DepthCosts::new(plain, round)
    }

    /// Sets `TURBOSPARK_QWEN4_MTP_DEFER` for this runner: off, a plain
    /// round primes its head row in its own step. Bit-exact either way;
    /// the gate's reference and A/B runs. Writes any deferred rows first.
    #[doc(hidden)]
    pub fn set_qwen4_mtp_defer(&mut self, on: bool) -> Result<(), RealForwardError> {
        self.qwen4_mtp_catch_up()?;
        if let Some(head) = self.real_qwen4.as_mut().and_then(|q| q.mtp.as_mut()) {
            head.defer = on;
        }
        Ok(())
    }

    /// Head rows plain rounds have deferred and not yet written; `None`
    /// without an open head.
    #[doc(hidden)]
    pub fn qwen4_mtp_deferred_rows(&self) -> Option<usize> {
        let head = self.real_qwen4.as_ref()?.mtp.as_ref()?;
        Some(head.deferred.len())
    }

    /// Sets `TURBOSPARK_QWEN4_MTP_FOLLOW` for this runner: off, sequential
    /// trunk passes leave the head behind (the next turn re-prefills). For
    /// A/B runs.
    #[doc(hidden)]
    pub fn set_qwen4_mtp_follow(&mut self, on: bool) {
        if let Some(head) = self.real_qwen4.as_mut().and_then(|q| q.mtp.as_mut()) {
            head.follow = on;
        }
    }

    /// The rows the head covers: written, then deferred. `None` without an
    /// open head, or when it is not following sequential passes: switched
    /// off, or prefix reuse off (`set_prefix_reuse`), where every turn
    /// resets the head and a level one buys nothing.
    fn qwen4_mtp_follow_covered(&self) -> Option<usize> {
        let head = self.real_qwen4.as_ref()?.mtp.as_ref()?;
        (head.follow && self.prefix_reuse_enabled).then(|| head.kv.position() + head.deferred.len())
    }

    /// Called before a sequential trunk pass feeds `token` at `position`
    /// (`produce`, and a chunk's first token): when the head covers exactly
    /// `[0, position - 1)`, takes its row at `position - 1` the way a plain
    /// round does ([`Self::qwen4_mtp_plain_row`]: `wide_x` row 0, which holds
    /// the trunk's residual there until this pass, paired with `token`).
    /// A head already level (the speculative loop primes before its own
    /// `produce` calls) or further behind (nothing left to pair) is left
    /// alone; a head behind by more than one makes the next turn re-prefill.
    pub(crate) fn qwen4_mtp_follow(
        &mut self,
        token: i32,
        position: usize,
    ) -> Result<(), RealForwardError> {
        let Some(covered) = self.qwen4_mtp_follow_covered() else {
            return Ok(());
        };
        if position == 0 || covered + 1 != position {
            return Ok(());
        }
        foundation::engaged!("qwen4_mtp_follow");
        self.qwen4_mtp_plain_row(token, position - 1)
    }

    /// The chunked half of [`Self::qwen4_mtp_follow`]: takes the row before
    /// the chunk, writes every pending row, and answers whether the chunk can
    /// prime the head over its own rows (the head level at `start` and the
    /// default chunked driver, `qwen4_chunked_drafter_prefill`). `false`
    /// leaves the head where it is, as does the speculative prefill's kill
    /// switch `TURBOSPARK_MTP_CHUNKED_PREFILL=0` (the chunked prime is the
    /// same code).
    pub(crate) fn qwen4_mtp_follow_chunk(
        &mut self,
        first: i32,
        start: usize,
    ) -> Result<bool, RealForwardError> {
        if self.qwen4_mtp_follow_covered().is_none()
            || !self.qwen4_chunked_drafter_prefill()
            || std::env::var("TURBOSPARK_MTP_CHUNKED_PREFILL").as_deref() == Ok("0")
        {
            return Ok(false);
        }
        self.qwen4_mtp_follow(first, start)?;
        if self.qwen4_mtp_follow_covered() != Some(start) {
            return Ok(false);
        }
        // The chunk's prime starts at the KV cursor.
        self.qwen4_mtp_catch_up()?;
        Ok(true)
    }

    /// A plain round's head row at `position`: the trunk's `h` there, in
    /// `wide_x` row 0 until the round's `produce`, paired with `next_token`.
    /// Deferred (the default) it is copied to the host for
    /// [`Self::qwen4_mtp_catch_up`], which runs first when 16 rows are
    /// already pending; eager it is primed now. Call before the `produce`.
    pub(crate) fn qwen4_mtp_plain_row(
        &mut self,
        next_token: i32,
        position: usize,
    ) -> Result<(), RealForwardError> {
        let vocab = self.arch.vocab_size as usize;
        let defer = self
            .real_qwen4
            .as_ref()
            .and_then(|q| q.mtp.as_ref())
            .ok_or_else(|| RealForwardError::Unsupported("no MTP head state".to_string()))?
            .defer;
        if !defer {
            return self.qwen4_mtp_step(next_token, position, 0, None);
        }
        if (next_token as usize) >= vocab {
            return Err(RealForwardError::Unsupported(format!(
                "plain-round token id {next_token} outside vocab {vocab}"
            )));
        }
        let full = self
            .real_qwen4
            .as_ref()
            .and_then(|q| q.mtp.as_ref())
            .is_some_and(|h| h.deferred.len() >= MAX_PREFILL_BATCH);
        if full {
            self.qwen4_mtp_catch_up()?;
        }
        let width = self.qwen4_wide_row_bytes();
        let qwen4 = self.real_qwen4.as_mut().expect("checked above");
        let head = qwen4.mtp.as_mut().expect("checked above");
        let expected = head.kv.position() + head.deferred.len();
        if position != expected {
            return Err(RealForwardError::Unsupported(format!(
                "plain-round head row at position {position}, but the head covers [0, {}) with \
                 {} rows deferred",
                head.kv.position(),
                head.deferred.len()
            )));
        }
        // The previous pass has completed (every pass waits), so row 0 holds
        // the trunk's residual at `position`.
        let h = gpu::read_buffer_bytes(&qwen4.wide_x, 0, width);
        head.deferred.push(DeferredRow {
            h,
            token: next_token,
        });
        foundation::engaged!("qwen4_mtp_deferred_prime");
        Ok(())
    }

    /// Writes the head rows plain rounds deferred: each row's `h` back into
    /// `wide_x` rows `0..k` (16 at a time) and one batched prime over them
    /// (per-row steps under `TURBOSPARK_MTP_BATCHED_PRIME=0`), then the live
    /// row 0 restored, where the next draft step reads it. A no-op with
    /// nothing deferred or no head.
    pub(crate) fn qwen4_mtp_catch_up(&mut self) -> Result<(), RealForwardError> {
        let width = self.qwen4_wide_row_bytes();
        let Some(head) = self.real_qwen4.as_mut().and_then(|q| q.mtp.as_mut()) else {
            return Ok(());
        };
        if head.deferred.is_empty() {
            return Ok(());
        }
        let rows = std::mem::take(&mut head.deferred);
        let mut start = head.kv.position();
        let live =
            gpu::read_buffer_bytes(&self.real_qwen4.as_ref().expect("qwen4").wide_x, 0, width);
        for chunk in rows.chunks(MAX_PREFILL_BATCH) {
            let wide_x = &self.real_qwen4.as_ref().expect("qwen4").wide_x;
            for (t, row) in chunk.iter().enumerate() {
                gpu::write_buffer_bytes(wide_x, t * width, &row.h);
            }
            let tokens: Vec<i32> = chunk.iter().map(|r| r.token).collect();
            if self.mtp_batched_prime {
                self.qwen4_mtp_prime_rows(&tokens, start, None)?;
            } else {
                for (t, &token) in tokens.iter().enumerate() {
                    self.qwen4_mtp_step(token, start + t, t, None)?;
                }
            }
            start += chunk.len();
        }
        gpu::write_buffer_bytes(&self.real_qwen4.as_ref().expect("qwen4").wide_x, 0, &live);
        foundation::engaged!("qwen4_mtp_catch_up");
        Ok(())
    }

    /// Bytes of one `wide_x` row: `[hc][hidden]` halves.
    fn qwen4_wide_row_bytes(&self) -> usize {
        self.real_qwen4
            .as_ref()
            .map_or(0, |q| q.hc_count * self.arch.hidden_size as usize * 2)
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
                "no MTP head state; open the model with a draft depth (--speculative N \
                 --speculative-drafter mtp, or TURBOSPARK_MTP_DRAFT=N)"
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
        // A priming step stops here. The KV and QSA rows it exists for are
        // written by the attention block; everything after (inject, MoE,
        // mixer) only builds the head's output residual, and the next reader
        // of `wide_x` row 0 after a priming step is a trunk pass that
        // re-embeds it (`produce`, the verify) or a prime of a later row.
        if !with_logits {
            pass.commit_checked().map_err(gpu_err)?.wait();
            if let Some(l) = qwen4.qsa.first_nan_score_layer() {
                return Err(RealForwardError::Unsupported(format!(
                    "MTP head (layer {l}): QSA indexer produced a NaN block score"
                )));
            }
            return Ok(());
        }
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
    /// Primes the head over a completed chunked-prefill micro-batch of
    /// `tokens` at `start`: row `t` of `wide_x` holds `h` for `start + t`,
    /// paired with the token at `start + t + 1` (the next row's, or `after`
    /// for the last row). `after == None` ends the prompt: that row is not
    /// primed (the first draft step takes it) and is copied to row 0, where
    /// that step reads `h`, as the token walk leaves it.
    ///
    /// One command buffer for the micro-batch ([`Self::qwen4_mtp_prime_rows`]);
    /// `TURBOSPARK_MTP_BATCHED_PRIME=0` primes row by row through
    /// [`Self::qwen4_mtp_step`] instead, the reference the gate holds it to.
    pub(crate) fn qwen4_mtp_prime_micro_batch(
        &mut self,
        tokens: &[i32],
        start: usize,
        after: Option<i32>,
    ) -> Result<(), RealForwardError> {
        let m = tokens.len();
        let mut next: Vec<i32> = tokens.get(1..).unwrap_or_default().to_vec();
        next.extend(after);
        let copy_to_row0 = (after.is_none() && m > 1).then_some(m - 1);
        if self.mtp_batched_prime {
            foundation::engaged!("qwen4_mtp_batched_prime");
            return self.qwen4_mtp_prime_rows(&next, start, copy_to_row0);
        }
        // A priming step reads row `t` and writes no row of `wide_x`.
        for (t, &token) in next.iter().enumerate() {
            self.qwen4_mtp_step(token, start + t, t, None)?;
        }
        if let Some(row) = copy_to_row0 {
            let pass = self.context.begin_pass_labeled("mtp last prompt row");
            self.encode_qwen4_wide_row_to_row0(&pass, row)?;
            pass.commit_checked().map_err(RealForwardError::Gpu)?.wait();
        }
        Ok(())
    }

    fn encode_qwen4_wide_row_to_row0(
        &mut self,
        pass: &gpu::PassEncoder,
        row: usize,
    ) -> Result<(), RealForwardError> {
        let qwen4 = self.real_qwen4.as_ref().expect("qwen4 state");
        let wide = (qwen4.hc_count * self.arch.hidden_size as usize) as u32;
        gpu::encode_dflash_copy_rows(
            &mut self.context,
            pass,
            (&qwen4.wide_x, row as u64 * u64::from(wide) * 2),
            (&qwen4.wide_x, 0),
            1,
            wide,
            wide,
        )
        .map_err(RealForwardError::Gpu)
    }

    /// [`Self::qwen4_mtp_step`] without logits over `next_tokens.len()` rows
    /// at once: row `t` of `wide_x` holds `h` for `start + t` and
    /// `next_tokens[t]` is the token at `start + t + 1`. Writes the head's
    /// KV and QSA rows `[start, start + k)`, then copies row `copy_to_row0`
    /// of `wide_x` to row 0 when asked; no other row of `wide_x` is written.
    ///
    /// The same kernels as the step, per row, except that `fc`, the attention
    /// hyper-connection and the q/k/v/indexer projections run as M-row
    /// GEMMs (`encode_gemm_any`, bit-exact against the step's GEMVs; the
    /// matrix-unit Q8_0 GEMM is never used here). The rows still enter the
    /// attention block one at a time in increasing position, which is what
    /// keeps the QSA pooled blocks equal to the step's.
    pub(crate) fn qwen4_mtp_prime_rows(
        &mut self,
        next_tokens: &[i32],
        start: usize,
        copy_to_row0: Option<usize>,
    ) -> Result<(), RealForwardError> {
        let k = next_tokens.len();
        let vocab = self.arch.vocab_size as usize;
        if k > MAX_PREFILL_BATCH || copy_to_row0.is_some_and(|r| r >= MAX_PREFILL_BATCH) {
            return Err(RealForwardError::Unsupported(format!(
                "MTP batched prime of {k} rows (row-0 copy {copy_to_row0:?}) does not fit \
                 wide_x's {MAX_PREFILL_BATCH} rows"
            )));
        }
        if let Some(&bad) = next_tokens.iter().find(|&&t| (t as usize) >= vocab) {
            return Err(RealForwardError::Unsupported(format!(
                "prime token id {bad} outside vocab {vocab}"
            )));
        }
        let qwen4 = self
            .real_qwen4
            .as_mut()
            .ok_or_else(|| RealForwardError::Unsupported("not a qwen4_exp install".to_string()))?;
        let mut head = qwen4.mtp.take().ok_or_else(|| {
            RealForwardError::Unsupported("no MTP head state to prime".to_string())
        })?;
        let cursor = head.kv.position();
        if start != cursor {
            qwen4.mtp = Some(head);
            return Err(RealForwardError::Unsupported(format!(
                "MTP batched prime at position {start} but the head's KV covers [0, {cursor})"
            )));
        }
        let mut head_qsa = head.qsa.take().expect("the head's QSA state is home");
        std::mem::swap(&mut qwen4.qsa, &mut head_qsa);
        qwen4.qsa.clear_selection_errors();
        let result = self.qwen4_mtp_encode_prime_rows(&head, next_tokens, start, copy_to_row0);
        let qwen4 = self.real_qwen4.as_mut().expect("checked above");
        std::mem::swap(&mut qwen4.qsa, &mut head_qsa);
        head.qsa = Some(head_qsa);
        if result.is_ok() {
            head.kv.advance_by(k);
        }
        qwen4.mtp = Some(head);
        result
    }

    /// The encode half of [`Self::qwen4_mtp_prime_rows`], run while the
    /// head's QSA state is swapped in. One pass, waited before returning.
    fn qwen4_mtp_encode_prime_rows(
        &mut self,
        head: &Qwen4MtpHead,
        next_tokens: &[i32],
        start: usize,
        copy_to_row0: Option<usize>,
    ) -> Result<(), RealForwardError> {
        let arch = self.arch.clone();
        let hidden = arch.hidden_size as usize;
        let vocab = arch.vocab_size as usize;
        let k = next_tokens.len();
        let gpu_err = RealForwardError::Gpu;
        let embed_name = "language_model.model.embed_tokens.weight";

        let pass = self.context.begin_pass_labeled("mtp batched prime");
        let (context, weights, index, scratch, qwen4) = (
            &mut self.context,
            &self.weights,
            &self.index,
            &self.scratch,
            self.real_qwen4.as_mut().expect("checked by the caller"),
        );
        let hc = qwen4.hc_count;
        let wide_dim = hc * hidden;
        let centered = qwen4.norms_centered;
        let wide_row = |t: usize| (t * wide_dim * 2) as u64;
        let row = |t: usize| (t * hidden * 2) as u64;

        if k > 0 {
            // fc's input per row, built exactly as a step builds row 0's.
            let w_h = norm_view(weights, index, NORM_HIDDEN, wide_dim)?;
            let w_e = norm_view(weights, index, NORM_EMBEDDING, hidden)?;
            for (t, &token) in next_tokens.iter().enumerate() {
                rms_norm_grouped(
                    centered,
                    context,
                    &pass,
                    (&qwen4.wide_x, wide_row(t)),
                    w_h,
                    (&head.h_norm, wide_row(t)),
                    1,
                    wide_dim as u32,
                    RMS_EPS,
                )
                .map_err(gpu_err)?;
                encode_embed_any(
                    context,
                    &pass,
                    weights,
                    index,
                    embed_name,
                    (&head.e_raw, row(t)),
                    token as u32,
                    hidden as u32,
                    vocab,
                    1.0,
                )?;
                rms_norm_grouped(
                    centered,
                    context,
                    &pass,
                    (&head.e_raw, row(t)),
                    w_e,
                    (&head.e_norm, row(t)),
                    1,
                    hidden as u32,
                    RMS_EPS,
                )
                .map_err(gpu_err)?;
                let concat_row = (t * hc * 2 * hidden * 2) as u64;
                gpu::encode_copy_rows_fp16_strided(
                    context,
                    &pass,
                    (&head.e_norm, row(t)),
                    (&head.concat, concat_row),
                    hc as u32,
                    hidden as u32,
                    0,
                    2 * hidden as u32,
                )
                .map_err(gpu_err)?;
                gpu::encode_copy_rows_fp16_strided(
                    context,
                    &pass,
                    (&head.h_norm, wide_row(t)),
                    (&head.concat, concat_row + (hidden * 2) as u64),
                    hc as u32,
                    hidden as u32,
                    hidden as u32,
                    2 * hidden as u32,
                )
                .map_err(gpu_err)?;
            }
            // fc over every (row, stream) pair: `k * hc` rows of `concat`
            // into `k * hc` hidden-wide rows of `wide`, which is the
            // `[rows][hc * hidden]` layout the hyper-connection reads.
            let pairs = k * hc;
            let mut first = 0;
            while first < pairs {
                let n = (pairs - first).min(gpu::MAX_BATCH_ROWS);
                encode_gemm_any(
                    context,
                    &pass,
                    weights,
                    index,
                    FC,
                    hidden,
                    2 * hidden,
                    (&head.concat, (first * 2 * hidden * 2) as u64),
                    (&head.wide, (first * hidden * 2) as u64),
                    n,
                )?;
                first += n;
            }

            if qwen4.batched_gemv.is_none() {
                qwen4.batched_gemv = Some(BatchedGemvScratch::new(context, &arch, qwen4));
            }
            // Held outside `qwen4` so the attention block can take `qwen4`
            // mutably; put back on every path.
            let mut rows = qwen4.batched_gemv.take().expect("allocated above");
            rows.q8_mma = false;
            let result = encode_head_attention_rows(
                context, &pass, weights, index, &arch, qwen4, scratch, head, &rows, start, k,
            );
            qwen4.batched_gemv = Some(rows);
            result?;
        }
        if let Some(r) = copy_to_row0 {
            // After every read of row 0 above.
            gpu::encode_dflash_copy_rows(
                context,
                &pass,
                (&qwen4.wide_x, wide_row(r)),
                (&qwen4.wide_x, 0),
                1,
                wide_dim as u32,
                wide_dim as u32,
            )
            .map_err(gpu_err)?;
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

/// The head layer's attention half over `k` primed rows of `head.wide`:
/// the hyper-connection and input projections once over the rows, then each
/// row's attention block (KV write, QSA raw key and pooling) in increasing
/// position. The output projection and everything after it are skipped, as
/// a priming step skips them.
#[allow(clippy::too_many_arguments)]
fn encode_head_attention_rows(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    weights: &gpu::ResidentGpuWeights,
    index: &model_io::ResidentIndex,
    arch: &model_io::ArchConfig,
    qwen4: &mut super::state::RealQwen4State,
    scratch: &crate::real_forward_types::DecodeScratch,
    head: &Qwen4MtpHead,
    rows: &BatchedGemvScratch,
    start: usize,
    k: usize,
) -> Result<(), RealForwardError> {
    let hidden = rows.widths.hidden;
    let hc_inject = qwen4.hc_inject.clone();
    encode_hyper_connection_rows(
        context,
        pass,
        weights,
        index,
        qwen4,
        (&head.wide, 0),
        &layer_tensor(head.layer, "attn_hyper_connection"),
        hidden,
        (&rows.normed, 0),
        (&hc_inject, 0),
        k,
        HcRows {
            normed: &rows.hc_normed,
            low: &rows.hc_low,
            up: &rows.hc_up,
            q8_mma: false,
        },
    )?;
    encode_attention_in_proj_batched(context, pass, weights, index, rows, head.layer, k)?;
    for t in 0..k {
        encode_full_attention_block(
            context,
            pass,
            weights,
            index,
            arch,
            qwen4,
            (&rows.normed, BatchedGemvScratch::row(t, hidden)),
            scratch,
            &head.kv,
            head.layer,
            start + t,
            RopePosition::Sequential,
            Some(&PreProjected { rows, t }),
        )?;
    }
    Ok(())
}

impl RealForwardRunner {
    /// Builds the head the open's `policy` asks for, after the trunk state.
    ///
    /// A named depth (`Fixed`) must be served: every failure is the open's
    /// error, as before. `Auto` (no depth named, the default) builds at
    /// [`crate::families::qwen::MtpDraftPolicy::AUTO_DEPTH`] when the
    /// install carries a head, by user decision (docs/QWEN4_EXP.md,
    /// 2026-12-09), and NEVER fails the open: a head this runner cannot
    /// serve (a vision tower, expert residency other than streamed, a head
    /// that does not build or attach) leaves it closed and records why in
    /// `mtp_declined`, which `speculation_blocker` reports. A headless
    /// install under `Auto` builds nothing and records nothing.
    pub(crate) fn qwen4_open_mtp_head(
        &mut self,
        dir: &std::path::Path,
        max_context: usize,
        policy: crate::families::qwen::MtpDraftPolicy,
        max_layout_bytes: u64,
    ) -> Result<(), RealForwardError> {
        use crate::families::qwen::MtpDraftPolicy;
        let auto = policy == MtpDraftPolicy::Auto;
        let policy = if auto {
            if !install_has_qwen4_mtp_head(&self.index) {
                return Ok(());
            }
            if let Some(why) = self.qwen4_auto_mtp_blocker() {
                self.real_qwen4.as_mut().expect("built above").mtp_declined = Some(why);
                return Ok(());
            }
            MtpDraftPolicy::Fixed(MtpDraftPolicy::AUTO_DEPTH)
        } else {
            policy
        };
        let built = Qwen4MtpHead::build(
            &mut self.context,
            &self.index,
            &self.arch,
            max_context,
            policy,
        )
        .and_then(|head| match head {
            // The attach pushes onto the runner's expert vectors only after
            // every check and allocation passed, so a failure here leaves the
            // trunk exactly as it was and the head is dropped with it.
            Some(head) => self
                .qwen4_attach_mtp_experts(dir, max_layout_bytes)
                .map(|()| Some(head)),
            None => Ok(None),
        });
        let qwen4 = self.real_qwen4.as_mut().expect("built above");
        match built {
            Ok(head) => qwen4.mtp = head,
            Err(e) if auto => {
                qwen4.mtp_declined = Some(format!(
                    "auto left the qwen4_exp multi-token-prediction head closed: {e}"
                ));
            }
            Err(e) => return Err(e),
        }
        Ok(())
    }

    /// Why `Auto` must not open this runner's head, checked before building
    /// it. The named-depth paths refuse the same conditions by name: the
    /// vision arm at `resolve_speculation`, the residency one at the attach.
    fn qwen4_auto_mtp_blocker(&self) -> Option<String> {
        if self.arch.vision.is_active() {
            return crate::families::qwen::MtpState::speculation_blocker(
                &self.index,
                &self.arch,
                true,
            );
        }
        qwen4_auto_residency_blocker(self.resolved_residency)
    }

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
                "the qwen4_exp MTP head streams its experts, and this runner resolved {} \
                 expert residency; open with --expert-residency streamed \
                 (`expertResidency` on the C ABI, TURBOSPARK_EXPERT_RESIDENCY=streamed)",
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

/// The head's KV and QSA indexer state over rows `[0, cursor)`, as raw
/// bytes ([`RealForwardRunner::qwen4_mtp_state`]).
#[doc(hidden)]
#[derive(PartialEq, Eq)]
pub struct Qwen4MtpState {
    pub cursor: usize,
    /// Per position, the K row then the V row.
    pub kv: Vec<u8>,
    /// Per position, the QSA raw (un-normed, un-roped) indexer key.
    pub raw_keys: Vec<u8>,
    pub pooled_blocks: usize,
    /// The pooled, normed and roped blocks `[0, pooled_blocks)`.
    pub pooled: Vec<u8>,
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

    /// The head's persistent state as bytes, `None` without an open head:
    /// what two priming paths must leave identical.
    #[doc(hidden)]
    pub fn qwen4_mtp_state(&self) -> Option<Qwen4MtpState> {
        let head = self.real_qwen4.as_ref()?.mtp.as_ref()?;
        let qsa = head.qsa.as_ref()?;
        let layer = head.layer;
        let cursor = head.kv.position();
        let (mut kv, mut raw_keys) = (Vec::new(), Vec::new());
        for p in 0..cursor {
            let (k, k_off) = head.kv.k_slot(layer, p);
            kv.extend(gpu::read_buffer_bytes(k, k_off, head.kv.k_stride(layer)));
            let (v, v_off) = head.kv.v_slot(layer, p);
            kv.extend(gpu::read_buffer_bytes(v, v_off, head.kv.v_stride(layer)));
            let (r, r_off) = qsa.raw_key_slot(layer, p);
            raw_keys.extend(gpu::read_buffer_bytes(r, r_off, qsa.raw_stride(layer)));
        }
        let pooled_blocks = qsa.pooled_block_count(layer);
        let pooled = gpu::read_buffer_bytes(
            qsa.pooled_blocks_buffer(layer),
            0,
            pooled_blocks * qsa.pooled_stride(),
        );
        Some(Qwen4MtpState {
            cursor,
            kv,
            raw_keys,
            pooled_blocks,
            pooled,
        })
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

#[cfg(test)]
mod budget_tests {
    /// `model_io::qwen4_mtp_budget` prices the head's scratch, the verify's
    /// all-rows buffers and the per-row PLE tail from copies of these
    /// constants (that crate cannot see this one). A moved constant here
    /// must move there, or the memory checks price a different allocation.
    #[test]
    fn qwen4_mtp_budget_mirrors_the_runtime() {
        assert_eq!(
            model_io::QWEN4_MTP_SCRATCH_ROWS,
            crate::real_forward_types::MAX_PREFILL_BATCH as u64
        );
        assert_eq!(
            model_io::QWEN4_PLE_CONV_HISTORY,
            super::super::state::PLE_CONV_HISTORY as u64
        );
    }
}
