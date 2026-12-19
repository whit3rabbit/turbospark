//! `mistral_large5`'s multi-token-prediction head: one single-stream layer
//! (NoPE attention with its own indexer, then a latent MoE with experts of
//! its own) that drafts the token two places on from a trunk hidden row and
//! the token after it. Transcribed from jundot/omlx#6567 `mtp.py`.
//!
//! ```text
//! x    = eagle_linear(norm_e(embed(t[i+1])) ++ norm_h(h[i]))
//! r    = x + mqa(input_layernorm(x))
//! out  = norm(r + moe(post_attention_layernorm(r), shortcut_norm(x)))
//! t[i+2] ~ lm_head(out)                          # the trunk's lm_head
//! ```
//!
//! `h[i]` is the trunk's row AFTER its final norm. A second draft has no
//! trunk row to read and takes `out` in its place.
//!
//! **A row costs almost nothing to cache.** What later rows read of row `i` is
//! its K, V and indexer key, all from `x`: no attention and no experts
//! ([`encode_mqa_cache`]). So the cache holds only rows made from the trunk's
//! `h`. A drafted row writes past the cursor and never moves it, and once the
//! trunk has verified it the row is written again from the real `h`. The
//! trunk's last rows wait in [`Mistral5Mtp::h`] until the token after the
//! newest is known, which is when the next pass of either kind starts; that
//! pass caches them first ([`Mistral5Mtp::owed`]). Plain decode keeps the head
//! level the same way, so a turn can continue from it.
//!
//! A verify is the chunk driver over the confirmed token and the drafts
//! (`prefill.rs`), bit-identical to decoding them. It keeps the recurrent
//! state after each row, so dropping the rejected ones is a buffer swap.

use std::path::Path;

use foundation::LogitValue;
use model_io::{ArchConfig, ResidentIndex};

use super::mixer::encode_mqa_cache;
use super::prefill::blocks;
use super::state::{
    check_matrix, check_moe, check_mqa, layer_offsets, new_gdp_state, read_router_biases, Carry,
    GdpState, BLOCK_ROWS,
};
use super::{ffn, mixer, LayerEncoder, RealMistral5State, EMBED};
use crate::families::qwen::MtpDraftPolicy;
use crate::real_forward::{RealForwardError, RealForwardRunner};
use crate::real_forward_dispatch::encode_embed_any;
use crate::real_forward_utils::norm_view;

const PREFIX: &str = "language_model.mtp.";
const EAGLE: &str = "language_model.mtp.eagle_linear.weight";

pub(super) fn head_tensor(suffix: &str) -> String {
    format!("{PREFIX}layers.0.{suffix}")
}

pub(crate) fn install_has_mistral5_mtp_head(index: &ResidentIndex) -> bool {
    index.entries.contains_key(EAGLE)
}

const HEADLESS_BLOCKER: &str =
    "this mistral_large5 install carries no multi-token-prediction head; pull the model again \
     to add it (docs/MTP.md)";

/// Why an install with a head decodes plainly unless asked. A verify of two
/// tokens reads both tokens' experts, so drafting only wins at a high
/// acceptance rate (`docs/SPEEDUP_PLAYBOOK.md`, "Mistral 5 MTP").
const OPT_IN_BLOCKER: &str =
    "mistral_large5 drafts with its multi-token-prediction head only when asked: expert reads \
     make a round cost nearly as much as the tokens it can save. Name a depth \
     (--speculative 1 --speculative-drafter mtp, or TURBOSPARK_MTP_DRAFT=1)";

/// A round at depth 1 and 2 in plain decode steps, so an adaptive run can drop
/// to plain decode. Read off the 2026-12-19 runs in `docs/MTP.md`: 16 expert
/// slots, streamed, on battery. Depth 3 was not run, so adaptive stops at 2.
const DEPTH_COSTS: [f64; 2] = [1.8, 2.5];

/// Why an open that built no head cannot draft.
pub(crate) fn closed_head_blocker(index: &ResidentIndex) -> Option<String> {
    let has_head = install_has_mistral5_mtp_head(index);
    Some(
        if has_head {
            OPT_IN_BLOCKER
        } else {
            HEADLESS_BLOCKER
        }
        .to_string(),
    )
}

/// The trunk rows held in [`Mistral5Mtp::h`].
struct TrunkRows {
    /// The first row's position.
    first: usize,
    /// The token after each row but the last, whose next token is not known.
    next: Vec<i32>,
}

/// Rows of `h` the head has yet to cache, with the token after each.
pub(super) struct Owed {
    /// The first row's position, and its row of `h`.
    position: usize,
    row: usize,
    tokens: Vec<i32>,
}

/// A verify whose rejected rows the caller has not yet named.
struct Verify {
    base: usize,
    feed: Vec<i32>,
}

pub(crate) struct Mistral5Mtp {
    /// The trunk's `num_layers`.
    layer: usize,
    depth: usize,
    max_context: usize,
    /// One layer, at index `layer`. Its cursor counts rows made from `h`.
    kv: gpu::KvCacheManager,
    carry: Carry,
    /// `[BLOCK_ROWS][hidden]`, the trunk's newest rows after its final norm.
    pub(super) h: gpu::MetalBuffer,
    trunk: Option<TrunkRows>,
    /// The last draft's output, and the position whose `h` it stands in for.
    own: gpu::MetalBuffer,
    chained: Option<usize>,
    /// `[BLOCK_ROWS]` rows each: embeddings, the two normed halves side by
    /// side, and `eagle_linear`'s output.
    embedded: gpu::MetalBuffer,
    pairs: gpu::MetalBuffer,
    x: gpu::MetalBuffer,
    /// `[depth + 1][vocab]`.
    pub(super) verify_logits: gpu::MetalBuffer,
    /// The recurrent state after each verify row but the last, per layer.
    pub(super) captured: Vec<Vec<Option<GdpState>>>,
    verify: Option<Verify>,
}

impl Mistral5Mtp {
    pub(super) fn reset(&mut self) {
        self.kv.reset();
        self.trunk = None;
        self.chained = None;
        self.verify = None;
    }

    /// The rows to cache, through `position`, now that `token` is known to
    /// follow it. `None` when `h` does not end at `position`.
    fn owed(&self, token: i32, position: usize) -> Option<Owed> {
        let trunk = self.trunk.as_ref()?;
        let cursor = self.kv.position();
        if position != trunk.first + trunk.next.len() || !(trunk.first..=position).contains(&cursor)
        {
            return None;
        }
        let row = cursor - trunk.first;
        let mut tokens = trunk.next[row..].to_vec();
        tokens.push(token);
        Some(Owed {
            position: cursor,
            row,
            tokens,
        })
    }

    /// [`Self::owed`] for a trunk pass that starts with `token` at `position`.
    pub(super) fn owed_before(&self, token: i32, position: usize) -> Option<Owed> {
        self.owed(token, position.checked_sub(1)?)
    }

    /// Whether `owed` leaves no uncached row before `position`.
    pub(super) fn level_at(&self, owed: Option<&Owed>, position: usize) -> bool {
        self.kv.position() + owed.map_or(0, |o| o.tokens.len()) == position
    }

    /// Books a finished trunk pass: `owed` is cached, as are `primed` of the
    /// pass's own rows, and `h` now starts at `first`.
    pub(super) fn trunk_ran(
        &mut self,
        owed: Option<Owed>,
        primed: usize,
        first: usize,
        next: Vec<i32>,
    ) {
        self.kv
            .advance_by(owed.map_or(0, |o| o.tokens.len()) + primed);
        self.trunk = Some(TrunkRows { first, next });
        self.chained = None;
    }

    /// Books a finished verify, which leaves `h` unusable until it settles.
    pub(super) fn verify_ran(&mut self, owed: Option<Owed>, base: usize, feed: &[i32]) {
        self.kv.advance_by(owed.map_or(0, |o| o.tokens.len()));
        self.trunk = None;
        self.chained = None;
        self.verify = Some(Verify {
            base,
            feed: feed.to_vec(),
        });
    }

    fn build(
        context: &gpu::MetalContext,
        arch: &ArchConfig,
        gdp: gpu::GdpShape,
        max_context: usize,
        depth: usize,
    ) -> Result<Self, RealForwardError> {
        // The trunk's layers as placeholders, which the manager gives a page.
        let layer = arch.num_layers as usize;
        let head = model_io::qwen4_mtp_head_arch(arch);
        let kv =
            gpu::KvCacheManager::new(context.device(), &head, max_context, false, None, 1, None)
                .map_err(RealForwardError::Gpu)?;
        let halfs = |n: usize| context.new_output_buffer((n * 2) as u64);
        let hidden = arch.hidden_size as usize;
        Ok(Self {
            layer,
            depth,
            max_context,
            kv,
            carry: Carry::new(context, arch, 1),
            h: halfs(BLOCK_ROWS * hidden),
            trunk: None,
            own: halfs(hidden),
            chained: None,
            embedded: halfs(BLOCK_ROWS * hidden),
            pairs: halfs(BLOCK_ROWS * 2 * hidden),
            x: halfs(BLOCK_ROWS * hidden),
            verify_logits: halfs((depth + 1) * arch.vocab_size as usize),
            captured: (0..depth)
                .map(|_| new_gdp_state(context, arch, gdp))
                .collect(),
            verify: None,
        })
    }
}

/// Fails at open, not at the first draft.
fn validate(
    weights: &gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    arch: &ArchConfig,
) -> Result<(), RealForwardError> {
    let hidden = arch.hidden_size as usize;
    check_matrix(index, EAGLE, hidden, 2 * hidden)?;
    for norm in [
        "norm_e.weight",
        "norm_h.weight",
        "norm.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
    ] {
        norm_view(weights, index, &format!("{PREFIX}{norm}"), hidden)?;
    }
    check_mqa(weights, index, arch, &|suffix| head_tensor(suffix))?;
    check_moe(weights, index, arch, &|suffix| head_tensor(suffix))
}

/// `x` and, normed, `mixer_x` for `enc.rows` consecutive rows: row `r` pairs
/// `tokens[r]` with `h`'s row `r`.
fn encode_inputs(
    enc: &mut LayerEncoder<'_>,
    mtp: &Mistral5Mtp,
    (h, h_offset): (&gpu::MetalBuffer, u64),
    tokens: &[i32],
) -> Result<(), RealForwardError> {
    let (state, hidden) = (enc.state, enc.hidden);
    let row_bytes = (hidden * 2) as u64;
    let norm_e = enc.bf16("language_model.mtp.norm_e.weight", hidden)?;
    let norm_h = enc.bf16("language_model.mtp.norm_h.weight", hidden)?;
    for (row, &token) in tokens.iter().enumerate() {
        let at = row as u64 * row_bytes;
        encode_embed_any(
            enc.context,
            enc.pass,
            enc.weights,
            enc.index,
            EMBED,
            (&mtp.embedded, at),
            token as u32,
            hidden as u32,
            enc.arch.vocab_size as usize,
            1.0,
        )?;
        // The embedding is the FIRST half of the pair.
        for (x, norm, out) in [
            ((&mtp.embedded, at), norm_e, 2 * at),
            ((h, h_offset + at), norm_h, 2 * at + row_bytes),
        ] {
            gpu::encode_rms_norm_bf16w(
                enc.context,
                enc.pass,
                x,
                norm,
                (&mtp.pairs, out),
                hidden as u32,
                state.rms_eps,
            )
            .map_err(RealForwardError::Gpu)?;
        }
    }
    enc.gemv(EAGLE, (hidden, 2 * hidden), &mtp.pairs, &mtp.x)?;
    let norm = head_tensor("input_layernorm.weight");
    encode_rows_norm(enc, &mtp.x, &norm, &state.mixer_x)
}

/// RMSNorm of each row alone.
fn encode_rows_norm(
    enc: &mut LayerEncoder<'_>,
    x: &gpu::MetalBuffer,
    norm: &str,
    out: &gpu::MetalBuffer,
) -> Result<(), RealForwardError> {
    let norm = enc.bf16(norm, enc.hidden)?;
    gpu::encode_rms_norm_bf16w_perhead(
        enc.context,
        enc.pass,
        (x, 0),
        norm,
        (out, 0),
        enc.rows as u32,
        enc.hidden as u32,
        enc.state.rms_eps,
    )
    .map_err(RealForwardError::Gpu)
}

fn encode_add(
    enc: &mut LayerEncoder<'_>,
    x: &gpu::MetalBuffer,
    delta: &gpu::MetalBuffer,
) -> Result<(), RealForwardError> {
    gpu::encode_residual_add(enc.context, enc.pass, (x, 0), (delta, 0), enc.hidden as u32)
        .map_err(RealForwardError::Gpu)
}

impl RealForwardRunner {
    fn mistral5_head_encoder<'a>(
        &'a mut self,
        state: &'a RealMistral5State,
        mtp: &'a Mistral5Mtp,
        pass: &'a gpu::PassEncoder,
        rows: usize,
    ) -> LayerEncoder<'a> {
        let mut enc = self.mistral5_encoder(state, &mtp.carry, pass, mtp.layer, 0, rows);
        enc.kv = &mtp.kv;
        enc
    }

    /// Caches the head's rows from `position` on: `h`'s rows from `h_row`,
    /// each followed by its token of `tokens`.
    pub(super) fn encode_mistral5_head_rows(
        &mut self,
        state: &RealMistral5State,
        mtp: &Mistral5Mtp,
        pass: &gpu::PassEncoder,
        (position, h_row): (usize, usize),
        tokens: &[i32],
    ) -> Result<(), RealForwardError> {
        let row_bytes = self.arch.hidden_size as usize * 2;
        for (first, count) in blocks(tokens.len()) {
            let mut enc = self.mistral5_head_encoder(state, mtp, pass, count);
            let h = (&mtp.h, ((h_row + first) * row_bytes) as u64);
            encode_inputs(&mut enc, mtp, h, &tokens[first..first + count])?;
            encode_mqa_cache(&mut enc, position + first)?;
        }
        Ok(())
    }

    /// What a trunk pass caches before it overwrites `h`.
    pub(super) fn encode_mistral5_owed(
        &mut self,
        state: &RealMistral5State,
        pass: &gpu::PassEncoder,
        owed: Option<&Owed>,
    ) -> Result<(), RealForwardError> {
        let (Some(mtp), Some(owed)) = (state.mtp.as_deref(), owed) else {
            return Ok(());
        };
        let at = (owed.position, owed.row);
        self.encode_mistral5_head_rows(state, mtp, pass, at, &owed.tokens)
    }

    pub(crate) fn mistral5_mtp(&self) -> Option<&Mistral5Mtp> {
        self.real_mistral5.as_ref()?.mtp.as_deref()
    }

    pub(crate) fn mistral5_mtp_depth(&self) -> usize {
        self.mistral5_mtp().map_or(0, |m| m.depth)
    }

    pub(crate) fn mistral5_depth_costs(&self) -> Option<crate::DepthCosts> {
        self.mistral5_mtp()?;
        // A plain round caches the head's row in the trunk's own pass.
        crate::DepthCosts::new(1.0, DEPTH_COSTS.to_vec())
    }

    /// Rows `[0, n)` the head's cache covers.
    pub(crate) fn mistral5_mtp_kv_position(&self) -> usize {
        self.mistral5_mtp().map_or(0, |m| m.kv.position())
    }

    /// Whether the next trunk pass, at `position`, finds the head level.
    pub(crate) fn mistral5_mtp_continues_at(&self, position: usize) -> bool {
        // The token's value does not matter to the answer.
        self.mistral5_mtp()
            .is_some_and(|m| m.owed_before(0, position).is_some())
    }

    /// One draft: the token two after `position`, from the trunk's row there
    /// (or the last draft's, when it stands in for that row) and
    /// `next_token`, the token after it.
    pub(crate) fn mistral5_mtp_step(
        &mut self,
        next_token: i32,
        position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let refuse = |what: String| Err(RealForwardError::Unsupported(what));
        let vocab = self.arch.vocab_size as usize;
        if usize::try_from(next_token).map_or(true, |t| t >= vocab) || logits.len() != vocab {
            return refuse(format!(
                "draft from token {next_token} into {} logits; the vocabulary is {vocab}",
                logits.len()
            ));
        }
        let mut state = self.real_mistral5.take().expect("mistral5 state present");
        let Some(mut mtp) = state.mtp.take() else {
            self.real_mistral5 = Some(state);
            return refuse("no MTP head is open".to_string());
        };
        let owed = mtp.owed(next_token, position);
        let chained = mtp.chained.take() == Some(position);
        let result = if position >= mtp.max_context {
            refuse(format!("draft at {position} is past the context window"))
        } else if owed.is_none() && !chained {
            refuse(format!(
                "draft at position {position}: the head holds neither the trunk's row there nor \
                 a draft standing in for it (its cache covers {} rows)",
                mtp.kv.position()
            ))
        } else {
            self.mistral5_mtp_step_inner(&state, &mtp, owed.as_ref(), next_token, position)
        };
        if result.is_ok() {
            mtp.kv.advance_by(owed.map_or(0, |o| o.tokens.len()));
            mtp.chained = Some(position + 1);
            gpu::read_buffer_f16_into(&self.scratch.logits, 0, logits);
        }
        state.mtp = Some(mtp);
        self.real_mistral5 = Some(state);
        result
    }

    fn mistral5_mtp_step_inner(
        &mut self,
        state: &RealMistral5State,
        mtp: &Mistral5Mtp,
        owed: Option<&Owed>,
        next_token: i32,
        position: usize,
    ) -> Result<(), RealForwardError> {
        foundation::engaged!("mistral5_mtp_draft");
        let pass = self.context.begin_pass_labeled("draft router");
        let source = match owed {
            Some(owed) => {
                // The newest row drafts; its own K and V are written with it.
                let before = owed.tokens.len() - 1;
                let at = (owed.position, owed.row);
                self.encode_mistral5_head_rows(state, mtp, &pass, at, &owed.tokens[..before])?;
                let row = owed.row + before;
                (&mtp.h, (row * self.arch.hidden_size as usize * 2) as u64)
            }
            None => (&mtp.own, 0),
        };
        let mut enc = self.mistral5_head_encoder(state, mtp, &pass, 1);
        encode_inputs(&mut enc, mtp, source, &[next_token])?;
        // Routed on the layer's input, before attention adds to it.
        let shortcut_norm = head_tensor("mlp.shortcut_norm.weight");
        encode_rows_norm(&mut enc, &mtp.x, &shortcut_norm, &state.shortcut_x)?;
        ffn::encode_router(&mut enc)?;
        pass.commit_checked().map_err(RealForwardError::Gpu)?.wait();

        let pass = self.context.begin_pass_labeled("draft mixer");
        let mut enc = self.mistral5_head_encoder(state, mtp, &pass, 1);
        mixer::encode_mqa(&mut enc, position)?;
        encode_add(&mut enc, &mtp.x, &mtp.carry.update)?;
        let ffn_norm = head_tensor("post_attention_layernorm.weight");
        encode_rows_norm(&mut enc, &mtp.x, &ffn_norm, &state.ffn_x)?;
        ffn::encode_shared_expert(&mut enc)?;
        // Waits on every way out: an early return would hand the caller
        // scratch this pass still writes.
        let committed = pass.commit_checked().map_err(RealForwardError::Gpu)?;
        let _mixer = committed.waiting_on_drop();

        let blob_layer = self.arch.routed_layers().len();
        let streamer = self.streamers[mtp.layer]
            .as_mut()
            .expect("an open head has a streamer");
        let slots = ffn::select_experts(
            state,
            &mtp.carry.router_logits,
            &self.arch,
            streamer,
            // The histogram has the trunk's layers.
            &mut None,
            &mut self.phases,
            &self.scratch,
            blob_layer,
        )?;

        let pass = self.context.begin_pass_labeled("draft routed cb (head)");
        let blobs: Vec<(&gpu::MetalBuffer, u64)> = slots
            .iter()
            .map(|&slot| (&self.slot_buffers[mtp.layer][slot], 0))
            .collect();
        let routed = self
            .routed_blobs
            .as_ref()
            .expect("a mistral_large5 install has a routed-blob buffer");
        // Field by field: the blobs above borrow `self.slot_buffers`.
        let mut enc = LayerEncoder {
            context: &mut self.context,
            pass: &pass,
            weights: &self.weights,
            index: &self.index,
            arch: &self.arch,
            kv: &mtp.kv,
            scratch: &self.scratch,
            state,
            carry: &mtp.carry,
            first: 0,
            rows: 1,
            layer: mtp.layer,
            hidden: self.arch.hidden_size as usize,
        };
        ffn::encode_routed_pair(&mut enc, routed, &self.moe_offsets[blob_layer], &blobs)?;
        ffn::encode_routed_update(&mut enc)?;
        encode_add(&mut enc, &mtp.x, &mtp.carry.update)?;
        encode_rows_norm(&mut enc, &mtp.x, "language_model.mtp.norm.weight", &mtp.own)?;
        enc.lm_head((&mtp.own, 0), (&self.scratch.logits, 0))?;
        pass.commit_checked().map_err(RealForwardError::Gpu)?.wait();
        state.refuse_nan_index_score(position)
    }

    /// Runs `tokens` as one pass with logits for every row. Until
    /// [`Self::mistral5_settle_verify`] says how many rows to keep, nothing
    /// else may run.
    pub(crate) fn verify_real_mistral5(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let depth = self.mistral5_mtp_depth();
        if tokens.is_empty() || tokens.len() > depth + 1 {
            return Err(RealForwardError::Unsupported(format!(
                "a mistral_large5 verify of {} tokens; the head was opened for {}",
                tokens.len(),
                if depth == 0 { 0 } else { depth + 1 }
            )));
        }
        foundation::engaged!("mistral5_verify");
        self.run_mistral5_chunk(tokens, start_position, logits, true)
    }

    /// Ends a verify, keeping its first `keep` rows. The later ones leave the
    /// recurrent state, the KV cursor and `h` as if never fed. `Ok(false)`
    /// when no verify is waiting.
    pub(crate) fn mistral5_settle_verify(&mut self, keep: usize) -> Result<bool, String> {
        let state = self.real_mistral5.as_mut().expect("checked by the caller");
        let Some(mtp) = state.mtp.as_deref_mut() else {
            return Ok(false);
        };
        let Some(verify) = &mtp.verify else {
            return Ok(false);
        };
        let rows = verify.feed.len();
        if keep == 0 || keep > rows {
            return Err(format!("keeping {keep} rows of a verify of {rows}"));
        }
        mtp.trunk = Some(TrunkRows {
            first: verify.base,
            next: verify.feed[1..keep].to_vec(),
        });
        mtp.verify = None;
        if keep < rows {
            std::mem::swap(&mut state.gdp_state, &mut mtp.captured[keep - 1]);
            self.kv.rewind_by(rows - keep);
        }
        Ok(true)
    }

    /// Where the verify that is waiting to settle began.
    pub(crate) fn mistral5_verify_base(&self) -> Option<usize> {
        Some(self.mistral5_mtp()?.verify.as_ref()?.base)
    }

    /// Drops a verify whose round failed. Its rows are in the recurrent state
    /// and nobody will say which to keep, so only a reset recovers.
    pub(crate) fn mistral5_abandon_verify(&mut self) {
        let Some(state) = self.real_mistral5.as_mut() else {
            return;
        };
        let pending = state.mtp.as_deref_mut().and_then(|m| m.verify.take());
        if pending.is_some() {
            state.mid_token = true;
            self.kv_prefix.taint();
        }
    }

    /// Drops cached head rows at or past `position`, with the trunk rows that
    /// would follow them.
    pub(crate) fn mistral5_mtp_rewind_to(&mut self, position: usize) {
        let mtp = self
            .real_mistral5
            .as_mut()
            .and_then(|s| s.mtp.as_deref_mut());
        let Some(mtp) = mtp else { return };
        mtp.chained = None;
        // A round ends with its accepted rows still owed, so past the cursor.
        if position < mtp.kv.position() {
            mtp.kv.rewind_by(mtp.kv.position() - position);
            mtp.trunk = None;
        }
    }

    /// Builds the head for a named depth. `Auto` leaves it closed
    /// ([`OPT_IN_BLOCKER`]).
    pub(crate) fn mistral5_open_mtp_head(
        &mut self,
        dir: &Path,
        max_context: usize,
        policy: MtpDraftPolicy,
        max_bytes: u64,
    ) -> Result<(), RealForwardError> {
        let refuse = |what: String| Err(RealForwardError::Unsupported(what));
        let depth = match policy {
            MtpDraftPolicy::Off | MtpDraftPolicy::Auto | MtpDraftPolicy::Fixed(0) => return Ok(()),
            MtpDraftPolicy::Fixed(depth) => depth,
        };
        if !install_has_mistral5_mtp_head(&self.index) {
            return refuse(format!("a draft depth of {depth}: {HEADLESS_BLOCKER}"));
        }
        if depth >= BLOCK_ROWS {
            return refuse(format!(
                "a draft depth of {depth}; a mistral_large5 verify holds {BLOCK_ROWS} rows"
            ));
        }
        validate(&self.weights, &self.index, &self.arch)?;
        self.mistral5_attach_mtp_experts(dir, max_bytes)?;

        let biases = head_tensor("mlp.router_biases");
        let biases = read_router_biases(&self.weights, &self.index, &biases)?;
        let state = self
            .real_mistral5
            .as_mut()
            .expect("the state is built first");
        let mtp = Mistral5Mtp::build(&self.context, &self.arch, state.gdp, max_context, depth)?;
        let key_bytes = max_context * self.arch.mistral5.index_head_dim as usize * 2;
        let keys = self.context.new_output_buffer(key_bytes as u64);
        state.index_keys.push(Some(keys));
        state.router_biases.push(biases);
        state.mtp = Some(Box::new(mtp));
        state.reset();
        Ok(())
    }

    /// Appends the head's experts to the runner's per-layer vectors: a
    /// streamer and a slot cache of its own at layer `num_layers`.
    fn mistral5_attach_mtp_experts(
        &mut self,
        dir: &Path,
        max_bytes: u64,
    ) -> Result<(), RealForwardError> {
        let refuse = |what: String| Err(RealForwardError::Unsupported(what));
        let layer = self.arch.num_layers as usize;
        let blob_layer = self.arch.routed_layers().len();
        if self.streamers.len() != layer
            || self.slot_buffers.len() != layer
            || self.moe_offsets.len() != blob_layer
        {
            return refuse(format!(
                "the MTP head's experts go after layer {layer}, but the runner's expert vectors \
                 are not sized to the trunk"
            ));
        }
        let entries = model_io::load_packed_experts_mtp_layers(dir, max_bytes)
            .map_err(RealForwardError::Model)?;
        let [entry] = entries.as_slice() else {
            return refuse(format!(
                "a mistral_large5 MTP head needs one mtpLayers entry in \
                 packed_experts/layout.json, found {}",
                entries.len()
            ));
        };
        let offsets = layer_offsets(entry, blob_layer, &self.arch)?;
        let slots = self.expert_cache_slots;
        let streamer = streaming::PreadExpertStreamer::open(
            streaming::StreamLayout::from_packed_experts_layer(entry, dir),
            slots,
            streaming::ExpertCachePolicy::from_env().map_err(RealForwardError::Unsupported)?,
        )
        .map_err(|e| RealForwardError::Unsupported(format!("MTP head expert streamer: {e}")))?;
        let wrapped = (0..slots)
            .map(|slot| {
                let (ptr, len) = streamer.slot_allocation(slot);
                gpu::wrap_page_aligned_no_copy(self.context.device(), ptr, len)
                    .map_err(RealForwardError::Gpu)
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.streamers.push(Some(streamer));
        self.slot_buffers.push(wrapped);
        self.moe_offsets.push(offsets);
        Ok(())
    }
}
