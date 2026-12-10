//! `qwen4_exp` speculative verify and rollback.
//!
//! The verify is one prefill micro-batch (`prefill.rs`) over the confirmed
//! token plus the proposals, with the output head run on EVERY row. By
//! default (user decision, docs/QWEN4_EXP.md 2026-12-09) it takes the
//! matrix-unit routed pair when the prefill does
//! (`TURBOSPARK_QWEN4_PREFILL_MMA`, a prefill default). That pair is
//! KL-bounded, so speculative greedy equals plain greedy only within the
//! prefill gate's KL bound (`qwen4exp_verify_mma_kl_gate.rs`,
//! `qwen4exp_mtp_mma_quality_gate.rs`). `TURBOSPARK_QWEN4_VERIFY_MMA=0` keeps
//! the exact chunked arms: row `r` then computes what `produce` computes at
//! `base + r` bit for bit, and speculative greedy is plain greedy.
//!
//! State a rejected row leaves behind and how [`Qwen4Checkpoint`] undoes it:
//! - KV and the QSA raw-key history: written at their own position, so the
//!   shared KV cursor rewind is enough.
//! - QSA pooled blocks: a block a rejected row completed was pooled from
//!   that row's key. `QsaIndexerCacheManager::rewind_to_position` lowers the
//!   cursor so it is pooled again when the position is re-reached.
//! - GDN recurrence and conv tails: a non-invertible fold, restored from a
//!   `GdnSnapshot` taken before the verify.
//! - PLE's dilated conv tail (GPU) and n-gram context (host): copied before
//!   the verify and written back.
//!
//! A partial round takes [`RealForwardRunner::qwen4_rollback_retaining`].
//! By default the verify keeps the recurrent state after each of its first
//! rows ([`Qwen4RowStates`]), and a partial round restores the state after
//! its last kept row directly: GDN state and conv tail per linear layer, the
//! PLE conv tail and n-gram context, then the KV and QSA cursor rewind and
//! the last kept row's residual moved to `wide_x` row 0. Without a capture
//! (`TURBOSPARK_QWEN4_ROW_STATE=0`, or a kept row past
//! [`ROW_STATE_MAX_ROWS`]) it restores the block start and re-runs the kept
//! rows through the trunk without the output head. The loop already holds
//! every kept row's logits from the verify, and the trunk is bit-identical
//! at any width, so either way the state equals a full re-verify's.
//!
//! Why a copy after each row's update, not a capture inside the GDN
//! kernels: the micro-batch already updates each layer's state once per row
//! in increasing position inside one serial compute pass, so a raw 32-bit
//! copy dispatched right after row `t`'s delta-rule update
//! (`gpu::encode_copy_u32`) reads exactly the state sequential decode holds
//! after `base + t`, and the parity-pinned conv and delta kernels stay
//! untouched. The copies cost about twice the captured bytes in bandwidth;
//! the replay they replace is a second trunk pass over the kept rows.

use foundation::LogitValue;
use model_io::NgramContext;

use super::prefill::Qwen4Head;
use super::RealQwen4State;
use crate::real_forward::RealForwardRunner;
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_BATCH};

/// Rows a verify captures at most. Each captured row holds every linear
/// layer's delta-rule state and conv tail plus the PLE conv tail: 61.5 MiB
/// on the 35B-A3B (30 linear layers of 2 MiB state and 48 KiB tail, a
/// 144 KiB PLE tail), so the widest verify the loop runs (16 rows, 15
/// captured) would hold 923 MiB. Four rows (246 MiB) cover every
/// partial round at blocks 1 to 4, and a deeper block's rounds that keep at
/// most four rows, which the acceptance measured on this family (2.29
/// committed per round at block 3, `docs/QWEN4_EXP.md`) suggests is most of
/// them. A round that keeps more takes the replay. Buffers are allocated on
/// first use, for the rows a verify needs.
/// The memory budget counts these rows (`model_io::qwen4_mtp_budget`), so the
/// value lives there.
pub(crate) const ROW_STATE_MAX_ROWS: usize = model_io::QWEN4_ROW_STATE_MAX_ROWS;

/// `TURBOSPARK_QWEN4_VERIFY_MMA` as the open reads it: on unless `0`. The
/// matrix-unit verify is the default by user decision (docs/QWEN4_EXP.md,
/// "MTP on by default for headed installs", 2026-12-09); `0` is the exact
/// verify every losslessness gate pins.
pub(crate) fn verify_mma_from_env(raw: Option<&str>) -> bool {
    raw.map(str::trim) != Some("0")
}

/// The recurrent state after each of a verify's first rows, so a partial
/// round restores the state after its last kept row instead of replaying.
pub(crate) struct Qwen4RowStates {
    /// `TURBOSPARK_QWEN4_ROW_STATE` (unset or anything but `0`: on), seeded
    /// at open; `set_qwen4_row_state` flips it. Off, every partial round
    /// takes the replay.
    pub(crate) enabled: bool,
    /// One shared buffer per captured row, `[linear layer][state, conv
    /// tail]` then the PLE conv tail. Grown on first need, never shrunk.
    rows: Vec<gpu::MetalBuffer>,
    /// Byte offset of each layer's (state, conv tail) pair in a row buffer;
    /// `None` at full-attention layers. Empty until the first capture.
    layer_offset: Vec<Option<u64>>,
    state_bytes: u64,
    conv_bytes: u64,
    ple_offset: u64,
    ple_bytes: u64,
    /// Set by a verify for its own micro-batch: (base position, rows).
    armed: Option<(usize, usize)>,
    /// The n-gram context after each captured row (host state).
    ngram: Vec<NgramContext>,
    /// What the last verify captured: (base position, rows). Cleared by
    /// every trunk micro-batch, a rollback and a reset, as `last_verify` is.
    pub(crate) captured: Option<(usize, usize)>,
    /// `wide_x` row 0 as the verify wrote it, before the last row's residual
    /// is copied over it: the residual a round that keeps one row needs.
    wide_row0: Vec<u8>,
    /// Partial rounds restored from a capture, for the gates.
    restores: u64,
}

impl Qwen4RowStates {
    pub(crate) fn new() -> Self {
        Self {
            enabled: std::env::var("TURBOSPARK_QWEN4_ROW_STATE").as_deref() != Ok("0"),
            rows: Vec::new(),
            layer_offset: Vec::new(),
            state_bytes: 0,
            conv_bytes: 0,
            ple_offset: 0,
            ple_bytes: 0,
            armed: None,
            ngram: Vec::new(),
            captured: None,
            wide_row0: Vec::new(),
            restores: 0,
        }
    }

    /// Bytes one captured row holds. Zero before the first capture.
    pub(crate) fn row_bytes(&self) -> u64 {
        self.ple_offset + self.ple_bytes
    }

    /// The capture row for `position` while a verify is armed.
    fn armed_row(&self, position: usize) -> Option<usize> {
        let (base, rows) = self.armed?;
        position.checked_sub(base).filter(|&t| t < rows)
    }
}

/// Copies `layer`'s GDN state and conv tail into the capture of the verify
/// row at `position`. Called by `encode_linear_block` right after the row's
/// delta-rule update; a no-op unless a verify armed a capture for that row.
pub(crate) fn capture_gdn_row(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    qwen4: &RealQwen4State,
    layer: usize,
    position: usize,
) -> Result<(), RealForwardError> {
    let rs = &qwen4.row_states;
    let Some(row) = rs.armed_row(position) else {
        return Ok(());
    };
    let off = rs.layer_offset[layer].expect("a linear layer has a capture slot");
    let dst = &rs.rows[row];
    gpu::encode_copy_u32(
        context,
        pass,
        (qwen4.gdn.state_buffer(layer), 0),
        (dst, off),
        rs.state_bytes,
    )
    .map_err(RealForwardError::Gpu)?;
    gpu::encode_copy_u32(
        context,
        pass,
        (qwen4.gdn.conv_tail_buffer(layer), 0),
        (dst, off + rs.state_bytes),
        rs.conv_bytes,
    )
    .map_err(RealForwardError::Gpu)
}

/// Copies the PLE conv tail (GPU) and n-gram context (host) into the
/// capture of the verify row at `position`, right after that row's PLE
/// step. A no-op unless a verify armed a capture for that row.
pub(crate) fn capture_ple_row(
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    qwen4: &mut RealQwen4State,
    position: usize,
) -> Result<(), RealForwardError> {
    let Some(row) = qwen4.row_states.armed_row(position) else {
        return Ok(());
    };
    let rs = &qwen4.row_states;
    gpu::encode_copy_u32(
        context,
        pass,
        (&qwen4.ple_conv_tail, 0),
        (&rs.rows[row], rs.ple_offset),
        rs.ple_bytes,
    )
    .map_err(RealForwardError::Gpu)?;
    // Rows step the context in order, so row `t` lands at index `t`.
    debug_assert_eq!(qwen4.row_states.ngram.len(), row);
    let ngram = qwen4.ngram_context.clone();
    qwen4.row_states.ngram.push(ngram);
    Ok(())
}

/// The trunk's recurrent state as bytes, for the gates: what a restored
/// partial round must leave identical to sequential decode.
#[doc(hidden)]
#[derive(PartialEq, Eq)]
pub struct Qwen4RecurrentState {
    pub position: usize,
    /// Every linear layer's delta-rule state then conv tail, layer order.
    pub gdn: Vec<u8>,
    pub ple_tail: Vec<u8>,
    /// The PLE n-gram context, `Debug`-formatted.
    pub ngram: String,
    /// Per QSA layer, the pooled block count and the pooled blocks.
    pub qsa: Vec<(usize, Vec<u8>)>,
    /// `wide_x` row 0: the residual the MTP head drafts from.
    pub wide_row0: Vec<u8>,
}

/// Everything a qwen4_exp verify mutates that a KV cursor rewind does not
/// undo, taken between passes (every pass waits before returning).
pub(crate) struct Qwen4Checkpoint {
    gdn: gpu::GdnSnapshot,
    ple_tail: Vec<u8>,
    ngram: NgramContext,
}

impl RealForwardRunner {
    pub(crate) fn qwen4_checkpoint(&self) -> Qwen4Checkpoint {
        let qwen4 = self.real_qwen4.as_ref().expect("qwen4 checkpoint");
        let tail_len = qwen4.ple_conv_tail.length() as usize;
        Qwen4Checkpoint {
            gdn: qwen4.gdn.snapshot(self.context.queue()),
            ple_tail: gpu::read_buffer_bytes(&qwen4.ple_conv_tail, 0, tail_len),
            ngram: qwen4.ngram_context.clone(),
        }
    }

    /// Restores the recurrent half of a checkpoint and rewinds the QSA
    /// pooled-block cursor to `position`. The caller rewinds the KV cursor.
    pub(crate) fn qwen4_restore(&mut self, point: &Qwen4Checkpoint, position: usize) {
        let queue = self.context.queue().clone();
        let qwen4 = self.real_qwen4.as_mut().expect("qwen4 rollback");
        qwen4.gdn.restore(&point.gdn, &queue);
        gpu::write_buffer_bytes(&qwen4.ple_conv_tail, 0, &point.ple_tail);
        qwen4.ngram_context = point.ngram.clone();
        qwen4.qsa.rewind_to_position(position);
    }

    /// `tokens.len()` rows at `start_position..`, one full-vocab row of
    /// `logits` per token: row `r` predicts the token after `tokens[r]`.
    pub(crate) fn verify_real_qwen4(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let m = tokens.len();
        let vocab = self.arch.vocab_size as usize;
        if m == 0 || m > MAX_PREFILL_BATCH {
            return Err(RealForwardError::Unsupported(format!(
                "a qwen4_exp verify takes 1 to {MAX_PREFILL_BATCH} rows, got {m}"
            )));
        }
        if logits.len() != m * vocab {
            return Err(RealForwardError::Unsupported(format!(
                "verify logits hold {} values, expected {m} rows of {vocab}",
                logits.len()
            )));
        }
        // Every row is embedded from the token table at a sequential rope
        // position, so an image prompt would verify with the wrong rows.
        if self.prompt_vision.is_some() {
            return Err(RealForwardError::Unsupported(
                "the qwen4_exp verify is vision-blind; speculation stays off for an image prompt"
                    .to_string(),
            ));
        }
        let qwen4 = self.real_qwen4.as_ref().expect("qwen4 verify");
        if qwen4.tap_capture.is_some() {
            return Err(RealForwardError::Unsupported(
                "a tapped qwen4_exp run walks every token through produce; it cannot verify"
                    .to_string(),
            ));
        }
        if self.qwen4_prefill_q8_mma {
            return Err(RealForwardError::Unsupported(
                "TURBOSPARK_QWEN4_PREFILL_Q8_MMA is KL-bounded; a verify must be exact".to_string(),
            ));
        }
        self.qwen4_arm_row_capture(start_position, m);
        let result = self.qwen4_verify_trunk(tokens, start_position, Qwen4Head::AllRows, logits);
        let qwen4 = self.real_qwen4.as_mut().expect("qwen4 verify");
        let armed = qwen4.row_states.armed.take();
        result?;
        qwen4.row_states.captured = armed;
        qwen4.last_verify = Some((start_position, tokens.to_vec()));
        Ok(())
    }

    /// Arms the next micro-batch to capture the state after each of its
    /// first rows, allocating capture rows on first need. A partial round
    /// keeps at most `m - 1` rows (after row `m - 1` the live state is the
    /// full-acceptance state), so that many, capped at
    /// [`ROW_STATE_MAX_ROWS`]. Nothing is armed when the loop will not take
    /// a retaining rollback (`TURBOSPARK_QWEN4_RETAINING_ROLLBACK=0`) or the
    /// capture is off.
    fn qwen4_arm_row_capture(&mut self, base: usize, m: usize) {
        let retains = self.qwen4_retains_on_rollback();
        let num_layers = self.arch.num_layers as usize;
        let (context, qwen4) = (
            &mut self.context,
            self.real_qwen4.as_mut().expect("qwen4 verify"),
        );
        let rows = (m - 1).min(ROW_STATE_MAX_ROWS);
        if !qwen4.row_states.enabled || !retains || rows == 0 {
            return;
        }
        let rs = &mut qwen4.row_states;
        if rs.layer_offset.is_empty() {
            rs.state_bytes = qwen4.gdn.state_bytes_per_layer as u64;
            rs.conv_bytes = qwen4.gdn.conv_tail_bytes_per_layer as u64;
            let mut at = 0u64;
            rs.layer_offset = (0..num_layers)
                .map(|layer| {
                    qwen4.gdn.is_linear(layer).then(|| {
                        let off = at;
                        at += rs.state_bytes + rs.conv_bytes;
                        off
                    })
                })
                .collect();
            rs.ple_offset = at;
            rs.ple_bytes = qwen4.ple_conv_tail.length();
        }
        while rs.rows.len() < rows {
            rs.rows.push(context.new_output_buffer(rs.row_bytes()));
        }
        rs.ngram.clear();
        rs.armed = Some((base, rows));
    }

    /// The verify's micro-batch, then the last row's residual copied to
    /// row 0.
    fn qwen4_verify_trunk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        head: Qwen4Head,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let m = tokens.len();
        let mut arms = self.qwen4_prefill_arms();
        // The matrix-unit pair only under its own switch (on unless
        // `TURBOSPARK_QWEN4_VERIFY_MMA=0`); chunking independent, so a
        // retaining rollback's re-run reproduces the verify's kept rows.
        arms.mma &= self.real_qwen4.as_ref().is_some_and(|q| q.verify_mma);
        if arms.mma {
            foundation::engaged!("qwen4_verify_mma");
        }
        gpu::autorelease_pool(|| {
            self.prefill_micro_batch_qwen4(tokens, start_position, head, logits, None, arms)
        })?;
        // The MTP head drafts the next round from the LAST row's pre-mixer
        // residual and reads it at row 0, where a sequential `produce`
        // leaves it (`mtp.rs`). A rejected round's retaining rollback ends
        // on the last kept row, so this is right after a rollback too.
        // Without it the head drafts off the round's first row and only its
        // accept rate shows it. A host copy: the pass has completed.
        if m > 1 {
            let qwen4 = self.real_qwen4.as_mut().expect("qwen4 verify");
            let row = qwen4.hc_count * self.arch.hidden_size as usize * 2;
            // A capturing verify keeps row 0 for a round that keeps one row;
            // rows 1.. stay in place until the next trunk pass.
            if qwen4.row_states.armed.is_some() {
                qwen4.row_states.wide_row0 = gpu::read_buffer_bytes(&qwen4.wide_x, 0, row);
            }
            let last = gpu::read_buffer_bytes(&qwen4.wide_x, (m - 1) * row, row);
            gpu::write_buffer_bytes(&qwen4.wide_x, 0, &last);
        }
        Ok(())
    }

    /// Sets `TURBOSPARK_QWEN4_VERIFY_MMA` for this runner: `true` (the
    /// default) lets the verify take the matrix-unit grouped pair when the
    /// prefill does, KL-bounded; `false` is the exact, lossless verify.
    #[doc(hidden)]
    pub fn set_qwen4_verify_mma(&mut self, on: bool) {
        if let Some(qwen4) = self.real_qwen4.as_mut() {
            qwen4.verify_mma = on;
        }
    }

    /// Whether this runner's qwen4_exp verify takes the matrix-unit pair:
    /// `None` with no qwen4_exp MTP head open, otherwise the switch above
    /// AND the prefill qualifying for the pair (the verify takes it only
    /// when the prefill does). For the startup line a front end prints.
    pub fn qwen4_verify_takes_mma(&self) -> Option<bool> {
        if !self.qwen4_mtp_open() {
            return None;
        }
        let on = self.real_qwen4.as_ref().is_some_and(|q| q.verify_mma);
        Some(on && self.qwen4_prefill_arms().mma)
    }

    /// Sets `TURBOSPARK_QWEN4_ROW_STATE` for this runner: off, a partial
    /// round replays its kept rows instead of restoring the verify's
    /// per-row capture. Bit-exact either way; A/B and tests.
    #[doc(hidden)]
    pub fn set_qwen4_row_state(&mut self, on: bool) {
        if let Some(qwen4) = self.real_qwen4.as_mut() {
            qwen4.row_states.enabled = on;
        }
    }

    /// Partial rounds restored from a per-row capture since open, `None` on
    /// another family: lets a gate tell the capture from the replay.
    #[doc(hidden)]
    pub fn qwen4_row_state_restores(&self) -> Option<u64> {
        self.real_qwen4.as_ref().map(|q| q.row_states.restores)
    }

    /// The trunk's recurrent state as bytes, `None` on another family. Reads
    /// every linear layer's state back to the host (about 61 MiB on the
    /// 35B-A3B): a gate instrument, not for the decode loop.
    #[doc(hidden)]
    pub fn qwen4_recurrent_state(&self) -> Option<Qwen4RecurrentState> {
        let qwen4 = self.real_qwen4.as_ref()?;
        let gdn = &qwen4.gdn;
        let mut bytes = Vec::new();
        let mut qsa = Vec::new();
        for layer in 0..self.arch.num_layers as usize {
            if gdn.is_linear(layer) {
                bytes.extend(gpu::read_buffer_bytes(
                    gdn.state_buffer(layer),
                    0,
                    gdn.state_bytes_per_layer,
                ));
                bytes.extend(gpu::read_buffer_bytes(
                    gdn.conv_tail_buffer(layer),
                    0,
                    gdn.conv_tail_bytes_per_layer,
                ));
            }
            if qwen4.qsa.is_qsa_layer(layer) {
                let count = qwen4.qsa.pooled_block_count(layer);
                let pooled = gpu::read_buffer_bytes(
                    qwen4.qsa.pooled_blocks_buffer(layer),
                    0,
                    count * qwen4.qsa.pooled_stride(),
                );
                qsa.push((count, pooled));
            }
        }
        let tail_len = qwen4.ple_conv_tail.length() as usize;
        let row = qwen4.hc_count * self.arch.hidden_size as usize * 2;
        Some(Qwen4RecurrentState {
            position: self.kv.position(),
            gdn: bytes,
            ple_tail: gpu::read_buffer_bytes(&qwen4.ple_conv_tail, 0, tail_len),
            ngram: format!("{:?}", qwen4.ngram_context),
            qsa,
            wide_row0: gpu::read_buffer_bytes(&qwen4.wide_x, 0, row),
        })
    }

    /// Whether the speculative loop takes [`Self::qwen4_rollback_retaining`]
    /// on a partial round. `TURBOSPARK_QWEN4_RETAINING_ROLLBACK=0` keeps the
    /// restore plus full re-verify, for A/B runs.
    pub(crate) fn qwen4_retains_on_rollback(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.real_qwen4.is_some()
            && *ON.get_or_init(|| {
                std::env::var("TURBOSPARK_QWEN4_RETAINING_ROLLBACK").as_deref() != Ok("0")
            })
    }

    /// Rolls back to `point` (taken right before the last verify) and keeps
    /// that verify's first `keep_rows` rows: from the verify's per-row
    /// capture when it holds the last kept row, else by restoring `point`
    /// and re-running them through the trunk with no output head. Their
    /// logits are already the caller's. Refuses, before mutating anything,
    /// unless the last trunk pass was that verify.
    pub(crate) fn qwen4_rollback_retaining(
        &mut self,
        point: &crate::real_forward::RollbackPoint,
        keep_rows: usize,
    ) -> Result<(), RealForwardError> {
        let qwen4 = self.real_qwen4.as_mut().expect("qwen4 rollback");
        let (base, tokens) = match qwen4.last_verify.take() {
            Some(v) => v,
            None => {
                return Err(RealForwardError::Unsupported(
                    "retaining rollback needs the last qwen4_exp trunk pass to be a verify"
                        .to_string(),
                ))
            }
        };
        if point.position() != base
            || self.kv.position() != base + tokens.len()
            || keep_rows == 0
            || keep_rows > tokens.len()
        {
            return Err(RealForwardError::Unsupported(format!(
                "retaining rollback of {keep_rows} rows to {}; the last verify covered {} rows \
                 from {base} and the cursor is at {}",
                point.position(),
                tokens.len(),
                self.kv.position()
            )));
        }
        foundation::engaged!("qwen4_retaining_rollback");
        let captured = self.real_qwen4.as_ref().and_then(|q| q.row_states.captured);
        if captured.is_some_and(|(at, rows)| at == base && keep_rows <= rows) {
            return self.qwen4_restore_row(base, tokens.len(), keep_rows);
        }
        self.rollback(point);
        self.qwen4_verify_trunk(&tokens[..keep_rows], base, Qwen4Head::None, &mut [])
    }

    /// Restores the state after verify row `keep_rows - 1` from its capture:
    /// the GDN state and conv tails and the PLE conv tail on the GPU (one
    /// pass, waited), the n-gram context, the QSA pooled-block cursor, the
    /// row's residual into `wide_x` row 0 (where `produce` leaves it for the
    /// MTP head), then the KV cursor back over the rejected rows.
    fn qwen4_restore_row(
        &mut self,
        base: usize,
        width: usize,
        keep_rows: usize,
    ) -> Result<(), RealForwardError> {
        let row = keep_rows - 1;
        let num_layers = self.arch.num_layers as usize;
        let wide_row = {
            let (context, qwen4) = (
                &mut self.context,
                self.real_qwen4.as_ref().expect("qwen4 rollback"),
            );
            let rs = &qwen4.row_states;
            let src = &rs.rows[row];
            let pass = context.begin_pass_labeled("qwen4 row-state restore");
            for layer in 0..num_layers {
                let Some(off) = rs.layer_offset[layer] else {
                    continue;
                };
                gpu::encode_copy_u32(
                    context,
                    &pass,
                    (src, off),
                    (qwen4.gdn.state_buffer(layer), 0),
                    rs.state_bytes,
                )
                .map_err(RealForwardError::Gpu)?;
                gpu::encode_copy_u32(
                    context,
                    &pass,
                    (src, off + rs.state_bytes),
                    (qwen4.gdn.conv_tail_buffer(layer), 0),
                    rs.conv_bytes,
                )
                .map_err(RealForwardError::Gpu)?;
            }
            // The PLE layer steps every row, so its capture exists exactly
            // when the install has one.
            if qwen4.ple_layer.is_some() {
                gpu::encode_copy_u32(
                    context,
                    &pass,
                    (src, rs.ple_offset),
                    (&qwen4.ple_conv_tail, 0),
                    rs.ple_bytes,
                )
                .map_err(RealForwardError::Gpu)?;
            }
            pass.commit_checked().map_err(RealForwardError::Gpu)?.wait();
            let width = qwen4.hc_count * self.arch.hidden_size as usize * 2;
            if row == 0 {
                rs.wide_row0.clone()
            } else {
                gpu::read_buffer_bytes(&qwen4.wide_x, row * width, width)
            }
        };
        let qwen4 = self.real_qwen4.as_mut().expect("qwen4 rollback");
        if qwen4.ple_layer.is_some() {
            qwen4.ngram_context = qwen4.row_states.ngram[row].clone();
        }
        gpu::write_buffer_bytes(&qwen4.wide_x, 0, &wide_row);
        qwen4.qsa.rewind_to_position(base + keep_rows);
        qwen4.row_states.captured = None;
        qwen4.row_states.restores += 1;
        self.kv.rewind_by(width - keep_rows);
        self.kv_prefix.rewind_to(base + keep_rows);
        foundation::engaged!("qwen4_row_state");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::verify_mma_from_env;

    /// The matrix-unit verify is the default (unset, empty, `1`, anything
    /// but `0`), and `0` is the exact verify the losslessness gates pin.
    #[test]
    fn the_matrix_unit_verify_is_the_default_and_zero_is_exact() {
        for raw in [None, Some(""), Some("1"), Some("on"), Some(" 1 ")] {
            assert!(
                verify_mma_from_env(raw),
                "{raw:?} must take the matrix-unit verify"
            );
        }
        for raw in [Some("0"), Some(" 0"), Some("0 ")] {
            assert!(
                !verify_mma_from_env(raw),
                "{raw:?} must be the exact verify"
            );
        }
    }
}
