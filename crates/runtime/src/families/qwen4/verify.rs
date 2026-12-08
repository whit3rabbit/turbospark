//! `qwen4_exp` speculative verify and rollback.
//!
//! The verify is one prefill micro-batch (`prefill.rs`) over the confirmed
//! token plus the proposals, with the output head run on EVERY row. It takes
//! only the exact chunked arms by default: the matrix-unit routed pair
//! (`TURBOSPARK_QWEN4_PREFILL_MMA`, a prefill default) is KL-bounded, and a
//! verify that is not bit-identical to sequential decode changes greedy
//! output. Row `r` computes what `produce` computes at `base + r`.
//! `TURBOSPARK_QWEN4_VERIFY_MMA=1` (opt-in) lets the verify take that pair
//! when the prefill does; speculative greedy then equals plain greedy only
//! within the prefill gate's KL bound (`qwen4exp_verify_mma_kl_gate.rs`).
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
//! A partial round takes [`RealForwardRunner::qwen4_rollback_retaining`]:
//! restore the block start, then re-run the kept rows through the trunk
//! without the output head. The loop already holds every kept row's logits
//! from the verify, and the trunk is bit-identical at any width, so the
//! state equals a full re-verify's.

use foundation::LogitValue;
use model_io::NgramContext;

use super::prefill::Qwen4Head;
use crate::real_forward::RealForwardRunner;
use crate::real_forward_types::{RealForwardError, MAX_PREFILL_BATCH};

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
        self.qwen4_verify_trunk(tokens, start_position, Qwen4Head::AllRows, logits)?;
        self.real_qwen4.as_mut().expect("qwen4 verify").last_verify =
            Some((start_position, tokens.to_vec()));
        Ok(())
    }

    /// The verify's micro-batch on the exact arms, then the last row's
    /// residual copied to row 0.
    fn qwen4_verify_trunk(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        head: Qwen4Head,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let m = tokens.len();
        let mut arms = self.qwen4_prefill_arms();
        // The matrix-unit pair only under its own opt-in; chunking
        // independent, so a retaining rollback's re-run reproduces the
        // verify's kept rows.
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
            let qwen4 = self.real_qwen4.as_ref().expect("qwen4 verify");
            let row = qwen4.hc_count * self.arch.hidden_size as usize * 2;
            let last = gpu::read_buffer_bytes(&qwen4.wide_x, (m - 1) * row, row);
            gpu::write_buffer_bytes(&qwen4.wide_x, 0, &last);
        }
        Ok(())
    }

    /// Sets `TURBOSPARK_QWEN4_VERIFY_MMA` for this runner: the verify takes
    /// the matrix-unit grouped pair when the prefill does. KL-bounded.
    #[doc(hidden)]
    pub fn set_qwen4_verify_mma(&mut self, on: bool) {
        if let Some(qwen4) = self.real_qwen4.as_mut() {
            qwen4.verify_mma = on;
        }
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
    /// that verify's first `keep_rows` rows by re-running them through the
    /// trunk with no output head: their logits are already the caller's.
    /// Refuses, before mutating anything, unless the last trunk pass was
    /// that verify.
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
        self.rollback(point);
        foundation::engaged!("qwen4_retaining_rollback");
        self.qwen4_verify_trunk(&tokens[..keep_rows], base, Qwen4Head::None, &mut [])
    }
}
