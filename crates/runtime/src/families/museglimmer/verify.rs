//! The DFlash2 verify for `muse_glimmer`: the drafter's tokens through the
//! trunk in ONE pass, a row of logits each.
//!
//! The layers are the exact batched prefill arm's
//! (`prefill_batched::encode_layer_batched` without Steel), so each row's
//! logits are the bits a one-token step at that position computes and a
//! speculative run commits the plain run's tokens. Three things differ from
//! prefill: the head runs over every row, the drafter's taps are captured,
//! and a batch may cross a sliding ring's wrap, because a round starts
//! wherever the last one ended and cannot be cut shorter.
//!
//! Undoing a verify is a KV rewind and nothing else: this family carries no
//! recurrent state. The pass is still recorded as a tape, so every guard
//! against running another pass over an unsettled round applies here too.

use std::time::Instant;

use foundation::LogitValue;

use super::prefill_batched::{encode_layer_batched, LayerBatch, MuseBatchScratch};
use super::state::{OUTPUT_MULTIPLIER, RMS_EPS};
use crate::real_forward::RealForwardRunner;
use crate::real_forward_dispatch::{encode_embed_any, encode_gemm_rows};
use crate::real_forward_rollback::VerifyTape;
use crate::real_forward_types::RealForwardError;
use crate::real_forward_utils::norm_view;

/// The verify's M-row buffers, allocated at open beside the drafter and
/// never without one.
pub(crate) struct MuseVerifyScratch {
    layers: MuseBatchScratch,
    /// `[rows][vocab]`.
    logits: gpu::MetalBuffer,
}

impl RealForwardRunner {
    /// Allocates the verify scratch if a drafter is open.
    pub(crate) fn open_muse_verify(&mut self) {
        let (Some(muse), Some(d)) = (self.real_muse.as_mut(), self.real_dflash.as_ref()) else {
            return;
        };
        let rows = d.block + 1;
        let vocab = self.arch.vocab_size as usize;
        muse.verify = Some(MuseVerifyScratch {
            layers: MuseBatchScratch::new(&self.context, &self.arch, rows, false),
            logits: self.context.new_output_buffer((rows * vocab * 2) as u64),
        });
    }

    /// `produce_batched` for this family: `tokens.len() * vocab` logits.
    pub(crate) fn verify_real_muse(
        &mut self,
        tokens: &[i32],
        start_position: usize,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        let started = Instant::now();
        let refuse = |why: String| Err(RealForwardError::Unsupported(why));
        let gpu_err = RealForwardError::Gpu;
        let arch = self.arch.clone();
        let hidden = arch.hidden_size as usize;
        let vocab = arch.vocab_size as usize;
        let layers = arch.num_layers as usize;
        let m = tokens.len();

        // Every row is embedded from the token table. The reply to an image is
        // text at raw positions, so only a row ON an image is wrong here.
        if let Some(position) = self.prompt_vision.as_ref().and_then(|pv| {
            (start_position..start_position + m).find(|&p| pv.row_index_for(p).is_some())
        }) {
            return refuse(format!(
                "{}: position {position} is an image row, which the muse_glimmer verify does \
                 not embed",
                crate::families::qwen::VISION_SPECULATION_BLOCKER_MARKER
            ));
        }
        if let Some(reason) = self.muse_batched_refusal() {
            return refuse(format!("the muse_glimmer verify cannot run: {reason}"));
        }
        if start_position != self.kv.position() {
            return refuse(format!(
                "non-sequential batched start {start_position}; KV cache is at {}",
                self.kv.position()
            ));
        }
        if logits.len() != m * vocab {
            return refuse(format!(
                "batched logits buffer is {}, expected {m} x {vocab}",
                logits.len()
            ));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return refuse(format!("token id {bad} outside vocab {vocab}"));
        }
        // A full layer's cache is linear: past its end there is no slot.
        for layer in (0..layers).filter(|&l| self.kv.ring_capacity(l) == 0) {
            let capacity = self.kv.capacity(layer);
            if start_position + m > capacity {
                return refuse(format!(
                    "a {m}-row verify at position {start_position} runs past layer {layer}'s \
                     {capacity} KV rows"
                ));
            }
        }

        let (context, weights, index, scratch, kv, muse, dflash, steering) = (
            &mut self.context,
            &self.weights,
            &self.index,
            &self.scratch,
            &self.kv,
            self.real_muse.as_ref().expect("caller checked"),
            self.real_dflash.as_ref(),
            self.steering.as_ref(),
        );
        let Some(verify) = &muse.verify else {
            return refuse(
                "no batched scratch; open the model with a DFlash2 drafter to verify".to_string(),
            );
        };
        if m > verify.layers.rows() {
            return refuse(format!(
                "batched forward of {m} rows against scratch sized for {}",
                verify.layers.rows()
            ));
        }

        let pass = context.begin_pass_labeled("muse verify");
        for (t, &token) in tokens.iter().enumerate() {
            let x = (&scratch.x, (t * hidden * 2) as u64);
            encode_embed_any(
                context,
                &pass,
                weights,
                index,
                "language_model.model.embed_tokens.weight",
                x,
                token as u32,
                hidden as u32,
                vocab,
                1.0,
            )?;
            gpu::encode_rms_norm_no_scale(context, &pass, x, x, hidden as u32, RMS_EPS)
                .map_err(gpu_err)?;
        }
        for layer in 0..layers {
            encode_layer_batched(
                context,
                &pass,
                &LayerBatch {
                    weights,
                    index,
                    arch: &arch,
                    muse,
                    batch: &verify.layers,
                    scratch,
                    kv,
                    steering,
                    resid_capture: None,
                    layer,
                    start_position,
                    m,
                },
            )?;
            if let Some(d) = dflash {
                d.encode_tap(context, &pass, &scratch.x, layer, m)?;
            }
        }

        // The one-token head over M rows: plain final norm, `lm_head`, then
        // the multiplier BEFORE the softcap.
        let final_norm = norm_view(weights, index, "language_model.model.norm.weight", hidden)?;
        let normed = verify.layers.normed();
        gpu::encode_rms_norm_bf16w_perhead(
            context,
            &pass,
            (&scratch.x, 0),
            final_norm,
            (normed, 0),
            m as u32,
            hidden as u32,
            RMS_EPS,
        )
        .map_err(gpu_err)?;
        encode_gemm_rows(
            context,
            &pass,
            weights,
            index,
            "language_model.lm_head.weight",
            vocab,
            hidden,
            (normed, 0),
            (&verify.logits, 0),
            m,
            false,
        )?;
        let count = (m * vocab) as u32;
        gpu::encode_scalar_mul(
            context,
            &pass,
            (&verify.logits, 0),
            OUTPUT_MULTIPLIER,
            count,
        )
        .map_err(gpu_err)?;
        gpu::encode_logit_softcap(
            context,
            &pass,
            (&verify.logits, 0),
            arch.final_logit_softcap as f32,
            count,
        )
        .map_err(gpu_err)?;
        pass.commit_checked().map_err(gpu_err)?.wait();
        gpu::read_buffer_f16_into(&verify.logits, 0, logits);

        self.kv.advance_by(m);
        if let Some(d) = self.real_dflash.as_mut() {
            d.note_capture(start_position, m);
        }
        self.batched_tape = Some(VerifyTape {
            start_position,
            rows: m,
        });
        self.phases.calls += m as u64;
        self.phases.total_nanos += started.elapsed().as_nanos() as u64;
        Ok(())
    }

    /// Ends the round the last verify began, keeping its first `keep_rows`
    /// rows. `base` is the checkpoint a rollback names, checked against the
    /// verify's own start.
    pub(crate) fn muse_settle_verify(
        &mut self,
        base: Option<usize>,
        keep_rows: usize,
    ) -> Result<(), String> {
        let tape = self
            .batched_tape
            .ok_or("the last trunk pass was not a muse_glimmer verify")?;
        if base.is_some_and(|b| b != tape.start_position) {
            return Err(format!(
                "retaining rollback to {base:?}, but the verify began at {}",
                tape.start_position
            ));
        }
        if keep_rows == 0 || keep_rows > tape.rows {
            return Err(format!(
                "cannot keep {keep_rows} rows of a {}-row verify",
                tape.rows
            ));
        }
        assert_eq!(
            self.kv.position(),
            tape.start_position + tape.rows,
            "the verify's row count does not match the KV cursor"
        );
        self.kv.rewind_by(tape.rows - keep_rows);
        self.kv_prefix.rewind_to(tape.start_position + keep_rows);
        self.batched_tape = None;
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "verify_tests.rs"]
mod tests;
