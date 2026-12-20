//! The ACE Music V1 Flash language model, opened as the looped music model it
//! is rather than as a chat model.
//!
//! Wraps a [`RealForwardRunner`] opened as [`OpenRole::MusicLoop`]: the dense
//! qwen flow with one logical layer per visit and the loop's state update in
//! front of each (`families/qwen/looped.rs`). It returns raw logits over the
//! whole vocabulary; the stage rules and the sampler are
//! `audio::music::ace_flash::stages`'s.

use std::path::Path;

use audio::music::ace_flash::stages::Scores;
use audio::{Result as AudioResult, SpeechError};
use foundation::{LogitValue, TokenId};
use model_io::ace_flash_loop_config::AceFlashLoopConfig;
use model_io::{ArchConfig, ExpertCacheSlots, ExpertResidency, KvQuant};

use crate::producer::{ChunkedPrefillRunner, LogitProducer};
use crate::real_forward::{RealForwardRunner, MAX_PREFILL_CHUNK_TOKENS};
use crate::real_forward_open::OpenRole;
use crate::real_forward_types::RealForwardError;

/// An open language model (see the module doc).
pub struct AceFlashLm {
    runner: RealForwardRunner,
    depth: u32,
    max_context: usize,
    /// The last logits, for [`Scores`].
    raw: Vec<LogitValue>,
    scores: Vec<f32>,
}

impl AceFlashLm {
    /// Opens the install in `dir`. `depth` is how often the core layers run
    /// per token, 1 to 3; `None` takes the install's default, 2.
    ///
    /// Drafters, steering, KV quantization, parked sessions and the ANE
    /// prefill split are off: none of them knows the loop. The prompt runs
    /// on the per-token prefill arm, because the matrix-unit and Steel arms
    /// round differently and this family has no verdict for them.
    pub fn open(
        dir: &Path,
        expecting: ArchConfig,
        depth: Option<u32>,
        max_context: usize,
    ) -> Result<Self, RealForwardError> {
        let depth = match depth {
            Some(depth) => depth,
            None => {
                AceFlashLoopConfig::load(dir, &expecting)
                    .map_err(|e| RealForwardError::Unsupported(e.to_string()))?
                    .default_depth
            }
        };
        let mut runner = RealForwardRunner::open_inner_with_role(
            dir,
            expecting,
            max_context,
            ExpertCacheSlots::Fixed(1),
            None,
            crate::families::qwen::DraftPolicies::off(),
            crate::steering::SteeringPolicy::off(),
            1,
            KvQuant::Off,
            ExpertResidency::Streamed,
            OpenRole::MusicLoop { depth },
        )?;
        runner.set_batched_gemv_prefill(false);
        Ok(AceFlashLm {
            runner,
            depth,
            max_context,
            raw: Vec::new(),
            scores: Vec::new(),
        })
    }

    /// Runs the prompt through the batched projections instead, on the Steel
    /// kernel or the scalar one. For the tests that measure them.
    #[doc(hidden)]
    pub fn set_batched_prefill(&mut self, steel: bool) {
        self.runner.set_batched_gemv_prefill(true);
        self.runner.set_prefill_steel(steel);
    }

    /// Core visits per token.
    pub fn depth(&self) -> u32 {
        self.depth
    }

    /// Scores per position.
    pub fn vocab_size(&self) -> usize {
        self.runner.arch.vocab_size as usize
    }

    /// Positions this model can hold.
    pub fn max_context(&self) -> usize {
        self.max_context
    }

    /// Tokens fed since the last [`Self::reset`].
    pub fn position(&self) -> usize {
        self.runner.kv.position()
    }

    /// Forgets every token: the KV rows and the recurrent state of every
    /// visit. The loop itself carries nothing from one token to the next.
    pub fn reset(&mut self) {
        self.runner.reset();
    }

    /// Feeds `tokens` after the current position and writes the last one's
    /// logits.
    pub fn prefill(
        &mut self,
        tokens: &[TokenId],
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        self.admit(tokens.len())?;
        for chunk in tokens.chunks(MAX_PREFILL_CHUNK_TOKENS) {
            let start = self.position();
            self.runner
                .prefill_chunk(chunk, start, logits)
                .map_err(RealForwardError::Unsupported)?;
        }
        Ok(())
    }

    /// Feeds one token and writes its logits.
    pub fn step(
        &mut self,
        token: TokenId,
        logits: &mut [LogitValue],
    ) -> Result<(), RealForwardError> {
        self.admit(1)?;
        let position = self.position();
        self.runner
            .produce(token, position, logits)
            .map_err(RealForwardError::Unsupported)
    }

    fn admit(&self, tokens: usize) -> Result<(), RealForwardError> {
        let end = self.position() + tokens;
        if tokens == 0 || end > self.max_context {
            return Err(RealForwardError::Unsupported(format!(
                "{tokens} tokens at position {} do not fit a context of {}",
                self.position(),
                self.max_context
            )));
        }
        Ok(())
    }
}

impl AceFlashLm {
    fn scores(
        &mut self,
        feed: impl FnOnce(&mut Self, &mut [LogitValue]) -> Result<(), RealForwardError>,
    ) -> AudioResult<&[f32]> {
        let mut raw = std::mem::take(&mut self.raw);
        raw.resize(self.vocab_size(), LogitValue::ZERO);
        // One token at a time for minutes: each command buffer's Metal
        // objects have to go with it.
        let fed = gpu::autorelease_pool(|| feed(self, &mut raw));
        self.scores.clear();
        self.scores.extend(raw.iter().map(|v| v.to_f32()));
        self.raw = raw;
        fed.map_err(|e| SpeechError::Unsupported {
            why: format!("ACE Music Flash language model: {e}"),
        })?;
        Ok(&self.scores)
    }
}

impl Scores for AceFlashLm {
    fn restart(&mut self, tokens: &[TokenId]) -> AudioResult<&[f32]> {
        self.reset();
        self.scores(|lm, raw| lm.prefill(tokens, raw))
    }

    fn next(&mut self, token: TokenId) -> AudioResult<&[f32]> {
        self.scores(|lm, raw| lm.step(token, raw))
    }
}
