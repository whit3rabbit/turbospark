//! The Qwen3-ASR speech runner: open, greedy transcription, and the
//! clip-level segment the session API consumes.
//!
//! Family-gated by
//! [`SpeechFamily::Qwen3Asr`](model_io::speech_family::SpeechFamily): the
//! runtime never dispatches on tensor names. This module is the portable
//! CPU path (the CPU audio tower plus the f32-dequantized text decoder);
//! the resident packed 8-bit Metal decoder stays opt-in in
//! [`crate::qwen3_asr_metal`] and nothing here selects it.

use std::path::Path;

use audio::stt::qwen3_asr::Qwen3Asr;
use model_io::speech_family::SpeechFamily;

use crate::whisper::{WhisperSegment, WhisperTranscription};

/// The budget of a clip up to 32 seconds.
const MIN_TOKENS: usize = 1_024;
/// mlx-audio's own `max_tokens` default. With a 20 minute prompt it still fits
/// the model's 65,536 positions.
const MAX_TOKENS: usize = 8_192;
/// The tokenizer spends about 1 token on an English word, 4 on a Hindi one and
/// 5 on a Greek one, so fast Greek reaches almost 20 a second. Running out of this
/// many means the model is repeating itself, or the clip is long enough to
/// meet [`MAX_TOKENS`].
const TOKENS_PER_SECOND: usize = 32;

/// Output token budget for one clip of `samples` 16 kHz samples.
pub(crate) fn token_cap(samples: usize) -> usize {
    (samples.div_ceil(16_000))
        .saturating_mul(TOKENS_PER_SECOND)
        .clamp(MIN_TOKENS, MAX_TOKENS)
}

/// Refuses a transcript that stopped at its budget instead of a stop token:
/// the rest of the speech is missing, and the clip-level segment would claim
/// it is not. A clip on the minimum budget is let through as it always was:
/// that budget holds all of its speech, and an error there would end a windowed
/// caller's whole recording over one window the model looped on.
pub(crate) fn check_complete(generated: usize, cap: usize) -> Result<(), String> {
    if cap > MIN_TOKENS && generated >= cap {
        return Err(format!(
            "Qwen3-ASR stopped at its limit of {cap} tokens before the end of the clip, so the \
             transcript is cut off; split the recording into shorter clips"
        ));
    }
    Ok(())
}

/// Resident Qwen3-ASR model on the portable CPU path.
pub struct Qwen3AsrRunner {
    model: Qwen3Asr,
}

impl Qwen3AsrRunner {
    /// The speech family this runner executes; guards the open path.
    pub fn family() -> SpeechFamily {
        SpeechFamily::Qwen3Asr
    }

    /// Opens one installed speech directory. The audio crate's loader
    /// re-validates the config, the tokenizer assets, and every tensor
    /// shape exactly as the catalog probe did at install time.
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let model = Qwen3Asr::load(model_dir).map_err(|error| error.to_string())?;
        Ok(Self { model })
    }

    /// Preserve language and token confidence for the additive audio API.
    /// A long clip whose transcript was cut off is an error.
    pub fn transcribe_with_details(
        &self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<audio::stt::qwen3_asr::Qwen3AsrTranscription, String> {
        let cap = token_cap(samples.len());
        let details = self
            .model
            .transcribe_with_details(samples, language, cap)
            .map_err(|e| e.to_string())?;
        check_complete(details.generation_tokens, cap)?;
        Ok(details)
    }

    /// Transcribes mono 16 kHz PCM. Qwen3-ASR has no alignment output, so
    /// the session contract returns one clip-level segment covering the
    /// whole buffer, with no word-level timing claim. `language` is
    /// `None`/`"auto"` for the model's default detection, or a supported
    /// language as a code (`"en"`) or a name (`"English"`); the transcription
    /// preserves the language reported by the decoder.
    pub fn transcribe(
        &self,
        samples: &[f32],
        language: Option<&str>,
    ) -> Result<WhisperTranscription, String> {
        // The checkpoint lists full names. An unknown code stays as it is, so
        // the refusal quotes what the caller sent.
        let requested = language
            .filter(|code| !code.is_empty() && *code != "auto")
            .map(crate::native_audio::qwen_language_name);
        let details = self.transcribe_with_details(samples, requested.as_deref())?;
        Ok(WhisperTranscription {
            segments: vec![WhisperSegment {
                index: 0,
                start_seconds: 0.0,
                end_seconds: samples.len() as f64 / 16_000.0,
                text: details.text,
            }],
            language: details.language,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::Qwen3AsrRunner;
    use model_io::speech_family::SpeechFamily;

    #[test]
    fn family_wire_string_is_stable() {
        assert_eq!(Qwen3AsrRunner::family(), SpeechFamily::Qwen3Asr);
        assert_eq!(Qwen3AsrRunner::family().as_str(), "qwen3_asr");
    }

    #[test]
    fn the_token_budget_follows_the_clip_up_to_the_reference_cap() {
        let minutes = |m: usize| super::token_cap(m * 60 * 16_000);
        assert_eq!(super::token_cap(1), 1_024);
        assert_eq!(super::token_cap(32 * 16_000), 1_024);
        assert_eq!(minutes(2), 3_840);
        // Fast Greek, about 19 tokens a second, for 5 minutes.
        assert!(minutes(5) > 19 * 300);
        assert_eq!(minutes(20), 8_192);
        assert_eq!(super::token_cap(usize::MAX), 8_192);
    }

    #[test]
    fn a_transcript_at_its_budget_is_cut_except_on_the_minimum_one() {
        use super::check_complete;
        assert!(check_complete(3_839, 3_840).is_ok());
        assert!(check_complete(3_840, 3_840).is_err());
        assert!(check_complete(8_192, 8_192).is_err());
        assert!(check_complete(1_024, 1_024).is_ok());
    }

    /// The runner seam the FFI dispatches through: open the pinned
    /// checkpoint and transcribe to the single clip-level segment the
    /// session contract promises.
    #[test]
    #[ignore = "requires the pinned Qwen3-ASR checkpoint and the reference WAV"]
    fn pinned_checkpoint_transcribes_through_the_runner() {
        let model_dir = std::env::var_os("TURBOSPARK_QWEN3_ASR_DIR")
            .expect("set TURBOSPARK_QWEN3_ASR_DIR to the pinned checkpoint directory");
        let wav = std::env::var_os("TURBOSPARK_QWEN3_ASR_WAV")
            .expect("set TURBOSPARK_QWEN3_ASR_WAV to the reference speech clip");
        let audio = audio::read_wav_f32(std::path::Path::new(&wav)).unwrap();
        assert_eq!(audio.sample_rate, 16_000);
        assert_eq!(audio.channels, 1);

        let runner = Qwen3AsrRunner::open(std::path::Path::new(&model_dir)).unwrap();
        let transcription = runner.transcribe(&audio.samples, None).unwrap();
        eprintln!(
            "qwen3_asr_runner text={:?} language={:?}",
            transcription.segments[0].text, transcription.language
        );
        assert_eq!(transcription.segments.len(), 1);
        assert_eq!(transcription.segments[0].index, 0);
        assert_eq!(transcription.segments[0].start_seconds, 0.0);
        assert_eq!(
            transcription.segments[0].end_seconds,
            audio.samples.len() as f64 / 16_000.0
        );
        assert_eq!(
            transcription.segments[0].text,
            "The quick brown fox jumps over the lazy dog."
        );
    }
}
