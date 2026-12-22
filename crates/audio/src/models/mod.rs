//! Audio model implementations organized by task family:
//! - [`music`][]: Music Generation (MiniMax Music 3)
//! - [`stt`][]: Speech-to-Text (Whisper, Moonshine, Parakeet, MMS, Granite Speech, Qwen3 ASR, Nemotron ASR)
//! - [`tts`][]: Text-to-Speech (Kokoro)
//! - [`vad`][]: Voice Activity Detection & Diarization (Silero VAD, Sortformer, Nemotron Diarization)
//! - [`sts`][]: Speech-to-Speech / Audio Enhancement (DeepFilterNet)
//! - [`codec`][]: Audio Codecs, Vocoders & Tokenizers
//! - [`lid`][]: Language Identification
//!
//! Aligned with the upstream structure of `mlx_audio/<task>/models/<family>`.

pub use crate::codec;
pub use crate::lid;
pub use crate::music;
pub use crate::sts;
pub use crate::stt;
pub use crate::tts;
pub use crate::vad;

// Re-exports preserving flat module paths for backwards compatibility
pub use crate::sts::deepfilternet;
pub use crate::sts::dialogue_sidon;
pub use crate::sts::mossformer2_se;
pub use crate::stt::moonshine;
pub use crate::stt::whisper;
pub use crate::tts::kokoro;
pub use crate::vad::silero_vad;
pub use crate::vad::sortformer;
