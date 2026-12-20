//! ACE Music V1 Flash: the diffusion transformer, the audio decoder, and the
//! portable half of the language model that writes their music tokens.
//!
//! Reference: upstream `ACE-Music/ACE-Music-V1-Flash` at
//! [`REFERENCE_COMMIT`] (Apache 2.0), its MLX backend, and the weights of
//! the same name at [`CHECKPOINT_REVISION`], which carry their own license.
//! `pins.json` in this directory pins every file. See `README.md` for what
//! is measured and what is not ported.

pub mod decoder;
pub mod dit;
pub mod lm;
pub mod plan;
pub mod prompt;
pub mod stages;
pub mod timeline;
pub mod tower;

pub use decoder::{Decoder, DecoderConfig};
pub use dit::{encode_text, Dit, FlashConfig, Text};
pub use timeline::Timeline;
pub use tower::Placement;

/// Upstream code revision this port is transcribed from.
pub const REFERENCE_COMMIT: &str = "7b525551f3419b2e106d848f5ed413a2f0b0c84a";

/// Pinned Hugging Face revision of `ACE-Music/ACE-Music-V1-Flash`.
pub const CHECKPOINT_REVISION: &str = "24af681c6be59f85cca8213a898de2e0b854ea04";

#[cfg(test)]
mod decoder_tests;
#[cfg(test)]
mod dit_tests;
#[cfg(test)]
mod fixtures;
#[cfg(test)]
mod session_tests;
#[cfg(test)]
mod stages_tests;
