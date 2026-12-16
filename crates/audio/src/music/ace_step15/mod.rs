//! ACE-Step 1.5: flow-matching music generation over Oobleck VAE
//! latents, with text2music, cover (restyle from source audio) and
//! repaint tasks.
//!
//! Reference: upstream `ACE-Step/ACE-Step-1.5` at commit
//! [`ca1e85fe9430179831e6bc6be790c332190a3866`](https://github.com/ACE-Step/ACE-Step-1.5/tree/ca1e85fe9430179831e6bc6be790c332190a3866)
//! (MIT) and the checkpoint `ACE-Music/Ace-Step1.5` at revision
//! `19671f406d603126926c1b7e2adc169acbcade22` (MIT). The VAE is the
//! diffusers `AutoencoderOobleck` that upstream loads (0.37.1 per its
//! uv.lock).
//!
//! Status: text2music and restyle run end to end ([`pipeline`]): the VAE
//! ([`vae`]), the Qwen3-Embedding text encoder ([`text`]), the condition
//! encoder, the DiT and the turbo sampler ([`dit`]), the FSQ tokenizer
//! and detokenizer that make cover hints ([`tokenizer`]) and source
//! preparation ([`source`]), and repaint and extend ([`repaint`]). See `README.md` in
//! this directory for the phase plan, the gates, and what is deliberately
//! not ported.

pub mod dcw;
pub mod dit;
pub mod guidance;
pub mod lora;
pub mod pipeline;
pub mod planner;
pub mod prompt;
pub mod repaint;
pub mod silence;
pub mod source;
pub mod text;
pub mod tokenizer;
pub mod transformer;
pub mod vae;

pub use dcw::{Dcw, DcwMode};
pub use dit::{
    cover_noise_start, cover_noise_start_in, cover_switch_step, renoise, sample, sample_turbo,
    sample_turbo_with, turbo_schedule, ConditionEncoder, Conditioning, Dit, Guided, Injection,
    Sampling, StepCondition,
};
pub use guidance::{apg, Guidance, Momentum};
pub use pipeline::{
    gaussian, vary, AceStep15, Generated, Source, Stage, Text2Music, Timings, Variation,
    SAMPLE_RATE,
};
pub use prompt::{caption_prompt, lyric_prompt, Metas, PromptTokenizer, Task};
pub use repaint::{Repaint, RepaintConfig};
pub use text::TextEncoder;
pub use tokenizer::{cover_hints, AudioDetokenizer, AudioTokenizer, Fsq};
pub use transformer::{check_unique_tensors, AceConfig, Loader};
pub use vae::{Moments, OobleckConfig, OobleckVae};

/// Pinned upstream ACE-Step commit this port is transcribed from.
pub const REFERENCE_COMMIT: &str = "ca1e85fe9430179831e6bc6be790c332190a3866";

/// Pinned Hugging Face revision of `ACE-Music/Ace-Step1.5`.
pub const CHECKPOINT_REVISION: &str = "19671f406d603126926c1b7e2adc169acbcade22";

#[cfg(test)]
mod cover_tests;
#[cfg(test)]
mod dcw_tests;
#[cfg(test)]
mod dit_tests;
#[cfg(test)]
mod guidance_tests;
#[cfg(test)]
mod lora_tests;
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod planner_tests;
#[cfg(test)]
mod prompt_tests;
#[cfg(test)]
mod repaint_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod text_tests;
