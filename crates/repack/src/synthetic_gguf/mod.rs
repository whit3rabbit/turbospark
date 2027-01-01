//! Builds byte-exact GGUF v3 files in memory, for exercising
//! [`crate::gguf_header`] and the GGUF repack walk without a multi-GB
//! download. Sibling of [`crate::synthetic_model`] and
//! [`crate::synthetic_qwen`], and used the same way.
//!
//! This is a WRITER FOR TESTS, not a production encoder: it lays every
//! tensor out at the next aligned offset in the order pushed, and it does
//! not quantize anything. Callers hand it already-packed bytes, which is
//! also exactly how the repack walk treats a real file, so a round trip
//! through here proves the same byte-identity property the walk must
//! preserve.
//!
//! The weights it emits are deterministic but meaningless. The existing
//! rule for the other synthetic builders applies unchanged: a test may
//! assert structure, offsets, and byte identity, never generated text.

mod builder;
mod gemma4;
mod gemma4_shape;
mod gptoss;

pub use builder::{GgufBuilder, GgufFileAndRanges};
pub use gemma4::{build_synthetic_gemma4_gguf, QuantMix, SyntheticGgufShape};
pub use gptoss::{build_synthetic_gpt_oss_gguf, SyntheticGptOssShape};

mod minimax;
pub use minimax::build_synthetic_minimax_gguf;

mod nemotron_h;
pub use nemotron_h::build_synthetic_nemotron_h_gguf;

mod qwen2;
pub use qwen2::build_synthetic_qwen2_gguf;

mod qwen4exp;
pub use qwen4exp::{
    build_synthetic_qwen4exp_gguf, QWEN4EXP_GGUF_EXPERTS, QWEN4EXP_GGUF_EXPERT_WIDTH,
    QWEN4EXP_GGUF_HC, QWEN4EXP_GGUF_HC_RANK, QWEN4EXP_GGUF_HIDDEN,
};

mod qwen35;
pub use qwen35::{
    build_synthetic_qwen35_dense_gguf, QWEN35_GGUF_HIDDEN, QWEN35_GGUF_LAYERS, QWEN35_GGUF_VOCAB,
};
