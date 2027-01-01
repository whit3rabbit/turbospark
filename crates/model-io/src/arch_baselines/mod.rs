//! The canonical architecture baselines, checked against an installed
//! model's manifest at load time. Ported from the `ArchConfig` static
//! members in `Infrastructure/ModelIO/ModelTypes.swift`.

mod ace_flash;
mod deepseek;
mod deepseek2;
mod flint;
mod gemma;
mod gemma2;
mod gemma3;
mod gpt_oss;
mod inkling2;
mod lfm3;
mod llama;
mod minimax;
mod mistral5;
mod muse_glimmer;
mod nemotron_h;
mod qwen;
mod spark;
mod unlimited_ocr2;

pub use ace_flash::ace_flash_lm;
pub use deepseek::deepseek_v4_flash_284b_a13b;
pub use deepseek2::{deepseek_v2_lite_16b, deepseek_vl2_tiny};
pub use flint::{flint_40b_a2_5b, flint_layer_mask};
pub use gemma::{gemma4_12b_dense, gemma4_26b_a4b};
pub use gemma2::{gemma2_2b, gemma2_layer_mask, GEMMA2_ATTN_LOGIT_SOFTCAP};
pub use gemma3::{gemma3_1b, gemma3_layer_mask};
pub use gpt_oss::gpt_oss_20b;
pub use inkling2::{inkling2_layer_mask, inkling2_mini};
pub use lfm3::{lfm3_1_7b, lfm3_layer_mask};
pub use llama::mixtral_8x7b;
pub use minimax::minimax_m2;
pub use mistral5::{mistral5_layer_pattern, mistral5_nano_95b_a7b, MISTRAL5_NANO_PATTERN};
pub use muse_glimmer::{muse_glimmer_30b, muse_glimmer_layer_mask};
pub use nemotron_h::{nemotron_h_30b_a3b, nemotron_h_layer_mask, NEMOTRON_H_30B_PATTERN};
pub use qwen::{
    qwen2_5_7b, qwen3_30b_a3b, qwen3_4b, qwen3_vl_4b, qwen4_exp_125b_a6b, qwen_gdn_dense_27b,
    qwen_gdn_moe_35b_a3b,
};
pub use spark::{spark_layer_mask, spark_x25_4b};
pub use unlimited_ocr2::unlimited_ocr2_12l;

use crate::arch_config::{ArchConfig, ModelFamily};

/// Registry keyed by `manifest.arch.family` for auto-detection at load.
pub fn known_architecture(family: ModelFamily) -> ArchConfig {
    match family {
        ModelFamily::Gemma4 => gemma4_26b_a4b(),
        ModelFamily::QwenGdnMoe => qwen_gdn_moe_35b_a3b(),
        ModelFamily::DeepseekV4Flash => deepseek_v4_flash_284b_a13b(),
        ModelFamily::Llama => mixtral_8x7b(),
        ModelFamily::Qwen3Moe => qwen3_30b_a3b(),
        ModelFamily::GptOss => gpt_oss_20b(),
        ModelFamily::QwenGdnDense => qwen_gdn_dense_27b(),
        ModelFamily::MuseGlimmer => muse_glimmer_30b(),
        ModelFamily::Qwen4Exp => qwen4_exp_125b_a6b(),
        ModelFamily::Spark25 => spark_x25_4b(),
        ModelFamily::Qwen3Dense => qwen3_4b(),
        ModelFamily::MiniMaxM2 => minimax_m2(),
        ModelFamily::Qwen2Dense => qwen2_5_7b(),
        ModelFamily::Deepseek2 => deepseek_v2_lite_16b(),
        ModelFamily::Qwen3Vl => qwen3_vl_4b(),
        ModelFamily::Flint => flint_40b_a2_5b(),
        ModelFamily::Lfm3 => lfm3_1_7b(),
        ModelFamily::UnlimitedOcr2 => unlimited_ocr2_12l(),
        ModelFamily::Gemma3 => gemma3_1b(),
        ModelFamily::Inkling2Loop => inkling2_mini(),
        ModelFamily::Gemma2 => gemma2_2b(),
        ModelFamily::MistralLarge5 => mistral5_nano_95b_a7b(),
        ModelFamily::AceFlashLoop => ace_flash_lm(),
        ModelFamily::NemotronH => nemotron_h_30b_a3b(),
    }
}

pub fn all_known_architectures() -> Vec<ArchConfig> {
    vec![
        gemma4_26b_a4b(),
        qwen_gdn_moe_35b_a3b(),
        deepseek_v4_flash_284b_a13b(),
        mixtral_8x7b(),
        qwen3_30b_a3b(),
        gpt_oss_20b(),
        qwen_gdn_dense_27b(),
        muse_glimmer_30b(),
        qwen4_exp_125b_a6b(),
        spark_x25_4b(),
        qwen3_4b(),
        minimax_m2(),
        qwen2_5_7b(),
        deepseek_v2_lite_16b(),
        deepseek_vl2_tiny(),
        qwen3_vl_4b(),
        flint_40b_a2_5b(),
        lfm3_1_7b(),
        unlimited_ocr2_12l(),
        gemma3_1b(),
        inkling2_mini(),
        gemma2_2b(),
        mistral5_nano_95b_a7b(),
        ace_flash_lm(),
        nemotron_h_30b_a3b(),
    ]
}
