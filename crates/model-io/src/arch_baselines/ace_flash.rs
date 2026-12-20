use super::qwen::{qwen_gdn_dense_27b, qwen_hybrid_layer_mask};
use crate::arch_config::{ArchConfig, ModelFamily};

/// The ACE Music V1 Flash language model, from `lm-mlx-4bit/config.json` at
/// `24af681c`: the `qwen3_5` text architecture at 2048 wide and 24 PHYSICAL
/// layers, with a tied head over a vocabulary that ends in 32768 music tokens.
///
/// The loop over layers 8 to 15 is not here; see
/// [`crate::ace_flash_loop_config::AceFlashLoopConfig`].
pub fn ace_flash_lm() -> ArchConfig {
    let mut arch = qwen_gdn_dense_27b();
    arch.family = ModelFamily::AceFlashLoop;
    arch.hidden_size = 2048;
    arch.intermediate_size = 6144;
    arch.num_heads = 8;
    arch.num_kv_heads = 2;
    arch.num_full_kv_heads = 2;
    arch.vocab_size = 280_845;
    arch.num_layers = 24;
    arch.full_attention_layer_mask = qwen_hybrid_layer_mask(24);
    arch.tie_word_embeddings = true;
    arch.linear_attention.num_v_heads = 16;
    arch
}
