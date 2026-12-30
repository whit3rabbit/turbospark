//! SimeronAI's Marlin GGUFs, read HEADER-ONLY (a few MB each).
//!
//! Marlin-4B and Marlin-9B are Qwen3.5 fine-tunes with no architecture of
//! their own. They are here because they were the first published dense
//! `qwen35` files with merged weights and padded shapes
//! (`gguf_checkpoint/defuse.rs`), and because they declare a
//! multi-token-prediction head they do not ship.
//!
//! ```sh
//! cargo test -p turbospark-repack --test marlin_gguf_network --release -- --ignored --nocapture
//! ```

use model_io::ModelFamily;
use turbospark_repack::{
    arch_from_gguf, fetch_gguf_header, gguf_plan_refusal, gguf_speculation, GgufSpeculation,
    HttpRangeSource,
};

const MARLIN_4B: &str =
    "https://huggingface.co/SimeronAI/Marlin-4B/resolve/92fcf688d3b65357bf94021405d896c50af8ff53";
const MARLIN_9B: &str =
    "https://huggingface.co/SimeronAI/Marlin-9B/resolve/b745e56cf44f96511c66f46f1d374840a2a1f3e8";

#[test]
#[ignore = "network: reads a few MB off four remote GGUF headers"]
fn the_marlin_files_plan_as_headless_dense_qwen35() {
    for (url, hidden, ffn, tied) in [
        (
            format!("{MARLIN_4B}/Marlin-4B-Q4_K_M.gguf"),
            2560,
            9216,
            true,
        ),
        (
            format!("{MARLIN_4B}/Marlin-4B-IQ3_M.gguf"),
            2560,
            9216,
            true,
        ),
        (
            format!("{MARLIN_9B}/Marlin-9B-Q4_K_M.gguf"),
            4096,
            12_288,
            false,
        ),
        (
            format!("{MARLIN_9B}/Marlin-9B-Q6_K.gguf"),
            4096,
            12_288,
            false,
        ),
    ] {
        let h = fetch_gguf_header(&HttpRangeSource::new(&url)).expect("fetch GGUF header");
        // The two properties this file exists for. A re-upload without them
        // would leave the test green and proving nothing.
        assert!(
            h.tensors.contains_key("blk.0.attn_qkv_gate.weight"),
            "{url}"
        );
        assert!(
            h.tensors.contains_key("blk.0.ssm_beta_alpha.weight"),
            "{url}"
        );
        assert_eq!(h.metadata_u64("qwen35.nextn_predict_layers"), Some(1));

        let arch = arch_from_gguf(&h).expect("arch");
        assert_eq!(arch.family, ModelFamily::QwenGdnDense);
        assert_eq!(arch.num_layers, 32, "the undelivered head is not a layer");
        assert_eq!(arch.hidden_size, hidden);
        assert_eq!(arch.intermediate_size, ffn);
        assert_eq!(arch.tie_word_embeddings, tied);
        assert_eq!(arch.linear_attention.num_v_heads, 32);

        gguf_plan_refusal(&h).unwrap_or_else(|e| panic!("{url}: {e}"));
        assert_eq!(gguf_speculation(&h, &arch), Some(GgufSpeculation::NoHead));
    }
}
