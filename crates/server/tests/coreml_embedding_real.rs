//! Real-model gate: `turbospark-server --embedding-model` opens the Core ML
//! EmbeddingGemma 2 install. The runtime's own gate does not cover this,
//! because the server loads a second tokenizer to count tokens, and the
//! install has no `tokenizer_config.json` for the chat loader.
//!
//! Model: `TURBOSPARK_EMBEDDINGGEMMA2_COREML_MODEL` (default
//! `~/models/coreml/embeddinggemma-2-coreml`). macOS 15 or newer.
//!
//!     cargo test --release -p turbospark-server --test coreml_embedding_real -- --ignored --nocapture

#![cfg(target_os = "macos")]

use std::path::PathBuf;

#[test]
#[ignore = "needs the Core ML EmbeddingGemma 2 checkpoint"]
fn the_server_opens_the_install_and_counts_its_tokens() {
    let dir = std::env::var_os("TURBOSPARK_EMBEDDINGGEMMA2_COREML_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var("HOME").unwrap_or_default())
                .join("models/coreml/embeddinggemma-2-coreml")
        });
    if !dir.is_dir() {
        eprintln!("skipping: {} not found", dir.display());
        return;
    }
    assert!(
        !dir.join("tokenizer_config.json").exists(),
        "the pinned install has no tokenizer_config.json, and one hides the fault"
    );
    let model = turbospark_server::open_embedding_model(&dir, "gemma".into()).expect("opens");
    assert!(model.supports_embeddings());
    assert!(!model.tokenizer().encode("a quick fox", false).is_empty());

    // One text over the limit is cut, and does not fail its batch.
    let long = "fox ".repeat(2 * model.max_context() as usize);
    let vectors = model.encode(&["a quick fox", &long]).expect("encodes");
    assert_eq!(vectors.len(), 2);
    for v in &vectors {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "norm {norm}");
    }
}
