//! The real encoder embedding backend: a live `TextEncoder` behind [`ChatModel`].

use std::path::Path;
use std::sync::Arc;

use runtime::encoder::TextEncoder;
use runtime::{GenerationConfig, LogitProducer, RawDecodeProgress, RawDecodeResult, RuntimeError};
use tokenizer::MfTokenizer;

use crate::model::ChatModel;
use crate::queue::GenerationQueue;

/// Batches encoded at once. The encoder is single-threaded CPU work over
/// shared weights, so a few run side by side; without a limit, a client's
/// timed-out retries pile up on the blocking pool that chat generation needs.
const ENCODER_PERMITS: usize = 4;

/// A live encoder model for embedding generation.
pub struct RealEncoderModel {
    tokenizer: MfTokenizer,
    runner: TextEncoder,
    model_id: String,
    queue: Arc<GenerationQueue>,
}

impl RealEncoderModel {
    /// Opens an encoder model from a directory containing `config.json`,
    /// `model.safetensors`, and `tokenizer.json`.
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let runner = TextEncoder::open(model_dir)?;
        let model_id = model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("encoder")
            .to_string();

        let tokenizer = MfTokenizer::load_for_embeddings(model_dir)
            .map_err(|e| format!("failed to load tokenizer from {}: {e}", model_dir.display()))?;

        Ok(Self {
            tokenizer,
            runner,
            model_id,
            queue: GenerationQueue::with_permits(ENCODER_PERMITS),
        })
    }

    pub fn with_model_id(mut self, id: String) -> Self {
        self.model_id = id;
        self
    }
}

impl ChatModel for RealEncoderModel {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.tokenizer
    }

    fn vocab_size(&self) -> usize {
        self.runner.vocab_size()
    }

    fn max_context(&self) -> u32 {
        self.runner.max_tokens() as u32
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    // An encoder has no generative completion path, so advertising a
    // Claude-discoverable alias for it would put an unusable choice in the
    // Claude Code model picker.
    fn model_aliases(&self) -> Vec<String> {
        Vec::new()
    }

    fn supports_embeddings(&self) -> bool {
        true
    }

    fn generation_queue(&self) -> Option<Arc<GenerationQueue>> {
        Some(Arc::clone(&self.queue))
    }

    fn encode(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        self.runner.encode_batch_text(texts)
    }

    fn with_producer(
        &self,
        _f: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        Err(RuntimeError::Producer(format!(
            "model '{}' is an embedding model and does not support generative completions",
            self.model_id
        )))
    }

    fn run_completion(
        &self,
        _prompt_ids: &[foundation::TokenId],
        _config: &GenerationConfig,
        _images: Option<&crate::vision::RequestImages>,
        _cancel: runtime::CancelFlag<'_>,
        _on_progress: &mut dyn FnMut(RawDecodeProgress),
    ) -> Result<RawDecodeResult, RuntimeError> {
        Err(RuntimeError::Producer(format!(
            "model '{}' is an embedding model and does not support generative completions",
            self.model_id
        )))
    }
}
