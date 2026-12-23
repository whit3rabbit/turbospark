//! EmbeddingGemma 2 on Core ML behind [`ChatModel`], for `/v1/embeddings`
//! and Ollama `/api/embed`. Sibling of `encoder_model.rs`.
//!
//! Requests carry no task, so texts embed without a prompt prefix. The
//! handler's generic `dimensions` truncation plus re-normalization is the
//! model's Matryoshka rule, so full 768-d vectors are returned here.

use std::path::Path;
use std::sync::Arc;

use runtime::coreml::{EmbeddingGemma2CoreMl, EmbeddingGemma2Options};
use runtime::{GenerationConfig, LogitProducer, RawDecodeProgress, RawDecodeResult, RuntimeError};
use tokenizer::MfTokenizer;

use crate::model::ChatModel;
use crate::queue::GenerationQueue;

pub struct CoreMlEmbeddingModel {
    tokenizer: MfTokenizer,
    model: EmbeddingGemma2CoreMl,
    model_id: String,
    /// One at a time: every call runs on the same Neural Engine program.
    queue: Arc<GenerationQueue>,
}

impl CoreMlEmbeddingModel {
    pub fn open(model_dir: &Path) -> Result<Self, String> {
        let model = EmbeddingGemma2CoreMl::open(model_dir, &EmbeddingGemma2Options::from_env()?)?;
        // Usage accounting counts tokens with the server's tokenizer type. Not
        // the chat loader: the install has no `tokenizer_config.json` to name
        // the `<bos>` and `<eos>` that one requires.
        let tokenizer = MfTokenizer::load_for_embeddings(model_dir)
            .map_err(|e| format!("failed to load tokenizer from {}: {e}", model_dir.display()))?;
        let model_id = model_dir
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("embeddinggemma-2-coreml")
            .to_string();
        Ok(Self {
            tokenizer,
            model,
            model_id,
            queue: GenerationQueue::shared(),
        })
    }

    pub fn with_model_id(mut self, id: String) -> Self {
        self.model_id = id;
        self
    }

    fn no_generation(&self) -> RuntimeError {
        RuntimeError::Producer(format!(
            "model '{}' is an embedding model and does not support generative completions",
            self.model_id
        ))
    }
}

impl ChatModel for CoreMlEmbeddingModel {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.tokenizer
    }

    fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    fn max_context(&self) -> u32 {
        self.model.max_tokens() as u32
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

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
        self.model.embed_texts(texts, None, None)
    }

    fn with_producer(
        &self,
        _f: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        Err(self.no_generation())
    }

    fn run_completion(
        &self,
        _prompt_ids: &[foundation::TokenId],
        _config: &GenerationConfig,
        _images: Option<&crate::vision::RequestImages>,
        _cancel: runtime::CancelFlag<'_>,
        _on_progress: &mut dyn FnMut(RawDecodeProgress),
    ) -> Result<RawDecodeResult, RuntimeError> {
        Err(self.no_generation())
    }
}

/// The public id of the embedding model `model_arg` named: an alias keeps its
/// name, and a path gives only its last component. `/v1/models` shows the id
/// to every client, and a full path names the user and the disk layout.
fn embedding_model_id(dir: &Path, model_arg: &str) -> String {
    let path = Path::new(model_arg);
    if dir != path && !path.is_dir() {
        return model_arg.to_string();
    }
    // `.` and `..` have no name of their own.
    path.file_name()
        .map(|name| name.to_os_string())
        .or_else(|| Some(dir.canonicalize().ok()?.file_name()?.to_os_string()))
        .map_or_else(
            || "embedding-model".to_string(),
            |name| name.to_string_lossy().into_owned(),
        )
}

/// Opens an embedding model directory with the backend its layout needs:
/// the Core ML EmbeddingGemma 2 export, or a safetensors encoder. `model_arg`
/// is the alias or path that resolved to `dir`.
pub fn open_embedding_model(dir: &Path, model_arg: String) -> Result<Arc<dyn ChatModel>, String> {
    let model_id = embedding_model_id(dir, &model_arg);
    if runtime::coreml::detect_layout(dir) == Some(runtime::coreml::CoreMlLayout::EmbeddingGemma2) {
        return Ok(Arc::new(
            CoreMlEmbeddingModel::open(dir)?.with_model_id(model_id),
        ));
    }
    Ok(Arc::new(
        crate::RealEncoderModel::open(dir)?.with_model_id(model_id),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_argument_publishes_only_the_directory_name() {
        let root = std::env::temp_dir().join(format!("turbospark-emb-id-{}", std::process::id()));
        let dir = root.join("bge-small");
        std::fs::create_dir_all(&dir).unwrap();
        let absolute = dir.to_str().unwrap().to_string();
        // The C ABI hands over the canonical directory, which on macOS is not
        // the argument for anything under /var or /tmp.
        let canonical = dir.canonicalize().unwrap();
        for (resolved, arg) in [
            (dir.as_path(), absolute.clone()),
            (canonical.as_path(), absolute.clone()),
            (dir.as_path(), format!("{absolute}/")),
            (dir.as_path(), format!("{absolute}/.")),
            (canonical.as_path(), format!("{absolute}/../bge-small/")),
        ] {
            assert_eq!(embedding_model_id(resolved, &arg), "bge-small", "{arg}");
        }
        // Tests run in the crate's directory, so these exist without a chdir.
        for arg in ["src", "./src", "src/", "../server/src"] {
            assert_eq!(embedding_model_id(Path::new(arg), arg), "src", "{arg}");
        }
        assert_eq!(embedding_model_id(Path::new("."), "."), "server");
        assert_eq!(embedding_model_id(&canonical, "my-alias"), "my-alias");
        std::fs::remove_dir_all(&root).unwrap();
    }
}
