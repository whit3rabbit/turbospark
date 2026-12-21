//! Text to vectors for the server and the app: the portable
//! [`BertEmbedder`] behind this module's directory checks.

use std::path::Path;

use model_io::encoder_config::EncoderConfig;
use turbospark_embeddings::bert::BertEmbedder;
use turbospark_embeddings::l2_normalize;
use turbospark_embeddings::st_config::PoolingConfig;

use super::check_encoder_dir;
use crate::model_dir_read::{read_bounded, read_bounded_string, CONFIG_LIMIT, TOKENIZER_LIMIT};

/// What [`BertEmbedder`] reads whole, with no cap of its own.
const CAPPED: &[(&str, u64)] = &[
    ("modules.json", CONFIG_LIMIT),
    ("config_sentence_transformers.json", CONFIG_LIMIT),
    ("sentence_bert_config.json", CONFIG_LIMIT),
    ("sentence_roberta_config.json", CONFIG_LIMIT),
    ("sentence_distilbert_config.json", CONFIG_LIMIT),
    ("sentence_camembert_config.json", CONFIG_LIMIT),
    ("sentence_albert_config.json", CONFIG_LIMIT),
    ("sentence_xlm-roberta_config.json", CONFIG_LIMIT),
    ("sentence_xlnet_config.json", CONFIG_LIMIT),
    ("tokenizer_config.json", CONFIG_LIMIT),
    ("tokenizer.json", TOKENIZER_LIMIT),
];

/// A BERT or XLM-RoBERTa embedding model with CLS pooling.
///
/// Text is cut to the model's own limit, not to the one `tokenizer.json`
/// happens to carry: arctic-embed-l-v2.0 ships 512 there and reads 8192.
pub struct TextEncoder {
    model: BertEmbedder,
}

impl TextEncoder {
    pub fn open(dir: &Path) -> Result<Self, String> {
        check_encoder_dir(dir)?;
        let config_path = dir.join("config.json");
        let text = read_bounded_string(&config_path, CONFIG_LIMIT)
            .map_err(|e| format!("failed to read {}: {e}", config_path.display()))?;
        // For its ceilings: the embedder sizes a Vec from the layer count
        // before it has checked a tensor.
        let config = EncoderConfig::from_json_str(&text)
            .map_err(|e| format!("failed to parse {}: {e}", config_path.display()))?;
        for (name, limit) in CAPPED {
            match read_bounded(&dir.join(name), *limit) {
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    if *name == "tokenizer.json" {
                        return Err("tokenizer.json is missing".into());
                    }
                }
                Err(e) => return Err(format!("failed to read {name}: {e}")),
            }
        }
        let model = if dir.join("1_Pooling").join("config.json").is_file() {
            BertEmbedder::load(dir)
        } else {
            // `check_pooling` lets a directory without one through as CLS.
            let mut cls = PoolingConfig::mean(config.hidden_size);
            cls.mean = false;
            cls.cls = true;
            BertEmbedder::load_with_pooling(dir, cls)
        }
        .map_err(|e| e.to_string())?;
        Ok(Self { model })
    }

    pub fn vocab_size(&self) -> usize {
        self.model.config().vocab_size
    }

    /// Longest text in tokens, special tokens included. The rest is cut.
    pub fn max_tokens(&self) -> usize {
        self.model.max_seq_length()
    }

    /// One unit-length vector per text, in order.
    pub fn encode_batch_text(&self, texts: &[&str]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = self
            .model
            .embed_batch(texts, None)
            .map_err(|e| e.to_string())?;
        // Not every checkpoint lists a Normalize module; callers expect it.
        out.iter_mut().for_each(|v| {
            l2_normalize(v);
        });
        Ok(out)
    }
}
