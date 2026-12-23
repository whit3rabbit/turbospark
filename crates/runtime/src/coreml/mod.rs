//! Core ML model pipelines. Each submodule turns one Core ML export (the
//! FluidInference ones, plus the eg2demo word-CTC experiment) into a
//! TurboSpark capability; `turbospark-coreml` does the Objective-C work.
//! See `docs/COREML.md`.

use std::path::Path;

pub mod diarization;
pub mod embedding_gemma2;
pub mod embedding_gemma2_media;
pub mod embeddinggemma2_ctc;
pub mod parakeet;
pub mod parakeet_unified;
pub mod parakeet_unified_stream;
pub mod unlimited_ocr;

pub use diarization::{Diarization, DiarizationCoreMl, DiarizationOptions, SpeakerTurn};
pub use embedding_gemma2::{EmbeddingGemma2CoreMl, EmbeddingGemma2Options};
pub use embedding_gemma2_media::AudioWindowEmbedding;
pub use parakeet::{ParakeetCoreMl, ParakeetCoreMlOptions};
pub use parakeet_unified::{ParakeetUnifiedCoreMl, UnifiedOptions};
pub use parakeet_unified_stream::{StreamUpdate, StreamWord, UnifiedStream};
pub use unlimited_ocr::{OcrEvent, OcrOptions, OcrPage, OcrResult, OcrStats, UnlimitedOcrCoreMl};

/// Which Core ML pipeline a model directory holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreMlLayout {
    /// FluidInference Parakeet TDT export: Preprocessor, Encoder, Decoder,
    /// JointDecisionv3 plus `parakeet_vocab.json`, or FluidVoice's Fluid
    /// Speech Pro export (`JointDecision`, see [`parakeet::ParakeetExport`]).
    ParakeetTdt,
    /// FluidInference Parakeet Unified EN streaming export: decoder, joint
    /// decision, `vocab.json`, `config.json` and one streaming encoder.
    /// Streaming only, through `ts_audio_stream_*`; batch opens refuse it.
    ParakeetUnified,
    /// FluidInference EmbeddingGemma 2 export: the multifunction text
    /// package, the bf16 token table, `tokenizer.json` and `config.json`
    /// (audio and vision packages optional).
    EmbeddingGemma2,
    /// FluidInference speaker diarization export, the pyannote community-1
    /// set: Segmentation, FBank, Embedding and PldaRho plus
    /// `plda-parameters.json`.
    SpeakerDiarization,
}

impl CoreMlLayout {
    pub fn family(self) -> &'static str {
        match self {
            Self::ParakeetTdt => "parakeet_tdt",
            Self::ParakeetUnified => "parakeet_unified",
            Self::EmbeddingGemma2 => "embeddinggemma2",
            Self::SpeakerDiarization => diarization::FAMILY,
        }
    }
}

/// Recognizes a Core ML model directory by its files. These exports ship no
/// `model_type`, so dispatch that reads `config.json` first must call this
/// before it. A directory that is not a known layout returns `None` and the
/// caller falls through to its usual checks.
pub fn detect_layout(dir: &Path) -> Option<CoreMlLayout> {
    if parakeet::ParakeetExport::detect(dir).is_some() {
        return Some(CoreMlLayout::ParakeetTdt);
    }
    if [parakeet_unified::DECODER, parakeet_unified::JOINT]
        .iter()
        .all(|d| dir.join(d).is_dir())
        && [parakeet_unified::CONFIG, parakeet_unified::VOCAB]
            .iter()
            .all(|f| dir.join(f).is_file())
        && !parakeet_unified::encoder_bundles(dir).is_empty()
    {
        return Some(CoreMlLayout::ParakeetUnified);
    }
    // The token table comes as bf16 or as int8 plus its row scales;
    // `EmbeddingGemma2CoreMl::open` takes either, by what config.json names.
    let has = |files: &[&str]| files.iter().all(|f| dir.join(f).is_file());
    if dir.join(embedding_gemma2::TEXT_PACKAGE).is_dir()
        && has(&[embedding_gemma2::TOKENIZER, embedding_gemma2::CONFIG])
        && (has(&[embedding_gemma2::TOKEN_TABLE])
            || has(&[
                embedding_gemma2::TOKEN_TABLE_I8,
                embedding_gemma2::TOKEN_TABLE_I8_SCALE,
            ]))
    {
        return Some(CoreMlLayout::EmbeddingGemma2);
    }
    if diarization::REQUIRED_DIRS
        .iter()
        .all(|d| dir.join(d).is_dir())
        && dir.join(diarization::PLDA_FILE).is_file()
    {
        return Some(CoreMlLayout::SpeakerDiarization);
    }
    None
}

/// Where compiled packages are cached: inside the install, so it moves and
/// is removed with it and no new store path is introduced.
pub(crate) fn cache_root(dir: &Path) -> std::path::PathBuf {
    dir.join(".compiled")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_parakeet_only_with_every_part() {
        let d = std::env::temp_dir().join(format!(
            "ts-coreml-layout-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for sub in parakeet::REQUIRED_DIRS {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        assert_eq!(detect_layout(&d), None, "vocab missing");
        std::fs::write(d.join(parakeet::VOCAB_FILE), b"{}").unwrap();
        assert_eq!(detect_layout(&d), Some(CoreMlLayout::ParakeetTdt));
        std::fs::remove_dir_all(d.join("Decoder.mlmodelc")).unwrap();
        assert_eq!(detect_layout(&d), None, "decoder missing");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn detects_parakeet_unified_only_with_every_part() {
        let d = std::env::temp_dir().join(format!(
            "ts-coreml-layout-unified-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for sub in [parakeet_unified::DECODER, parakeet_unified::JOINT] {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        for f in [parakeet_unified::CONFIG, parakeet_unified::VOCAB] {
            std::fs::write(d.join(f), b"{}").unwrap();
        }
        assert_eq!(detect_layout(&d), None, "encoder missing");
        std::fs::create_dir_all(d.join("parakeet_unified_encoder_streaming_70_7_7_int8.mlmodelc"))
            .unwrap();
        assert_eq!(detect_layout(&d), Some(CoreMlLayout::ParakeetUnified));
        std::fs::remove_file(d.join(parakeet_unified::VOCAB)).unwrap();
        assert_eq!(detect_layout(&d), None, "vocabulary missing");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn detects_embeddinggemma2_only_with_every_part() {
        let d = std::env::temp_dir().join(format!(
            "ts-coreml-layout-eg2-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(d.join(embedding_gemma2::TEXT_PACKAGE)).unwrap();
        for f in [embedding_gemma2::TOKEN_TABLE, embedding_gemma2::TOKENIZER] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert_eq!(detect_layout(&d), None, "config missing");
        std::fs::write(d.join(embedding_gemma2::CONFIG), b"{}").unwrap();
        assert_eq!(detect_layout(&d), Some(CoreMlLayout::EmbeddingGemma2));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Every EmbeddingGemma 2 row the catalog ships, by the row's own file
    /// list, so a new table layout cannot install and then fail to open.
    #[test]
    fn detects_every_catalog_embedding_gemma2_layout() {
        let rows: serde_json::Value = serde_json::from_slice(
            &std::fs::read(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../catalog/src/embedding_models.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let mut seen = 0;
        for row in rows["profiles"].as_array().unwrap() {
            if row["family"] != "embeddinggemma2" {
                continue;
            }
            seen += 1;
            let alias = row["alias"].as_str().unwrap();
            let d = std::env::temp_dir().join(format!("ts-coreml-{alias}-{}", std::process::id()));
            for asset in row["assets"].as_array().unwrap() {
                let path = d.join(asset["path"].as_str().unwrap());
                std::fs::create_dir_all(path.parent().unwrap()).unwrap();
                std::fs::write(path, b"x").unwrap();
            }
            assert_eq!(
                detect_layout(&d),
                Some(CoreMlLayout::EmbeddingGemma2),
                "{alias}"
            );
            if d.join(embedding_gemma2::TOKEN_TABLE_I8).is_file() {
                std::fs::remove_file(d.join(embedding_gemma2::TOKEN_TABLE_I8_SCALE)).unwrap();
                assert_eq!(detect_layout(&d), None, "{alias} without its scales");
            }
            std::fs::remove_dir_all(&d).unwrap();
        }
        assert_eq!(seen, 2, "the bf16 and the int8 row");
    }

    #[test]
    fn detects_speaker_diarization_only_with_every_part() {
        let d = std::env::temp_dir().join(format!(
            "ts-coreml-layout-diar-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for sub in diarization::REQUIRED_DIRS {
            std::fs::create_dir_all(d.join(sub)).unwrap();
        }
        assert_eq!(detect_layout(&d), None, "PLDA parameters missing");
        std::fs::write(d.join(diarization::PLDA_FILE), b"{}").unwrap();
        assert_eq!(detect_layout(&d), Some(CoreMlLayout::SpeakerDiarization));
        std::fs::remove_dir_all(d.join("Embedding.mlmodelc")).unwrap();
        assert_eq!(detect_layout(&d), None, "embedding missing");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
