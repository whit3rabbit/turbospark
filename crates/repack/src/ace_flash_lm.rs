//! Local intake of the ACE Music V1 Flash language model (`ace_flash_loop`).
//!
//! The source is the release's `lm-mlx-4bit` directory. Its `config.json`
//! says `model_type: qwen3_5`, and its tensors are a plain `qwen3_5` model's,
//! so nothing in the registry can tell it from one: the CALLER states the
//! family by calling this module, and the loop settings that make it a
//! different model come from `loop/`, which must be there.

use std::path::Path;

use model_io::ace_flash_loop_config::{AceFlashLoopConfig, ACE_FLASH_LOOP_CONFIG_FILE};
use model_io::{ArchConfig, ModelFamily};

use crate::gemma4_checkpoint::{
    parse_gemma4_quantization, write_gemma4_install_streamed, Gemma4Error, Gemma4Shards,
};
use crate::gguf_checkpoint::FileRangeSource;
use crate::qwen36_config::parse_qwen_gdn_dense_config;
use crate::ranged_download::RangeSource;
use crate::safetensors_header::{parse_header, SafetensorsHeader};

/// Files copied as they are, for the caller's tokenizer.
const SIDECARS: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];

/// The physical architecture of `config.json`: the dense `qwen3_5` text model
/// under this family's own name.
pub fn parse_ace_flash_lm_config(json: &str) -> Result<ArchConfig, Gemma4Error> {
    let mut arch = parse_qwen_gdn_dense_config(json)?;
    arch.family = ModelFamily::AceFlashLoop;
    Ok(arch)
}

/// The loop settings of `loop/config.json`. The starting-state table is not
/// in the checkpoint; its seed and size are the reference's own constants.
pub fn parse_ace_flash_loop_config(
    json: &str,
    arch: &ArchConfig,
) -> Result<AceFlashLoopConfig, Gemma4Error> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Source {
        layout: [u32; 3],
        depth: u32,
        injection: String,
        ortho_eps: f32,
    }
    let bad = |detail: String| Gemma4Error::Config(format!("loop/config.json: {detail}"));
    let source: Source = serde_json::from_str(json).map_err(|e| bad(e.to_string()))?;
    if source.injection != "orthoinj" {
        return Err(bad(format!("unknown injection {:?}", source.injection)));
    }
    let [head, core, tail] = source.layout;
    let total = [head, core, tail]
        .iter()
        .try_fold(0u32, |sum, &n| sum.checked_add(n));
    if total.map(i64::from) != Some(arch.num_layers) {
        return Err(bad(format!(
            "layout {:?} does not cover the model's {} layers",
            source.layout, arch.num_layers
        )));
    }
    let release = AceFlashLoopConfig::v1_flash();
    let config = AceFlashLoopConfig {
        core_start: head,
        core_end: head + core,
        default_depth: source.depth,
        ortho_eps: source.ortho_eps,
        ..release
    };
    config
        .validate_against(arch)
        .map_err(|e| bad(e.to_string()))?;
    Ok(config)
}

fn open_shard(path: &Path) -> Result<(SafetensorsHeader, FileRangeSource), Gemma4Error> {
    let fail = |e: String| Gemma4Error::Config(format!("{}: {e}", path.display()));
    let source = FileRangeSource::open(path).map_err(|e| fail(e.to_string()))?;
    let size = std::fs::metadata(path)
        .map_err(|e| fail(e.to_string()))?
        .len();
    let length = source.read_range(0, 8)?;
    let length = u64::from_le_bytes(
        length
            .try_into()
            .map_err(|_| fail("shorter than its length prefix".into()))?,
    );
    let end = length
        .checked_add(8)
        .filter(|&end| end <= size)
        .ok_or_else(|| fail("header runs past the end of the file".into()))?;
    let header = parse_header(&source.read_range(0, end)?, end).map_err(|e| fail(e.to_string()))?;
    Ok((header, source))
}

/// Writes the install of a local `lm-mlx-4bit` directory into `dir`, which
/// must not exist: the manifest and weights, the loop sidecar and the
/// tokenizer files. The vision tower in the checkpoint is left out.
pub fn write_ace_flash_lm_install(
    source: &Path,
    dir: &Path,
    model_id: &str,
    progress: impl FnMut(&str),
) -> Result<(ArchConfig, AceFlashLoopConfig), Box<dyn std::error::Error>> {
    if dir.exists() {
        return Err(format!("{} already exists", dir.display()).into());
    }
    let read = |name: &str| {
        std::fs::read_to_string(source.join(name))
            .map_err(|e| format!("{}: {e}", source.join(name).display()))
    };
    let config = read("config.json")?;
    let arch = parse_ace_flash_lm_config(&config)?;
    let quant = parse_gemma4_quantization(&config)?;
    let looped = parse_ace_flash_loop_config(&read("loop/config.json")?, &arch)?;

    let (trunk, trunk_source) = open_shard(&source.join("model.safetensors"))?;
    let (mut extra, extra_source) = open_shard(&source.join("loop/weights.safetensors"))?;
    let hidden = arch.hidden_size as u64;
    for (name, shape) in [
        ("projection.weight", vec![hidden, hidden]),
        ("dt_bias", vec![hidden]),
        ("log_a", vec![hidden]),
    ] {
        let found = extra.tensors.get(name).map(|t| &t.shape);
        if found != Some(&shape) {
            return Err(format!("loop weight {name}: expected {shape:?}, found {found:?}").into());
        }
    }
    if extra.tensors.len() != 3 {
        return Err("loop/weights.safetensors holds tensors this loop does not use".into());
    }
    extra.tensors = std::mem::take(&mut extra.tensors)
        .into_iter()
        .map(|(name, info)| (format!("loop.{name}"), info))
        .collect();

    let shards = Gemma4Shards::new(vec![
        (&trunk, &trunk_source as &dyn RangeSource),
        (&extra, &extra_source as &dyn RangeSource),
    ])?;
    write_gemma4_install_streamed(dir, &arch, model_id, &shards, &quant, progress)?;
    let sidecar = serde_json::to_string_pretty(&looped)?;
    std::fs::write(dir.join(ACE_FLASH_LOOP_CONFIG_FILE), sidecar + "\n")?;
    for name in SIDECARS {
        if source.join(name).exists() {
            std::fs::copy(source.join(name), dir.join(name))?;
        }
    }
    Ok((arch, looped))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOOP: &str = r#"{"layout":[8,8,8],"depth":2,"injection":"orthoinj","ortho_eps":1e-6}"#;

    #[test]
    fn the_release_loop_parses_to_the_documented_settings() {
        let parsed = parse_ace_flash_loop_config(LOOP, &model_io::ace_flash_lm()).unwrap();
        assert_eq!(parsed, AceFlashLoopConfig::v1_flash());
    }

    #[test]
    fn another_loop_is_refused() {
        let arch = model_io::ace_flash_lm();
        for (from, to) in [
            ("orthoinj", "add"),
            ("[8,8,8]", "[8,8,9]"),
            ("\"depth\":2", "\"depth\":4"),
            ("\"depth\"", "\"gate\":1,\"depth\""),
        ] {
            let json = LOOP.replace(from, to);
            assert_ne!(json, LOOP);
            assert!(parse_ace_flash_loop_config(&json, &arch).is_err(), "{json}");
        }
    }
}
