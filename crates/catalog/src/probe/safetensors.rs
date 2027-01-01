//! The safetensors half of the probe: `model_type`, the affine width, and
//! the routed-expert stride.

use model_io::{ArchConfig, ModelFamily};

use super::{ProbeReport, Verdict};
use crate::hf::{Client, RepoRef};

pub(super) fn probe_safetensors(
    client: &Client,
    repo: &RepoRef,
    files: &[String],
) -> Result<ProbeReport, String> {
    let config_bytes = client.get(&repo.file_url("config.json"))?;
    let config_text = String::from_utf8(config_bytes)
        .map_err(|e| format!("config.json of {repo} is not UTF-8: {e}"))?;
    let mut report = evaluate_config(&config_text, repo, download_bytes(client, repo, files))?;
    if let Some(arch) = &report.arch {
        report.expert_stride = mlx_expert_stride(client, repo, files, arch);
    }
    Ok(report)
}

/// Every safetensors gate, against a `config.json` that is already in hand.
///
/// The network half of a safetensors probe is two GETs and a HEAD per shard;
/// this is the part that decides anything, and splitting it out is what lets
/// the refusal paths -- an unregistered `model_type`, an affine shape with no
/// kernels, an unquantized checkpoint -- be tested with no network.
pub fn evaluate_config(
    config_text: &str,
    repo: &RepoRef,
    download_bytes: Option<u64>,
) -> Result<ProbeReport, String> {
    let config: serde_json::Value = serde_json::from_str(config_text)
        .map_err(|e| format!("parsing config.json of {repo}: {e}"))?;

    // Read the string for the report even when it resolves to nothing: an
    // unrecognized `model_type` is far more useful printed than elided.
    let architecture = ["model_type"]
        .iter()
        .find_map(|k| config.get(*k).and_then(|v| v.as_str()))
        .or_else(|| {
            config
                .get("text_config")
                .and_then(|t| t.get("model_type"))
                .and_then(|v| v.as_str())
        })
        .map(str::to_string);

    let mut report = ProbeReport {
        repo: repo.clone(),
        kind: crate::SourceKind::Mlx,
        file: None,
        download_bytes,
        architecture: architecture.clone(),
        family: None,
        arch: None,
        types: Vec::new(),
        affine: None,
        mxfp4: false,
        expert_stride: None,
        trained_context: repack::trained_context_meta::from_config_json(config_text),
        sidecars_present: Vec::new(),
        sidecars_missing: Vec::new(),
        chat_template: None,
        verdict: Verdict::Runnable,
        adapter: None,
        speculation: None,
        warnings: Vec::new(),
    };

    // Before the registry lookup, so the refusal names what the model is
    // rather than calling a known checkpoint unknown.
    if let Some(owner) = repack::headless_tts_trunk_owner(&config) {
        report.refuse(repack::describe_headless_tts_trunk(owner));
        return Ok(report);
    }
    let Some(family) = repack::config_json_family(&config) else {
        report.refuse(format!(
            "config.json declares model_type {:?}, which is not in this port's registry \
             (crates/repack/src/arch_registry.rs). Bring-up checklist: docs/NEW_MODEL.md",
            architecture.as_deref().unwrap_or("<absent>")
        ));
        return Ok(report);
    };
    report.family = Some(family);

    // The family picks the parser. Each parser refuses a config that
    // positively claims another family, so this cannot silently mis-parse.
    let parsed = match family {
        ModelFamily::Gemma4 => repack::parse_gemma4_config(config_text).map_err(|e| e.to_string()),
        ModelFamily::QwenGdnMoe => {
            repack::parse_qwen_gdn_moe_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::QwenGdnDense => {
            repack::parse_qwen_gdn_dense_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::MuseGlimmer => {
            repack::parse_muse_glimmer_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen4Exp => {
            repack::parse_qwen4_exp_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen2Dense => {
            repack::parse_qwen2_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen3Dense => {
            repack::parse_qwen3_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Llama => repack::parse_llama_config(config_text).map_err(|e| e.to_string()),
        ModelFamily::Qwen3Vl => {
            repack::parse_qwen3_vl_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Flint => repack::parse_flint_config(config_text).map_err(|e| e.to_string()),
        ModelFamily::UnlimitedOcr2 => {
            repack::parse_unlimited_ocr2_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Lfm3 => repack::parse_lfm3_config(config_text).map_err(|e| e.to_string()),
        ModelFamily::Deepseek2 => {
            repack::parse_deepseek_vl2_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::MistralLarge5 => {
            repack::parse_mistral_large5_config(config_text).map_err(|e| e.to_string())
        }
        ModelFamily::NemotronH => {
            repack::parse_nemotron_h_config(config_text).map_err(|e| e.to_string())
        }
        other => Err(format!(
            "model_type resolves to {}, whose safetensors intake is not wired here; \
             this port installs that family from GGUF instead",
            other.as_str()
        )),
    };
    match parsed {
        Ok(arch) => report.arch = Some(arch),
        Err(e) => {
            report.refuse(e);
            return Ok(report);
        }
    }

    // The quantization shape, which for this intake is the whole question:
    // an unquantized checkpoint has no kernels here at all.
    //
    // **The PRESENCE of the block is checked separately from parsing it, and
    // that is not belt-and-braces.** `parse_gemma4_quantization` answers
    // `Gemma4Quant::default()` -- 4-bit, group 64 -- when the key is absent,
    // which is right for its own callers (they have already established the
    // checkpoint is MLX-quantized) and wrong here, where the caller is asking
    // whether it is. Inheriting that default makes every BF16 checkpoint on
    // Hugging Face probe as a runnable INT4 one. A default is a claim about
    // what silence means, and this module's question makes silence mean
    // something else (AGENTS.md Gotcha 39).
    let unquantized = if family == ModelFamily::MuseGlimmer {
        // A Muse repack may declare its MLX block as `quantization_config`
        // alone (`repack::muse_glimmer_quant_block`).
        repack::muse_glimmer_quant_block(&config).is_none()
    } else {
        config
            .get("quantization")
            .and_then(|v| v.as_object())
            .is_none()
    };
    // Quantize-on-install (`repack::quantize_on_install`): the install walk
    // writes exactly what `mlx_lm.convert` would have, so this checkpoint has
    // the same kernels as its mlx-community 4-bit conversion. Admitted per
    // family, each on its own real gate; every other family keeps the
    // refusal below verbatim.
    if unquantized && repack::quantize_on_install::family_admits_quantize_on_install(family) {
        if let Some(why) = repack::quantize_on_install::quantize_refusal(family, &config) {
            report.refuse(why);
            return Ok(report);
        }
        report.affine = Some((4, repack::quantize_on_install::group_for(4)));
        report.warnings.push(
            "config.json declares no quantization block: the install quantizes the BF16 \
             weights to MLX affine 4-bit at group 64 as they stream, or 8-bit with \
             --quantize 8 or 2-bit (group 128) with --quantize 2. The download is the \
             full-precision size; the install is about a quarter of it."
                .to_string(),
        );
        if family == model_io::ModelFamily::QwenGdnMoe {
            report.warnings.push(
                "the Qwen MoE quantizes at 4-bit only (its routed kernels read 3- or 4-bit \
                 experts); the router and shared-expert gate are written at 8-bit, as \
                 mlx-community's conversion does. The fused experts are held in memory one \
                 layer at a time while they quantize (about 1.5 GiB for the 35B-A3B)."
                    .to_string(),
            );
        }
        if family == model_io::ModelFamily::Gemma4 {
            report.warnings.push(
                "quantize-on-install for Gemma 4 covers the dense text trunk only; the vision \
                 tower is not installed"
                    .to_string(),
            );
        }
        if family == model_io::ModelFamily::MuseGlimmer {
            report.warnings.push(
                "quantize-on-install for Muse Glimmer installs the text trunk only; the vision \
                 tower is not carried (use pull-vision for images)"
                    .to_string(),
            );
        }
        if !matches!(
            family,
            model_io::ModelFamily::QwenGdnDense
                | model_io::ModelFamily::QwenGdnMoe
                | model_io::ModelFamily::Qwen3Dense
                | model_io::ModelFamily::Gemma4
                | model_io::ModelFamily::MuseGlimmer
        ) {
            // Only the qwen35 trunks (dense and MoE) have been diffed byte for
            // byte against a published mlx-community conversion; say so
            // rather than imply it for the others.
            report.warnings.push(format!(
                "quantize-on-install for the {} family has not been byte-checked against a \
                 published MLX conversion; judge the install on its own output",
                family.as_str()
            ));
        }
        return Ok(report);
    }
    if unquantized {
        report.refuse(
            "config.json declares no `quantization` block, so this is an unquantized \
             checkpoint. This intake installs MLX-quantized checkpoints only (4- or \
             8-bit group 64, 1- or 2-bit group 128); there is no kernel here for BF16 \
             or FP16 weight matrices. Look for an mlx-community conversion of this \
             model, or a GGUF of it."
                .to_string(),
        );
        return Ok(report);
    }
    // Flint parses through its own reader, as the install walk does
    // (`stream.rs`): it renames MLX per-tensor keys and admits 3-bit routed
    // experts, which the generic reader refuses.
    //
    // qwen4_exp has its own reader too: its MLX conversions mix 3/5/6/8-bit
    // widths and group-128 tensors, which the install rewrites losslessly
    // (`repack::reexpressed_affine_bits`) or reads with wide routed pairs.
    //
    // The qwen3_5 dense family reads through its own reader for the same
    // lossless rewrite: Lumine2's MLX build is 6-bit on every matrix. Muse
    // Glimmer too, for OptiQ's per-projection widths.
    //
    // Mistral 5 too: its block is affine at the top with mxfp4 routed planes
    // per tensor, the inverse of the one mixed shape the generic reader takes.
    let flint = family == ModelFamily::Flint;
    let qwen4 = family == ModelFamily::Qwen4Exp;
    let gdn_dense = family == ModelFamily::QwenGdnDense;
    let parsed_quant = if flint {
        repack::parse_flint_quantization(config_text)
    } else if qwen4 {
        repack::parse_qwen4_quantization(config_text)
    } else if gdn_dense {
        repack::parse_qwen_gdn_dense_quantization(config_text)
    } else if family == ModelFamily::MistralLarge5 {
        repack::parse_mistral_large5_quantization(config_text)
    } else if family == ModelFamily::NemotronH {
        repack::parse_nemotron_h_quantization(config_text)
    } else if family == ModelFamily::MuseGlimmer {
        // What a `--repo` pull installs: the text trunk, with the tower's own
        // overrides set aside when the tower is quantized (below).
        repack::parse_muse_glimmer_quantization(config_text, false)
    } else {
        repack::parse_gemma4_quantization(config_text)
    };
    if family == ModelFamily::MuseGlimmer {
        if let Ok(Some(warning)) = crate::stream::muse_text_only_warning(config_text) {
            report.warnings.push(warning);
        }
    }
    let family_admits = |name: &str, bits: u32, gs: u32| {
        (flint && repack::flint_admits_affine_shape(name, bits, gs))
            || (qwen4 && repack::qwen4_admits_affine_shape(name, bits, gs))
            || (gdn_dense && repack::qwen_gdn_dense_admits_affine_shape(name, bits, gs))
            || (family == ModelFamily::MuseGlimmer
                && repack::muse_glimmer_admits_affine_shape(name, bits, gs))
    };
    match parsed_quant {
        Ok(quant) => {
            // An mxfp4 checkpoint has one legal default shape, which the
            // parser enforced; only its affine overrides are affine, each at
            // its own group size, and the parser enforced those too.
            let mxfp4 = quant.mode == repack::QuantMode::Mxfp4;
            report.mxfp4 = mxfp4;
            if !mxfp4 {
                report.affine = Some((quant.default_bits, quant.group_size));
            }
            let mut bad: Vec<(u32, u32)> = Vec::new();
            if !mxfp4
                && !repack::is_supported_affine_shape(quant.default_bits, quant.group_size)
                && !family_admits("<default>", quant.default_bits, quant.group_size)
            {
                bad.push((quant.default_bits, quant.group_size));
            }
            for (name, bits) in &quant.bits_overrides {
                let shape = (*bits, quant.group_for(name));
                if !repack::is_supported_affine_shape(shape.0, shape.1)
                    && !family_admits(name, shape.0, shape.1)
                    && !bad.contains(&shape)
                {
                    bad.push(shape);
                }
            }
            if !bad.is_empty() {
                let shapes: Vec<String> = bad
                    .iter()
                    .map(|(b, g)| format!("{b}-bit at group {g}"))
                    .collect();
                report.refuse(format!(
                    "no kernels for {}. This port dispatches MLX affine at 4- or 8-bit \
                     group 64 and at 1- or 2-bit group 128, and the pairs are checked as \
                     whole conjunctions rather than as independent lists.",
                    shapes.join(", ")
                ));
            }
        }
        Err(e) => {
            report.refuse(format!(
                "config.json declares no usable quantization block ({e}). This intake \
                 installs MLX-quantized checkpoints only; an unquantized checkpoint has \
                 no kernels here."
            ));
            return Ok(report);
        }
    }

    Ok(report)
}

/// The length of every shard together. The first unknown one ends the walk: a
/// total missing a shard understates the download, and each failure can
/// already cost a full retry ladder.
fn download_bytes(client: &Client, repo: &RepoRef, files: &[String]) -> Option<u64> {
    files
        .iter()
        .filter(|f| f.ends_with(".safetensors"))
        .map(|f| client.content_length(&repo.file_url(f)).ok().flatten())
        .sum::<Option<u64>>()
        .filter(|&bytes| bytes > 0)
}

/// Bytes of ONE routed expert in an MLX install, off the shard headers that
/// hold the first routed layer. The first shard need not: a model with dense
/// leading layers can have no expert in it.
///
/// The two routed markers differ per family (`.mlp.switch_mlp.` for Qwen,
/// `.experts.switch_glu.` for Gemma) and an unrecognized one is NOT an error
/// here: it means the model is dense, or that its experts live somewhere this
/// probe does not look, and either way the answer is "no stride reported"
/// rather than a wrong number.
fn mlx_expert_stride(
    client: &Client,
    repo: &RepoRef,
    files: &[String],
    arch: &ArchConfig,
) -> Option<u64> {
    if arch.num_experts <= 0 {
        return None;
    }
    let layer = format!("layers.{}.", arch.routed_layers().first()?);
    let routed = |name: &str| {
        [".mlp.switch_mlp.", ".mixer.switch_mlp.", ".experts.switch_glu."]
            .iter()
            .any(|marker| name.contains(marker))
            && name.contains(&layer)
            // An MTP head numbers its own layers from 0.
            && !name.contains("mtp.")
    };
    let mut total = 0u64;
    for shard in shards_holding(client, repo, files, &routed)? {
        let source =
            repack::HttpRangeSource::new(repo.file_url(shard)).with_optional_token(client.token());
        let header = repack::fetch_safetensors_header(&source).ok()?;
        let here = header
            .tensors
            .iter()
            .filter(|(name, _)| routed(name))
            .map(|(_, info)| info.data_offsets.1.saturating_sub(info.data_offsets.0))
            .fold(0u64, u64::saturating_add);
        // Shards are written in layer order, so the layer ends at the first
        // shard without it. Only an unindexed listing reaches this.
        if here == 0 && total > 0 {
            break;
        }
        total = total.saturating_add(here);
    }
    (total > 0).then(|| total / arch.num_experts as u64)
}

/// The shards whose headers can hold a `wanted` tensor: the index's answer, or
/// every shard in order when the repository publishes no index.
fn shards_holding<'a>(
    client: &Client,
    repo: &RepoRef,
    files: &'a [String],
    wanted: &dyn Fn(&str) -> bool,
) -> Option<Vec<&'a String>> {
    const INDEX: &str = "model.safetensors.index.json";
    let shards = files.iter().filter(|f| f.ends_with(".safetensors"));
    if !files.iter().any(|f| f == INDEX) {
        return Some(shards.collect());
    }
    let bytes = client.get(&repo.file_url(INDEX)).ok()?;
    let index: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    let named: std::collections::BTreeSet<&str> = index
        .get("weight_map")?
        .as_object()?
        .iter()
        .filter(|(name, _)| wanted(name))
        .filter_map(|(_, shard)| shard.as_str())
        .collect();
    Some(shards.filter(|f| named.contains(f.as_str())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_source::tests::{fixture_server, set_endpoint, ENDPOINT_LOCK, REVISION};
    use std::collections::BTreeMap;

    /// A shard whose tensors are `(name, bytes)`, padded past the first range
    /// the header fetch asks for.
    fn shard(tensors: &[(&str, u64)]) -> Vec<u8> {
        let mut at = 0;
        let mut header = serde_json::Map::new();
        for (name, bytes) in tensors {
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "U8", "shape": [bytes], "data_offsets": [at, at + bytes]}),
            );
            at += bytes;
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header);
        out.resize(out.len() + at as usize + (1 << 20), 0);
        out
    }

    fn stride(files: Vec<(&str, Vec<u8>)>, arch: &ArchConfig) -> Option<u64> {
        let _lock = ENDPOINT_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let names: Vec<String> = files.iter().map(|(name, _)| name.to_string()).collect();
        let server = fixture_server(BTreeMap::from_iter(
            files
                .into_iter()
                .map(|(name, body)| (name.to_string(), body)),
        ));
        let (_reset, client) = set_endpoint(&server);
        let repo = RepoRef::new("owner/model", REVISION);
        mlx_expert_stride(&client, &repo, &names, arch)
    }

    const FIRST: &str = "model-00001-of-00003.safetensors";
    const SECOND: &str = "model-00002-of-00003.safetensors";
    const THIRD: &str = "model-00003-of-00003.safetensors";

    /// Flint's first two layers are dense, so its first shard need not hold a
    /// single expert, and one routed layer can straddle two shards.
    #[test]
    fn the_stride_is_read_from_the_first_routed_layer_wherever_it_is() {
        let arch = model_io::known_architecture(ModelFamily::Flint);
        assert_eq!(arch.num_dense_leading_layers, 2);
        let experts = arch.num_experts as u64;
        let shards = || {
            vec![
                (FIRST, shard(&[("model.layers.0.mlp.gate_proj.weight", 64)])),
                (
                    SECOND,
                    shard(&[(
                        "model.layers.2.mlp.switch_mlp.gate_proj.weight",
                        8 * experts,
                    )]),
                ),
                (
                    THIRD,
                    shard(&[
                        ("model.layers.2.mlp.switch_mlp.up_proj.weight", 8 * experts),
                        ("model.layers.3.mlp.switch_mlp.up_proj.weight", 64 * experts),
                        // Neither a deeper layer nor the drafter's own.
                        (
                            "model.layers.22.mlp.switch_mlp.up_proj.weight",
                            64 * experts,
                        ),
                        ("mtp.layers.2.mlp.switch_mlp.up_proj.weight", 64 * experts),
                    ]),
                ),
            ]
        };
        let index = serde_json::json!({"weight_map": {
            "model.layers.0.mlp.gate_proj.weight": FIRST,
            "model.layers.2.mlp.switch_mlp.gate_proj.weight": SECOND,
            "model.layers.2.mlp.switch_mlp.up_proj.weight": THIRD,
            "model.layers.3.mlp.switch_mlp.up_proj.weight": THIRD,
        }});
        let mut indexed = shards();
        indexed.push((
            "model.safetensors.index.json",
            index.to_string().into_bytes(),
        ));
        assert_eq!(stride(indexed, &arch), Some(16));
        // A sharded repository may publish no index.
        assert_eq!(stride(shards(), &arch), Some(16));
    }

    /// A shard with no known length leaves the total unknown, never short.
    #[test]
    fn the_download_size_covers_every_shard_or_is_unknown() {
        let _lock = ENDPOINT_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let server = fixture_server(BTreeMap::from([
            (FIRST.to_string(), vec![0; 40]),
            (SECOND.to_string(), vec![0; 2]),
        ]));
        let (_reset, client) = set_endpoint(&server);
        let repo = RepoRef::new("owner/model", REVISION);
        let size = |names: &[&str]| {
            let names: Vec<String> = names.iter().map(|name| name.to_string()).collect();
            download_bytes(&client, &repo, &names)
        };
        assert_eq!(size(&["config.json", FIRST, SECOND]), Some(42));
        // The server does not have the third.
        assert_eq!(size(&[FIRST, SECOND, THIRD]), None);
        assert_eq!(size(&["config.json"]), None);
    }

    #[test]
    fn a_layer_zero_expert_still_gives_the_stride() {
        let arch = model_io::known_architecture(ModelFamily::Gemma4);
        let experts = arch.num_experts as u64;
        let name = "language_model.model.layers.0.experts.switch_glu.up_proj.weight";
        let body = shard(&[(name, 24 * experts)]);
        assert_eq!(stride(vec![("model.safetensors", body)], &arch), Some(24));
        let dense = shard(&[("model.layers.0.mlp.up_proj.weight", 64)]);
        assert_eq!(stride(vec![("model.safetensors", dense)], &arch), None);
    }
}
