use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use model_io::{ArchConfig, ModelFamily, VisionConfig};
use repack::{
    ByteProgressCallback, CancelFlag, Gemma4Shards, HttpRangeSource, RangeSource, SafetensorsHeader,
};

use crate::hf::{Client, RepoRef};
use crate::install::{InstallPlan, INSTALL_CANCELLED};

/// Stage line emitted once when a weights walk begins. Download and pack are
/// interleaved for the whole walk (each layer is fetched, converted and
/// written in turn), so this names the combined phase for a UI instead of
/// leaving it to guess from the prose. Deliberately free of the words a
/// prose matcher keys on (pack, verify, download, ...), so an older client
/// ignores it rather than misreading it.
pub(crate) const PHASE_TRANSFER: &str = "[phase] transfer";

/// The one place every `HttpRangeSource` of a walk is built, so the cancel
/// flag is attached to each of them exactly once. `None` is the CLI's
/// unstoppable shape, byte-for-byte as before.
pub(crate) fn range_source(
    url: String,
    byte_progress: Option<&ByteProgressCallback>,
    client: &Client,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
) -> HttpRangeSource {
    let mut source = match byte_progress {
        Some(cb) => HttpRangeSource::with_progress(url, Arc::clone(cb)),
        None => HttpRangeSource::new(url),
    }
    .with_optional_token(client.token());
    if let Some(cache_dir) = cache_dir {
        source = source.with_cache_dir(cache_dir);
    }
    match cancel {
        Some(flag) => source.with_cancel(flag.clone()),
        None => source,
    }
}

/// The folder of completed network ranges inside an install being streamed.
pub(crate) const DOWNLOAD_CACHE_DIR: &str = ".download-cache";

/// Immutable repository URLs can safely retain completed network ranges
/// between failed walks. Floating branches must never reuse cached bytes.
pub(crate) fn immutable_download_cache(dir: &Path, repo: &RepoRef) -> Option<PathBuf> {
    (repo.revision.len() == 40 && repo.revision.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .then(|| dir.join(DOWNLOAD_CACHE_DIR))
}

fn download_cache_for_install(dir: &Path, repo: &RepoRef, disabled: bool) -> Option<PathBuf> {
    if disabled {
        None
    } else {
        immutable_download_cache(dir, repo)
    }
}

fn download_cache_disabled() -> bool {
    std::env::var("TURBOSPARK_DISABLE_DOWNLOAD_CACHE").as_deref() == Ok("1")
}

/// Step-boundary cancel check for the whole-file GETs (`config.json`, a
/// shard index) that bypass `HttpRangeSource` and so cannot see the flag
/// mid-download. Those files are KB-scale, so a boundary check is the
/// right granularity for them.
fn check_cancelled(cancel: Option<&CancelFlag>) -> Result<(), String> {
    match cancel {
        Some(flag) if flag.checkpoint().is_err() => Err(INSTALL_CANCELLED.to_string()),
        _ => Ok(()),
    }
}

/// The error of a walk, as [`INSTALL_CANCELLED`] when its caller cancelled
/// it. Every layer between a range read and here has turned its error into
/// prose by then, so the flag, not the text, says which one this is.
fn cancelled_walk<T>(result: Result<T, String>, cancel: Option<&CancelFlag>) -> Result<T, String> {
    result.map_err(|error| match cancel {
        Some(flag) if flag.is_cancelled() => INSTALL_CANCELLED.to_string(),
        _ => error,
    })
}

pub(crate) fn stream_gguf(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    selected_files: Option<&[String]>,
) -> Result<ArchConfig, String> {
    let walked = walk_gguf(
        plan,
        dir,
        client,
        progress,
        byte_progress,
        cancel,
        selected_files,
    );
    cancelled_walk(walked, cancel)
}

fn walk_gguf(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    selected_files: Option<&[String]>,
) -> Result<ArchConfig, String> {
    if crate::gguf_head_graft::restore_interrupted_graft(dir)? {
        progress("an earlier pull stopped while adding its head; starting the install again");
    }
    let file = plan
        .file
        .as_deref()
        .ok_or_else(|| "a gguf install needs a filename".to_string())?;
    // A standalone head GGUF, grafted after the trunk is in place
    // (`gguf_head_graft`). Streamed over ranges with no persistent cache:
    // the cache lives inside the directory the graft clones.
    let head = match (&plan.mtp, &plan.mtp_file) {
        (Some(repo), Some(head_file)) => Some((
            range_source(
                client.pin_revision(repo, cancel)?.file_url(head_file),
                byte_progress,
                client,
                cancel,
                None,
            ),
            format!("{repo} {head_file}"),
        )),
        (None, Some(head_file)) => {
            return Err(format!(
                "mtp file {head_file:?} names no repository to fetch it from"
            ))
        }
        _ => None,
    };
    if let Some(existing) = &plan.reuse_trunk_from {
        // Only the head crosses the network. `--reuse-trunk-from` (the CLI)
        // has already matched the install's recorded repo and revision.
        let Some((source, label)) = &head else {
            return Err(format!(
                "{}: reusing an existing trunk needs a row whose mtp source names a head \
                 GGUF file to graft",
                plan.weights
            ));
        };
        progress(PHASE_TRANSFER);
        progress(&format!(
            "reusing the trunk already installed at {}",
            existing.display()
        ));
        crate::gguf_head_graft::graft_head_into(existing, dir, source, label, progress)?;
        return repack::peek_manifest_arch(dir);
    }
    progress(PHASE_TRANSFER);
    let cache = download_cache_for_install(dir, &plan.weights, download_cache_disabled());
    if download_cache_disabled() {
        progress(
            "persistent range cache disabled; an interrupted download will fetch the source again",
        );
    }
    // Only the URLs use the resolved commit. The cache and the resume identity
    // above and below stay off for a floating row, as they were.
    let weights = client.pin_revision(&plan.weights, cancel)?;
    let source = match selected_files {
        Some(files) => crate::gguf_source::load_selected(
            client,
            &weights,
            file,
            files,
            byte_progress,
            cancel,
            cache.as_deref(),
        )?,
        None => crate::gguf_source::load(
            client,
            &weights,
            file,
            byte_progress,
            cancel,
            cache.as_deref(),
        )?,
    };
    let header = &source.header;
    if header.architecture() == Some("minimax-m2") {
        let size = repack::minimax_gguf_sizing(header).map_err(|e| e.to_string())?;
        progress(&format!("MiniMax storage preflight: download {}, install allowance {}, resident {}, eight slots {}, FP16 KV at 8192 {} bytes", source.bytes, size.install_bytes(), size.resident_bytes, size.eight_slot_bytes, size.kv_8192_bytes));
    }
    let model_id = plan.weights.repo.clone();
    // Resume identity: leftover expert layers are adopted only for the same
    // repo, 40-hex commit and file. A floating branch yields `None`, so such
    // an install restarts its layers rather than trusting size alone.
    let provenance =
        repack::ResumeProvenance::new(&plan.weights.repo, &plan.weights.revision, file);
    let arch = repack::write_gguf_install_streamed_resumable(
        dir,
        header,
        &source,
        &model_id,
        provenance.as_ref(),
        |stage| progress(&format!("[repack] {stage}")),
    )
    .map_err(|e| format!("streaming {file}: {e}"))?;
    record_trained_context(
        dir,
        repack::trained_context_meta::from_gguf(header),
        progress,
    );
    if let Some((source, label)) = &head {
        crate::gguf_head_graft::graft_onto_walked_trunk(
            dir,
            cache.as_deref(),
            source,
            label,
            progress,
        )?;
    }
    Ok(arch)
}

/// Annotate the freshly written install with the checkpoint's own context
/// length, so `--max-context auto` has a ceiling to resolve against.
///
/// **Never fatal.** The install is complete and correct without it; all
/// that is lost is the model-side half of the context policy, which falls
/// back to the documented default exactly as it does for every install
/// written before the field existed. Failing a 20-minute stream over an
/// advisory number would be the wrong trade.
pub(crate) fn record_trained_context(
    dir: &Path,
    trained: Option<u32>,
    progress: &mut impl FnMut(&str),
) {
    match trained {
        Some(n) => match repack::trained_context_meta::record(dir, n) {
            Ok(()) => progress(&format!("trained context {n} recorded")),
            Err(e) => progress(&format!("could not record the trained context: {e}")),
        },
        None => progress("the checkpoint declares no trained context"),
    }
}

pub(crate) fn stream_mlx(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<ArchConfig, String> {
    let walked = walk_mlx(plan, dir, client, progress, byte_progress, cancel);
    cancelled_walk(walked, cancel)
}

fn walk_mlx(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<ArchConfig, String> {
    progress(PHASE_TRANSFER);
    let cache = download_cache_for_install(dir, &plan.weights, download_cache_disabled());
    check_cancelled(cancel)?;
    // Every file of a repository is read at one commit, as in `walk_gguf`.
    // The caller keeps the plan it passed, so the recorded revision and the
    // cache above still follow the row.
    let pin = |repo: &Option<RepoRef>| {
        repo.as_ref()
            .map(|repo| client.pin_revision(repo, cancel))
            .transpose()
    };
    let plan = &InstallPlan {
        weights: client.pin_revision(&plan.weights, cancel)?,
        mtp: pin(&plan.mtp)?,
        adapter: pin(&plan.adapter)?,
        ..plan.clone()
    };
    let config_text = String::from_utf8(client.get(&plan.weights.file_url("config.json"))?)
        .map_err(|e| format!("config.json is not UTF-8: {e}"))?;
    let config: serde_json::Value =
        serde_json::from_str(&config_text).map_err(|e| format!("parsing config.json: {e}"))?;
    if let Some(owner) = repack::headless_tts_trunk_owner(&config) {
        return Err(repack::describe_headless_tts_trunk(owner));
    }
    let family = repack::config_json_family(&config)
        .ok_or_else(|| "config.json declares no model_type this port recognizes".to_string())?;

    let mut arch = match family {
        ModelFamily::Gemma4 => repack::parse_gemma4_config(&config_text).map_err(|e| e.to_string()),
        ModelFamily::QwenGdnMoe => {
            repack::parse_qwen_gdn_moe_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::QwenGdnDense => {
            repack::parse_qwen_gdn_dense_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::MuseGlimmer => {
            repack::parse_muse_glimmer_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen4Exp => {
            repack::parse_qwen4_exp_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen2Dense => {
            repack::parse_qwen2_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen3Dense => {
            repack::parse_qwen3_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Llama => repack::parse_llama_config(&config_text).map_err(|e| e.to_string()),
        ModelFamily::Qwen3Vl => {
            repack::parse_qwen3_vl_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Flint => repack::parse_flint_config(&config_text).map_err(|e| e.to_string()),
        ModelFamily::UnlimitedOcr2 => {
            repack::parse_unlimited_ocr2_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Lfm3 => repack::parse_lfm3_config(&config_text).map_err(|e| e.to_string()),
        // The `deepseek2` family's MLX route is the DeepSeek-VL2 trunk only
        // (plain attention); an MLA V2/V3 MLX repo is refused by the parser.
        ModelFamily::Deepseek2 => {
            repack::parse_deepseek_vl2_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::MistralLarge5 => {
            repack::parse_mistral_large5_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::NemotronH => {
            repack::parse_nemotron_h_config(&config_text).map_err(|e| e.to_string())
        }
        other => Err(format!("{} has no safetensors intake here", other.as_str())),
    }?;
    enable_requested_vision(plan, family, &mut arch, &config_text)?;
    // Flint declares its INT8 embedding outside `quantization` (in the
    // producer's `mlx_export` block), so it parses through its own reader.
    //
    // An ABSENT block is decided here, not by `parse_gemma4_quantization`,
    // which answers its 4-bit default for silence (catalog Gotcha 39). Silence
    // means an unquantized checkpoint, which only quantize-on-install can
    // take, and only for the families it admits.
    let has_quant_block = if family == ModelFamily::MuseGlimmer {
        // A Muse repack may declare its MLX block as `quantization_config`
        // alone (`repack::muse_glimmer_quant_block`).
        repack::muse_glimmer_quant_block(&config).is_some()
    } else {
        config
            .get("quantization")
            .and_then(|v| v.as_object())
            .is_some()
    };
    let quantize_on_install = if has_quant_block {
        if let Some(bits) = plan.quantize_bits {
            return Err(format!(
                "{}: --quantize {bits} asks to quantize, but config.json already declares a \
                 quantization block; drop the flag",
                plan.weights
            ));
        }
        None
    } else {
        if !repack::quantize_on_install::family_admits_quantize_on_install(family) {
            return Err(format!(
                "{}: config.json declares no quantization block and quantize-on-install is \
                 not wired for the {} family",
                plan.weights,
                family.as_str()
            ));
        }
        if let Some(why) = repack::quantize_on_install::quantize_refusal(family, &config) {
            return Err(format!("{}: {why}", plan.weights));
        }
        let bits = plan.quantize_bits.unwrap_or(4);
        if !repack::quantize_on_install::is_supported_quantize_bits(bits) {
            return Err(format!("--quantize {bits}: only 2, 4 or 8 is supported"));
        }
        if !repack::quantize_on_install::family_supports_bits(family, bits) {
            return Err(format!(
                "--quantize {bits}: the {} family quantizes on install at 4-bit only \
                 (its routed experts read 3- or 4-bit)",
                family.as_str()
            ));
        }
        Some(bits)
    };
    let mut quant = if let Some(bits) = quantize_on_install {
        repack::Gemma4Quant {
            default_bits: bits,
            group_size: repack::quantize_on_install::group_for(bits),
            ..Default::default()
        }
    } else if family == ModelFamily::Flint {
        repack::parse_flint_quantization(&config_text)
            .map_err(|e| format!("parsing the quantization block: {e}"))?
    } else if family == ModelFamily::Qwen4Exp {
        repack::parse_qwen4_quantization(&config_text)
            .map_err(|e| format!("parsing the quantization block: {e}"))?
    } else if family == ModelFamily::QwenGdnDense {
        repack::parse_qwen_gdn_dense_quantization(&config_text)
            .map_err(|e| format!("parsing the quantization block: {e}"))?
    } else if family == ModelFamily::MistralLarge5 {
        repack::parse_mistral_large5_quantization(&config_text)
            .map_err(|e| format!("parsing the quantization block: {e}"))?
    } else if family == ModelFamily::NemotronH {
        repack::parse_nemotron_h_quantization(&config_text)
            .map_err(|e| format!("parsing the quantization block: {e}"))?
    } else if family == ModelFamily::MuseGlimmer {
        // Catalog intent has already decided the tower; a bytes-detected one
        // is never enabled over a quantized tower (`enable_bytes_detected_vision`).
        repack::parse_muse_glimmer_quantization(&config_text, arch.vision.is_active())
            .map_err(|e| format!("{}: {e}", plan.weights))?
    } else {
        repack::parse_gemma4_quantization(&config_text)
            .map_err(|e| format!("parsing the quantization block: {e}"))?
    };

    // Reuse an EXISTING install's trunk bytes rather than re-streaming them:
    // only the head crosses the network here. `--reuse-trunk-from` (the CLI
    // layer) has already checked the named install's recorded repo and
    // revision match `plan.weights` exactly before setting this.
    if let Some(existing_dir) = &plan.reuse_trunk_from {
        let mtp = plan.mtp.as_ref().ok_or_else(|| {
            "reuse_trunk_from is set but this row names no mtp source to graft".to_string()
        })?;
        if family != ModelFamily::QwenGdnDense {
            return Err(format!(
                "{}: reusing an existing trunk is only wired for the qwen35 dense family, \
                 got {}",
                plan.weights,
                family.as_str()
            ));
        }
        progress(&format!(
            "reusing the trunk already installed at {}",
            existing_dir.display()
        ));
        let head_pairs = fetch_mtp_shards(
            mtp,
            plan.mtp_file.as_deref(),
            client,
            byte_progress,
            cancel,
            cache.as_deref(),
        )?;
        let mtp_base_names: Vec<String> = head_pairs
            .iter()
            .flat_map(|(h, _)| h.tensors.keys().cloned())
            .collect();
        let mtp_bases: Vec<&str> = mtp_base_names.iter().map(String::as_str).collect();
        let head_shards_input: Vec<(&SafetensorsHeader, &dyn RangeSource)> = head_pairs
            .iter()
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect();
        let head_shards = Gemma4Shards::new(head_shards_input)
            .map_err(|e| format!("multi-token-prediction head shards: {e}"))?;
        let model_id = plan.weights.repo.clone();
        repack::graft_qwen_gdn_dense_mtp_head(
            existing_dir,
            dir,
            &arch,
            &model_id,
            &head_shards,
            &mtp_bases,
            &quant,
            |stage: &str| progress(&format!("[repack] {stage}")),
        )
        .map_err(|e| format!("grafting onto {}: {e}", existing_dir.display()))?;
        record_trained_context(
            dir,
            repack::trained_context_meta::from_config_json(&config_text),
            progress,
        );
        return Ok(arch);
    }

    // The shard list. A single-file checkpoint may still ship an index, so
    // the index is consulted first and `model.safetensors` is the fallback
    // rather than the other way round.
    let shard_names = shard_names(plan, client)?;
    progress(&format!(
        "{} shard(s), family {}, {}-bit affine at group {}",
        shard_names.len(),
        arch.family.as_str(),
        quant.default_bits,
        quant.group_size
    ));

    let mut sources: Vec<HttpRangeSource> = shard_names
        .iter()
        .map(|name| {
            let url = plan.weights.file_url(name);
            range_source(url, byte_progress, client, cancel, cache.as_deref())
        })
        .collect();
    let mut headers = sources
        .iter()
        .map(|s| repack::fetch_safetensors_header(s).map_err(|e| format!("shard header: {e}")))
        .collect::<Result<Vec<_>, _>>()?;

    // A LoRA adapter merges into the base's BF16 bytes, so it is located
    // against the HF spelling and BEFORE the headers are renamed below (byte
    // ranges survive the rename; names do not). An already-quantized base is
    // merged further down instead, by the names the walk itself reads.
    let lora = match &plan.adapter {
        Some(adapter) => Some(load_lora_adapter(
            adapter,
            plan.adapter_dir.as_deref(),
            quantize_on_install.is_none(),
            &headers,
            client,
            byte_progress,
            cancel,
            progress,
        )?),
        None => None,
    };

    // Quantize-on-install takes the HF transformers spelling as well as the
    // MLX one; the layout also decides the norm shift further down.
    let source_layout = if quantize_on_install.is_some() {
        let layout = repack::quantize_on_install::canonicalize_for_family(family, &mut headers)
            .map_err(|e| format!("{}: {e}", plan.weights))?;
        progress(&format!(
            "unquantized checkpoint ({layout:?} layout): quantizing to {}-bit affine at group \
             {} on install",
            quant.default_bits, quant.group_size
        ));
        Some(layout)
    } else {
        None
    };
    // A Muse repack may spell its head bare `lm_head.*`; the walk reads
    // `language_model.lm_head.*`. Runs after quantize-on-install's rename, so
    // a transformers export arrives here already canonical.
    if family == ModelFamily::MuseGlimmer {
        repack::canonicalize_muse_headers(&mut headers)
            .map_err(|e| format!("{}: {e}", plan.weights))?;
    }
    // Text-only MLX Qwen3 spells the trunk `model.*` just as Qwen2 does, and
    // so do Llama and Mistral (HF and MLX alike). The `internvl` wrapper's
    // conversion doubles the trunk prefix (`language_model.model.model.*`),
    // so its rename follows the same pass -- a no-op on every other header,
    // which is the rename's own gate.
    if matches!(
        family,
        ModelFamily::Qwen2Dense | ModelFamily::Qwen3Dense | ModelFamily::Llama
    ) {
        for header in &mut headers {
            repack::canonicalize_qwen2_header(header).map_err(|e| e.to_string())?;
            repack::canonicalize_internvl_header(header).map_err(|e| e.to_string())?;
        }
    }
    // The Idefics3 / SmolVLM conversions spell the trunk
    // `language_model.layers.*`, without the `model.` level.
    if family == ModelFamily::Llama {
        for header in &mut headers {
            repack::canonicalize_idefics3_header(header).map_err(|e| e.to_string())?;
        }
    }
    if family == ModelFamily::Deepseek2 {
        for header in &mut headers {
            repack::canonicalize_deepseek_vl2_header(header).map_err(|e| e.to_string())?;
        }
        // The overrides follow the header's shared-expert rename, or a
        // mixed-width conversion's 8-bit shared expert reads as 4-bit.
        repack::canonicalize_deepseek_vl2_quant(&mut quant).map_err(|e| e.to_string())?;
    }
    // Flint: namespace rename AND the U8-to-U32 re-labelling its packed
    // weights need before the shared walk can read them.
    if family == ModelFamily::Flint {
        for header in &mut headers {
            repack::canonicalize_flint_header(header).map_err(|e| e.to_string())?;
        }
    }

    // `backbone.layers.N.mixer.*`, one container name for three layer kinds.
    if family == ModelFamily::NemotronH {
        for header in &mut headers {
            repack::canonicalize_nemotron_h_header(header).map_err(|e| e.to_string())?;
        }
    }

    // qwen4_exp: the plain mlx-community and unsloth MLX conversions spell
    // the trunk `model.*`; the oQ ones already use `language_model.*`.
    let mut qwen4_mlx_lm = false;
    if family == ModelFamily::Qwen4Exp {
        for header in &mut headers {
            qwen4_mlx_lm |= repack::canonicalize_qwen4_header(header).map_err(|e| e.to_string())?;
            // The plain conversions also fuse `block_inject_weight` into the
            // hyper-connection down projection's last `mult` rows.
            let hc = &arch.hyper_connections;
            let split = repack::split_qwen4_fused_hc_down(
                header,
                u64::try_from(hc.lowrank).unwrap_or(0),
                u64::try_from(hc.mult).unwrap_or(0),
            )
            .map_err(|e| e.to_string())?;
            // The inject rows were quantized with the fused tensor, so they
            // take its per-tensor width and group, not the default.
            for (down, inject) in split {
                if let Some(&bits) = quant.bits_overrides.get(&down) {
                    quant.bits_overrides.insert(inject.clone(), bits);
                }
                if let Some(&group) = quant.group_overrides.get(&down) {
                    quant.group_overrides.insert(inject, group);
                }
            }
        }
    }

    // Unlimited-OCR-2: tower tensors into the resident namespace, and the
    // plural `shared_experts` onto the walk's spelling.
    if family == ModelFamily::UnlimitedOcr2 {
        for header in &mut headers {
            repack::canonicalize_unlimited_ocr2_header(header).map_err(|e| e.to_string())?;
        }
    }

    // `gemma4_unified` ships an audio projector beside its image embedder.
    // Audio is not ported: remove it by name and say so, so neither the text
    // walk nor the image walk reaches it as an unknown tensor.
    if is_gemma4_unified_config(&config_text) {
        let dropped: Vec<String> = headers
            .iter_mut()
            .flat_map(repack::drop_gemma4_unified_audio)
            .collect();
        if !dropped.is_empty() {
            progress(&format!(
                "leaving out the gemma4_unified audio projector (audio is not supported): {}",
                dropped.join(", ")
            ));
        }
    }

    // The HF-native `model.visual.` spelling renames onto `vision_tower.`
    // here, for the same three families `classify_for_family` buckets as
    // `VisionTower` -- the SAME canonicalization `stream_vision_sidecar`
    // already runs, so a combined walk and a sidecar walk cannot disagree
    // about which spellings name a tower. A header carrying BOTH spellings
    // is refused by `canonicalize_vision_header` itself; a text-only
    // checkpoint (Ornith's declare-but-not-ship rule) carries neither and
    // passes through untouched.
    if matches!(
        family,
        ModelFamily::QwenGdnDense
            | ModelFamily::QwenGdnMoe
            | ModelFamily::Qwen3Vl
            | ModelFamily::Qwen2Dense
    ) {
        for header in &mut headers {
            repack::canonicalize_vision_header(header).map_err(|e| e.to_string())?;
        }
    }

    // ROADMAP P2.9: a probe-driven pull of a combined VLM checkpoint keeps its
    // tower. `enable_requested_vision` above only fires on catalog-row intent,
    // which a `--repo` pull never has; the shard headers are the other half of
    // the answer and they are in hand by this line. A catalog row's `false`
    // is an answer too, so this is gated on `plan.vision_from_bytes`.
    enable_bytes_detected_vision(plan, family, &mut arch, &headers, &config_text)?;
    if family == ModelFamily::MuseGlimmer && plan.vision_from_bytes {
        if let Some(warning) = muse_text_only_warning(&config_text)? {
            progress(&format!("warning: {warning}"));
        }
    }
    if arch.vision.is_active() {
        install_vision_preprocessor(plan, family, dir, client)?;
    }

    // A separate repository carrying a multi-token-prediction head this
    // artifact's own conversion drops (`docs/MTP_SPECULATIVE.md` step 1).
    // Its shard(s) join the same multi-shard registry the trunk uses, so the
    // rest of the walk -- classification, quantization, the writer -- sees
    // one merged tensor namespace and needs no changes.
    if let Some(mtp) = &plan.mtp {
        if headers
            .iter()
            .any(|h| h.tensors.keys().any(|k| k.starts_with(repack::MTP_PREFIX)))
        {
            return Err(format!(
                "{}: the trunk already carries an MTP head; remove the catalog \
                 row's mtp source",
                plan.weights
            ));
        }
        progress(&format!(
            "fetching the multi-token-prediction head from {mtp}"
        ));
        for (header, source) in fetch_mtp_shards(
            mtp,
            plan.mtp_file.as_deref(),
            client,
            byte_progress,
            cancel,
            cache.as_deref(),
        )? {
            headers.push(header);
            sources.push(source);
        }
    }

    // A tied head is the embedding; a stray HF `lm_head.weight` would become a
    // second quantized matrix nothing reads.
    if quantize_on_install.is_some() && arch.tie_word_embeddings {
        repack::quantize_on_install::drop_tied_lm_head(&mut headers);
    }
    // The quantized VIEW of the shards: the walk below then sees exactly the
    // checkpoint `mlx_lm.convert` would have written, so no writer changes.
    // Base shards read through the LoRA merge when an adapter is set. The MTP
    // shards pushed after them are never merged: the adapter does not touch
    // `mtp.*`.
    let merged: Vec<repack::lora_merge::LoraMergedSource> = match &lora {
        Some((adapter, targets)) if quantize_on_install.is_some() => targets
            .iter()
            .enumerate()
            .map(|(i, t)| {
                repack::lora_merge::LoraMergedSource::new(&sources[i], adapter, t.clone())
            })
            .collect(),
        _ => Vec::new(),
    };
    let source_refs: Vec<&dyn RangeSource> = sources
        .iter()
        .enumerate()
        .map(|(i, s)| match merged.get(i) {
            Some(m) => m as &dyn RangeSource,
            None => s as &dyn RangeSource,
        })
        .collect();
    // mlx-lm's qwen4 conversions (the `model.*` spelling) bake `+1` into the
    // zero-centred norms, which this runtime applies itself; read them raw.
    let unshifted: Vec<repack::Qwen4NormUnshift> = if qwen4_mlx_lm {
        headers
            .iter()
            .zip(source_refs.iter().copied())
            .map(|(h, s)| repack::Qwen4NormUnshift::new(h, s))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())?
    } else {
        Vec::new()
    };
    let source_refs: Vec<&dyn RangeSource> = if qwen4_mlx_lm {
        progress(&format!(
            "mlx-lm qwen4 conversion: {} zero-centred norms read with their +1 removed",
            unshifted.iter().map(|u| u.len()).sum::<usize>()
        ));
        unshifted.iter().map(|u| u as &dyn RangeSource).collect()
    } else {
        source_refs
    };
    let quantized = match (quantize_on_install, source_layout) {
        (Some(bits), Some(layout)) => {
            // The mean cross-checks a norm SHIFT, so only a family that shifts
            // has anything to check.
            if repack::quantize_on_install::shifts_norms(family) {
                let mean =
                    repack::quantize_on_install::check_norm_layout(&headers, &source_refs, layout)
                        .map_err(|e| format!("{}: {e}", plan.weights))?;
                progress(&format!(
                    "trunk layernorm mean {mean:.3}, consistent with {layout:?}"
                ));
            }
            let v = repack::quantize_on_install::quantize_on_install_shards_for(
                family,
                &headers,
                &source_refs,
                bits,
                layout,
            )
            .map_err(|e| format!("{}: {e}", plan.weights))?;
            // Tensors the conversion writes at another width (the Qwen MoE
            // router and shared-expert gate) must be declared to the walk.
            for shard in &v {
                for (base, b) in shard.bits_overrides() {
                    quant.bits_overrides.insert(base.clone(), *b);
                }
            }
            progress(&format!(
                "{} trunk matrices will be quantized as they stream",
                v.iter().map(|s| s.quantized_count()).sum::<usize>()
            ));
            Some(v)
        }
        _ => None,
    };
    let requantized = match &lora {
        Some((adapter, _)) if quantize_on_install.is_none() => Some(
            repack::lora_merge_quantized::merge_into_quantized_shards(
                &headers,
                &source_refs,
                adapter,
                &quant,
            )
            .map_err(|e| format!("{}: {e}", plan.weights))?,
        ),
        _ => None,
    };
    let shard_pairs: Vec<(&SafetensorsHeader, &dyn RangeSource)> = match (&quantized, &requantized)
    {
        (Some(v), _) => v
            .iter()
            .map(|s| (s.header(), s as &dyn RangeSource))
            .collect(),
        // The merge moves no tensor, so the base's own headers describe it.
        (None, Some(v)) => headers
            .iter()
            .zip(v)
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
        (None, None) => headers.iter().zip(source_refs.iter().copied()).collect(),
    };
    let shards = Gemma4Shards::new(shard_pairs).map_err(|e| format!("checkpoint shards: {e}"))?;

    let model_id = plan.weights.repo.clone();
    let report = |stage: &str| progress(&format!("[repack] {stage}"));
    match family {
        ModelFamily::Gemma4 => {
            repack::write_gemma4_install_streamed(dir, &arch, &model_id, &shards, &quant, report)
        }
        ModelFamily::QwenGdnMoe => repack::write_qwen_gdn_moe_install_streamed(
            dir, &arch, &model_id, &shards, &quant, report,
        ),
        ModelFamily::QwenGdnDense => {
            // The Hadamard-folded contract (the Bonsai-2 line) rides the same
            // config.json: a config whose modules declare transformed bases
            // routes to the contract-carrying walk, and the folded walk
            // itself refuses a checkpoint with `.signs` tensors that arrived
            // here without one -- so the two entry points cannot be confused
            // silently, whichever way a future row is misdeclared.
            let hadamard = repack::parse_prism_hadamard(&config_text)
                .map_err(|e| format!("parsing the hadamard contract: {e}"))?;
            match hadamard {
                Some(contract) => repack::write_qwen_gdn_dense_install_streamed_with_hadamard(
                    dir, &arch, &model_id, &shards, &quant, &contract, report,
                ),
                None => repack::write_qwen_gdn_dense_install_streamed(
                    dir, &arch, &model_id, &shards, &quant, report,
                ),
            }
        }
        // MISSING THIS ARM IS THE WORST OF THE THREE (`docs/NEW_MODEL.md`
        // Phase 7): the probe would say RUNNABLE, the sidecars would fetch
        // and verify, and it would die at the top of the stream.
        ModelFamily::MuseGlimmer => repack::write_muse_glimmer_install_streamed(
            dir, &arch, &model_id, &shards, &quant, report,
        ),
        ModelFamily::Qwen4Exp => {
            repack::write_qwen4_exp_install_streamed(dir, &arch, &model_id, &shards, &quant, report)
        }
        ModelFamily::Qwen2Dense => repack::write_qwen2_dense_install_streamed(
            dir, &arch, &model_id, &shards, &quant, report,
        ),
        ModelFamily::Qwen3Dense => repack::write_qwen3_dense_install_streamed(
            dir, &arch, &model_id, &shards, &quant, report,
        ),
        // MISSING THIS ARM IS THE WORST OF THE THREE (`docs/NEW_MODEL.md`
        // Phase 7), same as Muse Glimmer's above.
        ModelFamily::Llama => repack::write_llama_dense_install_streamed(
            dir, &arch, &model_id, &shards, &quant, report,
        ),
        ModelFamily::Qwen3Vl => {
            repack::write_qwen3_vl_install_streamed(dir, &arch, &model_id, &shards, &quant, report)
        }
        ModelFamily::Flint => {
            repack::write_flint_install_streamed(dir, &arch, &model_id, &shards, &quant, report)
        }
        ModelFamily::Lfm3 => {
            repack::write_lfm3_install_streamed(dir, &arch, &model_id, &shards, &quant, report)
        }
        ModelFamily::UnlimitedOcr2 => {
            // The parser above already validated this object, so a missing
            // key here means the file changed underneath the walk.
            let root: serde_json::Value = serde_json::from_str(&config_text)
                .map_err(|e| format!("parsing config.json: {e}"))?;
            let sparse = root
                .get("sparse_attention_config")
                .ok_or("config.json lost its sparse_attention_config")?;
            repack::write_unlimited_ocr2_install_streamed(
                dir, &arch, &model_id, &headers, &shards, &quant, sparse, report,
            )
        }
        // No entry point of its own: the shared walk does all of this
        // family's work by `arch.family` (gateless blobs, FP32 parameters,
        // the skipped vision tower and MTP head).
        ModelFamily::MistralLarge5 | ModelFamily::NemotronH => {
            repack::write_gemma4_install_streamed(dir, &arch, &model_id, &shards, &quant, report)
        }
        ModelFamily::Deepseek2 => repack::write_deepseek_vl2_install_streamed(
            dir, &arch, &model_id, &shards, &quant, report,
        ),
        other => Err(Box::<dyn std::error::Error>::from(format!(
            "{} has no safetensors writer here",
            other.as_str()
        ))),
    }
    .map_err(|e| format!("streaming {}: {e}", plan.weights))?;
    record_trained_context(
        dir,
        repack::trained_context_meta::from_config_json(&config_text),
        progress,
    );
    Ok(arch)
}

/// Apply a catalog row's explicit combined-vision intent to the architecture
/// passed to the streamed writer. The trunk parsers deliberately return a
/// text-only architecture, so this cannot be inferred from `config.json`.
fn enable_requested_vision(
    plan: &InstallPlan,
    family: ModelFamily,
    arch: &mut ArchConfig,
    config_text: &str,
) -> Result<(), String> {
    if !plan.include_vision {
        return Ok(());
    }
    if !matches!(
        family,
        ModelFamily::QwenGdnDense
            | ModelFamily::QwenGdnMoe
            | ModelFamily::Qwen3Vl
            | ModelFamily::Qwen4Exp
            | ModelFamily::Qwen2Dense
            // The `internvl` wrapper (InternVL3.5) resolves its plain dense
            // `qwen3` trunk through the registry, so this family joins the
            // vision-ingesting set for that wrapper alone.
            | ModelFamily::Qwen3Dense
            | ModelFamily::Lfm3
            | ModelFamily::MuseGlimmer
    ) && !(family == ModelFamily::Llama && is_idefics3_config(config_text))
        && !(family == ModelFamily::Gemma4 && is_gemma4_unified_config(config_text))
    {
        return Err(format!(
            "{}: combined vision ingestion is only wired for the qwen35 dense, qwen36 MoE, \
             qwen3_vl, qwen4_exp, qwen2 (Qwen2.5-VL and InternVL2.5/3), qwen3 (the internvl \
             wrapper), lfm3 and muse_glimmer trunks, the llama trunk of the idefics3 and \
             smolvlm wrappers, and the gemma4_unified trunk",
            plan.alias
        ));
    }
    let vision = parse_vision_for_family(family, config_text).map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{}: catalog row requests vision, but config.json declares no vision_config",
            plan.alias
        ));
    }
    if vision.out_hidden_size != arch.hidden_size {
        return Err(format!(
            "{}: vision output width {} does not match trunk hidden size {}",
            plan.alias, vision.out_hidden_size, arch.hidden_size
        ));
    }
    arch.vision = vision;
    Ok(())
}

/// The `pull-vision` refusal for `gemma4_unified`, by name: the runtime opens
/// its embedder from a combined install only.
fn refuse_gemma4_unified_sidecar(
    weights: &crate::hf::RepoRef,
    config: &serde_json::Value,
) -> Result<(), String> {
    if config.get("model_type").and_then(|v| v.as_str()) == Some(repack::GEMMA4_UNIFIED_MODEL_TYPE)
    {
        return Err(format!(
            "{weights}: a gemma4_unified image embedder cannot be installed as a sidecar. \
             Install the whole checkpoint with `turbospark-model pull --repo`, which keeps it"
        ));
    }
    Ok(())
}

/// The `pull-vision` refusal for `mage_vl`, by name: the runtime flattens its
/// prompt positions for a combined install only.
fn refuse_mage_vl_sidecar(
    weights: &crate::hf::RepoRef,
    config: &serde_json::Value,
) -> Result<(), String> {
    if config.get("model_type").and_then(|v| v.as_str()) == Some(repack::MAGE_VL_MODEL_TYPE) {
        return Err(format!(
            "{weights}: a mage_vl tower cannot be installed as a sidecar. Install the whole \
             checkpoint with `turbospark-model pull --repo`, which keeps it"
        ));
    }
    Ok(())
}

/// The `pull-vision` refusal for either MiniCPM-V wrapper, by name.
fn refuse_minicpm_sidecar(
    weights: &crate::hf::RepoRef,
    config: &serde_json::Value,
) -> Result<(), String> {
    match config.get("model_type").and_then(|v| v.as_str()) {
        Some(wrapper @ ("minicpmv4_6" | "minicpmv4_7")) => Err(format!(
            "{weights}: a MiniCPM-V ({wrapper}) tower cannot be installed as a sidecar; its \
             pairing record cannot tell its trunk from an unrelated qwen3.5 trunk of the same \
             width. Install the whole checkpoint with `turbospark-model pull --repo`, which \
             keeps the tower"
        )),
        _ => Ok(()),
    }
}

/// Whether a config is one of the Idefics3 / SmolVLM wrappers, the one case
/// where a llama trunk ingests a tower.
fn is_idefics3_config(config_text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config_text)
        .ok()
        .and_then(|v| {
            v.get("model_type")
                .and_then(serde_json::Value::as_str)
                .map(|m| m == repack::IDEFICS3_MODEL_TYPE || m == repack::SMOLVLM_MODEL_TYPE)
        })
        .unwrap_or(false)
}

/// Whether a config is the `gemma4_unified` wrapper, the one case where a
/// Gemma 4 trunk ingests a tower through the catalog. The 26B `gemma4` wrapper
/// keeps installing text-only here, as before.
fn is_gemma4_unified_config(config_text: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(config_text)
        .ok()
        .is_some_and(|v| {
            v.get("model_type").and_then(serde_json::Value::as_str)
                == Some(repack::GEMMA4_UNIFIED_MODEL_TYPE)
        })
}

/// The family's vision-config reader. The `lfm3` trunk carries its own tower
/// kind (`docs/LFM3_VL_VISION_PHASE0.md`), and the two InternVL wrappers
/// (`internvl_chat` over qwen2, `internvl` over qwen3) carry InternViT
/// (`docs/INTERNVL_VISION_PHASE0.md`); every other ingesting family reads
/// the Qwen SigLIP-class tower. The InternVL dispatch keys on the config's
/// ROOT model_type because the family resolves through the trunk, which the
/// same file also names.
fn parse_vision_for_family(
    family: ModelFamily,
    config_text: &str,
) -> Result<model_io::VisionConfig, repack::Gemma4Error> {
    let wrapper = serde_json::from_str::<serde_json::Value>(config_text)
        .ok()
        .and_then(|v| {
            v.get("model_type")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        });
    match wrapper.as_deref() {
        Some(repack::INTERNVL_CHAT_MODEL_TYPE) | Some(repack::INTERNVL_MODEL_TYPE) => {
            repack::parse_internvl_vision_config(config_text)
        }
        Some(repack::IDEFICS3_MODEL_TYPE) | Some(repack::SMOLVLM_MODEL_TYPE) => {
            repack::parse_idefics3_vision_config(config_text)
        }
        Some(repack::GEMMA4_UNIFIED_MODEL_TYPE) => {
            repack::parse_gemma4_unified_vision_config(config_text)
        }
        Some(repack::MAGE_VL_MODEL_TYPE) => repack::parse_mage_vl_vision_config(config_text),
        _ if family == ModelFamily::Lfm3 => repack::parse_lfm3_vl_vision_config(config_text),
        _ => repack::parse_vision_config(config_text),
    }
}

/// Why a Muse checkpoint installs without its vision tower, or `None` when
/// the tower is one this port reads. One sentence for the probe report and
/// the install log, so a pull cannot drop vision silently.
pub(crate) fn muse_text_only_warning(config_text: &str) -> Result<Option<String>, String> {
    let tower =
        repack::muse_glimmer_quantized_tower_module(config_text).map_err(|e| e.to_string())?;
    Ok(tower.map(|(name, bits, group)| {
        format!(
            "this model installs without vision: its vision tower is quantized ({name} is \
             {bits}-bit at group {group}) and the Muse tower installs from BF16 weights only"
        )
    }))
}

/// Detect a combined vision tower from the checkpoint's BYTES and enable it
/// on the architecture passed to the streamed writer (ROADMAP P2.9).
///
/// [`enable_requested_vision`] answers a catalog row's INTENT; this answers
/// what the artifact actually ships, and only for a plan with no intent of
/// its own ([`InstallPlan::vision_from_bytes`]). Ungated, it turned the
/// text-only `qwen38-27b` and `qwen38-27b-mtp` rows vision-active, because
/// `mlx-community/Qwen3.8-27B-4bit` ships its tower in the trunk's shards,
/// and the MTP install then had every speculative verify refused at
/// runtime. The trunk parsers deliberately return a
/// text-only architecture because `config.json` alone cannot be trusted to:
/// `ornith-ai/Ornith-1.5-35B-A3B` declares a tower in its config and ships no
/// `vision_tower.` tensors, so the config gate must stay insufficient. The
/// shard headers, fetched by the time [`stream_mlx`] reaches this call, are
/// the bytes half of that rule -- and a checkpoint that ships tower tensors
/// has a tower, whatever a sibling repo's config does.
///
/// Detection matches [`repack::VISION_PREFIX`] alone, the exact string
/// `classify_for_family` buckets as `VisionTower` for these families. The
/// HF-native `model.visual.` spelling stays a sidecar-path concern, as its
/// classify comment records: the combined walk has never read one, and
/// enabling a tower the walk would then drop (or refuse on) helps nobody.
fn enable_bytes_detected_vision(
    plan: &InstallPlan,
    family: ModelFamily,
    arch: &mut ArchConfig,
    headers: &[SafetensorsHeader],
    config_text: &str,
) -> Result<(), String> {
    if arch.vision.is_active() || !plan.vision_from_bytes {
        // Catalog intent already decided, either way. When it enabled the
        // tower, its parse + width check ran.
        return Ok(());
    }
    // The same family gate `classify_for_family` applies to `VisionTower`:
    // both halves of the shared qwen3_5 architecture and nothing else (an
    // enabled tower under a family that buckets the prefix as
    // `ExcludedMultimodal` would write a manifest declaring tensors the
    // install does not carry). Qwen3Dense joins for the `internvl` wrapper.
    if !matches!(
        family,
        ModelFamily::QwenGdnDense
            | ModelFamily::QwenGdnMoe
            | ModelFamily::Qwen3Vl
            | ModelFamily::Qwen4Exp
            | ModelFamily::Qwen2Dense
            | ModelFamily::Qwen3Dense
            | ModelFamily::Lfm3
            | ModelFamily::MuseGlimmer
    ) && !(family == ModelFamily::Llama && is_idefics3_config(config_text))
        && !(family == ModelFamily::Gemma4 && is_gemma4_unified_config(config_text))
    {
        return Ok(());
    }
    // A wrapper whose `vision_tower.` is not this family's tower (MiniCPM-V
    // over a Qwen trunk) installs text-only: the prefix matches, the tower
    // does not, and `parse_vision_config` would refuse the whole install.
    let config: serde_json::Value =
        serde_json::from_str(config_text).map_err(|e| format!("parsing config.json: {e}"))?;
    if repack::has_foreign_vision_tower(&config) {
        return Ok(());
    }
    // A Muse checkpoint whose tower is quantized (the QAD INT4 repack) has
    // no tower reader here. Inferred intent installs its text trunk, and the
    // caller warns; an explicit vision request is refused by the quantization
    // parse.
    if family == ModelFamily::MuseGlimmer && muse_text_only_warning(config_text)?.is_some() {
        return Ok(());
    }
    // An InternVL wrapper's tower prefixes are its OWN (`vision_model.` /
    // `vision_tower.` beside `mlp1.` / `multi_modal_projector.`), so the
    // carries-tower check names them -- but only under a wrapper this port
    // resolves as InternVL, so no other checkpoint's coincidental prefix
    // turns a text-only install into a refused one.
    let root_model_type = config.get("model_type").and_then(|v| v.as_str());
    let internvl_wrapper = root_model_type == Some(repack::INTERNVL_CHAT_MODEL_TYPE)
        || root_model_type == Some(repack::INTERNVL_MODEL_TYPE);
    let idefics3_wrapper = is_idefics3_config(config_text);
    let unified_wrapper = is_gemma4_unified_config(config_text);
    let carries_tower = headers.iter().any(|h| {
        h.tensors.keys().any(|k| {
            k.starts_with(repack::VISION_PREFIX)
                || (unified_wrapper && k.starts_with(repack::GEMMA4_UNIFIED_EMBEDDER_PREFIX))
                || (idefics3_wrapper && k.starts_with(repack::IDEFICS3_TOWER_PREFIX))
                || (internvl_wrapper
                    && (k.starts_with(repack::INTERNVL_CHAT_TOWER_PREFIX)
                        || k.starts_with(repack::INTERNVL_TOWER_PREFIX)))
        })
    });
    if !carries_tower {
        // The OptiQ conversions keep the tower in `optiq/optiq_vision.safetensors`,
        // outside the shard set, and spell the trunk and its per-tensor widths
        // another way. A silent text-only install would not be that model.
        if root_model_type == Some(repack::MAGE_VL_MODEL_TYPE) {
            return Err(format!(
                "{}: this mage_vl conversion carries no vision_tower.* tensors in its weight \
                 shards (the OptiQ layout keeps them in a separate file); use a plain MLX \
                 conversion such as mlx-community/Mage-VL-8bit",
                plan.weights
            ));
        }
        return Ok(());
    }
    // The bytes are present, so a config this port cannot pair with them is
    // an inconsistency in the checkpoint itself, and the walk refuses by name
    // rather than silently dropping a third of the tensors -- which is
    // precisely the behavior this function exists to replace.
    let vision = parse_vision_for_family(family, config_text).map_err(|e| {
        format!(
            "{}: the checkpoint ships {} vision_tower tensors, but its config.json does not \
             describe a tower this port supports: {e}",
            plan.weights,
            headers
                .iter()
                .map(|h| h
                    .tensors
                    .keys()
                    .filter(|k| k.starts_with(repack::VISION_PREFIX))
                    .count())
                .sum::<usize>()
        )
    })?;
    if !vision.is_active() {
        return Err(format!(
            "{}: the checkpoint ships vision_tower tensors, but its config.json declares no \
             vision_config they could belong to",
            plan.weights
        ));
    }
    if vision.out_hidden_size != arch.hidden_size {
        return Err(format!(
            "{}: vision output width {} does not match trunk hidden size {}",
            plan.alias, vision.out_hidden_size, arch.hidden_size
        ));
    }
    arch.vision = vision;
    Ok(())
}

/// Fetch the checkpoint's `preprocessor_config.json` into an install whose
/// tower was enabled from BYTES (ROADMAP P2.9 residual).
///
/// A catalog row's `include_vision` intent carries the file in its own
/// sidecar list, fetched before the walk runs; a probe-driven `--repo` pull
/// has no row, and `KNOWN_SIDECARS` is a tokenizer list that has never named
/// the preprocessor config. Without this the install opens, decodes text,
/// and refuses its first image with "this install declares no image
/// preprocessing config" -- a combined install that cannot see was exactly
/// the silent-drop class the bytes detection replaced, one file over.
///
/// **A 404 REFUSES RATHER THAN WARNS.** The bytes detection has already
/// established the tower is real, and `vision_dir()` names this file as the
/// one place every image consumer reads, so an install without it is a
/// booby trap: refuse by name and let the walk's staging directory go away.
/// Any other transport failure says so (an unauthenticated gated repo is the
/// `probe`'s own 401 case, not a missing file).
fn install_vision_preprocessor(
    plan: &InstallPlan,
    family: ModelFamily,
    dir: &Path,
    client: &Client,
) -> Result<(), String> {
    if family == ModelFamily::Lfm3 {
        return install_lfm3_preprocessor(plan, dir, client);
    }
    let mut fetched = client
        .get_optional(&plan.weights.file_url("preprocessor_config.json"))
        .map_err(|e| {
            format!(
                "fetching preprocessor_config.json from {}: {e}. If this is a gated \
                 repository refusing an unauthenticated request rather than a missing \
                 file, export HF_TOKEN and re-run.",
                plan.weights
            )
        });
    // Muse-Glimmer ships `processor_config.json` instead, with the image
    // processor's keys nested under `image_processor`; this port reads the
    // flat spelling, so the nested object is written out as the file the
    // readers look for.
    if matches!(fetched, Ok(None)) {
        if let Ok(Some(bytes)) =
            client.get_optional(&plan.weights.file_url("processor_config.json"))
        {
            if let Some(flat) = flatten_processor_config(&bytes) {
                fetched = Ok(Some(flat));
            }
        }
    }
    // An InternVL wrapper may ship neither usable file
    // (`mlx-community/InternVL3_5-1B-4bit`'s `processor_config.json` names
    // only `image_seq_length`). The reference processor defaults its tiling
    // controls and normalization constants for such a file
    // (`internvl/processing_internvl.py::from_pretrained` reads
    // `processor_config.json` for `image_seq_length` alone and sizes the
    // image processor from `config.json`'s own defaults), so the stub below
    // writes exactly those defaults -- the same values every published
    // InternVL preprocessor_config.json states -- rather than refusing an
    // install whose images would preprocess identically.
    if matches!(fetched, Ok(None)) {
        let wrapper_is_internvl = client
            .get_optional(&plan.weights.file_url("config.json"))
            .ok()
            .flatten()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|c| {
                c.get("model_type")
                    .and_then(|v| v.as_str())
                    .map(str::to_owned)
            })
            .is_some_and(|m| {
                m == repack::INTERNVL_CHAT_MODEL_TYPE || m == repack::INTERNVL_MODEL_TYPE
            });
        if wrapper_is_internvl {
            fetched = Ok(Some(
                serde_json::to_vec_pretty(&internvl_default_preprocessor_json())
                    .map_err(|e| e.to_string())?,
            ));
        }
    }
    write_vision_preprocessor(
        &plan.weights,
        &dir.join("preprocessor_config.json"),
        fetched,
    )
}

/// The reference InternVL image processor's defaults, as the stub
/// `preprocessor_config.json` written when a wrapper ships no usable one.
/// The values are the reference's own defaults (`size` 448 from
/// `vision_config.image_size`, the ImageNet mean/std pair), which the
/// published files that DO carry the file state verbatim.
fn internvl_default_preprocessor_json() -> serde_json::Value {
    serde_json::json!({
        "crop_size": 448,
        "do_center_crop": true,
        "do_normalize": true,
        "do_resize": true,
        "image_mean": [0.485, 0.456, 0.406],
        "image_std": [0.229, 0.224, 0.225],
        "resample": 3,
        "size": 448,
        "synthesized_by": "turbospark (the checkpoint ships no preprocessor_config.json; \
                           these are the reference processor's defaults)"
    })
}

/// LFM3-VL ships no `preprocessor_config.json`: its image settings are the
/// `image_processor` object of `processor_config.json`, which has exactly the
/// flat keys the preprocessor reader takes (`patch_size`,
/// `temporal_patch_size`, `merge_size`, `size`, `image_mean`, `image_std`,
/// `rescale_factor`). This writes that object under the name every image
/// consumer reads.
fn install_lfm3_preprocessor(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
) -> Result<(), String> {
    let dest = dir.join("preprocessor_config.json");
    if dest.is_file() {
        return Ok(());
    }
    let fetched = client
        .get_optional(&plan.weights.file_url("processor_config.json"))
        .map_err(|e| {
            format!(
                "fetching processor_config.json from {}: {e}. If this is a gated repository \
                 refusing an unauthenticated request rather than a missing file, export \
                 HF_TOKEN and re-run.",
                plan.weights
            )
        })?;
    let bytes = fetched.ok_or_else(|| {
        format!(
            "{} ships a vision tower but no processor_config.json; this port cannot \
             preprocess images for it, so the combined install is refused",
            plan.weights
        )
    })?;
    let flat = lfm3_preprocessor_json(&bytes)?;
    std::fs::write(&dest, flat).map_err(|e| format!("writing {}: {e}", dest.display()))
}

/// The `image_processor` object of an LFM3-VL `processor_config.json`, as the
/// flat document the preprocessor reader takes. Refuses a file lacking the
/// object or any key the reader requires, by name.
fn lfm3_preprocessor_json(processor_config: &[u8]) -> Result<Vec<u8>, String> {
    let root: serde_json::Value = serde_json::from_slice(processor_config)
        .map_err(|e| format!("parsing processor_config.json: {e}"))?;
    let image = root
        .get("image_processor")
        .filter(|v| v.is_object())
        .ok_or_else(|| "processor_config.json has no image_processor object".to_string())?;
    for key in [
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "size",
        "image_mean",
        "image_std",
    ] {
        if image.get(key).is_none() {
            return Err(format!(
                "processor_config.json image_processor has no {key}"
            ));
        }
    }
    serde_json::to_vec_pretty(image).map_err(|e| e.to_string())
}

/// The `image_processor` object of a `processor_config.json`, serialized as a
/// standalone `preprocessor_config.json`. `None` when the document has no such
/// object, so a file that is not an image-processor wrapper is not written
/// out as one.
pub(crate) fn flatten_processor_config(bytes: &[u8]) -> Option<Vec<u8>> {
    let root: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    let inner = root.get("image_processor")?.as_object()?;
    serde_json::to_vec_pretty(inner).ok()
}

/// The decision half of [`install_vision_preprocessor`], split so the
/// keep-existing, 404-refusal and write paths are testable without a
/// transport. The fetch itself happens unconditionally in the caller: the
/// file is KB-scale, and deciding from the fetch result keeps the
/// exists-check and the bytes in one place.
fn write_vision_preprocessor(
    weights: &crate::hf::RepoRef,
    dest: &Path,
    fetched: Result<Option<Vec<u8>>, String>,
) -> Result<(), String> {
    if dest.is_file() {
        // The catalog-intent path fetched it with the rest of the row's
        // sidecars; keep those bytes rather than second-guessing them.
        return Ok(());
    }
    match fetched {
        Ok(Some(bytes)) => {
            std::fs::write(dest, bytes).map_err(|e| format!("writing {}: {e}", dest.display()))
        }
        Ok(None) => Err(format!(
            "{weights} ships a vision tower but no preprocessor_config.json; this port \
             cannot preprocess images for it, so the combined install is refused"
        )),
        Err(e) => Err(e),
    }
}

/// The multi-token-prediction head's shard(s), read from a repository
/// SEPARATE from the trunk and filtered down to its `mtp.`-prefixed tensors
/// alone.
///
/// The filter matters: `Qwen/Qwen3.8-27B`'s last shard also carries a bare
/// BF16 `lm_head.weight` this port already has, quantized, under the trunk's
/// own `language_model.lm_head.weight` name. Left in, `Gemma4Shards`' merged
/// registry would offer it under a name `classify_for_family` does not
/// recognize and the walk would refuse the whole install by name, most of an
/// hour into the trunk's own stream.
///
/// A thin wrapper over [`fetch_prefixed_shards`], so every existing caller
/// and test keeps this exact return shape (no shard filename, which nothing
/// here has ever needed) while the general form gains a second caller in
/// [`stream_vision_sidecar`].
/// Download a PEFT adapter, check it against the base shard headers, and
/// locate its targets per shard (`headers` order).
///
/// `dir` is the adapter's folder inside its repository. A `quantized` base
/// gets no float targets: `repack::lora_merge_quantized` matches the modules
/// against the base triples itself.
///
/// The adapter file is read whole in one request (~640 MB for a 27B r=32
/// adapter) rather than per factor, and its factors are decoded to f32
/// (~1.3 GB held for the walk) so the merge never touches the network again.
#[allow(clippy::too_many_arguments)]
fn load_lora_adapter(
    adapter: &RepoRef,
    dir: Option<&str>,
    quantized: bool,
    headers: &[SafetensorsHeader],
    client: &Client,
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    progress: &mut impl FnMut(&str),
) -> Result<
    (
        repack::lora_merge::LoraAdapter,
        Vec<repack::lora_merge::MergeTargets>,
    ),
    String,
> {
    progress(&format!("fetching the LoRA adapter {adapter}"));
    let file = |name: &str| match dir {
        Some(dir) => adapter.file_url(&format!("{dir}/{name}")),
        None => adapter.file_url(name),
    };
    let cfg_text = String::from_utf8(client.get(&file("adapter_config.json"))?)
        .map_err(|e| format!("{adapter}: adapter_config.json is not UTF-8: {e}"))?;
    let (format, cfg) = repack::lora_merge::parse_any_adapter_config(&cfg_text)
        .map_err(|e| format!("{adapter}: {e}"))?;
    let source = range_source(
        file(format.weights_file()),
        byte_progress,
        client,
        cancel,
        None,
    );
    let header = repack::fetch_safetensors_header(&source)
        .map_err(|e| format!("{adapter}: adapter header: {e}"))?;
    let end = header
        .tensors
        .keys()
        .filter_map(|n| header.absolute_range(n))
        .map(|(_, e)| e)
        .max()
        .ok_or_else(|| format!("{adapter}: the adapter file carries no tensors"))?;
    let bytes = source
        .read_range(0, end)
        .map_err(|e| format!("{adapter}: reading the adapter: {e}"))?;
    let loaded = repack::lora_merge::LoraAdapter::load_any(
        format,
        &cfg,
        &header,
        &repack::MemoryRangeSource::new(&bytes),
    )
    .map_err(|e| format!("{adapter}: {e}"))?;
    progress(&format!(
        "merging {} LoRA modules (rank {}, multiplier {}) into the base as it streams",
        loaded.len(),
        cfg.rank,
        cfg.scaling()
    ));
    if quantized {
        return Ok((loaded, Vec::new()));
    }
    loaded
        .check_against(headers)
        .map_err(|e| format!("{adapter}: {e}"))?;
    let targets = headers
        .iter()
        .map(|h| loaded.locate(h))
        .collect::<Result<Vec<_>, _>>()?;
    let located: usize = targets.iter().map(|t| t.len()).sum();
    if located != loaded.len() {
        return Err(format!(
            "{adapter}: {} adapter modules but only {located} located in the base shards",
            loaded.len()
        ));
    }
    Ok((loaded, targets))
}

/// The multi-token-prediction head's shard(s), or `file` when the repository's
/// index does not list the head.
fn fetch_mtp_shards(
    mtp: &RepoRef,
    file: Option<&str>,
    client: &Client,
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
) -> Result<Vec<(SafetensorsHeader, HttpRangeSource)>, String> {
    let shards = fetch_prefixed_shards(
        mtp,
        &[repack::MTP_PREFIX],
        file,
        client,
        byte_progress,
        cancel,
        cache_dir,
    )
    .map_err(|e| {
        // Preserve the head-specific wording for the "nothing matched"
        // cases, which name the head rather than a generic prefix list --
        // nothing tests the string today, but a caller reading a failed
        // `pull --reuse-trunk-from` error deserves the specific one. The
        // second form is the single-file fallback's ("model.safetensors
        // carries no tensor under ... after filtering"), reached when the
        // index named nothing that survived `retain_existing_shard_names`
        // and the consolidated file carries no head either.
        if e.contains("declares no tensor under") || e.contains("carries no tensor under") {
            format!("{mtp} declares no mtp.* tensor; the catalog row's mtp source is wrong")
        } else {
            e
        }
    })?;
    Ok(shards.into_iter().map(|(_name, h, s)| (h, s)).collect())
}

/// Which shard file(s) in a safetensors index carry at least one tensor whose
/// name starts with one of `prefixes`.
///
/// Pure and split out from the network fetch so it is testable with a
/// constructed JSON value and no HTTP round trip -- the same split
/// `crate::probe`'s `evaluate_gguf`/`evaluate_config` already make between a
/// gate's decision and its fetch.
fn shard_names_for_prefixes(
    index: &serde_json::Value,
    prefixes: &[&str],
) -> Result<BTreeSet<String>, String> {
    let map = index
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| "shard index has no weight_map".to_string())?;
    let mut names = BTreeSet::new();
    for (tensor, shard) in map {
        if prefixes.iter().any(|p| tensor.starts_with(p)) {
            if let Some(shard) = shard.as_str() {
                names.insert(shard.to_string());
            }
        }
    }
    Ok(names)
}

/// Shard(s) of `repo` carrying at least one tensor under any of `prefixes`,
/// each header filtered down to just those tensors.
///
/// Reads `repo`'s safetensors shard index when it has one (a repository too
/// small to shard, or one this port reads only for a sub-component such as a
/// vision tower, may have none at all) and falls back to `explicit_file` when
/// the index is absent OR present but names nothing under `prefixes` -- the
/// same "index first, explicit name as the fallback" order [`shard_names`]
/// already uses for the trunk's own shard list. Refuses only when NEITHER
/// source names a candidate, so a caller with no index and no `--file` gets a
/// message naming the gap rather than an empty result.
/// Keeps the shard names from a repo's index only when the repository still
/// lists ALL of them.
///
/// **A REPO'S SHARD INDEX IS A CLAIM, NOT A FACT** (`docs/QWEN3VL_PHASE0.md`
/// section 0): `mlx-community/Qwen3-VL-4B-Instruct-4bit` ships an index
/// naming two shards from an earlier two-shard upload while the repo as it
/// stands carries one consolidated `model.safetensors` -- so every
/// index-derived name 404s at the first header fetch and the whole pull
/// dies on a file the publisher deleted. The repository's own file listing
/// is what the download URLs are built from, so it is the authority; an
/// index name not in the listing is stale by definition. The index is atomic:
/// if any referenced shard is stale, the whole set is discarded so the caller
/// falls back to its single-file convention rather than installing a partial
/// model from the surviving shards.
fn retain_existing_shard_names(
    repo: &RepoRef,
    client: &Client,
    names: BTreeSet<String>,
) -> Result<BTreeSet<String>, String> {
    if names.is_empty() {
        return Ok(names);
    }
    let files = client.file_list(repo)?;
    Ok(retain_complete_shard_set(names, &files))
}

fn retain_complete_shard_set(names: BTreeSet<String>, files: &[String]) -> BTreeSet<String> {
    let listed: std::collections::HashSet<&str> = files.iter().map(String::as_str).collect();
    if names.iter().all(|name| listed.contains(name.as_str())) {
        names
    } else {
        BTreeSet::new()
    }
}

pub(crate) fn fetch_prefixed_shards(
    repo: &RepoRef,
    prefixes: &[&str],
    explicit_file: Option<&str>,
    client: &Client,
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
) -> Result<Vec<(String, SafetensorsHeader, HttpRangeSource)>, String> {
    check_cancelled(cancel)?;
    let index_url = repo.file_url("model.safetensors.index.json");
    let indexed = client.get_optional(&index_url)?;
    let mut shard_names: BTreeSet<String> = match &indexed {
        Some(bytes) => {
            let index: serde_json::Value = serde_json::from_slice(bytes)
                .map_err(|e| format!("parsing {repo}'s shard index: {e}"))?;
            let names =
                shard_names_for_prefixes(&index, prefixes).map_err(|e| format!("{repo}: {e}"))?;
            retain_existing_shard_names(repo, client, names)?
        }
        None => BTreeSet::new(),
    };
    if shard_names.is_empty() && explicit_file.is_none() && indexed.is_some() {
        // A STALE INDEX: it named shards the repo no longer has (the
        // `mlx-community/Qwen3-VL-30B-A3B-Instruct-4bit` index names 13
        // shards, in the HF-native spelling, while the repo holds 4 that
        // carry `vision_tower.`). The repo's real shard list is the next
        // honest source, and each candidate's header says whether it holds a
        // tensor under the prefixes. Falling straight through to
        // `model.safetensors` would 404.
        if let Ok(files) = client.file_list(repo) {
            for name in files.iter().filter(|f| f.ends_with(".safetensors")) {
                let source = range_source(
                    repo.file_url(name),
                    byte_progress,
                    client,
                    cancel,
                    cache_dir,
                );
                let Ok(header) = repack::fetch_safetensors_header(&source) else {
                    continue;
                };
                if header
                    .tensors
                    .keys()
                    .any(|t| prefixes.iter().any(|p| t.starts_with(p)))
                {
                    shard_names.insert(name.clone());
                }
            }
        }
    }
    if shard_names.is_empty() {
        match explicit_file {
            Some(file) => {
                shard_names.insert(file.to_string());
            }
            None => {
                // The single-file convention, the same fallback
                // [`shard_names`] makes for the trunk: the repo may carry
                // one consolidated `model.safetensors` that NO index names
                // -- because it ships none (`Qwen/Qwen3-VL-4B-Instruct`) or
                // because its index describes an earlier sharding pass and
                // every name it lists was just dropped as stale
                // (`mlx-community/Qwen3-VL-4B-Instruct-4bit`, the same repo
                // `retain_existing_shard_names` was written for). The
                // prefix filter cannot consult the single file's header
                // before this point, so the caller's own
                // "no `VISION_PREFIX` tensor after canonicalization"
                // refusal is what catches a repo whose one file carries no
                // tower.
                shard_names.insert("model.safetensors".to_string());
            }
        }
    }

    let mut out = Vec::with_capacity(shard_names.len());
    for shard_name in shard_names {
        check_cancelled(cancel)?;
        let url = repo.file_url(&shard_name);
        let source = range_source(url, byte_progress, client, cancel, cache_dir);
        let mut header = repack::fetch_safetensors_header(&source)
            .map_err(|e| format!("{repo}/{shard_name} header: {e}"))?;
        header
            .tensors
            .retain(|name, _| prefixes.iter().any(|p| name.starts_with(p)));
        if header.tensors.is_empty() {
            return Err(format!(
                "{repo}/{shard_name} carries no tensor under {prefixes:?} after filtering; \
                 wrong shard or wrong prefix list"
            ));
        }
        out.push((shard_name, header, source));
    }
    Ok(out)
}

/// Streams a vision-tower SIDECAR install (vision memory sidecar, part A5):
/// `weights`'s `config.json` decides the family and the tower's own shape,
/// its shard(s) are fetched and canonicalized, and the result is written
/// through [`repack::write_vision_sidecar`] into `out_dir`.
///
/// **Fetches its own `config.json`, independent of whatever sidecar files
/// `install()` wrote into `out_dir`**, the same way [`stream_mlx`] fetches
/// its own copy rather than reading one a caller may have written first: the
/// two `stream_*` functions are meant to be usable on their own, and a
/// vision-only install additionally keeps `config.json` on disk afterwards
/// (`crate::install::InstallPlan::vision_only`), which is a property of the
/// INSTALL rather than of this function's own needs.
///
/// Refuses a repository declaring no vision tower at all, and refuses one
/// whose trunk `hidden_size` disagrees with its own `vision_config`'s
/// `out_hidden_size` -- architecturally the two are the same number (the
/// merger writes straight into the trunk's residual stream), so a mismatch
/// is a checkpoint this walk has never seen rather than a value to silently
/// prefer one side of.
///
/// `weights` is read at the commit the caller pinned. `row` is the same
/// repository as the plan names it, which decides whether ranges are kept,
/// as in [`walk_mlx`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_vision_sidecar(
    weights: &RepoRef,
    row: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    base_size: Option<u32>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<VisionConfig, String> {
    let walked = walk_vision_sidecar(
        weights,
        row,
        out_dir,
        explicit_file,
        base_size,
        client,
        progress,
        byte_progress,
        cancel,
    );
    cancelled_walk(walked, cancel)
}

#[allow(clippy::too_many_arguments)]
fn walk_vision_sidecar(
    weights: &RepoRef,
    row: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    base_size: Option<u32>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<VisionConfig, String> {
    let cache = download_cache_for_install(out_dir, row, download_cache_disabled());
    check_cancelled(cancel)?;
    let config_text = String::from_utf8(client.get(&weights.file_url("config.json"))?)
        .map_err(|e| format!("config.json is not UTF-8: {e}"))?;
    let config: serde_json::Value =
        serde_json::from_str(&config_text).map_err(|e| format!("parsing config.json: {e}"))?;

    // A LLaVA checkpoint is not a family this port has a safetensors trunk
    // intake for (the `llama` family installs from GGUF), so it cannot go
    // through `config_json_family` below. Its tower is a sidecar of that
    // GGUF trunk (`docs/LLAVA_VISION_PHASE0.md`).
    // LLaVA 1.6 takes the same route, with its `image_newline` and its own
    // tower kind (`docs/LLAVA_NEXT_VISION_PHASE0.md`).
    if matches!(
        config.get("model_type").and_then(|m| m.as_str()),
        Some(repack::LLAVA_MODEL_TYPE) | Some(repack::LLAVA_NEXT_MODEL_TYPE)
    ) {
        return stream_clip_vision_sidecar(
            weights,
            out_dir,
            explicit_file,
            client,
            progress,
            byte_progress,
            cancel,
            cache.as_deref(),
            &config_text,
        );
    }

    // LLaVA-OneVision is the same case: a Qwen2-7B trunk that installs from
    // GGUF under the `qwen2` family, with its SigLIP tower as a sidecar of it
    // (`docs/LLAVA_ONEVISION_VISION_PHASE0.md`).
    if config.get("model_type").and_then(|m| m.as_str()) == Some(repack::ONEVISION_MODEL_TYPE) {
        return stream_onevision_vision_sidecar(
            weights,
            out_dir,
            explicit_file,
            client,
            progress,
            byte_progress,
            cancel,
            cache.as_deref(),
            &config_text,
        );
    }

    // Pixtral is the same case: a Mistral-Nemo trunk that installs from GGUF
    // under the `llama` family, with the tower as a sidecar of it
    // (`docs/PIXTRAL_VISION_PHASE0.md`).
    if config.get("model_type").and_then(|m| m.as_str()) == Some(repack::PIXTRAL_MODEL_TYPE) {
        return stream_pixtral_vision_sidecar(
            weights,
            out_dir,
            explicit_file,
            client,
            progress,
            byte_progress,
            cancel,
            cache.as_deref(),
            &config_text,
        );
    }
    // DeepSeek-VL2 carries a SigLIP tower the qwen walk below does not know
    // (`docs/DEEPSEEK_VL2_VISION_PHASE0.md`): its own names, packed F16-scaled
    // planes, a projector and two learned embeddings.
    if config.get("model_type").and_then(|m| m.as_str()) == Some(repack::DEEPSEEK_VL2_MODEL_TYPE) {
        return stream_siglip_vision_sidecar(
            weights,
            out_dir,
            explicit_file,
            client,
            progress,
            byte_progress,
            cancel,
            cache.as_deref(),
            &config_text,
        );
    }

    // DeepSeek-OCR carries a SAM + CLIP-L encoder on the same trunk shape
    // (`docs/DEEPSEEK_OCR_VISION_PHASE0.md`).
    if matches!(
        config.get("model_type").and_then(|m| m.as_str()),
        Some(repack::DEEPSEEK_OCR_MODEL_TYPE) | Some(repack::UNLIMITED_OCR_MODEL_TYPE)
    ) {
        return stream_deepseek_ocr_vision_sidecar(
            weights,
            out_dir,
            explicit_file,
            base_size,
            client,
            progress,
            byte_progress,
            cancel,
            cache.as_deref(),
            &config_text,
        );
    }

    // Family and hidden_size, off the SAME text-config-unwrapping logic every
    // family parser already carries -- reused rather than re-derived, so a
    // future family's `text_config` convention change cannot drift the two
    // apart. Only `hidden_size` is used, as a cross-check on the tower's own
    // declared output width; the rest of the arch this returns describes the
    // TRUNK, which this walk does not install.
    // A MiniCPM-V tower is refused as a sidecar: its pairing record can only
    // say a family and a hidden width (4.7: "qwen35moe, 2048"), which an
    // unrelated Qwen trunk also says, so attaching it would be silent where this tower's mergers
    // and trunk fine-tune are not interchangeable. It is a combined install.
    refuse_minicpm_sidecar(weights, &config)?;
    refuse_gemma4_unified_sidecar(weights, &config)?;
    refuse_mage_vl_sidecar(weights, &config)?;
    // Inkling 2 is not in the generic HF table (its trunk has its own
    // intake, `install_inkling2_repo`), so its root `model_type` is resolved
    // here; the tower then goes through the shared walk below
    // (`docs/INKLING2_VISION_PHASE0.md`).
    let family = if config.get("model_type").and_then(|m| m.as_str())
        == Some(repack::INKLING2_MODEL_TYPE)
    {
        ModelFamily::Inkling2Loop
    } else {
        repack::config_json_family(&config)
            .ok_or_else(|| "config.json declares no model_type this port recognizes".to_string())?
    };
    let arch = match family {
        ModelFamily::Inkling2Loop => repack::parse_inkling2_config(&config_text)
            .map(|(arch, _)| arch)
            .map_err(|e| e.to_string()),
        ModelFamily::Gemma4 => repack::parse_gemma4_config(&config_text).map_err(|e| e.to_string()),
        ModelFamily::QwenGdnMoe => {
            repack::parse_qwen_gdn_moe_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::QwenGdnDense => {
            repack::parse_qwen_gdn_dense_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::MuseGlimmer => {
            repack::parse_muse_glimmer_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen4Exp => {
            repack::parse_qwen4_exp_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen3Vl => {
            repack::parse_qwen3_vl_config(&config_text).map_err(|e| e.to_string())
        }
        ModelFamily::Qwen2Dense => {
            repack::parse_qwen2_config(&config_text).map_err(|e| e.to_string())
        }
        // The Qwen3-VL MoE trunk is a GGUF install (its routed experts have no
        // safetensors writer on this flow), so only its width is needed here:
        // the cross-check against the tower's `out_hidden_size` and the
        // sidecar's pairing record. The baseline supplies everything else.
        ModelFamily::Qwen3Moe => {
            let hidden = config
                .get("text_config")
                .unwrap_or(&config)
                .get("hidden_size")
                .and_then(serde_json::Value::as_i64)
                .ok_or_else(|| "config.json declares no hidden_size".to_string())?;
            let mut arch = model_io::known_architecture(ModelFamily::Qwen3Moe);
            arch.hidden_size = hidden;
            Ok(arch)
        }
        other => Err(format!(
            "{} has no safetensors intake here, so its vision tower cannot be read either",
            other.as_str()
        )),
    }?;

    let vision = repack::parse_vision_config(&config_text).map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{weights} declares no vision_config; there is no tower here to install"
        ));
    }
    if arch.hidden_size != vision.out_hidden_size {
        return Err(format!(
            "{weights}: trunk hidden_size {} does not match vision_config.out_hidden_size {}; \
             refusing an inconsistent checkpoint",
            arch.hidden_size, vision.out_hidden_size
        ));
    }

    progress(&format!(
        "{weights}: family {}, tower depth {}, out_hidden_size {}",
        family.as_str(),
        vision.depth,
        vision.out_hidden_size
    ));

    // Muse-Glimmer keeps its tower under three prefixes (the adapter and the
    // projection into the trunk sit beside `vision_tower.`).
    // The plain mlx-community qwen4 conversions nest the tower under the
    // trunk (`model.vision_tower.`), which the shared list does not name.
    const QWEN4_SOURCE_PREFIXES: [&str; 2] = [repack::VISION_PREFIX, "model.vision_tower."];
    let source_prefixes: &[&str] = if family == ModelFamily::MuseGlimmer {
        &repack::MUSE_SOURCE_PREFIXES
    } else if family == ModelFamily::Qwen4Exp {
        &QWEN4_SOURCE_PREFIXES
    } else {
        &repack::VISION_SOURCE_PREFIXES
    };
    let fetched = fetch_prefixed_shards(
        weights,
        source_prefixes,
        explicit_file,
        client,
        byte_progress,
        cancel,
        cache.as_deref(),
    )?;
    progress(&format!("{} vision shard(s) fetched", fetched.len()));

    let mut shard_names = Vec::with_capacity(fetched.len());
    let mut headers = Vec::with_capacity(fetched.len());
    let mut sources = Vec::with_capacity(fetched.len());
    for (name, mut header, source) in fetched {
        // The same rename the combined walk runs (`stream_mlx`), so a sidecar
        // and a combined install agree on which names are the tower.
        if family == ModelFamily::Qwen4Exp {
            repack::canonicalize_qwen4_header(&mut header).map_err(|e| e.to_string())?;
        }
        repack::canonicalize_vision_header(&mut header).map_err(|e| e.to_string())?;
        shard_names.push(name);
        headers.push(header);
        sources.push(source);
    }

    let vision_bases: Vec<&str> = headers
        .iter()
        .flat_map(|h| h.tensors.keys())
        .filter(|k| {
            if family == ModelFamily::MuseGlimmer {
                repack::MUSE_SOURCE_PREFIXES
                    .iter()
                    .any(|p| k.starts_with(p))
            } else {
                k.starts_with(repack::VISION_PREFIX)
            }
        })
        // A packed plane's `.scales`/`.biases` companions are read beside
        // its `.weight`, never as bases, the same skip `classify_names`
        // makes for the install walk.
        .filter(|k| !k.ends_with(".scales") && !k.ends_with(".biases"))
        .map(String::as_str)
        .collect();
    if vision_bases.is_empty() {
        return Err(format!(
            "{weights}: fetched shard(s) carry no {:?}-prefixed tensor after canonicalization",
            repack::VISION_PREFIX
        ));
    }

    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .map_err(|e| format!("vision tower shards: {e}"))?;
    // The quant block decides how a packed tower plane (the qwen4_exp MLX
    // conversion's, `docs/QWEN4EXP_VISION_PHASE0.md`) is dequantized. A
    // trunk-only override this parser refuses must not block a BF16 tower,
    // so a failed parse becomes `None`, and a packed plane is then refused by
    // dtype at the read.
    let quant = if family == ModelFamily::Qwen4Exp {
        repack::parse_qwen4_quantization(&config_text).ok()
    } else if family == ModelFamily::QwenGdnDense {
        repack::parse_qwen_gdn_dense_quantization(&config_text).ok()
    } else if family == ModelFamily::MuseGlimmer {
        // A quantized Muse tower is refused by name rather than read at the
        // trunk's default width.
        Some(
            repack::parse_muse_glimmer_quantization(&config_text, true)
                .map_err(|e| format!("{weights}: {e}"))?,
        )
    } else {
        repack::parse_gemma4_quantization(&config_text).ok()
    };
    let read =
        repack::read_vision_entries_quantized(&shards, &vision_bases, &vision, quant.as_ref())
            .map_err(|e| format!("reading the vision tower: {e}"))?;

    // Reported the same way `write_gemma4_install_streamed` reports the
    // combined-install tower's cost (`crates/repack` Gotcha 13): a nonzero
    // count here means values in FP16's subnormal range, never a wholesale
    // precision loss.
    let lossy: usize = read.lossy_conversion.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "converted {} vision tensors to FP16 with {lossy} values losing bits \
             (subnormals; the normal range is exact)",
            read.lossy_conversion.len()
        ));
    }

    let record = model_io::SidecarRecord {
        kind: model_io::SIDECAR_KIND.to_string(),
        pairs_with: model_io::PairsWith {
            family: family.as_str().to_string(),
            hidden_size: vision.out_hidden_size,
        },
        source: model_io::SidecarSource {
            repo: weights.repo.clone(),
            revision: weights.revision.clone(),
            prefix: repack::VISION_PREFIX.to_string(),
            file: shard_names.join(", "),
        },
        tower_blocks: vision.depth,
        block_stride: read.block_stride,
    };

    repack::write_vision_sidecar(out_dir, family, &vision, &weights.repo, &read, record)
        .map_err(|e| format!("writing the vision sidecar: {e}"))?;
    progress(&format!(
        "vision sidecar written: {} block(s), {} bytes/block",
        vision.depth, read.block_stride
    ));

    Ok(vision)
}

/// The CLIP (LLaVA) arm of [`stream_vision_sidecar`]: the tower and the
/// two-layer projector, fetched by ranged reads from the checkpoint's shards,
/// fused and converted to FP16 by [`repack::read_vision_entries`], and written
/// as a sidecar pairing with the `llama` family at the projector's width.
///
/// The pairing is `(family, hidden_size)` and nothing more, so a 4096-wide
/// sidecar also pairs with ANY other 4096-wide llama trunk (Mistral 7B, say):
/// the revision pin in the record is the only thing that says which
/// checkpoint's trunk the projector was trained against.
#[allow(clippy::too_many_arguments)]
fn stream_clip_vision_sidecar(
    weights: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
    config_text: &str,
) -> Result<VisionConfig, String> {
    let next = serde_json::from_str::<serde_json::Value>(config_text)
        .ok()
        .is_some_and(|c| {
            c.get("model_type").and_then(serde_json::Value::as_str)
                == Some(repack::LLAVA_NEXT_MODEL_TYPE)
        });
    let (vision, prefixes): (_, &[&str]) = if next {
        (
            repack::parse_llava_next_vision_config(config_text),
            &repack::CLIP_NEXT_SOURCE_PREFIXES,
        )
    } else {
        (
            repack::parse_llava_vision_config(config_text),
            &repack::CLIP_SOURCE_PREFIXES,
        )
    };
    let vision = vision.map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{weights} declares no vision_config; there is no tower here to install"
        ));
    }
    progress(&format!(
        "{weights}: LLaVA CLIP tower, {} block(s) run, projector out_hidden_size {}",
        vision.depth, vision.out_hidden_size
    ));

    let fetched = fetch_prefixed_shards(
        weights,
        prefixes,
        explicit_file,
        client,
        byte_progress,
        cancel,
        cache_dir,
    )?;
    progress(&format!("{} vision shard(s) fetched", fetched.len()));

    let mut shard_names = Vec::with_capacity(fetched.len());
    let mut headers = Vec::with_capacity(fetched.len());
    let mut sources = Vec::with_capacity(fetched.len());
    for (name, header, source) in fetched {
        shard_names.push(name);
        headers.push(header);
        sources.push(source);
    }
    let bases: Vec<&str> = headers
        .iter()
        .flat_map(|h| h.tensors.keys())
        .map(String::as_str)
        .collect();
    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .map_err(|e| format!("vision tower shards: {e}"))?;
    let read = repack::read_vision_entries(&shards, &bases, &vision)
        .map_err(|e| format!("reading the vision tower: {e}"))?;
    let lossy: usize = read.lossy_conversion.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "converted {} vision tensors to FP16 with {lossy} values losing bits \
             (subnormals; the normal range is exact)",
            read.lossy_conversion.len()
        ));
    }

    let record = model_io::SidecarRecord {
        kind: model_io::SIDECAR_KIND.to_string(),
        pairs_with: model_io::PairsWith {
            family: ModelFamily::Llama.as_str().to_string(),
            hidden_size: vision.out_hidden_size,
        },
        source: model_io::SidecarSource {
            repo: weights.repo.clone(),
            revision: weights.revision.clone(),
            prefix: repack::CLIP_MODEL_PREFIX.to_string(),
            file: shard_names.join(", "),
        },
        tower_blocks: vision.depth,
        block_stride: read.block_stride,
    };
    repack::write_vision_sidecar(
        out_dir,
        ModelFamily::Llama,
        &vision,
        &weights.repo,
        &read,
        record,
    )
    .map_err(|e| format!("writing the vision sidecar: {e}"))?;
    progress(&format!(
        "vision sidecar written: {} block(s), {} bytes/block",
        vision.depth, read.block_stride
    ));
    Ok(vision)
}

/// The LLaVA-OneVision arm of [`stream_vision_sidecar`]: the SigLIP tower, the
/// two-layer projector and `image_newline`, fetched by ranged reads from the
/// checkpoint's first shard (the language model fills the rest), fused and
/// converted to FP16 by [`repack::read_vision_entries`], and written as a
/// sidecar pairing with the `qwen2` family at the projector's width.
///
/// The pairing is `(family, hidden_size)` and nothing more, so a 3584-wide
/// sidecar also pairs with any other 3584-wide `qwen2` trunk (Qwen2.5-VL-7B's
/// own sidecar included, in the other direction): the manifest's tower kind
/// and the revision pin in the record are what say which checkpoint it was
/// trained against, and `--vision-sidecar auto` would not check either.
#[allow(clippy::too_many_arguments)]
fn stream_onevision_vision_sidecar(
    weights: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
    config_text: &str,
) -> Result<VisionConfig, String> {
    let vision =
        repack::parse_llava_onevision_vision_config(config_text).map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{weights} declares no vision_config; there is no tower here to install"
        ));
    }
    progress(&format!(
        "{weights}: LLaVA-OneVision SigLIP tower, {} block(s), projector out_hidden_size {}",
        vision.depth, vision.out_hidden_size
    ));

    let fetched = fetch_prefixed_shards(
        weights,
        &repack::ONEVISION_SOURCE_PREFIXES,
        explicit_file,
        client,
        byte_progress,
        cancel,
        cache_dir,
    )?;
    progress(&format!("{} vision shard(s) fetched", fetched.len()));

    let mut shard_names = Vec::with_capacity(fetched.len());
    let mut headers = Vec::with_capacity(fetched.len());
    let mut sources = Vec::with_capacity(fetched.len());
    for (name, header, source) in fetched {
        shard_names.push(name);
        headers.push(header);
        sources.push(source);
    }
    let bases: Vec<&str> = headers
        .iter()
        .flat_map(|h| h.tensors.keys())
        .map(String::as_str)
        .collect();
    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .map_err(|e| format!("vision tower shards: {e}"))?;
    let read = repack::read_vision_entries(&shards, &bases, &vision)
        .map_err(|e| format!("reading the vision tower: {e}"))?;
    let lossy: usize = read.lossy_conversion.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "converted {} vision tensors to FP16 with {lossy} values losing bits \
             (subnormals; the normal range is exact)",
            read.lossy_conversion.len()
        ));
    }

    let record = model_io::SidecarRecord {
        kind: model_io::SIDECAR_KIND.to_string(),
        pairs_with: model_io::PairsWith {
            family: ModelFamily::Qwen2Dense.as_str().to_string(),
            hidden_size: vision.out_hidden_size,
        },
        source: model_io::SidecarSource {
            repo: weights.repo.clone(),
            revision: weights.revision.clone(),
            prefix: repack::CLIP_MODEL_PREFIX.to_string(),
            file: shard_names.join(", "),
        },
        tower_blocks: vision.depth,
        block_stride: read.block_stride,
    };
    repack::write_vision_sidecar(
        out_dir,
        ModelFamily::Qwen2Dense,
        &vision,
        &weights.repo,
        &read,
        record,
    )
    .map_err(|e| format!("writing the vision sidecar: {e}"))?;
    progress(&format!(
        "vision sidecar written: {} block(s), {} bytes/block",
        vision.depth, read.block_stride
    ));
    Ok(vision)
}

/// The Pixtral arm of [`stream_vision_sidecar`]: the tower and the two-layer
/// projector, fetched by ranged reads from the checkpoint's shards, fused and
/// converted to FP16 by [`repack::read_vision_entries`], and written as a
/// sidecar pairing with the `llama` family at the projector's width.
///
/// The config does not carry the three ids the prompt layout needs, so the
/// repository's `tokenizer.json` is read for `[IMG]`, `[IMG_BREAK]` and
/// `[IMG_END]` and the break and end ids are recorded in the tower's
/// `VisionConfig` (the fields Gemma 4 uses for its `boi` and `eoi`). `[IMG]`
/// must agree with the config's `image_token_index`.
///
/// Like LLaVA's, the pairing is `(family, hidden_size)` and nothing more: a
/// 5120-wide sidecar attaches to any other 5120-wide `llama` trunk, and
/// `--vision-sidecar auto` would do it silently.
#[allow(clippy::too_many_arguments)]
fn stream_pixtral_vision_sidecar(
    weights: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
    config_text: &str,
) -> Result<VisionConfig, String> {
    let mut vision = repack::parse_pixtral_vision_config(config_text).map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{weights} declares no vision_config; there is no tower here to install"
        ));
    }
    let tokenizer_json = String::from_utf8(client.get(&weights.file_url("tokenizer.json"))?)
        .map_err(|e| format!("tokenizer.json is not UTF-8: {e}"))?;
    let (image, image_break, image_end) =
        repack::pixtral_special_token_ids(&tokenizer_json).map_err(|e| e.to_string())?;
    if image != vision.image_token_id {
        return Err(format!(
            "{weights}: config image_token_index {} but tokenizer.json puts [IMG] at {image}",
            vision.image_token_id
        ));
    }
    vision.vision_start_token_id = image_break;
    vision.vision_end_token_id = image_end;
    progress(&format!(
        "{weights}: Pixtral tower, {} block(s), projector out_hidden_size {}, [IMG]/[IMG_BREAK]/\
         [IMG_END] = {image}/{image_break}/{image_end}",
        vision.depth, vision.out_hidden_size
    ));

    let fetched = fetch_prefixed_shards(
        weights,
        &repack::PIXTRAL_SOURCE_PREFIXES,
        explicit_file,
        client,
        byte_progress,
        cancel,
        cache_dir,
    )?;
    progress(&format!("{} vision shard(s) fetched", fetched.len()));

    let mut shard_names = Vec::with_capacity(fetched.len());
    let mut headers = Vec::with_capacity(fetched.len());
    let mut sources = Vec::with_capacity(fetched.len());
    for (name, header, source) in fetched {
        shard_names.push(name);
        headers.push(header);
        sources.push(source);
    }
    let bases: Vec<&str> = headers
        .iter()
        .flat_map(|h| h.tensors.keys())
        .map(String::as_str)
        .collect();
    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .map_err(|e| format!("vision tower shards: {e}"))?;
    let read = repack::read_vision_entries(&shards, &bases, &vision)
        .map_err(|e| format!("reading the vision tower: {e}"))?;
    let lossy: usize = read.lossy_conversion.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "converted {} vision tensors to FP16 with {lossy} values losing bits \
             (subnormals; the normal range is exact)",
            read.lossy_conversion.len()
        ));
    }

    let record = model_io::SidecarRecord {
        kind: model_io::SIDECAR_KIND.to_string(),
        pairs_with: model_io::PairsWith {
            family: ModelFamily::Llama.as_str().to_string(),
            hidden_size: vision.out_hidden_size,
        },
        source: model_io::SidecarSource {
            repo: weights.repo.clone(),
            revision: weights.revision.clone(),
            prefix: repack::PIXTRAL_TOWER_PREFIX.to_string(),
            file: shard_names.join(", "),
        },
        tower_blocks: vision.depth,
        block_stride: read.block_stride,
    };
    repack::write_vision_sidecar(
        out_dir,
        ModelFamily::Llama,
        &vision,
        &weights.repo,
        &read,
        record,
    )
    .map_err(|e| format!("writing the vision sidecar: {e}"))?;
    progress(&format!(
        "vision sidecar written: {} block(s), {} bytes/block",
        vision.depth, read.block_stride
    ));
    Ok(vision)
}

/// The SigLIP (DeepSeek-VL2) arm of [`stream_vision_sidecar`]: the tower, the
/// projector and the two learned embeddings, fetched by ranged reads from the
/// checkpoint's shards, dequantized to FP16 by [`repack::read_vision_entries_quantized`]
/// and written as a sidecar pairing with the `deepseek2` family at the trunk
/// width.
#[allow(clippy::too_many_arguments)]
fn stream_siglip_vision_sidecar(
    weights: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
    config_text: &str,
) -> Result<VisionConfig, String> {
    let vision =
        repack::parse_deepseek_vl2_vision_config(config_text).map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{weights} declares no vision_config; there is no tower here to install"
        ));
    }
    // The image processor settings live in `processor_config.json`; the CLI
    // reads them from the sidecar directory (`vision_dir()`), so they are
    // written beside the tower, validated by the reader that will use them.
    let processor = client
        .get(&weights.file_url("processor_config.json"))
        .map_err(|e| format!("fetching processor_config.json from {weights}: {e}"))?;
    // Only the shape is checked here (catalog does not link vision-io); the
    // front ends parse it with `DeepseekVl2Params` at the first image and
    // refuse a value they do not implement.
    let parsed: serde_json::Value = serde_json::from_slice(&processor)
        .map_err(|e| format!("{weights}: processor_config.json does not parse: {e}"))?;
    if parsed.get("candidate_resolutions").is_none() {
        return Err(format!(
            "{weights}: processor_config.json has no candidate_resolutions; this is not a \
             DeepSeek-VL2 processor"
        ));
    }
    std::fs::write(out_dir.join("processor_config.json"), &processor)
        .map_err(|e| format!("writing processor_config.json: {e}"))?;
    let trunk = repack::parse_deepseek_vl2_config(config_text).map_err(|e| e.to_string())?;
    if trunk.hidden_size != vision.out_hidden_size {
        return Err(format!(
            "{weights}: trunk hidden_size {} does not match the projector's n_embed {}; \
             refusing an inconsistent checkpoint",
            trunk.hidden_size, vision.out_hidden_size
        ));
    }
    progress(&format!(
        "{weights}: DeepSeek-VL2 SigLIP tower, {} block(s), projector out_hidden_size {}",
        vision.depth, vision.out_hidden_size
    ));

    let fetched = fetch_prefixed_shards(
        weights,
        &repack::SIGLIP_SOURCE_PREFIXES,
        explicit_file,
        client,
        byte_progress,
        cancel,
        cache_dir,
    )?;
    progress(&format!("{} vision shard(s) fetched", fetched.len()));

    let mut shard_names = Vec::with_capacity(fetched.len());
    let mut headers = Vec::with_capacity(fetched.len());
    let mut sources = Vec::with_capacity(fetched.len());
    for (name, header, source) in fetched {
        shard_names.push(name);
        headers.push(header);
        sources.push(source);
    }
    let bases: Vec<&str> = headers
        .iter()
        .flat_map(|h| h.tensors.keys())
        .filter(|k| !k.ends_with(".scales") && !k.ends_with(".biases"))
        .map(String::as_str)
        .collect();
    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .map_err(|e| format!("vision tower shards: {e}"))?;
    let quant = repack::parse_gemma4_quantization(config_text).ok();
    let read = repack::read_vision_entries_quantized(&shards, &bases, &vision, quant.as_ref())
        .map_err(|e| format!("reading the vision tower: {e}"))?;
    let lossy: usize = read.lossy_conversion.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "converted {} vision tensors to FP16 with {lossy} values losing bits \
             (affine dequantization rounds; not a quality defect by itself)",
            read.lossy_conversion.len()
        ));
    }

    let record = model_io::SidecarRecord {
        kind: model_io::SIDECAR_KIND.to_string(),
        pairs_with: model_io::PairsWith {
            family: ModelFamily::Deepseek2.as_str().to_string(),
            hidden_size: vision.out_hidden_size,
        },
        source: model_io::SidecarSource {
            repo: weights.repo.clone(),
            revision: weights.revision.clone(),
            prefix: repack::SIGLIP_MODEL_PREFIX.to_string(),
            file: shard_names.join(", "),
        },
        tower_blocks: vision.depth,
        block_stride: read.block_stride,
    };
    repack::write_vision_sidecar(
        out_dir,
        ModelFamily::Deepseek2,
        &vision,
        &weights.repo,
        &read,
        record,
    )
    .map_err(|e| format!("writing the vision sidecar: {e}"))?;
    progress(&format!(
        "vision sidecar written: {} block(s), {} bytes/block",
        vision.depth, read.block_stride
    ));
    Ok(vision)
}

/// The DeepSeek-OCR arm of [`stream_vision_sidecar`]: the SAM and CLIP-L towers,
/// the quantized linear projector and the two learned layout rows, read off the
/// checkpoint's shards by [`repack::read_vision_entries_quantized`] and written
/// as a sidecar pairing with the `deepseek2` family at the trunk width.
#[allow(clippy::too_many_arguments)]
/// The processor config with the catalog row's base view side written in:
/// `base_size` and `image_size` set to `side`, `cropping` off (the reference's
/// one-view mode, the only one the tower runs off 1024). A config that already
/// names a different `base_size`, or asks for cropping, contradicts the row and
/// is refused rather than overwritten.
fn with_ocr_base_size(mut parsed: serde_json::Value, side: u32) -> Result<Vec<u8>, String> {
    let object = parsed
        .as_object_mut()
        .ok_or("processor_config.json is not a JSON object")?;
    if let Some(existing) = object.get("base_size").filter(|v| !v.is_null()) {
        if existing.as_u64() != Some(u64::from(side)) {
            return Err(format!(
                "processor_config.json says base_size {existing}, but the catalog row says {side}"
            ));
        }
    }
    if object.get("cropping").and_then(|v| v.as_bool()) == Some(true) {
        return Err(format!(
            "processor_config.json asks for cropping, which a {side} px view does not use"
        ));
    }
    object.insert("base_size".to_string(), side.into());
    object.insert("image_size".to_string(), side.into());
    object.insert("cropping".to_string(), false.into());
    serde_json::to_vec_pretty(&parsed)
        .map_err(|e| format!("re-serialising processor_config.json: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn stream_deepseek_ocr_vision_sidecar(
    weights: &RepoRef,
    out_dir: &Path,
    explicit_file: Option<&str>,
    base_size: Option<u32>,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    cache_dir: Option<&Path>,
    config_text: &str,
) -> Result<VisionConfig, String> {
    let vision =
        repack::parse_deepseek_ocr_vision_config(config_text).map_err(|e| e.to_string())?;
    if !vision.is_active() {
        return Err(format!(
            "{weights} declares no vision_config; there is no tower here to install"
        ));
    }
    // The image processor settings live in `processor_config.json`; the front
    // ends read them from the sidecar directory, so they are written beside the
    // tower. Only the shape is checked here (catalog does not link vision-io).
    let processor = client
        .get(&weights.file_url("processor_config.json"))
        .map_err(|e| format!("fetching processor_config.json from {weights}: {e}"))?;
    let parsed: serde_json::Value = serde_json::from_slice(&processor)
        .map_err(|e| format!("{weights}: processor_config.json does not parse: {e}"))?;
    if parsed.get("candidate_resolutions").is_none() {
        return Err(format!(
            "{weights}: processor_config.json has no candidate_resolutions; this is not a \
             DeepSeek-OCR processor"
        ));
    }
    let processor = match base_size {
        None => processor,
        Some(side) => with_ocr_base_size(parsed, side).map_err(|e| format!("{weights}: {e}"))?,
    };
    std::fs::write(out_dir.join("processor_config.json"), &processor)
        .map_err(|e| format!("writing processor_config.json: {e}"))?;
    let trunk = repack::parse_deepseek_vl2_config(config_text).map_err(|e| e.to_string())?;
    if trunk.hidden_size != vision.out_hidden_size {
        return Err(format!(
            "{weights}: trunk hidden_size {} does not match the projector's n_embed {}; \
             refusing an inconsistent checkpoint",
            trunk.hidden_size, vision.out_hidden_size
        ));
    }
    progress(&format!(
        "{weights}: DeepSeek-OCR SAM + CLIP-L tower, {} CLIP block(s), projector out_hidden_size {}",
        vision.depth, vision.out_hidden_size
    ));

    let fetched = fetch_prefixed_shards(
        weights,
        &repack::OCR_SOURCE_PREFIXES,
        explicit_file,
        client,
        byte_progress,
        cancel,
        cache_dir,
    )?;
    progress(&format!("{} vision shard(s) fetched", fetched.len()));

    let mut shard_names = Vec::with_capacity(fetched.len());
    let mut headers = Vec::with_capacity(fetched.len());
    let mut sources = Vec::with_capacity(fetched.len());
    for (name, header, source) in fetched {
        shard_names.push(name);
        headers.push(header);
        sources.push(source);
    }
    let bases: Vec<&str> = headers
        .iter()
        .flat_map(|h| h.tensors.keys())
        .filter(|k| !k.ends_with(".scales") && !k.ends_with(".biases"))
        .map(String::as_str)
        .collect();
    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .map_err(|e| format!("vision tower shards: {e}"))?;
    let quant = repack::parse_gemma4_quantization(config_text).ok();
    let read = repack::read_vision_entries_quantized(&shards, &bases, &vision, quant.as_ref())
        .map_err(|e| format!("reading the vision tower: {e}"))?;
    let lossy: usize = read.lossy_conversion.iter().map(|(_, n)| n).sum();
    if lossy > 0 {
        progress(&format!(
            "converted {} vision tensors to FP16 with {lossy} values losing bits \
             (affine dequantization rounds; not a quality defect by itself)",
            read.lossy_conversion.len()
        ));
    }

    let record = model_io::SidecarRecord {
        kind: model_io::SIDECAR_KIND.to_string(),
        pairs_with: model_io::PairsWith {
            family: ModelFamily::Deepseek2.as_str().to_string(),
            hidden_size: vision.out_hidden_size,
        },
        source: model_io::SidecarSource {
            repo: weights.repo.clone(),
            revision: weights.revision.clone(),
            prefix: repack::OCR_SAM_PREFIX.to_string(),
            file: shard_names.join(", "),
        },
        tower_blocks: vision.depth,
        block_stride: read.block_stride,
    };
    repack::write_vision_sidecar(
        out_dir,
        ModelFamily::Deepseek2,
        &vision,
        &weights.repo,
        &read,
        record,
    )
    .map_err(|e| format!("writing the vision sidecar: {e}"))?;
    progress(&format!(
        "vision sidecar written: {} CLIP block(s), {} bytes/block, {} resident tensor(s)",
        vision.depth,
        read.block_stride,
        read.entries.len()
    ));
    Ok(vision)
}

/// Shard filenames, from the index where there is one.
pub(crate) fn shard_names(plan: &InstallPlan, client: &Client) -> Result<Vec<String>, String> {
    let index_url = plan.weights.file_url("model.safetensors.index.json");
    if let Some(bytes) = client.get_optional(&index_url)? {
        let index: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("parsing the shard index: {e}"))?;
        let map = index
            .get("weight_map")
            .and_then(|m| m.as_object())
            .ok_or_else(|| "the shard index has no weight_map".to_string())?;
        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for value in map.values() {
            if let Some(name) = value.as_str() {
                names.insert(name.to_string());
            }
        }
        // The index is cross-checked against the repo's real file list
        // before any of its names is trusted -- the stale-index 404 this
        // prevents is `retain_existing_shard_names`'s own doc.
        let names = retain_existing_shard_names(&plan.weights, client, names)?;
        if !names.is_empty() {
            return Ok(names.into_iter().collect());
        }
    }
    // No usable index. A consolidated `model.safetensors` in the listing
    // wins, so a repo that ships one is read exactly as before. Otherwise a
    // repo may be sharded WITHOUT publishing an index (`RecursiveSI/flint-int4`
    // ships `model-00000.safetensors` .. `model-00004.safetensors` and no
    // `model.safetensors.index.json`), and guessing `model.safetensors` for it
    // 404s at the first header fetch.
    let files = client.file_list(&plan.weights)?;
    if !files.iter().any(|f| f == "model.safetensors") {
        let sharded = unindexed_shard_names(&files);
        if !sharded.is_empty() {
            return Ok(sharded);
        }
    }
    Ok(vec!["model.safetensors".to_string()])
}

/// The shards of a repository that publishes them without an index: names of
/// the form `model-00000.safetensors` or `model-00001-of-00005.safetensors`
/// at the repository root.
///
/// Returns nothing, and so lets the caller fall back, when a name carries an
/// `-of-N` total and the listing does not hold exactly N distinct shards of
/// that total: a partial set would install a model with missing layers that
/// still opens. Without a total (the zero-based form above) the listing is
/// the only authority, and the repack walk refuses a checkpoint whose tensors
/// are not all present.
fn unindexed_shard_names(files: &[String]) -> Vec<String> {
    let mut shards: Vec<(u64, Option<u64>, &str)> = Vec::new();
    for name in files {
        let Some(middle) = name
            .strip_prefix("model-")
            .and_then(|rest| rest.strip_suffix(".safetensors"))
        else {
            continue;
        };
        let (index, total) = match middle.split_once("-of-") {
            Some((index, total)) => (index, Some(total)),
            None => (middle, None),
        };
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        if !digits(index) || total.is_some_and(|t| !digits(t)) {
            continue;
        }
        let (Ok(index), Ok(total)) = (
            index.parse::<u64>(),
            total.map(str::parse::<u64>).transpose(),
        ) else {
            continue;
        };
        shards.push((index, total, name.as_str()));
    }
    if shards.is_empty() {
        return Vec::new();
    }
    // Every name that declares a total must agree on it, and the listing must
    // hold exactly that many shards.
    let totals: std::collections::BTreeSet<u64> = shards.iter().filter_map(|s| s.1).collect();
    if let Some(&total) = totals.iter().next() {
        if totals.len() != 1 || shards.len() as u64 != total || shards.iter().any(|s| s.1.is_none())
        {
            return Vec::new();
        }
    }
    shards.sort();
    shards
        .into_iter()
        .map(|(_, _, name)| name.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{lfm3_preprocessor_json, unindexed_shard_names};

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    /// The real `processor_config.json` shape of `LiquidAI/LFM3-VL-2B-MLX-4bit`:
    /// the flat preprocessor document is its `image_processor` object, and the
    /// video block is not carried over.
    #[test]
    fn the_lfm3_preprocessor_is_the_image_processor_object() {
        let real = br#"{
            "image_processor": {"patch_size": 16, "temporal_patch_size": 2, "merge_size": 2,
                "size": {"shortest_edge": 65536, "longest_edge": 16777216},
                "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                "rescale_factor": 0.00392156862745098},
            "video_processor": {"patch_size": 16, "fps": 2.0},
            "processor_class": "Lfm3VlProcessor"
        }"#;
        let flat: serde_json::Value =
            serde_json::from_slice(&lfm3_preprocessor_json(real).unwrap()).unwrap();
        assert_eq!(flat["patch_size"], 16);
        assert_eq!(flat["size"]["longest_edge"], 16_777_216);
        assert!(flat.get("video_processor").is_none());
        assert!(flat.get("fps").is_none());
    }

    #[test]
    fn the_lfm3_preprocessor_refuses_a_file_missing_what_the_reader_needs() {
        assert!(lfm3_preprocessor_json(b"{}")
            .unwrap_err()
            .contains("image_processor"));
        let no_mean = br#"{"image_processor": {"patch_size": 16, "temporal_patch_size": 2,
            "merge_size": 2, "size": {}, "image_std": [0.5, 0.5, 0.5]}}"#;
        assert!(lfm3_preprocessor_json(no_mean)
            .unwrap_err()
            .contains("image_mean"));
    }

    /// `RecursiveSI/flint-int4`'s real listing: five zero-based shards, no
    /// index, plus the sidecars that must not be mistaken for shards.
    #[test]
    fn a_zero_based_sharded_repo_without_an_index_lists_its_shards() {
        let files = names(&[
            "README.md",
            "chat_template.jinja",
            "config.json",
            "flint-int4.json",
            "model-00000.safetensors",
            "model-00001.safetensors",
            "model-00002.safetensors",
            "model-00003.safetensors",
            "model-00004.safetensors",
            "tokenizer.json",
        ]);
        assert_eq!(
            unindexed_shard_names(&files),
            names(&[
                "model-00000.safetensors",
                "model-00001.safetensors",
                "model-00002.safetensors",
                "model-00003.safetensors",
                "model-00004.safetensors",
            ])
        );
    }

    #[test]
    fn a_complete_of_n_set_is_accepted_and_ordered() {
        let files = names(&[
            "model-00002-of-00002.safetensors",
            "model-00001-of-00002.safetensors",
        ]);
        assert_eq!(
            unindexed_shard_names(&files),
            names(&[
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors"
            ])
        );
    }

    /// A partial `-of-N` set would install a model with missing layers that
    /// still opens, so it is refused and the caller falls back.
    #[test]
    fn an_incomplete_of_n_set_is_refused() {
        let files = names(&["model-00001-of-00005.safetensors"]);
        assert!(unindexed_shard_names(&files).is_empty());
        let mixed = names(&[
            "model-00001-of-00002.safetensors",
            "model-00002.safetensors",
        ]);
        assert!(unindexed_shard_names(&mixed).is_empty());
    }

    #[test]
    fn lookalikes_and_nested_files_are_not_shards() {
        let files = names(&[
            "model.safetensors",
            "model-lora.safetensors",
            "model-00000.safetensors.index.json",
            "model-00001.bin",
            "sub/model-00000.safetensors",
            "adapter_model-00000.safetensors",
        ]);
        // `sub/model-00000.safetensors` is not at the root: its name does not
        // start with `model-`.
        assert!(unindexed_shard_names(&files).is_empty());
    }

    #[test]
    fn the_transfer_marker_avoids_every_prose_keyword_the_app_matches() {
        // The Swift stage matcher keys on these substrings; an older app must
        // treat the marker as unknown rather than as Packing or Verifying.
        let lower = super::PHASE_TRANSFER.to_lowercase();
        for word in [
            "verif", "validat", "manifest", "pack", "convert", "writing", "download", "fetch",
            "stream", "connect",
        ] {
            assert!(!lower.contains(word), "{word} would be matched");
        }
        assert!(super::PHASE_TRANSFER.starts_with("[phase] "));
    }

    use std::collections::BTreeSet;

    use super::{
        download_cache_for_install, enable_bytes_detected_vision, enable_requested_vision,
        immutable_download_cache, muse_text_only_warning, refuse_gemma4_unified_sidecar,
        refuse_mage_vl_sidecar, refuse_minicpm_sidecar, retain_complete_shard_set,
        shard_names_for_prefixes, write_vision_preprocessor,
    };
    use crate::{Catalog, InstallPlan};
    use model_io::ModelFamily;
    use repack::{SafetensorsHeader, TensorInfo, VISION_PREFIX};

    /// The 27-depth tower config every qwen3_5 vision checkpoint carries,
    /// trued up to `qwen_gdn_dense_27b`'s hidden size.
    fn vision_config_text() -> String {
        serde_json::json!({
            "text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}},
            "vision_config": {
                "depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
                "num_heads": 16, "patch_size": 16, "temporal_patch_size": 2,
                "in_channels": 3, "spatial_merge_size": 2,
                "num_position_embeddings": 2304, "out_hidden_size": 5120
            },
            "vision_start_token_id": 1, "vision_end_token_id": 2,
            "image_token_id": 3, "video_token_id": 4
        })
        .to_string()
    }

    fn header_with(tensor_names: &[&str]) -> SafetensorsHeader {
        SafetensorsHeader {
            tensors: tensor_names
                .iter()
                .map(|name| {
                    (
                        (*name).to_string(),
                        TensorInfo {
                            dtype: "BF16".to_string(),
                            shape: vec![4, 4],
                            data_offsets: (0, 32),
                        },
                    )
                })
                .collect(),
            metadata: None,
            header_len: 8,
        }
    }

    fn probe_plan() -> InstallPlan {
        // A probe-driven plan is the shape that has no catalog intent to lean
        // on. Built through `InstallPlan::from_probe` itself, so these tests
        // also hold that constructor to `vision_from_bytes: true`; the probe
        // report's verdict does not matter to the plan.
        let repo = crate::hf::RepoRef::new("example/vlm", "main");
        let report = crate::evaluate_config("{}", &repo, None).unwrap();
        InstallPlan::from_probe("probe-vlm", &report, repo)
    }

    /// The `stream_mlx` order: catalog intent first, then the shard bytes.
    fn vision_after_stream_decisions(
        plan: &InstallPlan,
        headers: &[SafetensorsHeader],
    ) -> model_io::ArchConfig {
        let mut arch = model_io::qwen_gdn_dense_27b();
        assert!(!arch.vision.is_active());
        enable_requested_vision(
            plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &vision_config_text(),
        )
        .unwrap();
        enable_bytes_detected_vision(
            plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            headers,
            &vision_config_text(),
        )
        .unwrap();
        arch
    }

    /// The 2026-10-11 regression: a fresh `qwen38-27b-mtp` pull came out
    /// vision-active (`visionDepth: 27`, `packed_vision/`, a 98,526,976-byte
    /// larger `model_weights.bin`) because its trunk repo ships
    /// `vision_tower.*` and bytes detection ignored the row's text-only
    /// intent. The runtime then refused every speculative verify on it.
    /// The headers here are that trunk's shape: tower tensors beside the
    /// language model, which is exactly what the real shards carry.
    #[test]
    fn an_mtp_row_without_vision_intent_stays_text_only_over_tower_bytes() {
        let catalog = Catalog::embedded().unwrap();
        let entry = catalog.get("qwen38-27b-mtp").unwrap();
        let plan = InstallPlan::from_entry(entry);
        assert!(plan.mtp.is_some(), "the row must still carry its MTP head");
        assert!(!plan.include_vision);
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            &format!("{VISION_PREFIX}blocks.0.norm1.weight"),
            &format!("{VISION_PREFIX}merger.norm.weight"),
        ])];
        let arch = vision_after_stream_decisions(&plan, &headers);
        assert!(
            !arch.vision.is_active(),
            "qwen38-27b-mtp must install text-only, or its drafter never runs"
        );
    }

    /// The same rule for every curated model row: absent `include_vision`
    /// means text-only (`CatalogEntry::include_vision`), whatever the shards
    /// ship. `qwen38-27b` backs frozen oracle and quality numbers that a
    /// silently added tower would invalidate.
    #[test]
    fn no_catalog_row_without_vision_intent_enables_a_tower_from_bytes() {
        let catalog = Catalog::embedded().unwrap();
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            &format!("{VISION_PREFIX}blocks.0.norm1.weight"),
        ])];
        let mut checked = Vec::new();
        for entry in catalog.entries() {
            if entry.include_vision || entry.kind != crate::entry::EntryKind::Model {
                continue;
            }
            let plan = InstallPlan::from_entry(entry);
            assert!(!plan.vision_from_bytes, "{}", entry.alias);
            let arch = vision_after_stream_decisions(&plan, &headers);
            assert!(
                !arch.vision.is_active(),
                "{} turned vision-active from shard bytes alone",
                entry.alias
            );
            checked.push(entry.alias.as_str());
        }
        for alias in ["qwen38-27b", "qwen38-27b-mtp"] {
            assert!(checked.contains(&alias), "{alias} was not checked");
        }
    }

    #[test]
    fn only_immutable_revisions_receive_a_durable_range_cache() {
        let root = std::path::Path::new("/tmp/install");
        let pinned =
            crate::hf::RepoRef::new("example/model", "0123456789abcdef0123456789abcdef01234567");
        assert_eq!(
            immutable_download_cache(root, &pinned),
            Some(root.join(".download-cache"))
        );
        let floating = crate::hf::RepoRef::new("example/model", "main");
        assert_eq!(immutable_download_cache(root, &floating), None);
    }

    #[test]
    fn disk_constrained_install_can_skip_the_persistent_range_cache() {
        let root = std::path::Path::new("/tmp/install");
        let pinned =
            crate::hf::RepoRef::new("example/model", "0123456789abcdef0123456789abcdef01234567");
        assert_eq!(
            download_cache_for_install(root, &pinned, false),
            Some(root.join(".download-cache"))
        );
        assert_eq!(download_cache_for_install(root, &pinned, true), None);
    }

    #[test]
    fn probe_driven_bytes_carrying_the_tower_enable_combined_vision() {
        let plan = probe_plan();
        let mut arch = model_io::qwen_gdn_dense_27b();
        assert!(!arch.vision.is_active());
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            "vision_tower.blocks.0.norm1.weight",
        ])];
        enable_bytes_detected_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            &vision_config_text(),
        )
        .unwrap();
        assert!(arch.vision.is_active(), "tower bytes must enable the tower");
        assert_eq!(arch.vision.depth, 27);
    }

    /// The QAD INT4 Muse repack quantizes its tower at group 32, which has no
    /// reader here. A `--repo` pull infers vision from the tower bytes, so
    /// it must stay text-only rather than read the tower at the trunk's width
    /// or refuse a checkpoint whose trunk installs, and the warning must say
    /// vision is left out and why.
    #[test]
    fn a_probe_driven_muse_pull_over_a_quantized_tower_stays_text_only() {
        let config =
            include_str!("../../repack/tests/fixtures/muse_glimmer_15_qad_int4_config.json");
        let mut arch = model_io::known_architecture(ModelFamily::MuseGlimmer);
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            "vision_tower.layers.0.attn.q_proj.weight",
            "vision_tower.layers.0.attn.q_proj.scales",
        ])];
        enable_bytes_detected_vision(
            &probe_plan(),
            ModelFamily::MuseGlimmer,
            &mut arch,
            &headers,
            config,
        )
        .unwrap();
        assert!(!arch.vision.is_active(), "a quantized tower is not enabled");

        let warning = muse_text_only_warning(config).unwrap().unwrap();
        assert!(warning.contains("without vision"), "{warning}");
        assert!(warning.contains("group 32"), "{warning}");
        // The report printed before the pull carries the same sentence.
        let repo = crate::hf::RepoRef::new("owner/model", "main");
        let report = crate::evaluate_config(config, &repo, None).unwrap();
        assert!(report.warnings.contains(&warning), "{:?}", report.warnings);
        // A Muse checkpoint with an unquantized tower keeps its vision.
        let plain = r#"{"quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}"#;
        assert_eq!(muse_text_only_warning(plain).unwrap(), None);
    }

    /// `mlx-community/Qwen4-35B-A3B-4bit` nests its tower under the trunk
    /// (`model.vision_tower.`). After the qwen4 rename `stream_mlx` runs, a
    /// probe-driven pull keeps it, as the catalog-intent gate already did.
    #[test]
    fn a_probe_driven_qwen4_pull_keeps_its_nested_tower() {
        let mut header = header_with(&[
            "model.embed_tokens.weight",
            "model.vision_tower.blocks.0.norm1.weight",
            "lm_head.weight",
        ]);
        repack::canonicalize_qwen4_header(&mut header).unwrap();
        let mut arch = model_io::known_architecture(ModelFamily::Qwen4Exp);
        arch.hidden_size = 2048;
        let config = vision_config_text().replace("5120", "2048");
        enable_bytes_detected_vision(
            &probe_plan(),
            ModelFamily::Qwen4Exp,
            &mut arch,
            &[header],
            &config,
        )
        .unwrap();
        assert!(
            arch.vision.is_active(),
            "the qwen4 tower must not be dropped"
        );
        assert_eq!(arch.vision.out_hidden_size, 2048);
    }

    /// MiniCPM-V 4.6 is a dense qwen3.5 trunk, so it takes the dense arm of
    /// bytes detection with its own tower kind, and never a sidecar.
    #[test]
    fn a_minicpm_v46_wrapper_enables_its_tower_and_refuses_a_sidecar() {
        let config = include_str!("../../repack/tests/fixtures/minicpm_v46_4bit_config.json");
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            "vision_tower.post_layernorm.weight",
            "vit_merger.linear_1.weight",
            "merger.mlp.0.linear_1.weight",
        ])];
        let mut arch = model_io::qwen_gdn_dense_27b();
        arch.hidden_size = 1024;
        enable_bytes_detected_vision(
            &probe_plan(),
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            config,
        )
        .unwrap();
        assert_eq!(arch.vision.tower, model_io::VisionTowerKind::MiniCpmV46);

        let repo = crate::hf::RepoRef::new("example/vlm", "main");
        for wrapper in ["minicpmv4_6", "minicpmv4_7"] {
            let err = refuse_minicpm_sidecar(&repo, &serde_json::json!({"model_type": wrapper}))
                .unwrap_err();
            assert!(err.contains(wrapper), "{err}");
        }
        let plain = serde_json::json!({"model_type": "qwen3_5"});
        assert!(refuse_minicpm_sidecar(&repo, &plain).is_ok());
    }

    /// The one llama-trunk case that ingests a tower: the Idefics3 / SmolVLM
    /// wrappers, whose tower sits under `vision_model.`. The same tensor name
    /// beside a plain llama config enables nothing.
    #[test]
    fn an_idefics3_wrapper_enables_the_tower_over_a_llama_trunk() {
        let plan = probe_plan();
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            "vision_model.post_layernorm.weight",
        ])];
        let config = |model_type: &str| {
            serde_json::json!({
                "model_type": model_type, "scale_factor": 4, "image_token_id": 190,
                "text_config": {"model_type": "llama", "hidden_size": 576},
                "vision_config": {
                    "model_type": "idefics3_vision", "hidden_size": 768,
                    "intermediate_size": 3072, "num_hidden_layers": 12,
                    "num_attention_heads": 12, "image_size": 512, "patch_size": 16,
                    "num_channels": 3
                }
            })
            .to_string()
        };
        let mut arch = model_io::known_architecture(ModelFamily::Llama);
        arch.hidden_size = 576;
        let text_only = arch.clone();
        enable_bytes_detected_vision(
            &plan,
            ModelFamily::Llama,
            &mut arch,
            &headers,
            &config("idefics3"),
        )
        .unwrap();
        assert_eq!(arch.vision.tower, model_io::VisionTowerKind::SigLipNaViT);
        assert!(arch.vision.is_active());

        let mut arch = text_only;
        enable_bytes_detected_vision(
            &plan,
            ModelFamily::Llama,
            &mut arch,
            &headers,
            &config("llama"),
        )
        .unwrap();
        assert!(!arch.vision.is_active());
    }

    /// The Ornith rule, held at the new layer: a config that DECLARES a tower
    /// is not a checkpoint that SHIPS one, and the gate answers to bytes.
    #[test]
    fn a_declared_config_without_tower_bytes_stays_text_only() {
        let plan = probe_plan();
        let mut arch = model_io::qwen_gdn_dense_27b();
        let headers = [header_with(&["language_model.model.embed_tokens.weight"])];
        enable_bytes_detected_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            &vision_config_text(),
        )
        .unwrap();
        assert!(!arch.vision.is_active());
    }

    #[test]
    fn tower_bytes_without_a_parseable_tower_config_refuse_by_name() {
        let plan = probe_plan();
        let mut arch = model_io::qwen_gdn_dense_27b();
        let headers = [header_with(&[&format!(
            "{VISION_PREFIX}blocks.0.norm1.weight"
        )])];
        let err = enable_bytes_detected_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            "{\"text_config\": {}}",
        )
        .unwrap_err();
        assert!(err.contains("vision_tower"), "{err}");
        assert!(!arch.vision.is_active());
    }

    #[test]
    fn tower_bytes_with_a_mismatched_hidden_size_refuse_by_name() {
        let plan = probe_plan();
        let mut arch = model_io::qwen_gdn_dense_27b();
        let headers = [header_with(&[&format!(
            "{VISION_PREFIX}blocks.0.norm1.weight"
        )])];
        let mismatched = serde_json::json!({
            "text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}},
            "vision_config": {
                "depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
                "num_heads": 16, "patch_size": 16, "temporal_patch_size": 2,
                "in_channels": 3, "spatial_merge_size": 2,
                "num_position_embeddings": 2304, "out_hidden_size": 3584
            },
            "vision_start_token_id": 1, "vision_end_token_id": 2,
            "image_token_id": 3, "video_token_id": 4
        })
        .to_string();
        let err = enable_bytes_detected_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            &mismatched,
        )
        .unwrap_err();
        assert!(err.contains("does not match trunk hidden size"), "{err}");
    }

    /// Catalog intent keeps its precedence: the row's own parse + width check
    /// already ran by the time bytes detection is reached, and this function
    /// must not second-guess or double-apply it.
    #[test]
    fn bytes_detection_is_a_no_op_when_catalog_intent_already_set_the_tower() {
        let catalog = Catalog::embedded().unwrap();
        let entry = catalog.get("qwen38-27b-vision").unwrap();
        let plan = InstallPlan::from_entry(entry);
        assert!(plan.include_vision);
        let mut arch = model_io::qwen_gdn_dense_27b();
        enable_requested_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &vision_config_text(),
        )
        .unwrap();
        let headers = [header_with(&[
            "language_model.model.embed_tokens.weight",
            "vision_tower.blocks.0.norm1.weight",
        ])];
        enable_bytes_detected_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            // A config that could not back the tower the intent path already
            // enabled must not be consulted at all.
            "{\"text_config\": {}}",
        )
        .unwrap();
        assert!(arch.vision.is_active());
    }

    /// The HF-native `model.visual.` spelling reaches the same combined
    /// enablement, through the same canonicalization the sidecar walk runs.
    #[test]
    fn the_hf_native_spelling_enables_combined_vision_after_canonicalization() {
        let plan = probe_plan();
        let mut arch = model_io::qwen_gdn_dense_27b();
        let mut headers = [header_with(&["model.visual.blocks.0.norm1.weight"])];
        for header in &mut headers {
            repack::canonicalize_vision_header(header).unwrap();
        }
        enable_bytes_detected_vision(
            &plan,
            ModelFamily::QwenGdnDense,
            &mut arch,
            &headers,
            &vision_config_text(),
        )
        .unwrap();
        assert!(arch.vision.is_active());
    }

    /// The family gate mirrors `classify_for_family`'s `VisionTower` arm
    /// exactly: both halves of qwen3_5, `qwen3_vl` and `qwen2` (the Qwen2.5-VL
    /// trunk), nothing else (AGENTS.md Gotcha 61).
    #[test]
    fn bytes_detection_ignores_families_that_do_not_classify_the_prefix() {
        let plan = probe_plan();
        for family in [ModelFamily::Gemma4, ModelFamily::Llama] {
            let mut arch = model_io::known_architecture(family);
            let headers = [header_with(&[&format!(
                "{VISION_PREFIX}blocks.0.norm1.weight"
            )])];
            enable_bytes_detected_vision(&plan, family, &mut arch, &headers, &vision_config_text())
                .unwrap();
            assert!(
                !arch.vision.is_active(),
                "{} must not enable a tower its walk cannot classify",
                arch.family.as_str()
            );
        }
    }

    /// The whole `stream_mlx` walk over a loopback `gemma4_unified` repo: the
    /// audio projector is named and left out, a probe plan installs the
    /// embedder, and a plan without vision intent installs text only.
    #[test]
    fn a_gemma4_unified_pull_installs_the_embedder_and_leaves_audio_out() {
        use crate::gguf_source::tests::{fixture_server, set_endpoint, ENDPOINT_LOCK};

        const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
        let _lock = ENDPOINT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (config, blob, _) = repack::synthetic_gemma4_unified_checkpoint(128, 6, 8);
        let server = fixture_server(std::collections::BTreeMap::from([
            ("config.json".to_string(), config.into_bytes()),
            ("model.safetensors".to_string(), blob),
            (
                "processor_config.json".to_string(),
                br#"{"image_processor": {"max_soft_tokens": 280}}"#.to_vec(),
            ),
        ]));
        let (_reset, client) = set_endpoint(&server);
        for from_bytes in [true, false] {
            let dir = std::env::temp_dir().join(format!(
                "tsp_g4_unified_pull_{}_{from_bytes}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut plan = probe_plan();
            plan.weights = crate::hf::RepoRef::new("owner/model", REVISION);
            plan.kind = crate::SourceKind::Mlx;
            plan.vision_from_bytes = from_bytes;
            let mut log = Vec::new();
            let arch = crate::stream::stream_mlx(
                &plan,
                &dir,
                &client,
                &mut |line: &str| log.push(line.to_string()),
                None,
                None,
            )
            .unwrap();
            assert!(
                log.iter()
                    .any(|l| l.contains("embed_audio.embedding_projection.weight")),
                "{log:?}"
            );
            assert_eq!(arch.vision.is_active(), from_bytes);
            assert_eq!(dir.join("packed_vision/blobs.bin").is_file(), from_bytes);
            assert_eq!(dir.join("preprocessor_config.json").is_file(), from_bytes);
            let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
            assert_eq!(manifest.contains("\"gemma4_unified\""), from_bytes);
            if !from_bytes {
                assert!(
                    log.iter().any(|l| l.contains("dropped 10 vision-tower")),
                    "{log:?}"
                );
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// `main` can move while a walk runs, so shards and config must all come
    /// from the commit it named first. The fixture serves files at that commit
    /// only.
    #[test]
    fn a_floating_safetensors_pull_reads_every_file_at_one_commit() {
        use crate::gguf_source::tests::{fixture_server, set_endpoint, ENDPOINT_LOCK};

        let _lock = ENDPOINT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (config, blob, _) = repack::synthetic_gemma4_unified_checkpoint(128, 6, 8);
        let server = fixture_server(std::collections::BTreeMap::from([
            ("config.json".to_string(), config.into_bytes()),
            ("model.safetensors".to_string(), blob),
        ]));
        let (_reset, client) = set_endpoint(&server);
        let dir = std::env::temp_dir().join(format!("tsp_floating_mlx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut plan = probe_plan();
        plan.weights = crate::hf::RepoRef::new("owner/model", "main");
        plan.kind = crate::SourceKind::Mlx;
        plan.vision_from_bytes = false;
        let walked = crate::stream::stream_mlx(&plan, &dir, &client, &mut |_: &str| {}, None, None);
        // Ranges of a floating row are still not kept.
        let cached = dir.join(crate::stream::DOWNLOAD_CACHE_DIR).exists();
        let _ = std::fs::remove_dir_all(&dir);
        walked.unwrap();
        assert!(!cached);
    }

    /// The whole `stream_mlx` walk over a loopback `mage_vl` repo: the tower
    /// comes in under its own kind with the preprocessor config. The same repo
    /// with its tower outside the shard (the OptiQ layout) is refused, and so
    /// is a sidecar.
    #[test]
    fn a_mage_vl_pull_installs_the_tower_or_refuses_by_name() {
        use crate::gguf_source::tests::{fixture_server, set_endpoint, ENDPOINT_LOCK};

        const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
        let _lock = ENDPOINT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fixture = repack::synthetic_mage_vl_checkpoint(128, [100, 101, 102, 103]);
        let blob = fixture.safetensors;
        // Renaming in the header keeps every offset and length.
        let mut towerless = blob.clone();
        let needle = b"\"vision_tower.";
        for at in 0..towerless.len() - needle.len() {
            if &towerless[at..at + needle.len()] == needle {
                towerless[at + 1..at + 7].copy_from_slice(b"audio_");
            }
        }
        assert_ne!(towerless, blob);
        for (case, shard) in [blob, towerless].into_iter().enumerate() {
            let server = fixture_server(std::collections::BTreeMap::from([
                (
                    "config.json".to_string(),
                    fixture.config_json.clone().into_bytes(),
                ),
                ("model.safetensors".to_string(), shard),
                (
                    "preprocessor_config.json".to_string(),
                    fixture.preprocessor_json.clone().into_bytes(),
                ),
            ]));
            let (_reset, client) = set_endpoint(&server);
            let dir = std::env::temp_dir()
                .join(format!("tsp_mage_vl_pull_{}_{case}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut plan = probe_plan();
            plan.weights = crate::hf::RepoRef::new("owner/model", REVISION);
            plan.kind = crate::SourceKind::Mlx;
            plan.vision_from_bytes = true;
            let result =
                crate::stream::stream_mlx(&plan, &dir, &client, &mut |_: &str| {}, None, None);
            if case == 0 {
                let arch = result.unwrap();
                assert_eq!(arch.family, ModelFamily::Qwen3Dense);
                assert_eq!(arch.vision.tower, model_io::VisionTowerKind::MageVit);
                assert!(dir.join("packed_vision/blobs.bin").is_file());
                assert!(dir.join("preprocessor_config.json").is_file());
                let manifest = std::fs::read_to_string(dir.join("manifest.json")).unwrap();
                assert!(manifest.contains("\"mage_vit\""), "{manifest}");
            } else {
                let err = result.unwrap_err();
                assert!(err.contains("OptiQ"), "{err}");
            }
            let _ = std::fs::remove_dir_all(&dir);
        }
        let repo = crate::hf::RepoRef::new("example/vlm", "main");
        let err = refuse_mage_vl_sidecar(&repo, &serde_json::json!({"model_type": "mage_vl"}))
            .unwrap_err();
        assert!(err.contains("mage_vl"), "{err}");
        assert!(
            refuse_mage_vl_sidecar(&repo, &serde_json::json!({"model_type": "qwen3_5"})).is_ok()
        );
    }

    /// Catalog intent reaches the same tower, a Gemma 4 26B config with an
    /// embedder-shaped tensor does not, and `pull-vision` refuses by name.
    #[test]
    fn only_the_unified_wrapper_gets_a_gemma4_tower_through_the_catalog() {
        let (config, _, _) = repack::synthetic_gemma4_unified_checkpoint(128, 6, 8);
        let arch = || repack::parse_gemma4_config(&config).unwrap();
        let headers = [header_with(&["vision_embedder.patch_dense.weight"])];

        let mut enabled = arch();
        enable_bytes_detected_vision(
            &probe_plan(),
            ModelFamily::Gemma4,
            &mut enabled,
            &headers,
            &config,
        )
        .unwrap();
        assert_eq!(
            enabled.vision.tower,
            model_io::VisionTowerKind::Gemma4Unified
        );

        let mut plan = probe_plan();
        plan.include_vision = true;
        let mut intent = arch();
        enable_requested_vision(&plan, ModelFamily::Gemma4, &mut intent, &config).unwrap();
        assert_eq!(intent.vision, enabled.vision);

        let plain = config.replacen(
            "\"model_type\":\"gemma4_unified\"",
            "\"model_type\":\"gemma4\"",
            1,
        );
        assert_ne!(plain, config);
        let mut other = arch();
        enable_bytes_detected_vision(
            &probe_plan(),
            ModelFamily::Gemma4,
            &mut other,
            &headers,
            &plain,
        )
        .unwrap();
        assert!(!other.vision.is_active());
        assert!(enable_requested_vision(&plan, ModelFamily::Gemma4, &mut other, &plain).is_err());

        let repo = crate::hf::RepoRef::new("example/vlm", "main");
        let err = refuse_gemma4_unified_sidecar(
            &repo,
            &serde_json::json!({"model_type": "gemma4_unified"}),
        )
        .unwrap_err();
        assert!(err.contains("gemma4_unified"), "{err}");
        assert!(
            refuse_gemma4_unified_sidecar(&repo, &serde_json::json!({"model_type": "gemma4"}))
                .is_ok()
        );
    }

    /// Muse-Glimmer ships `processor_config.json` with the image processor
    /// nested; install writes the nested object as the flat file readers use.
    #[test]
    fn a_nested_processor_config_is_flattened_and_anything_else_is_not() {
        let nested = br#"{"image_processor": {"patch_size": 14, "max_image_tokens": 4096},
                          "processor_class": "MuseGlimmerProcessor"}"#;
        let flat = crate::stream::flatten_processor_config(nested).expect("has image_processor");
        let v: serde_json::Value = serde_json::from_slice(&flat).unwrap();
        assert_eq!(v["patch_size"], 14);
        assert_eq!(v["max_image_tokens"], 4096);
        assert!(v.get("processor_class").is_none());
        // A document with no image_processor object is not a wrapper.
        assert!(crate::stream::flatten_processor_config(br#"{"patch_size": 14}"#).is_none());
        assert!(crate::stream::flatten_processor_config(b"not json").is_none());
    }

    /// A bytes-enabled tower lands with its preprocessor config beside the
    /// install, the file `vision_dir()` names as the one place every image
    /// consumer reads.
    #[test]
    fn a_bytes_enabled_tower_writes_the_preprocessor_config() {
        let dir = std::env::temp_dir().join(format!(
            "turbospark-preprocessor-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("preprocessor_config.json");
        write_vision_preprocessor(
            &crate::hf::RepoRef::new("example/vlm", "main"),
            &dest,
            Ok(Some(b"{\"patch_size\": 16}".to_vec())),
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"{\"patch_size\": 16}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_tower_without_a_preprocessor_config_refuses_by_name() {
        let dir = std::env::temp_dir().join(format!(
            "turbospark-preprocessor-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("preprocessor_config.json");
        let err = write_vision_preprocessor(
            &crate::hf::RepoRef::new("example/vlm", "main"),
            &dest,
            Ok(None),
        )
        .unwrap_err();
        assert!(err.contains("preprocessor_config.json"), "{err}");
        assert!(!dest.is_file(), "a refusal must not leave a partial file");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The catalog-intent path fetches the file with the row's own sidecars;
    /// the bytes-path helper must keep those bytes rather than overwrite.
    #[test]
    fn an_existing_preprocessor_config_is_kept() {
        let dir = std::env::temp_dir().join(format!(
            "turbospark-preprocessor-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("preprocessor_config.json");
        std::fs::write(&dest, b"row-fetched").unwrap();
        write_vision_preprocessor(
            &crate::hf::RepoRef::new("example/vlm", "main"),
            &dest,
            Ok(Some(b"bytes-path".to_vec())),
        )
        .unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"row-fetched");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_vision_catalog_row_enables_the_combined_tower() {
        let catalog = Catalog::embedded().unwrap();
        let entry = catalog.get("qwen38-27b-vision").unwrap();
        let plan = InstallPlan::from_entry(entry);
        assert!(plan.include_vision);

        let mut arch = model_io::qwen_gdn_dense_27b();
        assert!(!arch.vision.is_active());
        let config = serde_json::json!({
            "text_config": {"rope_parameters": {"mrope_section": [11, 11, 10]}},
            "vision_config": {
                "depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
                "num_heads": 16, "patch_size": 16, "temporal_patch_size": 2,
                "in_channels": 3, "spatial_merge_size": 2,
                "num_position_embeddings": 2304, "out_hidden_size": 5120
            },
            "vision_start_token_id": 1, "vision_end_token_id": 2,
            "image_token_id": 3, "video_token_id": 4
        })
        .to_string();
        enable_requested_vision(&plan, ModelFamily::QwenGdnDense, &mut arch, &config).unwrap();
        assert!(arch.vision.is_active());
        assert_eq!(arch.vision.depth, 27);
    }

    /// The pure half of [`super::fetch_prefixed_shards`]: given an index, find
    /// the shard(s) carrying at least one tensor under any of the prefixes,
    /// with no HTTP round trip.
    #[test]
    fn shard_names_for_prefixes_finds_matching_shards_across_the_map() {
        let index = serde_json::json!({
            "weight_map": {
                "language_model.model.embed_tokens.weight": "model-00001-of-00003.safetensors",
                "vision_tower.blocks.0.norm1.weight": "model-00002-of-00003.safetensors",
                "vision_tower.merger.norm.weight": "model-00003-of-00003.safetensors",
                "mtp.fc.weight": "model-00003-of-00003.safetensors",
            }
        });
        let names = shard_names_for_prefixes(&index, &["vision_tower.", "model.visual."]).unwrap();
        assert_eq!(
            names,
            [
                "model-00002-of-00003.safetensors",
                "model-00003-of-00003.safetensors"
            ]
            .into_iter()
            .map(str::to_string)
            .collect()
        );
    }

    #[test]
    fn shard_names_for_prefixes_matches_the_hf_native_spelling_too() {
        let index = serde_json::json!({
            "weight_map": {
                "model.visual.blocks.0.norm1.weight": "shard-a.safetensors",
                "model.language_model.embed_tokens.weight": "shard-b.safetensors",
            }
        });
        let names = shard_names_for_prefixes(&index, &["vision_tower.", "model.visual."]).unwrap();
        assert_eq!(
            names,
            ["shard-a.safetensors"]
                .into_iter()
                .map(str::to_string)
                .collect()
        );
    }

    #[test]
    fn shard_names_for_prefixes_is_empty_when_nothing_matches() {
        let index = serde_json::json!({
            "weight_map": {
                "language_model.model.embed_tokens.weight": "shard-a.safetensors",
            }
        });
        let names = shard_names_for_prefixes(&index, &["vision_tower.", "model.visual."]).unwrap();
        assert!(names.is_empty());
    }

    #[test]
    fn shard_names_for_prefixes_refuses_a_map_with_no_weight_map() {
        let index = serde_json::json!({"not_weight_map": {}});
        let err = shard_names_for_prefixes(&index, &["vision_tower."]).unwrap_err();
        assert!(err.contains("weight_map"), "{err}");
    }

    #[test]
    fn a_partially_stale_index_discards_every_indexed_shard() {
        let names = ["model-00001.safetensors", "model-00002.safetensors"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let files = vec!["model-00001.safetensors".to_string()];

        assert!(retain_complete_shard_set(names, &files).is_empty());
    }

    #[test]
    fn a_fully_listed_index_keeps_every_indexed_shard() {
        let names: BTreeSet<String> = ["model-00001.safetensors", "model-00002.safetensors"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let files = vec![
            "model-00002.safetensors".to_string(),
            "model-00001.safetensors".to_string(),
        ];

        assert_eq!(retain_complete_shard_set(names.clone(), &files), names);
    }
}

#[cfg(test)]
mod ocr_base_size_tests {
    use super::with_ocr_base_size;

    fn published() -> serde_json::Value {
        serde_json::json!({
            "candidate_resolutions": [[1024, 1024]],
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "patch_size": 16,
        })
    }

    #[test]
    fn the_row_writes_the_2048_view_into_the_published_config() {
        let bytes = with_ocr_base_size(published(), 2048).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(v["base_size"], 2048);
        assert_eq!(v["image_size"], 2048);
        assert_eq!(v["cropping"], false);
        // Everything else is the checkpoint's own.
        assert_eq!(
            v["candidate_resolutions"],
            published()["candidate_resolutions"]
        );
        assert_eq!(v["image_mean"], published()["image_mean"]);
    }

    #[test]
    fn a_config_that_contradicts_the_row_is_refused() {
        let mut other = published();
        other["base_size"] = 1024.into();
        assert!(with_ocr_base_size(other, 2048).is_err());
        let mut same = published();
        same["base_size"] = 2048.into();
        assert!(with_ocr_base_size(same, 2048).is_ok());
        let mut cropping = published();
        cropping["cropping"] = true.into();
        assert!(with_ocr_base_size(cropping, 2048).is_err());
        assert!(with_ocr_base_size(serde_json::json!([1]), 2048).is_err());
    }
}
