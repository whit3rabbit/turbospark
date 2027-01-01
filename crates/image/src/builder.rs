//! Atomic assembly of a checked image-generation install.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[path = "builder_files.rs"]
mod builder_files;
#[path = "builder_manifest.rs"]
mod builder_manifest;

use crate::install::{image_family_for_model_id, ImageFamily};
use crate::packed::PackedTensorReport;
use builder_files::{
    collect_paths, copy_tree, future_canonical_path, output_parent, staging_path, write_receipt,
};
use builder_manifest::make_manifest;

const COMPONENTS_DIR: &str = "components";
const TEXT_ENCODER_INDEX: &str = "model.safetensors.index.json";
const TRANSFORMER_INDEX: &str = "diffusion_pytorch_model.safetensors.index.json";
const VAE_INDEX: &str = "diffusion_pytorch_model.safetensors.index.json";
/// mflux-converted repositories (for example the deepsweet Z-Image rows) name
/// their transformer and VAE indexes like the text encoder does.
const MFLUX_INDEX: &str = "model.safetensors.index.json";

/// Resolve the safetensors index name for one component, accepting both the
/// Diffusers shard spelling and the mflux spelling.
fn resolve_component_index(component_dir: &Path, preferred: &str) -> String {
    if component_dir.join(preferred).is_file() {
        return preferred.to_string();
    }
    if component_dir.join(MFLUX_INDEX).is_file() {
        return MFLUX_INDEX.to_string();
    }
    preferred.to_string()
}

/// Source tree expected by [`build_image_install`].
///
/// The source is a Diffusers-style export with tokenizer assets under
/// `tokenizer/`, the scheduler config under `scheduler/scheduler_config.json`,
/// and indexed or conventional single-file safetensors under `text_encoder/`,
/// `transformer/`, and `vae/`. The builder also accepts the install component
/// spellings `config.json` and `vae_decoder/` for local fixtures. It does not
/// download or mutate this tree.
#[derive(Debug, Clone)]
pub struct ImageInstallSpec {
    pub source_root: PathBuf,
    pub output_root: PathBuf,
    pub model_id: String,
    pub model_revision: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInstallReport {
    pub output_root: PathBuf,
    pub component_reports: BTreeMap<String, PackedTensorReport>,
    pub file_count: usize,
    pub total_bytes: u64,
}

/// Pack and publish a complete image install without exposing a partial tree.
pub fn build_image_install(spec: &ImageInstallSpec) -> Result<ImageInstallReport, String> {
    build_image_install_with_progress(spec, |_| {})
}

/// Pack and publish an image install while reporting coarse, UI-safe stages.
pub fn build_image_install_with_progress(
    spec: &ImageInstallSpec,
    mut progress: impl FnMut(&str),
) -> Result<ImageInstallReport, String> {
    validate_spec(spec)?;
    let staging = staging_path(&spec.output_root)?;
    fs::create_dir(&staging).map_err(|e| format!("failed to create staging install: {e}"))?;

    let result = build_staged(spec, &staging, &mut progress);
    if result.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    let report = result?;
    fs::rename(&staging, &spec.output_root).map_err(|e| {
        let _ = fs::remove_dir_all(&staging);
        format!(
            "failed to publish image install {}: {e}",
            spec.output_root.display()
        )
    })?;
    Ok(ImageInstallReport {
        output_root: spec.output_root.clone(),
        ..report
    })
}

fn validate_spec(spec: &ImageInstallSpec) -> Result<(), String> {
    if !spec.source_root.is_dir() {
        return Err(format!(
            "image source root is not a directory: {}",
            spec.source_root.display()
        ));
    }
    if spec.output_root.exists() {
        return Err(format!(
            "refusing to overwrite existing image install {}",
            spec.output_root.display()
        ));
    }
    if spec.model_id.trim().is_empty() || spec.model_revision.trim().is_empty() {
        return Err("image install requires model_id and model_revision".to_string());
    }
    let parent = output_parent(&spec.output_root);
    if !parent.is_dir() {
        return Err(format!(
            "image install output parent is not a directory: {}",
            parent.display()
        ));
    }
    Ok(())
}

fn build_staged(
    spec: &ImageInstallSpec,
    staging: &Path,
    progress: &mut impl FnMut(&str),
) -> Result<ImageInstallReport, String> {
    let components = staging.join(COMPONENTS_DIR);
    fs::create_dir(&components)
        .map_err(|e| format!("failed to create components directory: {e}"))?;
    // Qwen-Image-2.1 snapshots carry the tokenizer assets under `processor/`
    // the way Diffusers names the component in its processor-era layout.
    let tokenizer_source = if spec.source_root.join("tokenizer").is_dir() {
        "tokenizer"
    } else {
        "processor"
    };
    copy_tree(
        &spec.source_root.join(tokenizer_source),
        &components.join("tokenizer"),
    )?;

    let mut component_reports = BTreeMap::new();
    let krea2 = image_family_for_model_id(&spec.model_id) == ImageFamily::Krea2Turbo;
    let transformer_source = if krea2 {
        spec.source_root.clone()
    } else {
        spec.source_root.join("transformer")
    };
    let transformer_index = if krea2 {
        MFLUX_INDEX
    } else {
        TRANSFORMER_INDEX
    };
    let components_to_pack = [
        (
            "text_encoder",
            spec.source_root.join("text_encoder"),
            TEXT_ENCODER_INDEX,
        ),
        ("transformer", transformer_source, transformer_index),
        (
            "vae_decoder",
            spec.source_root
                .join(if spec.source_root.join("vae").is_dir() {
                    "vae"
                } else {
                    "vae_decoder"
                }),
            VAE_INDEX,
        ),
    ];
    for (name, component_path, preferred_index) in components_to_pack {
        progress(&format!("packing {name}"));
        let index_name = resolve_component_index(&component_path, preferred_index);
        let report =
            crate::packed::pack_component(&component_path, &index_name, &components.join(name))?;
        // Nothing reads the packed weights of a family only MLX can run: it
        // opens the source tree the installer keeps. The index stays, since
        // the manifest describes the tensors from it.
        if !image_family_for_model_id(&spec.model_id).has_native_runtime() {
            let data = components.join(name).join(crate::packed::PACKED_DATA_NAME);
            fs::remove_file(&data)
                .map_err(|e| format!("failed to remove {}: {e}", data.display()))?;
        }
        component_reports.insert(name.to_string(), report);
    }

    let scheduler_dst = components.join("scheduler");
    fs::create_dir(&scheduler_dst)
        .map_err(|e| format!("failed to create scheduler component: {e}"))?;
    let scheduler_config = [
        spec.source_root.join("scheduler/scheduler_config.json"),
        spec.source_root.join("scheduler/config.json"),
    ]
    .into_iter()
    .find(|path| path.is_file())
    .ok_or_else(|| {
        format!(
            "image scheduler source is missing scheduler/scheduler_config.json: {}",
            spec.source_root.display()
        )
    })?;
    fs::copy(scheduler_config, scheduler_dst.join("config.json"))
        .map_err(|e| format!("failed to copy scheduler config: {e}"))?;

    progress("verifying image install");
    let manifest = make_manifest(spec, staging, &component_reports)?;
    manifest.validate()?;
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| format!("failed to serialize image manifest: {e}"))?;
    fs::write(staging.join("manifest.json"), manifest_bytes)
        .map_err(|e| format!("failed to write image manifest: {e}"))?;
    write_receipt(spec, staging, &manifest)?;
    let final_directory_path = future_canonical_path(&spec.output_root)?;
    let validation = manifest.verify_files_for_publication(staging, &final_directory_path)?;
    let total_bytes = collect_paths(staging)?
        .into_iter()
        .map(|path| {
            fs::metadata(&path)
                .map(|metadata| metadata.len())
                .map_err(|error| format!("failed to stat {}: {error}", path.display()))
        })
        .try_fold(0u64, |total, size| {
            size?
                .checked_add(total)
                .ok_or_else(|| "image install byte count overflowed u64".to_string())
        })?;

    Ok(ImageInstallReport {
        output_root: PathBuf::new(),
        component_reports,
        file_count: validation.file_count,
        total_bytes,
    })
}

#[cfg(test)]
#[path = "builder_tests.rs"]
mod tests;
