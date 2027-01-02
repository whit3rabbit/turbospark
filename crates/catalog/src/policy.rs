//! Policy overlays: the LoRA weights and action heads a computer-use model
//! publishes beside an otherwise ordinary checkpoint (SkyCUA-27B).
//!
//! `vanch007/SkyCUA-27B-mlx-4bit` is two folders under a root `config.json`
//! that only says `model_type: skycua`. `backbone/` is an ordinary MLX
//! Qwen3.8-27B layout and streams through the normal walk, scoped by
//! [`RepoRef::subfolder`]. `policy/` is copied here, byte for byte, into the
//! install's own `policy/` folder with a record of where it came from.
//!
//! **The folder is published whole or not at all.** Both files are fetched
//! into a hidden staging folder, checked against their pinned size and
//! SHA-256, and only then renamed to `policy/`. The runtime changes what the
//! model does when that folder exists, so a partial one must never appear.

use std::collections::BTreeMap;
use std::path::Path;

use model_io::speech_receipt::FileEntry;
use serde::{Deserialize, Serialize};

use crate::hf::{Client, RepoRef};
use crate::install::{human_bytes, ByteProgressCallback, CancelFlag, INSTALL_CANCELLED};
use crate::probe::ProbeReport;
use crate::PinnedAsset;

/// The overlay's folder, in the source repository and in the install.
pub const POLICY_DIR: &str = "policy";
/// The overlay's files, as paths from the repository root.
pub const POLICY_FILES: [&str; 2] = [CONFIG_PATH, WEIGHTS_PATH];
/// The record written beside them: a [`PolicyRecord`].
pub const POLICY_RECORD_FILE: &str = "policy_record.json";

const CONFIG_PATH: &str = "policy/config.json";
const WEIGHTS_PATH: &str = "policy/model.safetensors";
const STAGING_DIR: &str = ".policy.partial";
const RECORD_SCHEMA: u32 = 1;
/// The real one is 29 KB; it is read whole into memory.
const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const HASH_CHUNK_BYTES: usize = 1 << 20;

/// The policy `config.json` the runtime implements. Another version may move
/// a head or a slot, which would return wrong actions rather than an error.
const POLICY_VERSION: u64 = 3;
const POLICY_FORMAT: &str = "qwen38_tool_v1";

const SKYCUA_MODEL_TYPE: &str = "skycua";
const SKYCUA_BACKBONE: &str = "backbone";
/// The row whose pins a probed SkyCUA repository is held to.
const SKYCUA_ALIAS: &str = "skycua-27b";

/// What an install plan needs to fetch an overlay.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyPlan {
    /// The repository ROOT, since [`POLICY_FILES`] are paths from it.
    pub repo: RepoRef,
    pub files: Vec<PinnedAsset>,
}

/// Where an installed overlay came from, written into `policy/` last.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PolicyRecord {
    pub schema_version: u32,
    pub repository: String,
    /// The commit the files were read at, also when the plan named a branch.
    pub revision: String,
    /// By name inside `policy/`.
    pub files: BTreeMap<String, FileEntry>,
}

/// Refuses a pin list that is not exactly [`POLICY_FILES`] with usable pins.
pub(crate) fn validate_pins(files: &[PinnedAsset]) -> Result<(), String> {
    for path in POLICY_FILES {
        pin(files, path)?;
    }
    if files.len() != POLICY_FILES.len() {
        return Err(format!("a policy pins exactly {}", POLICY_FILES.join(", ")));
    }
    for file in files {
        let hex = file.sha256.len() == 64
            && file
                .sha256
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        if !hex || file.size == 0 {
            return Err(format!("{} has no usable size and SHA-256 pin", file.path));
        }
    }
    if pin(files, CONFIG_PATH)?.size > MAX_CONFIG_BYTES {
        return Err(format!("{CONFIG_PATH} is over {MAX_CONFIG_BYTES} bytes"));
    }
    Ok(())
}

fn pin<'a>(files: &'a [PinnedAsset], path: &str) -> Result<&'a PinnedAsset, String> {
    files
        .iter()
        .find(|file| file.path == path)
        .ok_or_else(|| format!("the policy pins no {path}"))
}

/// The file's name inside `policy/`.
fn local_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Refuses a policy this port does not implement.
fn check_config(bytes: &[u8]) -> Result<(), String> {
    let config: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| format!("parsing {CONFIG_PATH}: {e}"))?;
    let version = config.get("version").and_then(|v| v.as_u64());
    if version != Some(POLICY_VERSION) {
        return Err(format!(
            "{CONFIG_PATH} declares version {}, and only version {POLICY_VERSION} is supported",
            config.get("version").unwrap_or(&serde_json::Value::Null)
        ));
    }
    let format = config
        .pointer("/model/format_version")
        .unwrap_or(&serde_json::Value::Null);
    if format.as_str() != Some(POLICY_FORMAT) {
        return Err(format!(
            "{CONFIG_PATH} declares model.format_version {format}, and only \
             {POLICY_FORMAT:?} is supported"
        ));
    }
    Ok(())
}

/// Fetches `plan`'s overlay into `dir/policy`. An overlay already there from
/// the same commit is kept after its hashes are checked again.
pub(crate) fn fetch(
    plan: &PolicyPlan,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<(), String> {
    let repo = client.pin_revision(&plan.repo, cancel)?;
    validate_pins(&plan.files).map_err(|e| format!("{repo}: {e}"))?;
    let config = pin(&plan.files, CONFIG_PATH)?;
    let weights = pin(&plan.files, WEIGHTS_PATH)?;
    let record = PolicyRecord {
        schema_version: RECORD_SCHEMA,
        repository: repo.repo.clone(),
        revision: repo.revision.clone(),
        files: plan
            .files
            .iter()
            .map(|file| {
                let entry = FileEntry {
                    size: file.size,
                    sha256: file.sha256.clone(),
                };
                (local_name(&file.path).to_string(), entry)
            })
            .collect(),
    };

    let dest = dir.join(POLICY_DIR);
    let replaces = std::fs::symlink_metadata(&dest).is_ok();
    if replaces {
        let found = read_record(&dest).map_err(|e| {
            format!(
                "{} is not a policy folder TurboSpark wrote ({e}); move it aside first",
                dest.display()
            )
        })?;
        if found == record
            && has_pinned_bytes(&dest.join(local_name(CONFIG_PATH)), config, cancel)?
            && has_pinned_bytes(&dest.join(local_name(WEIGHTS_PATH)), weights, cancel)?
        {
            progress("the policy overlay is already downloaded and matches its pin");
            return Ok(());
        }
    }

    // Before any byte of it: a repository without one of the files is refused
    // by what it lacks.
    let listed = client.file_list(&repo)?;
    if let Some(missing) = POLICY_FILES
        .iter()
        .find(|path| !listed.iter().any(|name| name == *path))
    {
        return Err(format!(
            "{repo} has no {missing}; without it this model is only its plain trunk"
        ));
    }

    let staging = dir.join(STAGING_DIR);
    std::fs::create_dir_all(&staging)
        .map_err(|e| format!("creating {}: {e}", staging.display()))?;

    let bytes = client.get_bounded(&repo.file_url(CONFIG_PATH), MAX_CONFIG_BYTES as usize)?;
    if bytes.len() as u64 != config.size || model_io::hash_data(&bytes) != config.sha256 {
        return Err(mismatch(&repo, CONFIG_PATH));
    }
    check_config(&bytes).map_err(|e| format!("{repo}: {e}"))?;
    write(&staging.join(local_name(CONFIG_PATH)), &bytes)?;
    if let Some(cb) = byte_progress {
        cb(bytes.len() as u64);
    }

    progress(&format!(
        "fetching the policy overlay from {repo} ({})",
        human_bytes(weights.size)
    ));
    let staged = staging.join(local_name(WEIGHTS_PATH));
    // Its own range cache, not the trunk's: a file that fails its hash must
    // not be rebuilt from the same ranges on the next try.
    let ranges = crate::stream::range_cache(&staging, &repo);
    if !has_pinned_bytes(&staged, weights, cancel)? {
        remove_file_if_present(&staged)?;
        crate::stream::range_source(
            repo.file_url(WEIGHTS_PATH),
            byte_progress,
            client,
            cancel,
            ranges.as_deref(),
        )
        .download_to(&staged, weights.size)
        .map_err(|e| match e {
            repack::DownloadError::Cancelled => INSTALL_CANCELLED.to_string(),
            other => format!("downloading {WEIGHTS_PATH} from {repo}: {other}"),
        })?;
        if !has_pinned_bytes(&staged, weights, cancel)? {
            remove_dir_if_present(&staging)?;
            return Err(mismatch(&repo, WEIGHTS_PATH));
        }
    }
    if let Some(ranges) = &ranges {
        remove_dir_if_present(ranges)?;
    }

    let json = serde_json::to_vec_pretty(&record).map_err(|e| e.to_string())?;
    write(&staging.join(POLICY_RECORD_FILE), &json)?;
    // The old overlay stays until its replacement is ready, so an interrupted
    // pull over a finished install does not turn it into the plain trunk.
    if replaces {
        remove_owned(&dest)?;
    }
    std::fs::rename(&staging, &dest).map_err(|e| format!("publishing {}: {e}", dest.display()))?;
    progress("policy overlay verified against its pinned SHA-256");
    Ok(())
}

/// Checks a finished install's overlay: its record, its version, and both
/// files at their recorded size. Not a re-hash; [`fetch`] hashed every byte.
pub(crate) fn verify(dir: &Path) -> Result<(), String> {
    let policy = dir.join(POLICY_DIR);
    let record = read_record(&policy)?;
    for path in POLICY_FILES {
        let name = local_name(path);
        let size = record
            .files
            .get(name)
            .ok_or_else(|| format!("the policy record does not name {name}"))?
            .size;
        let found = std::fs::symlink_metadata(policy.join(name))
            .map_err(|e| format!("the installed policy has no {name}: {e}"))?;
        if !found.is_file() || found.len() != size {
            return Err(format!("the installed policy's {name} is the wrong size"));
        }
    }
    let config = policy.join(local_name(CONFIG_PATH));
    check_config(&std::fs::read(&config).map_err(|e| format!("{}: {e}", config.display()))?)
}

/// Removes an overlay left by an earlier pull into the same folder, for a
/// plan that has none: the runtime would apply it to the wrong trunk. A
/// `policy/` folder TurboSpark did not write is left alone.
pub(crate) fn remove_stale(dir: &Path) -> Result<(), String> {
    remove_dir_if_present(&dir.join(STAGING_DIR))?;
    let policy = dir.join(POLICY_DIR);
    match read_record(&policy) {
        Ok(_) => remove_owned(&policy),
        Err(_) => Ok(()),
    }
}

/// The overlay for a probed repository: a SkyCUA one is held to the catalog
/// row's pins, since those are the only weights the runtime's heads are
/// checked against. An unreadable catalog leaves no pins, which [`fetch`]
/// refuses, rather than an install without the overlay.
pub(crate) fn plan_for_probe(repo: &RepoRef) -> Option<PolicyPlan> {
    (repo.subfolder.as_deref() == Some(SKYCUA_BACKBONE)).then(|| PolicyPlan {
        repo: repo.with_subfolder(None),
        files: skycua_pins(),
    })
}

fn skycua_pins() -> Vec<PinnedAsset> {
    crate::Catalog::embedded()
        .ok()
        .and_then(|catalog| catalog.get(SKYCUA_ALIAS)?.policy.clone())
        .map(|policy| policy.files)
        .unwrap_or_default()
}

/// Probes a SkyCUA repository through its `backbone/` folder, or answers
/// `None` for any other. The report's `repo` names that folder, which is what
/// an install then streams.
pub(crate) fn probe_skycua(
    client: &Client,
    repo: &RepoRef,
    files: &[String],
    sidecar_repo: Option<&RepoRef>,
) -> Result<Option<ProbeReport>, String> {
    let has = |name: &str| files.iter().any(|file| file == name);
    let backbone_config = format!("{SKYCUA_BACKBONE}/config.json");
    if repo.subfolder.is_some() || !has("config.json") || !has(&backbone_config) {
        return Ok(None);
    }
    let config: serde_json::Value =
        serde_json::from_slice(&client.get(&repo.file_url("config.json"))?)
            .map_err(|e| format!("parsing config.json of {repo}: {e}"))?;
    if config.get("model_type").and_then(|v| v.as_str()) != Some(SKYCUA_MODEL_TYPE) {
        return Ok(None);
    }

    let backbone = repo.with_subfolder(Some(SKYCUA_BACKBONE));
    let sidecars = match sidecar_repo {
        Some(other) if other != repo => other,
        _ => &backbone,
    };
    let mut report = crate::probe::probe_as(
        client,
        &backbone,
        None,
        Some(sidecars),
        Some(crate::SourceKind::Mlx),
    )?;
    if report.family != Some(model_io::ModelFamily::QwenGdnDense) {
        report.refuse(format!(
            "{backbone} is not the qwen35 trunk a SkyCUA policy applies to"
        ));
    }
    if let Some(missing) = POLICY_FILES.iter().find(|path| !has(path)) {
        report.refuse(format!(
            "{repo} has no {missing}; without it this model is only its plain trunk"
        ));
        return Ok(Some(report));
    }
    let bytes = client.get_bounded(&repo.file_url(CONFIG_PATH), MAX_CONFIG_BYTES as usize)?;
    if let Err(why) = check_config(&bytes) {
        report.refuse(format!("{repo}: {why}"));
    }
    let size = client
        .content_length(&repo.file_url(WEIGHTS_PATH))
        .ok()
        .flatten();
    let config = bytes.len() as u64;
    report.download_bytes = report
        .download_bytes
        .zip(size)
        .map(|(trunk, weights)| trunk + weights + config);
    report.warnings.push(format!(
        "{repo} is a computer-use model: the trunk in {SKYCUA_BACKBONE}/ plus a policy overlay \
         in {POLICY_DIR}/, which installs only if it matches the catalog's pinned SHA-256"
    ));
    Ok(Some(report))
}

fn mismatch(repo: &RepoRef, path: &str) -> String {
    format!(
        "{path} from {repo} does not match its pinned size and SHA-256, so it is not the policy \
         this port was checked against"
    )
}

fn read_record(policy: &Path) -> Result<PolicyRecord, String> {
    let path = policy.join(POLICY_RECORD_FILE);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let record: PolicyRecord =
        serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    if record.schema_version != RECORD_SCHEMA {
        return Err(format!(
            "{}: schema_version {} is not {RECORD_SCHEMA}",
            path.display(),
            record.schema_version
        ));
    }
    Ok(record)
}

/// Whether `path` is a regular file holding exactly the pinned bytes.
fn has_pinned_bytes(
    path: &Path,
    pin: &PinnedAsset,
    cancel: Option<&CancelFlag>,
) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(found) if found.is_file() && found.len() == pin.size => {}
        _ => return Ok(false),
    }
    model_io::hash_file_observed(path, HASH_CHUNK_BYTES, |_| {
        cancel.is_none_or(|flag| flag.checkpoint().is_ok())
    })
    .map_err(|e| format!("hashing {}: {e}", path.display()))?
    .map(|hash| hash == pin.sha256)
    .ok_or_else(|| INSTALL_CANCELLED.to_string())
}

/// Removes the files this module writes, then the folder. A folder that also
/// holds something else stays, and the removal says so.
fn remove_owned(policy: &Path) -> Result<(), String> {
    for path in POLICY_FILES {
        remove_file_if_present(&policy.join(local_name(path)))?;
    }
    remove_file_if_present(&policy.join(POLICY_RECORD_FILE))?;
    std::fs::remove_dir(policy).map_err(|e| format!("removing {}: {e}", policy.display()))
}

fn remove_file_if_present(path: &Path) -> Result<(), String> {
    absent_is_fine(std::fs::remove_file(path), path)
}

fn remove_dir_if_present(path: &Path) -> Result<(), String> {
    absent_is_fine(std::fs::remove_dir_all(path), path)
}

fn absent_is_fine(result: std::io::Result<()>, path: &Path) -> Result<(), String> {
    match result {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            Err(format!("removing {}: {e}", path.display()))
        }
        _ => Ok(()),
    }
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("writing {}: {e}", path.display()))
}

#[cfg(test)]
#[path = "policy_tests.rs"]
mod tests;
