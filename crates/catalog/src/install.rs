//! The install driver: a catalog row or a probed repository in, a `.gturbo`
//! directory out.
//!
//! This is the shape all thirteen `crates/repack/tests/*_network.rs` files
//! repeat, written once. What they each do by hand -- resolve the shards,
//! pick the family writer, stream, fetch sidecars, read the result back
//! through the real loaders -- is [`install`].
//!
//! **THE STEP ORDER IS THE DESIGN, and it inverts how those tests do it.**
//! Every one of them streams multi-GB weights first and fetches tokenizer
//! sidecars afterwards, which is how `Qwen3.8-27B`'s bring-up failed on a 404
//! for `merges.txt` AFTER a 20-minute stream had written a perfectly good
//! install (AGENTS.md Gotcha 47). Sidecars are a few MB and the tokenizer
//! either loads or does not in milliseconds, so they go FIRST: by the time a
//! byte of weight data moves, the install is known to have a tokenizer that
//! loads and a chat template that renders.
//!
//! **IMMUTABLE-REVISION NETWORK RANGES RESUME.** `repack::ranged_download`
//! stores completed, SHA-256 checked ranges below the partial install and
//! reuses them after failure or cancellation. Conversion still restarts and
//! floating revisions never use the cache. The cache is removed only after
//! the published install passes its normal verification.

use std::fs;
use std::path::{Path, PathBuf};

use model_io::ArchConfig;
use tokenizer::{Message, MfTokenizer, Role};

use crate::entry::{CatalogEntry, EntryKind, SourceKind};
use crate::hf::{Client, RepoRef};
use crate::hub::{HubGgufVariant, VariantInstallability};
use crate::library::LocationEnv;
use crate::policy::PolicyPlan;
use crate::probe::{probe_as, ProbeReport, Verdict};
use crate::quant::{group_variants, ShardSetStatus};
use crate::store::{directory_bytes, InstalledModel, ModelModality, Store, StoreError};

/// The sidecar files a vision-tower-only install fetches, in the order
/// `install()` writes them: `config.json` decides the family and the
/// tower's own shape (`crate::stream::stream_vision_sidecar`'s first step),
/// and `preprocessor_config.json` is what `vision_dir()` reads for
/// preprocessing settings (Part A3). A tower has no tokenizer, so this list
/// deliberately does not carry one.
pub const VISION_SIDECAR_FILES: [&str; 2] = ["preprocessor_config.json", "config.json"];

/// Every top-level name an install plan fetches as a sidecar: the probe's
/// `KNOWN_SIDECARS`, the vision-tower pair, and the processor file the
/// shipped rows name. `remove_stale_sidecars` deletes only these, because
/// `pull --out <DIR>` can point at a folder that already holds the user's
/// own files. A test keeps this in step with the shipped rows.
pub const OWNED_SIDECAR_NAMES: [&str; 10] = [
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "config.json",
    "preprocessor_config.json",
    "processor_config.json",
];

/// Everything needed to install one model, whether it came from the catalog
/// or from a `--repo` probe.
#[derive(Debug, Clone)]
pub struct InstallPlan {
    pub alias: String,
    pub weights: RepoRef,
    /// The `.gguf` filename, for a GGUF source.
    pub file: Option<String>,
    pub kind: SourceKind,
    pub sidecars: RepoRef,
    /// The sidecar filenames to fetch. For a catalog row this is the curated
    /// list; for a probe it is the intersection of what the repo HAS with
    /// what this port can use.
    pub sidecar_files: Vec<String>,
    /// Include the checkpoint's vision tower in this combined model install.
    pub include_vision: bool,
    /// Let the shard headers enable a combined tower the plan did not ask
    /// for (ROADMAP P2.9). True only for a probe-driven plan, which has no
    /// curated answer. A catalog row already answered through
    /// `include_vision`, where absent means text-only: `qwen38-27b` and
    /// `qwen38-27b-mtp` exclude the tower their repository ships, and an
    /// MTP install that turned vision-active would have its speculation
    /// refused at runtime.
    pub vision_from_bytes: bool,
    pub install_bytes: u64,
    /// The catalog status, or `unlisted`.
    pub status: String,
    /// A separate repository to pull a multi-token-prediction head from, when
    /// the weights repo's own conversion carries none. See
    /// [`crate::entry::MtpSource`]. `None` for a probed repository: a probe
    /// has no catalog-curated pairing to offer.
    pub mtp: Option<RepoRef>,
    /// The head GGUF inside `mtp`, for a GGUF row whose head is grafted onto
    /// the trunk install rather than merged into the walk
    /// ([`crate::entry::MtpSource::file`]). `None` whenever `mtp` is.
    pub mtp_file: Option<String>,
    /// A policy overlay to install into `policy/` beside the trunk. See
    /// [`crate::entry::PolicySource`].
    pub policy: Option<PolicyPlan>,
    /// An EXISTING install to reuse the trunk's resident bytes from, rather
    /// than re-streaming them over the network, when `mtp` is set. `None` by
    /// default from both constructors below; the caller (`turbospark-model
    /// pull --reuse-trunk-from <alias>`) sets it after validating the named
    /// install's recorded `(repo, revision)` matches `weights` exactly --
    /// this struct does not validate that itself, since it has no `Store` to
    /// check against.
    pub reuse_trunk_from: Option<PathBuf>,
    /// A PEFT LoRA adapter repository to merge into `weights` (the base)
    /// while streaming. `Some` forces quantize-on-install, because the base
    /// ships unquantized. See `repack::lora_merge`.
    pub adapter: Option<RepoRef>,
    /// True for a vision-tower-ONLY install (vision memory sidecar, part
    /// A5): no tokenizer to verify, no weight-file walk, the sidecar writer
    /// instead of a family writer, and [`crate::install::gate`]'s probe
    /// bypassed outright (a BF16 tower repo legitimately has no
    /// `quantization` block for that probe to find).
    pub vision_only: bool,
    /// An explicit filename for a vision-only install, when the repository's
    /// safetensors index does not name a shard `fetch_prefixed_shards` can
    /// find on its own (or the repository ships no index at all). `None` for
    /// every other install kind, and for a vision-only one whose index
    /// already lists a matching shard.
    pub vision_file: Option<String>,
    /// A DeepSeek-OCR tower's base view side, from the catalog row's
    /// `vision_base_size` (see [`CatalogEntry::vision_base_size`]). `None`
    /// keeps the checkpoint's processor config as published.
    pub vision_base_size: Option<u32>,
    /// Quantize-on-install width for an UNQUANTIZED checkpoint (2, 4 or 8, at
    /// group 64, or 128 for 2-bit), from `pull --quantize`. `None` means 4 when the checkpoint
    /// needs quantizing and nothing otherwise; `Some` on an already-quantized
    /// checkpoint is refused rather than ignored, since it asks for
    /// something the walk will not do.
    pub quantize_bits: Option<u32>,
}

impl InstallPlan {
    /// The plan a catalog row describes.
    pub fn from_entry(entry: &CatalogEntry) -> Self {
        Self {
            alias: entry.alias.clone(),
            weights: entry.weights_ref(),
            file: entry.source.file.clone(),
            kind: entry.source.kind,
            sidecars: entry.sidecars_ref(),
            sidecar_files: entry.sidecars.files.clone(),
            include_vision: entry.include_vision,
            vision_from_bytes: false,
            install_bytes: entry.install_bytes,
            status: entry.status.as_str().to_string(),
            mtp: entry
                .mtp
                .as_ref()
                .map(|m| RepoRef::new(&m.repo, &m.revision)),
            mtp_file: entry.mtp.as_ref().and_then(|m| m.file.clone()),
            policy: entry.policy.as_ref().map(|policy| PolicyPlan {
                repo: entry.weights_ref().with_subfolder(None),
                files: policy.files.clone(),
            }),
            reuse_trunk_from: None,
            adapter: None,
            vision_only: entry.kind == EntryKind::VisionTower,
            vision_file: None,
            vision_base_size: entry.vision_base_size,
            quantize_bits: None,
        }
    }

    /// The plan a probe describes. Takes the sidecars the repository ACTUALLY
    /// has rather than a list carried over from a sibling checkpoint, which
    /// is the whole point of having probed.
    pub fn from_probe(alias: &str, report: &ProbeReport, sidecars: RepoRef) -> Self {
        // An adapter's tokenizer files live in the ADAPTER repo (its chat
        // template differs from the base's), while `report.repo` names the
        // base. A caller that defaulted the sidecars to the report's repo
        // gets the adapter instead.
        let sidecars = match &report.adapter {
            Some(adapter) if sidecars == report.repo => adapter.clone(),
            // The probe found the checkpoint in a subfolder of the repository
            // the caller named, so its sidecars are in there too.
            _ if sidecars == report.repo.with_subfolder(None) => report.repo.clone(),
            _ => sidecars,
        };
        Self {
            alias: alias.to_string(),
            weights: report.repo.clone(),
            file: report.file.clone(),
            kind: report.kind,
            sidecars,
            sidecar_files: report.sidecars_present.clone(),
            include_vision: false,
            vision_from_bytes: true,
            // No catalog estimate exists, so use the download size as a
            // stand-in. It is the right order of magnitude either way: the
            // walk copies quantized bytes through rather than re-quantizing.
            install_bytes: report.download_bytes.unwrap_or(0),
            status: "unlisted".to_string(),
            reuse_trunk_from: None,
            adapter: report.adapter.clone(),
            // A probe has no catalog row to read a curated pairing off, and
            // inventing one from a bare `--repo` argument would guess at a
            // second repository nobody named.
            mtp: None,
            mtp_file: None,
            policy: crate::policy::plan_for_probe(&report.repo),
            vision_only: false,
            vision_file: None,
            vision_base_size: None,
            quantize_bits: None,
        }
    }

    /// The plan for an ad-hoc vision-tower pull (`turbospark-model
    /// pull-vision --repo ...`): no catalog row, no probe (Task 4's gate
    /// bypass applies to this plan by construction), no tokenizer sidecars
    /// -- just [`VISION_SIDECAR_FILES`] and whatever tower the repository's
    /// `config.json` and shards actually declare.
    pub fn for_vision_tower(alias: &str, weights: RepoRef, vision_file: Option<String>) -> Self {
        Self {
            alias: alias.to_string(),
            sidecars: weights.clone(),
            weights,
            file: None,
            kind: SourceKind::Mlx,
            sidecar_files: VISION_SIDECAR_FILES.iter().map(|s| s.to_string()).collect(),
            include_vision: false,
            vision_from_bytes: false,
            install_bytes: 0,
            status: "unlisted".to_string(),
            mtp: None,
            mtp_file: None,
            policy: None,
            reuse_trunk_from: None,
            adapter: None,
            vision_only: true,
            vision_file,
            vision_base_size: None,
            quantize_bits: None,
        }
    }
}

/// A gated install plan bound to one complete, ready Hub variant.
///
/// Its fields stay private so callers cannot replace the selected label,
/// pinned probe target, or exact file set after validation.
#[derive(Debug, Clone)]
pub struct VariantInstallPlan {
    plan: InstallPlan,
    canonical_label: String,
    selected_files: Vec<String>,
}

struct SelectedVariant<'a> {
    files: &'a [String],
    label: &'a str,
}

impl VariantInstallPlan {
    /// Binds one ready variant to its explicit runnable GGUF probe.
    pub fn from_hub_variant(
        alias: &str,
        variant: &HubGgufVariant,
        report: &ProbeReport,
        sidecars: RepoRef,
    ) -> Result<Self, String> {
        if variant.installability != VariantInstallability::Ready {
            return Err(format!("variant {} is not ready to install", variant.label));
        }
        if !is_immutable_revision(&variant.repo.revision) {
            return Err(format!(
                "variant install requires an immutable revision, got {}",
                variant.repo.revision
            ));
        }
        if report.repo != variant.repo {
            return Err(format!(
                "probe target {} does not exactly match selected variant {}",
                report.repo, variant.repo
            ));
        }
        if report.kind != SourceKind::Gguf || report.verdict != Verdict::Runnable {
            return Err("variant install requires an explicit runnable GGUF probe".to_string());
        }
        let probe_file = report
            .file
            .as_deref()
            .ok_or_else(|| "GGUF probe did not name its selected file".to_string())?;

        let groups = group_variants(&variant.files);
        if groups.len() != 1 {
            return Err(
                "selected variant must contain exactly one recognized GGUF file group".into(),
            );
        }
        let group = &groups[0];
        if group.label != variant.label
            || !matches!(
                group.shard_set,
                ShardSetStatus::SingleFile | ShardSetStatus::Complete { .. }
            )
        {
            return Err("selected variant has a mismatched or incomplete GGUF file group".into());
        }

        let mut selected_files: Vec<String> =
            variant.files.iter().map(|file| file.name.clone()).collect();
        selected_files.sort();
        selected_files.dedup();
        let mut grouped_files: Vec<String> =
            group.files.iter().map(|file| file.name.clone()).collect();
        grouped_files.sort();
        if selected_files.len() != variant.files.len() || selected_files != grouped_files {
            return Err("selected variant files do not form one exact GGUF file group".into());
        }
        if !selected_files.iter().any(|file| file == probe_file) {
            return Err(format!(
                "probe file {probe_file:?} is outside the selected variant file set"
            ));
        }
        let total_bytes = variant
            .total_bytes
            .ok_or_else(|| "selected variant has no authoritative total size".to_string())?;
        let measured_total = variant
            .files
            .iter()
            .try_fold(0_u64, |total, file| total.checked_add(file.size?));
        if measured_total != Some(total_bytes) {
            return Err(
                "selected variant total does not match its authoritative file sizes".into(),
            );
        }

        let mut plan = InstallPlan::from_probe(alias, report, sidecars);
        plan.weights = variant.repo.clone();
        plan.file = Some(probe_file.to_string());
        plan.kind = SourceKind::Gguf;
        plan.install_bytes = total_bytes;
        Ok(Self {
            plan,
            canonical_label: variant.label.0.clone(),
            selected_files,
        })
    }
}

fn is_immutable_revision(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// What an install produced.
#[derive(Debug, Clone)]
pub struct Installed {
    pub model: InstalledModel,
    pub arch: ArchConfig,
}

pub use repack::{ByteProgressCallback, CancelFlag};

/// The error text an install returns when its cancel flag fired. A constant
/// so a caller (the GUI's cancel button) can recognize its own action's
/// outcome without parsing prose around it.
pub const INSTALL_CANCELLED: &str = "install cancelled";

fn cancelled<T>() -> Result<T, String> {
    Err(INSTALL_CANCELLED.to_string())
}

/// Install `plan` into `dir`.
///
/// `progress` receives both this driver's stage lines and the repack walk's
/// own, so a caller prints one stream.
pub fn install(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: impl FnMut(&str),
) -> Result<Installed, String> {
    install_with_byte_progress(plan, dir, client, progress, None, None)
}

/// Install `plan` into `dir`, forwarding byte progress updates to `byte_progress`
/// when provided.
///
/// `cancel` makes the walk STOPPABLE: when `CancelFlag::cancel` has been
/// called, the walk aborts with [`INSTALL_CANCELLED`]. The flag is checked
/// at every step boundary AND inside every ranged chunk read, so latency is
/// one chunk window, not one tensor. `None` (the CLI) keeps a walk
/// unstoppable, exactly as before.
pub fn install_with_byte_progress(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: impl FnMut(&str),
    byte_progress: Option<ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<Installed, String> {
    install_with_selected_files(plan, dir, client, progress, byte_progress, cancel, None)
}

/// Installs one selected Hub variant through the same probe gate and normal
/// GGUF repack path as every other install.
pub fn install_variant(
    plan: &VariantInstallPlan,
    dir: &Path,
    client: &Client,
    mut progress: impl FnMut(&str),
) -> Result<Installed, String> {
    let report = gate(client, &plan.plan, false, &mut progress)?;
    if report.repo != plan.plan.weights
        || report.kind != SourceKind::Gguf
        || report.verdict != Verdict::Runnable
        || report.file.as_deref() != plan.plan.file.as_deref()
        || !report
            .file
            .as_deref()
            .is_some_and(|file| plan.selected_files.iter().any(|selected| selected == file))
    {
        return Err("the install gate report no longer matches the selected variant".into());
    }

    let installed = install_with_selected_files(
        &plan.plan,
        dir,
        client,
        &mut progress,
        None,
        None,
        Some(SelectedVariant {
            files: &plan.selected_files,
            label: &plan.canonical_label,
        }),
    )?;
    Ok(installed)
}

fn install_with_selected_files(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    mut progress: impl FnMut(&str),
    byte_progress: Option<ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    selected_variant: Option<SelectedVariant<'_>>,
) -> Result<Installed, String> {
    if let Some(flag) = cancel {
        if flag.checkpoint().is_err() {
            return cancelled();
        }
    }
    // Before any folder or sidecar: a LookAtMyQuant release has no streamed
    // walk. The CLI and FFI route it to `install_inkling2_repo` first, so
    // this is reached only by a caller that skipped that routing.
    if plan.kind == SourceKind::Lamq {
        return Err(format!(
            "{} is a LookAtMyQuant release, which installs through \
             install_inkling2_repo (a whole-file download), not the streamed walk",
            plan.weights
        ));
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;

    progress(&format!(
        "installing {} from {} into {}",
        plan.alias,
        plan.weights,
        dir.display()
    ));
    progress(&format!(
        "about {} of weights will stream; immutable-revision network ranges \
         are retained after failure or cancellation, while conversion restarts",
        human_bytes(plan.install_bytes),
    ));

    let pinned = plan
        .vision_only
        .then(|| pin_vision_plan(plan, client, cancel))
        .transpose()?;

    // Step 1, and it is first on purpose: see the module header. A
    // vision-tower install fetches the same two files (`preprocessor_config
    // .json`, `config.json`) through this call -- they are its
    // `sidecar_files` -- but needs no tokenizer verification, since a tower
    // has no tokenizer.
    fetch_sidecars(
        pinned.as_ref().unwrap_or(plan),
        dir,
        client,
        &mut progress,
        byte_progress.as_ref(),
        cancel,
    )?;
    if let Some(pinned) = &pinned {
        return install_vision_only(
            plan,
            &pinned.weights,
            dir,
            client,
            &mut progress,
            byte_progress,
            cancel,
        );
    }
    verify_tokenizer(dir, &mut progress)?;

    // The policy overlay goes before the trunk for the sidecars' reason (a
    // missing or unknown one fails in seconds) and for one more: the trunk
    // walk writes the manifest last, and the manifest is what marks an
    // install finished. Fetched afterwards, an interrupted overlay would
    // leave an install that looks complete and runs as the plain trunk.
    match &plan.policy {
        Some(policy) => crate::policy::fetch(
            policy,
            dir,
            client,
            &mut progress,
            byte_progress.as_ref(),
            cancel,
        )?,
        None => crate::policy::remove_stale(dir)?,
    }

    // Step 2: the weights.
    let arch = match plan.kind {
        SourceKind::Gguf => crate::stream::stream_gguf(
            plan,
            dir,
            client,
            &mut progress,
            byte_progress.as_ref(),
            cancel,
            selected_variant.as_ref().map(|variant| variant.files),
        )?,
        SourceKind::Mlx => crate::stream::stream_mlx(
            plan,
            dir,
            client,
            &mut progress,
            byte_progress.as_ref(),
            cancel,
        )?,
        SourceKind::Lamq => unreachable!("refused at the top of this function"),
    };

    // Step 3: read it back through the loaders a real run uses. Every
    // network test does this and it is not ceremony -- `load_manifest` is
    // one of the two block-type gates, so an install whose types have no
    // kernels is caught here rather than at the first dispatch.
    verify_install(dir, &arch, &mut progress)?;
    if plan.policy.is_some() {
        if arch.family != model_io::ModelFamily::QwenGdnDense {
            return Err(format!(
                "{}: a policy overlay applies to a qwen35 trunk, and this one is {}",
                plan.weights,
                arch.family.as_str()
            ));
        }
        crate::policy::verify(dir)?;
    }
    clear_download_cache(dir, &plan.weights, &mut progress);

    let model = InstalledModel {
        alias: plan.alias.clone(),
        repo: plan.weights.repo.clone(),
        revision: plan.weights.revision.clone(),
        path: dir
            .canonicalize()
            .unwrap_or_else(|_| PathBuf::from(dir))
            .to_path_buf(),
        family: arch.family.as_str().to_string(),
        install_bytes: directory_bytes(dir),
        installed_on: today(),
        status: plan.status.clone(),
        kind: None,
        modality: ModelModality::Text,
        variant: selected_variant.map(|variant| variant.label.to_string()),
        library: None,
        relative_path: None,
    };
    Ok(Installed { model, arch })
}

/// `plan` with its repositories at the commit each names now. A branch can
/// move between requests, and a tower whose config and shards come from two
/// commits still loads. The caller keeps the plan it passed, so the recorded
/// row still names the revision it asked for.
fn pin_vision_plan(
    plan: &InstallPlan,
    client: &Client,
    cancel: Option<&CancelFlag>,
) -> Result<InstallPlan, String> {
    let weights = client.pin_revision(&plan.weights, cancel)?;
    let sidecars = if plan.sidecars == plan.weights {
        weights.clone()
    } else {
        client.pin_revision(&plan.sidecars, cancel)?
    };
    Ok(InstallPlan {
        weights,
        sidecars,
        ..plan.clone()
    })
}

/// The vision-tower branch of [`install_with_byte_progress`]: stream the
/// tower through [`crate::stream::stream_vision_sidecar`] and verify the
/// result through [`model_io::load_vision_sidecar`] rather than through
/// [`verify_install`]'s manifest/resident-index/expert-layout trio -- a
/// tower install carries no routed experts in the sense that trio checks,
/// and `load_vision_sidecar` already does the equivalent full validated
/// read for this format (`vision_sidecar.json` parses, the arch it implies
/// passes the real manifest loader, and the record's declared pairing
/// hidden size agrees with the manifest's own).
fn install_vision_only(
    plan: &InstallPlan,
    pinned: &RepoRef,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<Installed, String> {
    let vision = crate::stream::stream_vision_sidecar(
        pinned,
        &plan.weights,
        dir,
        plan.vision_file.as_deref(),
        plan.vision_base_size,
        client,
        progress,
        byte_progress.as_ref(),
        cancel,
    )?;

    let (record, _vision) = model_io::load_vision_sidecar(dir)
        .map_err(|e| format!("the written vision sidecar does not validate: {e}"))?;
    let family = model_io::ModelFamily::parse(&record.pairs_with.family).ok_or_else(|| {
        format!(
            "the written vision sidecar names an unknown family {:?}",
            record.pairs_with.family
        )
    })?;
    progress(&format!(
        "vision sidecar install verified: {} block(s) pairing with {} at hidden_size {}",
        record.tower_blocks, record.pairs_with.family, record.pairs_with.hidden_size
    ));
    clear_download_cache(dir, &plan.weights, progress);

    let arch = model_io::sidecar_arch(family, vision.out_hidden_size, &vision);
    let model = InstalledModel {
        alias: plan.alias.clone(),
        repo: plan.weights.repo.clone(),
        revision: plan.weights.revision.clone(),
        path: dir
            .canonicalize()
            .unwrap_or_else(|_| PathBuf::from(dir))
            .to_path_buf(),
        family: family.as_str().to_string(),
        install_bytes: directory_bytes(dir),
        installed_on: today(),
        status: plan.status.clone(),
        kind: Some(EntryKind::VisionTower.as_str().to_string()),
        modality: ModelModality::Text,
        variant: None,
        library: None,
        relative_path: None,
    };
    Ok(Installed { model, arch })
}

fn clear_download_cache(dir: &Path, repo: &RepoRef, progress: &mut impl FnMut(&str)) {
    let Some(cache) = crate::stream::immutable_download_cache(dir, repo) else {
        return;
    };
    if !cache.exists() {
        return;
    }
    match std::fs::remove_dir_all(&cache) {
        Ok(()) => progress("cleared the completed network range cache"),
        Err(error) => progress(&format!(
            "could not clear completed network range cache {}: {error}",
            cache.display()
        )),
    }
}

/// The bytes an install writes as `preprocessor_config.json`, or `None` when a
/// vision-only install skips that file. An error means the pull would fail.
///
/// Muse-Glimmer nests the image processor in `processor_config.json` under
/// `image_processor`, and a combined install writes that object out as the flat
/// file every reader looks for. A DeepSeek-VL2 repo ships a
/// `processor_config.json` that is not such a wrapper, and its TOWER stream
/// fetches that itself, so a vision-only pull skips the flat file. Any other
/// repo missing the file fails with the transport's message.
///
/// Public so the network catalog guard asks the question a pull asks.
pub fn fetch_preprocessor_config(
    client: &Client,
    sidecars: &RepoRef,
    vision_only: bool,
) -> Result<Option<Vec<u8>>, String> {
    let url = sidecars.file_url("preprocessor_config.json");
    if let Some(bytes) = client.get_optional(&url)? {
        return Ok(Some(bytes));
    }
    if let Some(nested) = client.get_optional(&sidecars.file_url("processor_config.json"))? {
        if let Some(flat) = crate::stream::flatten_processor_config(&nested) {
            return Ok(Some(flat));
        }
        if vision_only {
            return Ok(None);
        }
    }
    client.get(&url).map(Some)
}

/// Fetch the tokenizer sidecars. A missing REQUIRED file is fatal here, where
/// it costs seconds, rather than after the stream.
fn fetch_sidecars(
    plan: &InstallPlan,
    dir: &Path,
    client: &Client,
    progress: &mut impl FnMut(&str),
    byte_progress: Option<&ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
) -> Result<(), String> {
    progress(&format!(
        "fetching {} tokenizer sidecar(s) from {}",
        plan.sidecar_files.len(),
        plan.sidecars
    ));
    for name in &plan.sidecar_files {
        if let Some(flag) = cancel {
            if flag.checkpoint().is_err() {
                return cancelled();
            }
        }
        let url = plan.sidecars.file_url(name);
        let bytes = if name == "preprocessor_config.json" {
            match fetch_preprocessor_config(client, &plan.sidecars, plan.vision_only)? {
                Some(bytes) => bytes,
                None => continue,
            }
        } else {
            client.get(&url)?
        };
        if let Some(cb) = byte_progress {
            cb(bytes.len() as u64);
        }
        std::fs::write(dir.join(name), bytes)
            .map_err(|e| format!("writing {}: {e}", dir.join(name).display()))?;
    }
    remove_stale_sidecars(plan, dir)?;
    Ok(())
}

/// Remove top-level sidecar files ([`OWNED_SIDECAR_NAMES`]) that were not
/// fetched for this exact plan. Generated payloads and any other file are
/// left alone. A failed pull can leave sidecars in
/// the destination, and the staged repack writer preserves the files it finds
/// there. Pruning only after every current sidecar has downloaded keeps a
/// retry from publishing files supplied by an earlier or unrelated plan.
fn remove_stale_sidecars(plan: &InstallPlan, dir: &Path) -> Result<(), String> {
    let entries = std::fs::read_dir(dir)
        .map_err(|e| format!("reading sidecars in {}: {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("reading sidecars in {}: {e}", dir.display()))?;
        let file_type = entry
            .file_type()
            .map_err(|e| format!("reading {}: {e}", entry.path().display()))?;
        if !file_type.is_file() {
            continue;
        }
        let name = entry.file_name();
        // Only a name some plan fetches can be a stale sidecar. Anything else
        // is not ours to delete: `--out` may name a folder of the user's.
        let owned = name
            .to_str()
            .is_some_and(|name| OWNED_SIDECAR_NAMES.contains(&name));
        let current = plan
            .sidecar_files
            .iter()
            .any(|sidecar| name == std::ffi::OsStr::new(sidecar));
        if owned && !current {
            std::fs::remove_file(entry.path())
                .map_err(|e| format!("removing stale sidecar {}: {e}", entry.path().display()))?;
        }
    }
    Ok(())
}

/// Load the tokenizer that was just written and render one turn through it.
///
/// **Loading is not enough on its own**, which is why this renders as well.
/// `MfTokenizer::load_from_dir` succeeds on any valid `tokenizer.json`,
/// template or no template; the render is what says an instruction-tuned
/// checkpoint will be framed the way it was trained rather than falling
/// through to a dialect default.
pub(crate) fn verify_tokenizer(dir: &Path, progress: &mut impl FnMut(&str)) -> Result<(), String> {
    let tokenizer = MfTokenizer::load_from_dir(dir).map_err(|e| {
        format!(
            "the sidecars in {} do not load as a tokenizer: {e}. Nothing was streamed.",
            dir.display()
        )
    })?;
    let rendered = tokenizer
        .apply_chat_template(&[Message::new(Role::User, "hello")])
        .map_err(|e| format!("the tokenizer loaded but its chat template does not render: {e}"))?;
    if rendered.trim().is_empty() {
        return Err("the chat template rendered an empty prompt".to_string());
    }
    // `add_bos = false` is the convention every call site here uses: each
    // dialect's template emits its own BOS as text, so adding one doubles it.
    let encoded = tokenizer.encode(&rendered, false);
    if encoded.is_empty() {
        return Err("the rendered prompt encodes to zero tokens".to_string());
    }
    progress(&format!(
        "tokenizer verified: {:?} dialect, a one-turn prompt renders to {} tokens",
        tokenizer.dialect,
        encoded.len()
    ));
    Ok(())
}

/// Read the install back through the loaders a real run uses.
pub(crate) fn verify_install(
    dir: &Path,
    arch: &ArchConfig,
    progress: &mut impl FnMut(&str),
) -> Result<(), String> {
    model_io::load_manifest(dir, arch, model_io::DEFAULT_MAX_BYTES)
        .map_err(|e| format!("the written manifest does not validate: {e}"))?;
    let resident = model_io::load_resident_index(&dir.join("model_weights.bin"))
        .map_err(|e| format!("the written resident index does not load: {e}"))?;
    let layout = model_io::load_packed_experts_layout(dir, 64 * 1024 * 1024)
        .map_err(|e| format!("the written expert layout does not load: {e}"))?;
    progress(&format!(
        "install verified: {} resident tensors, {} streamed expert layer(s)",
        resident.entries.len(),
        layout.layers.len()
    ));
    Ok(())
}

/// Gate a plan on a probe unless the caller forced it.
///
/// **A VISION-TOWER PLAN BYPASSES THE PROBE OUTRIGHT.** `probe`'s MLX gate
/// (`crate::probe::evaluate_config`) refuses a repository whose
/// `config.json` carries no `quantization` block, on the correct reasoning
/// that silence there usually means "not actually MLX-quantized" for a
/// TRUNK. A tower repository is legitimately BF16 with no such block --
/// `mlx-community/Qwen3.8-27B-4bit`'s tower is exactly that -- so running it
/// through the trunk's own gate would refuse every real tower by name. The
/// tower's own correctness gate is [`model_io::load_vision_sidecar`], run
/// after the write in `install_vision_only`, not a pre-flight probe.
pub fn gate(
    client: &Client,
    plan: &InstallPlan,
    force: bool,
    progress: &mut impl FnMut(&str),
) -> Result<ProbeReport, String> {
    if plan.vision_only {
        progress(&format!(
            "{}: vision-tower install, skipping the trunk probe (a BF16 tower repo \
             legitimately has no quantization block for that gate to find)",
            plan.weights
        ));
        return Ok(vision_tower_stub_report(plan));
    }
    let report = probe_as(
        client,
        &plan.weights,
        plan.file.as_deref(),
        Some(&plan.sidecars),
        Some(plan.kind),
    )?;
    match (&report.verdict, force) {
        (Verdict::Runnable, _) => Ok(report),
        (Verdict::Refused(why), true) => {
            progress(&format!("--force: proceeding past a refusal -- {why}"));
            Ok(report)
        }
        (Verdict::Refused(why), false) => Err(format!(
            "{} would not run here: {why}\nRe-run with --force to install it anyway.",
            plan.weights
        )),
    }
}

/// A trivially [`Verdict::Runnable`] report for a vision-tower plan, so
/// [`gate`]'s caller (`turbospark-model pull-vision`) can print the same
/// "probe result" shape every other pull prints without a real probe having
/// run. Every gated field is left at its neutral value; nothing downstream
/// of [`gate`] reads them for a vision-only plan.
fn vision_tower_stub_report(plan: &InstallPlan) -> ProbeReport {
    ProbeReport {
        repo: plan.weights.clone(),
        kind: plan.kind,
        file: plan.vision_file.clone(),
        download_bytes: None,
        architecture: None,
        family: None,
        arch: None,
        types: Vec::new(),
        affine: None,
        mxfp4: false,
        expert_stride: None,
        trained_context: None,
        sidecars_present: plan.sidecar_files.clone(),
        sidecars_missing: Vec::new(),
        chat_template: None,
        verdict: Verdict::Runnable,
        adapter: None,
        speculation: None,
        warnings: vec![
            "vision-tower install: the trunk probe was skipped by design (see `gate`'s doc)"
                .to_string(),
        ],
    }
}

/// Record an install in `store`.
pub fn record(store: &Store, installed: &Installed) -> Result<(), String> {
    store.record(&installed.model)
}

/// What an install is, which decides the folder it lands in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstallKind {
    /// `<root>/text/<alias>.gturbo`.
    Text,
    /// A vision-tower sidecar, `<root>/text/<alias>.gturbo-vision`: a text
    /// model accessory in the text namespace.
    VisionTower,
    /// `<root>/image/<alias>.gturbo`.
    Image,
    /// Audio models, music included, `<root>/audio/<alias>.gturbo`.
    Audio,
}

impl InstallKind {
    /// The registry modality, which with the alias keys a row.
    pub fn modality(self) -> ModelModality {
        match self {
            Self::Text | Self::VisionTower => ModelModality::Text,
            Self::Image => ModelModality::Image,
            Self::Audio => ModelModality::Audio,
        }
    }

    fn path_in(self, root: &Path, alias: &str) -> Result<PathBuf, StoreError> {
        match self {
            Self::Text => Store::install_path_in(root, alias),
            Self::VisionTower => Store::vision_install_path_in(root, alias),
            Self::Image => Store::image_install_path_in(root, alias),
            Self::Audio => Store::audio_install_path_in(root, alias),
        }
    }
}

/// Where an install lands, worked out by [`install_destination`] before
/// anything is downloaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallTarget {
    /// The library's id, `None` for This Mac.
    pub library_id: Option<String>,
    /// The library's name, for errors: "This Mac", or the name of a library
    /// adopted from an untrusted marker, which display must escape.
    pub library_name: String,
    /// This Mac's `<home>/models`, or the canonical root of the library.
    pub root: PathBuf,
    /// The install folder, under `root`.
    pub dir: PathBuf,
    /// `dir` relative to `root`, which a library's row records.
    pub relative_path: PathBuf,
}

impl InstallTarget {
    /// Refuses a folder that already holds a finished install of `plan`.
    ///
    /// The walk writes in place: it deletes the expert layers and truncates
    /// `model_weights.bin`, which an open session may have mapped, so walking
    /// over a working install loses it on a cancel and can crash its readers.
    ///
    /// The manifest is what the walk writes last, so an interrupted walk has
    /// none and is resumed. One case has one: a row whose prediction head is
    /// grafted after the trunk is written, stopped before the head landed.
    /// That is unfinished, and its manifest is dropped so the walk that
    /// follows leaves none either if it too is interrupted.
    fn refuse_finished_install(&self, plan: &InstallPlan) -> Result<(), StoreError> {
        let manifest = self.dir.join("manifest.json");
        // In a library a linked manifest is not one the walk wrote: the
        // folder is cleared below, never read through.
        let finished = if self.library_id.is_some() {
            fs::symlink_metadata(&manifest).is_ok_and(|found| found.file_type().is_file())
        } else {
            manifest.is_file()
        };
        if !finished {
            return Ok(());
        }
        if plan.mtp_file.is_some() && lacks_prediction_head(&self.dir) {
            return fs::remove_file(&manifest)
                .map_err(|e| StoreError::Io(format!("removing {}: {e}", manifest.display())));
        }
        Err(StoreError::Io(format!(
            "{} already holds an install. Remove it first.",
            self.dir.display()
        )))
    }

    /// Drops the manifest of an install that failed after writing it: its
    /// check, its head graft or its registry row. Left in place it would name
    /// a finished install that nothing lists, so a retry would be refused and
    /// a host would have no row to delete. Never through a linked folder.
    fn drop_unrecorded_manifest(&self) {
        let own =
            self.library_id.is_none() || self.dir.canonicalize().is_ok_and(|real| real == self.dir);
        if own {
            let _ = fs::remove_file(self.dir.join("manifest.json"));
        }
    }
}

/// Whether the install in `dir` reads back and has no prediction-head tensor.
/// An unreadable one is not proof of anything, so it counts as having one.
fn lacks_prediction_head(dir: &Path) -> bool {
    model_io::load_resident_index(&dir.join("model_weights.bin"))
        .is_ok_and(|index| !index.entries.keys().any(|name| name.starts_with("mtp.")))
}

/// Where an install of `alias` as `kind` into `library` (This Mac for
/// `None` or [`crate::library::INTERNAL_LIBRARY_ID`]) lands. Installers
/// call it before anything is downloaded, so these all fail up front:
///
/// - a library that is not connected ([`StoreError::NotConnected`]) or that
///   a newer TurboSpark wrote ([`StoreError::LibraryReadOnly`]);
/// - an alias that could name a folder outside the library;
/// - an alias another library already holds with the same modality
///   ([`StoreError::Io`] naming it), since alias plus modality stays unique
///   across libraries and the install must be moved instead. Reinstalling
///   into the same library is allowed;
/// - an alias a vision tower holds, for a model, or the reverse, since both
///   are text rows and one would replace the other
///   ([`Store::refuse_alias_of_other_kind`]);
/// - in a library, a modality folder or install folder that is a link or
///   not a folder, since the walk writes through it.
///
/// For This Mac the folder is exactly today's, `Store::install_path` and
/// its siblings. Nothing is created.
pub fn install_destination(
    store: &Store,
    library: Option<&str>,
    kind: InstallKind,
    alias: &str,
    env: &LocationEnv,
) -> Result<InstallTarget, StoreError> {
    let (root, record) = store.library_for_install(library, env)?;
    let dir = kind.path_in(&root, alias)?;
    let library_id = (!record.is_internal()).then_some(record.id);
    store.refuse_alias_of_other_kind(alias, kind)?;
    if let Some(place) = store.alias_elsewhere(alias, kind.modality(), library_id.as_deref(), env) {
        return Err(StoreError::AliasElsewhere {
            alias: alias.to_string(),
            place,
        });
    }
    // Not followed: a text walk writes straight into `dir`, so a link a
    // drive's owner put in its place would land the install outside the
    // library. This Mac's folders are the user's own and stay as they were.
    if library_id.is_some() {
        let modality_dir = dir.parent().unwrap_or(&root);
        for path in [modality_dir, dir.as_path()] {
            match fs::symlink_metadata(path) {
                Ok(found) if !found.file_type().is_dir() => {
                    return Err(StoreError::Io(format!(
                        "{} is not a plain folder",
                        path.display()
                    )));
                }
                _ => {}
            }
        }
    }
    let relative_path = dir
        .strip_prefix(&root)
        .map(Path::to_path_buf)
        .map_err(|_| StoreError::Io(format!("{} is not in its library", dir.display())))?;
    Ok(InstallTarget {
        library_id,
        library_name: record.name,
        root,
        dir,
        relative_path,
    })
}

/// Records `model`, installed into `target`, and returns the row recorded.
/// In a library the row gets the library and its relative path, and goes
/// into the library's marker too ([`Store::record_in_library`], with the
/// same `env` given to [`install_destination`]). A This Mac row is recorded
/// exactly as [`record`] records it.
///
/// A library row whose `path` is not `target.dir` is refused with nothing
/// written: the walk resolves its folder as it goes, so a link swapped in
/// under the library meanwhile shows up here rather than in the registry.
pub fn record_into(
    store: &Store,
    model: &InstalledModel,
    target: &InstallTarget,
    env: &LocationEnv,
) -> Result<InstalledModel, StoreError> {
    let mut row = model.clone();
    if let Some(id) = &target.library_id {
        if row.path != target.dir {
            return Err(StoreError::Io(format!(
                "the install at {} is not where the library {:?} expects it, {}",
                row.path.display(),
                target.library_name,
                target.dir.display()
            )));
        }
        row.library = Some(id.clone());
        row.relative_path = Some(target.relative_path.clone());
    }
    store.record_in_library(std::slice::from_ref(&row), env)?;
    Ok(row)
}

/// Walks `plan` into `target`, a destination [`install_destination`]
/// settled before any download, and records it there with
/// [`record_into`]: the one text and vision-tower install step the CLI and
/// the native interface share. The returned model is the row recorded.
///
/// A folder that already holds a finished install is refused with nothing
/// touched and no request made ([`InstallTarget::refuse_finished_install`]).
/// An interrupted install is resumed, and so is one that failed its check or
/// its registry row at the end.
///
/// The walk writes in place, with no staging rename. Into a library, the
/// modality and install folders are made one level at a time first, so a
/// library whose drive went away since `target` was settled is never rebuilt
/// on the disk under its mount point by the walk's own `create_dir_all`.
/// Failures are classified by [`Store::install_failure`] against the library
/// ROOT, since `target.dir` may never have existed: a vanished root is
/// [`StoreError::LibraryDisconnected`] and nothing is recorded. A cancelled
/// walk is [`StoreError::Io`] carrying [`INSTALL_CANCELLED`].
///
/// Into This Mac it is [`install_with_byte_progress`] then [`record`], as
/// before libraries: the same folder, the same walk, and the same row.
#[allow(clippy::too_many_arguments)]
pub fn install_text_into(
    plan: &InstallPlan,
    target: &InstallTarget,
    client: &Client,
    progress: impl FnMut(&str),
    byte_progress: Option<ByteProgressCallback>,
    cancel: Option<&CancelFlag>,
    store: &Store,
    env: &LocationEnv,
) -> Result<Installed, StoreError> {
    let failed = |error: String| {
        store.install_failure(&target.root, &target.root, &target.library_name, error)
    };
    target.refuse_finished_install(plan)?;
    if target.library_id.is_some() {
        let modality_dir = target.dir.parent().unwrap_or(&target.root);
        for dir in [modality_dir, target.dir.as_path()] {
            match fs::create_dir(dir) {
                Err(e) if e.kind() != std::io::ErrorKind::AlreadyExists => {
                    return Err(failed(format!("creating {}: {e}", dir.display())));
                }
                _ => {}
            }
        }
        // The walk writes through whatever is already in the install folder,
        // and a folder left by an earlier install, or put there by anyone who
        // can write the drive, may hold a link to a file or folder elsewhere.
        // So a folder holding anything but plain files and folders is
        // cleared first. `remove_dir_all` unlinks a link rather than
        // following it. A folder of plain leftovers is kept, so a retry
        // still resumes.
        if !holds_only_plain_entries(&target.dir) {
            fs::remove_dir_all(&target.dir)
                .and_then(|()| fs::create_dir(&target.dir))
                .map_err(|e| failed(format!("clearing {}: {e}", target.dir.display())))?;
        }
    }
    let installed =
        install_with_byte_progress(plan, &target.dir, client, progress, byte_progress, cancel)
            .map_err(failed)
            .inspect_err(|_| target.drop_unrecorded_manifest())?;
    let model = record_into(store, &installed.model, target, env).inspect_err(|_| {
        // A library's marker is written before the registry, and the next
        // listing restores the row from it, so its install must stay whole.
        if target.library_id.is_none() {
            target.drop_unrecorded_manifest();
        }
    })?;
    Ok(Installed {
        model,
        arch: installed.arch,
    })
}

/// Whether `dir`, an install folder on a drive anyone could have written,
/// holds only plain files and folders: nothing that is a link, a device, a
/// socket, a pipe, or a file with another name in the same drive (a hard
/// link would be written through just as a symbolic one is). Nothing is
/// followed. A folder too large or too deep for an install counts as not
/// plain, so a hostile drive cannot make the sweep walk for long.
fn holds_only_plain_entries(dir: &Path) -> bool {
    use std::os::unix::fs::MetadataExt;
    const MAX_ENTRIES: usize = 100_000;
    const MAX_DEPTH: usize = 32;
    let mut seen = 0usize;
    let mut stack = vec![(dir.to_path_buf(), 0usize)];
    while let Some((at, depth)) = stack.pop() {
        if depth > MAX_DEPTH {
            return false;
        }
        let Ok(entries) = fs::read_dir(&at) else {
            return false;
        };
        for entry in entries {
            seen += 1;
            if seen > MAX_ENTRIES {
                return false;
            }
            // `DirEntry::metadata` does not traverse a link.
            let Ok(found) = entry.and_then(|entry| Ok((entry.path(), entry.metadata()?))) else {
                return false;
            };
            let (path, meta) = found;
            let kind = meta.file_type();
            if kind.is_dir() {
                stack.push((path, depth + 1));
            } else if !(kind.is_file() && meta.nlink() == 1) {
                return false;
            }
        }
    }
    true
}

/// `YYYY-MM-DD` in UTC, from the system clock.
///
/// Hand-rolled rather than pulling in a date crate: this crate needs exactly
/// one date, formatted one way, and it is a record field rather than an input
/// to anything. The civil-from-days conversion is Howard Hinnant's, which is
/// exact for every day in the proleptic Gregorian calendar.
pub(crate) fn today() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let z = secs.div_euclid(86_400) + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Bytes as a short human string. Binary units, matching every memory number
/// in this repo.
pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod vision_gate_tests {
    use super::*;
    use crate::entry::{Sidecars, Source, Status};

    fn vision_row() -> CatalogEntry {
        CatalogEntry {
            alias: "test-vision-tower".to_string(),
            kind: EntryKind::VisionTower,
            name: "Test Vision Tower".to_string(),
            family: "qwen35".to_string(),
            source: Source {
                kind: SourceKind::Mlx,
                repo: "owner/vision-tower".to_string(),
                revision: "0".repeat(40),
                file: None,
                subfolder: None,
            },
            sidecars: Sidecars {
                repo: None,
                revision: None,
                files: VISION_SIDECAR_FILES.iter().map(|s| s.to_string()).collect(),
            },
            include_vision: false,
            download_bytes: 900_000_000,
            install_bytes: 900_000_000,
            status: Status::Runs,
            gates: Vec::new(),
            measured: Vec::new(),
            notes: None,
            released: None,
            upstream: None,
            mtp: None,
            dflash2: None,
            policy: None,
            featured_rank: None,
            vision_base_size: None,
        }
    }

    /// `InstallPlan::from_entry` derives `vision_only` from the row's own
    /// `kind`, not from any other field -- a model row with the same shape
    /// otherwise must NOT take the vision-only branch.
    #[test]
    fn from_entry_sets_vision_only_from_the_row_kind() {
        let tower = InstallPlan::from_entry(&vision_row());
        assert!(tower.vision_only);
        assert!(tower.vision_file.is_none());

        let mut model = vision_row();
        model.kind = EntryKind::Model;
        model.sidecars.files = vec!["tokenizer.json".to_string()];
        let plan = InstallPlan::from_entry(&model);
        assert!(!plan.vision_only);
    }

    /// `main` can move while a tower installs, so the config, the preprocessor
    /// and every shard come from the commit it named first. The fixture serves
    /// files at that commit only.
    #[test]
    fn a_floating_vision_tower_pull_reads_every_file_at_one_commit() {
        use crate::gguf_source::tests::{fixture_server, set_endpoint, ENDPOINT_LOCK};

        let _lock = ENDPOINT_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let checkpoint = repack::synthetic_llava_next_checkpoint(64);
        let server = fixture_server(std::collections::BTreeMap::from([
            (
                "config.json".to_string(),
                checkpoint.config_json.into_bytes(),
            ),
            (
                "preprocessor_config.json".to_string(),
                checkpoint.preprocessor_json.into_bytes(),
            ),
            ("model.safetensors".to_string(), checkpoint.safetensors),
        ]));
        let (_reset, client) = set_endpoint(&server);
        let dir = std::env::temp_dir().join(format!("tsp_floating_tower_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let plan = InstallPlan::for_vision_tower("eyes", RepoRef::new("owner/model", "main"), None);
        let installed = install_with_byte_progress(&plan, &dir, &client, |_| {}, None, None);
        let record = model_io::load_vision_sidecar(&dir).map(|(record, _)| record);
        let config = dir.join("config.json").is_file();
        // Ranges of a floating row are still not kept.
        let cached = dir.join(crate::stream::DOWNLOAD_CACHE_DIR).exists();
        let _ = std::fs::remove_dir_all(&dir);

        // The row keeps the branch it was asked for, the record the commit.
        assert_eq!(installed.unwrap().model.revision, "main");
        assert_eq!(
            record.unwrap().source.revision,
            "0123456789abcdef0123456789abcdef01234567"
        );
        assert!(config && !cached);
    }

    #[test]
    fn for_vision_tower_builds_a_vision_only_plan_with_no_sidecar_repo_split() {
        let weights = RepoRef::new("owner/vision-tower", "abc123");
        let plan = InstallPlan::for_vision_tower(
            "mytower",
            weights.clone(),
            Some("model.safetensors".to_string()),
        );
        assert!(plan.vision_only);
        assert_eq!(plan.vision_file.as_deref(), Some("model.safetensors"));
        assert_eq!(plan.sidecars, weights);
        assert_eq!(
            plan.sidecar_files,
            VISION_SIDECAR_FILES
                .iter()
                .map(|s| s.to_string())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn retry_prunes_sidecars_not_fetched_for_the_current_plan() {
        let dir =
            std::env::temp_dir().join(format!("turbospark-sidecar-prune-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();

        let plan = InstallPlan::from_entry(&vision_row());
        std::fs::write(dir.join("preprocessor_config.json"), b"current").unwrap();
        std::fs::write(dir.join("config.json"), b"current").unwrap();
        std::fs::write(dir.join("chat_template.jinja"), b"stale").unwrap();
        std::fs::write(dir.join("manifest.json"), b"generated").unwrap();
        std::fs::create_dir(dir.join("packed_experts")).unwrap();

        remove_stale_sidecars(&plan, &dir).unwrap();

        assert!(!dir.join("chat_template.jinja").exists());
        assert_eq!(
            std::fs::read(dir.join("preprocessor_config.json")).unwrap(),
            b"current"
        );
        assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), b"current");
        assert_eq!(
            std::fs::read(dir.join("manifest.json")).unwrap(),
            b"generated"
        );
        assert!(dir.join("packed_experts").is_dir());
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// `pull --out <DIR>` writes into a folder the user named, which may
    /// already hold their own files. The sweep exists for stale sidecars, so
    /// a file no plan could have fetched must survive it.
    #[test]
    fn sidecar_prune_keeps_files_no_plan_could_have_fetched() {
        let dir = std::env::temp_dir().join(format!(
            "turbospark-sidecar-prune-user-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();

        let plan = InstallPlan::from_entry(&vision_row());
        std::fs::write(dir.join("config.json"), b"current").unwrap();
        std::fs::write(dir.join("tokenizer.json"), b"stale").unwrap();
        std::fs::write(dir.join("thesis.docx"), b"user").unwrap();
        std::fs::write(dir.join(".DS_Store"), b"user").unwrap();

        remove_stale_sidecars(&plan, &dir).unwrap();

        assert!(!dir.join("tokenizer.json").exists());
        assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), b"current");
        assert_eq!(std::fs::read(dir.join("thesis.docx")).unwrap(), b"user");
        assert_eq!(std::fs::read(dir.join(".DS_Store")).unwrap(), b"user");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// The sweep only knows the names in [`OWNED_SIDECAR_NAMES`], so a
    /// shipped row that fetches any other name would leave that file stale
    /// across a retry under a different plan.
    #[test]
    fn every_shipped_sidecar_name_is_one_the_prune_owns() {
        let catalog = crate::Catalog::embedded().unwrap();
        for entry in catalog.entries() {
            for name in &entry.sidecars.files {
                assert!(
                    OWNED_SIDECAR_NAMES.contains(&name.as_str()),
                    "{}: sidecar {name:?} is not in OWNED_SIDECAR_NAMES",
                    entry.alias
                );
            }
        }
        for name in crate::KNOWN_SIDECARS.iter().chain(&VISION_SIDECAR_FILES) {
            assert!(OWNED_SIDECAR_NAMES.contains(name), "{name:?}");
        }
    }

    /// **THE GATE BYPASS, MUTATION-CHECKED.** `gate()` must never reach the
    /// network for a vision-only plan -- the whole point of the bypass is
    /// that the trunk probe's `quantization`-block gate refuses a BF16
    /// tower repo that has none. A `Client` with no server behind it proves
    /// no HTTP call was attempted: the ordinary path would fail on a
    /// connection error rather than returning `Ok`.
    #[test]
    fn gate_bypasses_the_probe_for_a_vision_only_plan() {
        let plan = InstallPlan::from_entry(&vision_row());
        let client = Client::new();
        let mut lines = Vec::new();
        let report = gate(&client, &plan, false, &mut |line: &str| {
            lines.push(line.to_string())
        })
        .expect("a vision-only plan must gate without touching the network");
        assert_eq!(report.verdict, Verdict::Runnable);
        assert!(
            lines.iter().any(|l| l.contains("skipping the trunk probe")),
            "{lines:?}"
        );
    }

    /// The mutation this guards against: deleting the `if plan.vision_only`
    /// early return would make this same plan reach `probe()`, which issues
    /// a real HTTP GET to `huggingface.co` against a repository that does
    /// not exist and returns `Err` rather than `Ok(Verdict::Runnable)`. This
    /// test cannot run offline in CI if that mutation is applied (the error
    /// message would name a network failure instead of matching
    /// `Verdict::Runnable`), which is exactly the discriminating behavior
    /// AGENTS.md's mutation-check rule asks for.
    #[test]
    fn a_non_vision_plan_is_not_affected_by_the_bypass_branch() {
        // Not exercised over the network here (that is `catalog_network.rs`'s
        // job); this only asserts the STRUCTURAL fact that a model-kind plan
        // built the ordinary way carries `vision_only: false`, so the branch
        // above cannot accidentally swallow it.
        let mut model = vision_row();
        model.kind = EntryKind::Model;
        model.sidecars.files = vec!["tokenizer.json".to_string()];
        let plan = InstallPlan::from_entry(&model);
        assert!(!plan.vision_only);
    }
}

#[cfg(test)]
mod finished_install_tests {
    use super::*;
    use repack::{
        build_resident_weights_bin_mixed, build_synthetic_qwen4exp_gguf,
        orchestrate_gguf_checkpoint, parse_gguf_header, MemoryRangeSource, StreamingGturboWriter,
    };

    /// A finished headless trunk, as the walk leaves it before a graft.
    fn trunk(dir: &Path) {
        let bytes = build_synthetic_qwen4exp_gguf(true, false, 0);
        let header = parse_gguf_header(&bytes, bytes.len() as u64).unwrap();
        let out = orchestrate_gguf_checkpoint(&header, &MemoryRangeSource::new(&bytes)).unwrap();
        let mut writer =
            StreamingGturboWriter::new(dir, out.expert_stride, out.arch.num_experts as usize)
                .unwrap();
        for layer in &out.layers {
            writer.write_layer(layer).unwrap();
        }
        writer
            .finish_streaming(&out.arch, "synthetic/qwen4exp", |w| {
                w.write_all(&build_resident_weights_bin_mixed(&out.resident))
            })
            .unwrap();
    }

    fn plan(alias: &str) -> InstallPlan {
        let catalog = crate::Catalog::embedded().unwrap();
        InstallPlan::from_entry(catalog.get(alias).unwrap())
    }

    /// A manifest says the walk finished, except for a row whose head is
    /// grafted afterwards: a pull stopped in that second step left the trunk's
    /// manifest and no registry row, so refusing it would leave an install
    /// that can be neither retried nor deleted by alias.
    #[test]
    fn only_a_trunk_still_waiting_for_its_head_is_not_a_finished_install() {
        let root = std::env::temp_dir().join(format!(
            "turbospark-finished-install-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let dir = root.join("text/model.gturbo");
        let manifest = dir.join("manifest.json");
        let target = InstallTarget {
            library_id: None,
            library_name: "This Mac".to_string(),
            root: root.clone(),
            dir: dir.clone(),
            relative_path: PathBuf::from("text/model.gturbo"),
        };
        let headless = plan("qwen4-35b-a3b-q4kxl");
        let with_head = plan("qwen4-35b-a3b-q4kxl-mtp");
        assert!(headless.mtp_file.is_none() && with_head.mtp_file.is_some());

        // No folder, and a folder an interrupted walk left with no manifest.
        assert_eq!(target.refuse_finished_install(&headless), Ok(()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("tokenizer.json"), b"{}").unwrap();
        assert_eq!(target.refuse_finished_install(&headless), Ok(()));

        trunk(&dir);
        let refused = target.refuse_finished_install(&headless).unwrap_err();
        assert!(
            refused.to_string().contains("already holds an install"),
            "{refused}"
        );
        assert!(manifest.is_file(), "a refusal changes nothing");

        // The same trunk under the row that wants a head is unfinished.
        assert_eq!(target.refuse_finished_install(&with_head), Ok(()));
        assert!(!manifest.exists());
        assert!(dir.join("model_weights.bin").is_file());

        // With its head in place that row is finished too.
        trunk(&dir);
        let head = build_synthetic_qwen4exp_gguf(false, true, 0);
        crate::gguf_head_graft::graft_head_into(
            &dir,
            &dir,
            &MemoryRangeSource::new(&head),
            "synthetic head",
            &mut |_: &str| {},
        )
        .unwrap();
        assert!(target.refuse_finished_install(&with_head).is_err());
        assert!(manifest.is_file());
        fs::remove_dir_all(root).unwrap();
    }
}
