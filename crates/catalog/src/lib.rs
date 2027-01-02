//! The model catalog, the Hugging Face probe, and the install driver behind
//! `turbospark-model`.
//!
//! Three layers, and they answer three different questions:
//!
//! - [`Catalog`] -- **what has been run here.** A curated table whose every
//!   row names a repository and a revision that were streamed and generated
//!   on real hardware, with the gate targets that assert it. Small by design.
//! - [`probe()`] -- **what COULD be run here.** Reads a header and decides:
//!   architecture, block types or affine width, expert granularity, tokenizer
//!   sidecars. Costs KB and seconds, never a download. This is the layer that
//!   scales past the table.
//! - [`install()`] -- **the walk**, once, instead of thirteen times. The shape
//!   every `crates/repack/tests/*_network.rs` file repeats by hand, with the
//!   step order inverted so the cheap failures happen first.
//!
//! Nothing here decodes, dispatches or allocates a Metal buffer, so this
//! crate builds on every platform even though the models it installs only run
//! on macOS.

#![forbid(unsafe_code)]

pub mod ace_flash_install;
pub mod audio_catalog;
mod auth;
mod catalog;
mod check;
pub mod drama3_install;
pub mod embedding;
mod entry;
mod gguf_head_graft;
mod gguf_source;
mod hf;
mod hub;
mod hub_transfer;
mod hub_validation;
mod image;
mod inkling2_local;
mod inkling2_repo;
mod install;
pub mod library;
pub mod music;
pub mod ocr;
mod pinned_dir;
mod policy;
mod probe;
mod quant;
mod recommend;
pub mod speech;
mod store;
mod stream;
mod vision;

pub use audio_catalog::{
    AudioAsset, AudioCapabilities, AudioCatalog, AudioDerived, AudioFrontendProvenance,
    AudioFrontendResource, AudioInstalledRecordError, AudioInstalledReport, AudioLegacyInstall,
    AudioNotConnectedInstall, AudioPcmFormat, AudioProfile, AudioProfileIdentity, AudioReadiness,
    AudioTask, VERIFY_CANCELLED,
};
pub use auth::{
    resolve_hf_token, resolve_hf_token_with_source, validate_hf_token, HfTokenSource,
    HfTokenValidationStatus,
};
pub use catalog::{Catalog, SCHEMA_VERSION};
pub use check::{arch_hint, check_repo, ArchHint, CheckState, RepoCheck};
pub use embedding::{EmbeddingCatalog, EmbeddingProfile};
pub use entry::{
    CatalogEntry, EntryKind, Measured, MtpSource, PolicySource, Sidecars, Source, SourceKind,
    Status,
};
pub use gguf_head_graft::{interrupted_graft_leftovers, restore_interrupted_graft};
pub use hf::{hf_endpoint, set_hf_endpoint_override, Client, PopularRepo, RepoFile, RepoRef};
pub use hub::{
    matches_exact_source, BundledTarget, DownloadReceipt, EntryProvenance, FitSummary, HubClient,
    HubDownloadProgress, HubEntry, HubError, HubFormat, HubGgufVariant, HubPage, HubQuery, HubSort,
    LiveTarget, PinnedArtifactPlan, PinnedSourceFile, PinnedSourceGroup, Refresh,
    ResolvedSourceFile, ResolvedSourceIdentity, SourceIdentityMismatch, VariantInstallability,
    VerifiedSourceFile, VerifiedSourceGroup, DEFAULT_TRENDING_LIMIT, MAX_HUB_PAGE_ENTRIES,
};
pub use hub_validation::{
    HubFileMetadata, HubMetadataValidator, HubRepoMetadata, HubSearchEntry, HubValidationError,
    HubValidationLimits, LiveMeta, RejectedHubEntry, ValidationReport,
};
pub use image::{
    image_family_for_model_id, materialize_image_source, normalize_mflux_source,
    validate_krea2_ram_bits, ImageCatalog, ImageCatalogEntry, ANIMA_TURBO_PREFIX,
    QWEN_IMAGE_21_TURBO_PREFIX,
};
pub use inkling2_local::{
    detect_inkling2_local, inkling2_local_required_bytes, install_inkling2_local,
    Inkling2LocalSource,
};
pub use inkling2_repo::{
    detect_inkling2_repo, install_inkling2_repo, install_inkling2_row, is_inkling2_row,
    Inkling2RepoKind, Inkling2RepoSource, INKLING2_TOKENIZER_REPO,
};
pub use install::{
    fetch_preprocessor_config, gate, human_bytes, install, install_destination, install_text_into,
    install_variant, install_with_byte_progress, record, record_into, ByteProgressCallback,
    CancelFlag, InstallKind, InstallPlan, InstallTarget, Installed, VariantInstallPlan,
    INSTALL_CANCELLED, OWNED_SIDECAR_NAMES, VISION_SIDECAR_FILES,
};
pub use music::{
    embedded_music_entries, embedded_music_entry, install_music, install_music_into,
    MusicCatalogEntry, MusicQuantization,
};
pub use ocr::{OcrCatalog, OcrProfile};
pub use pinned_dir::{PinnedAsset, PinnedDirReceipt};
pub use policy::{PolicyPlan, PolicyRecord, POLICY_DIR, POLICY_FILES, POLICY_RECORD_FILE};
pub use probe::{
    evaluate_config, evaluate_gguf, probe, ProbeReport, TypeShare, Verdict, KNOWN_SIDECARS,
};
pub use quant::{
    group_variants, quant_label, QuantLabel, ShardSetIssue, ShardSetStatus, VariantFiles,
};
pub use recommend::{
    context_ladder, discover, fit, from_entry, from_entry_with_draft, gguf_variants,
    gguf_variants_from_files, name_params_hint, newest_that_fits, probe_entry,
    rank_recommendations, recommend_catalog, recommend_catalog_probed,
    recommend_catalog_probed_with_draft, recommend_catalog_probed_with_progress, CountedSource,
    DiscoverOptions, DraftAsk, Evidence, Fit, FitVerdict, GgufVariant, GgufVariants, LadderRung,
    Machine, MtpDraft, Origin, Recommendation, ResidencyRoom, ResidentExperts, Shape,
    ThroughputBand,
};
pub use speech::{
    embedded_entries as embedded_speech_entries, embedded_entry as embedded_speech_entry,
    install_speech_receipt, probe_speech_dir, verify_speech_install, SpeechCatalogEntry,
    SpeechProbeReport,
};
// The typed speech receipt rides the catalog boundary so server and CLI
// classify speech installs without each depending on model-io directly.
pub use model_io::speech_receipt;
pub use store::{
    default_root, directory_bytes, not_connected_message, relocate_default_store,
    resolve_image_arg, resolve_model_arg, resolve_ocr_arg, set_default_root, InstalledEntry,
    InstalledModel, ModelModality, Store, StoreError, StoreRelocation,
};
pub use vision::{resolve_vision_sidecar, resolve_vision_sidecar_auto, AutoVisionSidecar};

// Token id width consumed from the core primitives, keeping the dependency
// edge live and documenting the interchange type this crate's tokenizer
// verification step produces.
pub use foundation::TokenId;
