//! Model install layout: manifest/arch validation, packed-expert layout,
//! resident tensor index, SHA-256 verification, and the trusted install
//! receipt. Ported from `Infrastructure/ModelIO` (minus the Metal-specific
//! buffer wrapping, which belongs to the `gpu` crate in a later phase).
//!
//! Unlike the earlier phases, this crate is allowed a narrow amount of
//! `unsafe` (the `mmap` call and the `sysconf(_SC_PAGESIZE)` query in
//! `resident_buffer`, and the `statvfs` call in `disk_space`) and platform
//! assumptions (the manifest check floors expert-stride alignment at 4 KiB
//! while the mmap path queries the real page size), per the workspace's
//! cross-cutting rule that model I/O and streaming are where that trade-off
//! is made.

pub mod ace_flash_loop_config;
mod arch_baselines;
mod arch_config;
mod arch_validation;
mod bounded_read;
mod cgroup;
mod context_policy;
mod dash_config;
mod disk_space;
pub mod encoder_config;
mod error;
mod expert_cache_policy;
pub mod inkling2_config;
mod install_receipt;
mod kv_quant;
mod load_guard;
mod manifest;
mod mtp_verify;
mod ngram_hash;
mod ngram_table;
mod packed_experts_layout;
mod qwen4_mtp_budget;
mod resident_buffer;
mod resident_index;
pub mod safetensors;
mod sha256;
pub mod speech_family;
pub mod speech_receipt;
mod steering_set;
pub mod trunk_role;
mod vision_sidecar;
pub mod whisper_config;

pub use arch_baselines::{
    ace_flash_lm, all_known_architectures, deepseek_v2_lite_16b, deepseek_v4_flash_284b_a13b,
    deepseek_vl2_tiny, flint_40b_a2_5b, flint_layer_mask, gemma2_2b, gemma2_layer_mask, gemma3_1b,
    gemma3_layer_mask, gemma4_12b_dense, gemma4_26b_a4b, gpt_oss_20b, inkling2_layer_mask,
    inkling2_mini, known_architecture, lfm3_1_7b, lfm3_layer_mask, minimax_m2,
    mistral5_layer_pattern, mistral5_nano_95b_a7b, mixtral_8x7b, muse_glimmer_30b,
    muse_glimmer_layer_mask, nemotron_h_30b_a3b, nemotron_h_layer_mask, qwen2_5_7b, qwen3_30b_a3b,
    qwen3_4b, qwen3_vl_4b, qwen4_exp_125b_a6b, qwen_gdn_dense_27b, qwen_gdn_moe_35b_a3b,
    spark_layer_mask, spark_x25_4b, unlimited_ocr2_12l, GEMMA2_ATTN_LOGIT_SOFTCAP,
    MISTRAL5_NANO_PATTERN, NEMOTRON_H_30B_PATTERN,
};
pub use arch_config::{
    ArchConfig, CompressedAttentionConfig, HyperConnectionConfig, LinearAttentionConfig,
    Mamba2Config, Mistral5Config, MlaConfig, ModelFamily, PleConfig, RopeScalingConfig,
    VisionConfig, VisionTowerKind, MAX_VISION_DEEPSTACK_MERGERS, ML5_FFN_DENSE, ML5_FFN_MOE,
    ML5_FFN_NONE,
};
pub use cgroup::{
    parse_limit as parse_cgroup_limit, probe_self as probe_cgroup_memory, CgroupMemoryLimit,
};
pub use context_policy::{
    committed_breakdown, committed_breakdown_with_residency, committed_breakdown_with_wiring,
    committed_bytes, gdn_state_bytes, kv_bytes_for_context, kv_bytes_for_context_with,
    largest_context_within, largest_context_within_with, live_kv_bytes_with, qsa_indexer_bytes,
    resolve_max_context, resolve_max_context_for_install, resolve_max_context_with,
    session_pool_bytes, session_pool_bytes_with, short_conv_state_bytes, CommittedBytes,
    ContextCap, ContextFloorUnmet, ContextOverCap, ContextPlan, ContextRefused, ContextTooLarge,
    MaxContext, CONTEXT_BUDGET_FRACTION, CONTEXT_GRANULARITY, CONTEXT_RESERVE_BYTES,
    INKLING2_RING_SLACK_ROWS, MAX_SUPPORTED_CONTEXT,
};
pub use dash_config::{DashConfig, DASH_INFER_TOPM, DASH_SIDECAR};
pub use disk_space::available_bytes;
pub use encoder_config::{EncoderConfig, EncoderQuantization};
pub use error::ModelError;
pub use expert_cache_policy::{
    auto_keeps_experts_resident, auto_residency_prefers_mapped, mapped_residency_fits,
    resident_auto_allowed, resident_auto_eligible, resident_auto_headroom_fits,
    resident_auto_needs_headroom, resident_maps_experts, resident_residency_supported,
    wiring_default_for, ExpertCacheSlots, ExpertResidency, ExpertSlotWiring,
    ResolvedExpertResidency, HEADROOM_FRACTION, HEADROOM_RESERVE_BYTES, MAPPED_WIRED_RESERVE_BYTES,
    RESIDENT_AUTO_HEADROOM_BYTES, WIRED_HEADROOM_FRACTION,
};
pub use install_receipt::{
    load as load_install_receipt, validate as validate_install_receipt,
    validate_manifest_binding as validate_install_receipt_manifest_binding,
    FileEntry as InstallReceiptFileEntry, ModelIntegrityPolicy, VerifiedInstallReceipt,
    DEFAULT_MAX_BYTES as INSTALL_RECEIPT_DEFAULT_MAX_BYTES,
};
pub use kv_quant::{
    keeps_recent_rows, key_angle_row_bytes, kv_layer_strides, kv_quant_family_refusal,
    layer_is_quantized, recent_row_bytes, rht_supported, splits_key_bias, tq_packed_words,
    tq_row_bytes, KvQuant, KV_RECENT_FIRST_ROWS, KV_RECENT_WINDOW,
};
pub use load_guard::{GuardBudget, LoadGuard, LoadPolicy};
pub use manifest::{
    check_manifest_quant, known_flags, load as load_manifest, peek_family,
    validate as validate_manifest, Manifest, ManifestArch, ManifestFileEntry, ManifestHadamard,
    ManifestHadamardSigns, ManifestProducer, ManifestQuant, ManifestQuantSlot, DEFAULT_MAX_BYTES,
    EXECUTABLE_GGUF_TYPES, INKLING2_GGUF_ROUTED_SCHEME, INKLING2_LAMQ_ROUTED_SCHEME,
    INKLING2_ROUTED_SCHEME, LAMQ_SCHEME, MANIFEST_VERSION_MAJOR, MANIFEST_VERSION_MINOR,
    MANIFEST_VERSION_MINOR_BASE, REQUIRED_FILES, RESIDENT_ONLY_GGUF_TYPES,
};
pub use mtp_verify::{MTP_BATCHED_GEMM_DTYPES, MTP_GGUF_BATCHED_DTYPES, MTP_VERIFY_PROJECTIONS};
pub use ngram_hash::{
    build_layer_multipliers, derive_head_vocab_and_offsets, find_nth_prime_after, ple_ngram_rows,
    NgramContext,
};
pub use ngram_table::{
    load_ngram_table_layout, ngram_inline_row_type, NgramInlineRowType, NgramTableLayout,
    NGRAM_HEADER_MAX_BYTES, NGRAM_TABLE_BLOB, NGRAM_TABLE_DIR, NGRAM_TABLE_HEADER,
};
pub use packed_experts_layout::{
    load as load_packed_experts_layout, load_from as load_packed_layout_from,
    load_mtp_layers as load_packed_experts_mtp_layers, ExpertEntry, LayerLayout,
    PackedExpertsLayout, SubTensorEntry,
    DEFAULT_MAX_BYTES as PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES, PACKED_EXPERTS_DIR,
    PACKED_VISION_DIR,
};
pub use qwen4_mtp_budget::{
    largest_context_within_with_qwen4_mtp, qwen4_mtp_draft_bytes, qwen4_mtp_head_arch,
    qwen4_mtp_head_context_bytes, qwen4_mtp_head_expert_stride, qwen4_mtp_request_for_install,
    qwen4_row_state_row_bytes, resolve_max_context_with_qwen4_mtp, Qwen4MtpBytes, Qwen4MtpPlan,
    Qwen4MtpRefused, Qwen4MtpRequest, QWEN4_MTP_SCRATCH_ROWS, QWEN4_PLE_CONV_HISTORY,
    QWEN4_ROW_STATE_MAX_ROWS,
};
pub use resident_buffer::ResidentBuffer;
pub use resident_index::{
    load as load_resident_index, ResidentIndex, ResidentIndexEntry, ResidentIndexHeader,
    ENTRY_BYTES, HEADER_BYTES, INDEX_FORMAT_VERSION, INDEX_MAGIC, TRAILER_BYTES,
};
pub use safetensors::SafetensorsFile;
pub use sha256::{hash_data, hash_file, hash_file_observed, verify_file};
pub use speech_family::SpeechFamily;
pub use speech_receipt::{
    SpeechInstallReceipt, AUDIO_MODALITY, SPEECH_INSTALL_KIND, SPEECH_RECEIPT_FILENAME,
    SPEECH_RECEIPT_SCHEMA_VERSION,
};
pub use steering_set::{LayerDirection, SteeringSet};
pub use vision_sidecar::{
    is_sidecar_dir, load as load_vision_sidecar, sidecar_arch, PairsWith, SidecarRecord,
    SidecarSource, SIDECAR_KIND, SIDECAR_RECORD_FILE,
};
pub use whisper_config::{WhisperConfig, WhisperSpecialTokens};

// Token id width consumed from the core primitives, keeping the dependency
// edge live and documenting the interchange type this crate uses throughout.
pub use foundation::TokenId;
