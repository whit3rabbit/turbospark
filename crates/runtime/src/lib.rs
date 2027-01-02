//! The raw-completion prefill+decode loop, wiring the `selection` sampler,
//! the `tokenizer` crate's streaming detokenizer and stop matcher, and a
//! pluggable [`LogitProducer`] into one token generation loop. Ported from
//! `Runtime/Generation/RawCompletion.swift` and `LogitProducer.swift`.
#![forbid(unsafe_code)]

mod config;
mod dflash_tree;
mod draft_lattice;
#[cfg(target_os = "macos")]
pub mod embedding_probe;
#[cfg(target_os = "macos")]
pub mod encoder;
mod error;
mod expert_layout_validation;
#[cfg(target_os = "macos")]
mod families;
#[cfg(target_os = "macos")]
mod ffn_hist;
#[cfg(target_os = "macos")]
mod gpu_fault;
#[cfg(target_os = "macos")]
mod hidden_trunk;
#[cfg(target_os = "macos")]
mod int4_strips;
#[cfg(target_os = "macos")]
mod kernel_warmup;
#[cfg(target_os = "macos")]
mod kv_prefix;
#[cfg(target_os = "macos")]
mod kv_write;
mod lab_hooks;
#[cfg(target_os = "macos")]
mod layer_split;
#[cfg(target_os = "macos")]
mod model_dir_read;
#[cfg(target_os = "macos")]
mod moe_prefill_pipeline;
mod pacing;
mod power;
mod producer;
mod prompt_copy;
mod raw_completion;
mod raw_completion_chunked;
#[cfg(target_os = "macos")]
mod real_forward;
#[cfg(target_os = "macos")]
mod real_forward_api;
#[cfg(target_os = "macos")]
mod real_forward_dispatch;
#[cfg(target_os = "macos")]
mod real_forward_dispatch_moe;
#[cfg(target_os = "macos")]
mod real_forward_init;
#[cfg(target_os = "macos")]
mod real_forward_layout;
#[cfg(target_os = "macos")]
mod real_forward_open;
#[cfg(target_os = "macos")]
mod real_forward_rollback;
#[cfg(target_os = "macos")]
mod real_forward_traits;
#[cfg(target_os = "macos")]
mod real_forward_types;
#[cfg(target_os = "macos")]
mod real_forward_utils;
#[cfg(target_os = "macos")]
mod real_forward_vision_api;
#[cfg(target_os = "macos")]
mod resid_capture;
#[cfg(target_os = "macos")]
mod router_hist;
#[cfg(target_os = "macos")]
mod session_pool;
#[cfg(target_os = "macos")]
pub mod skycua;
pub mod spec_probe;
#[cfg(target_os = "macos")]
mod speculation_policy;
mod speculative;
mod speculative_adaptive;
#[cfg(target_os = "macos")]
mod startup;
#[cfg(target_os = "macos")]
mod steering;
mod token_sink;
#[cfg(target_os = "macos")]
mod turn_snapshot;
mod turn_stream;
#[cfg(target_os = "macos")]
pub mod vision;
#[cfg(target_os = "macos")]
pub mod whisper;

pub use config::GenerationConfig;
#[cfg(target_os = "macos")]
pub use encoder::{cosine_similarity, EncoderRunner, TextEncoder};
#[cfg(target_os = "macos")]
pub use qwen3_asr::Qwen3AsrRunner;
#[cfg(target_os = "macos")]
pub use whisper::{WhisperProgress, WhisperRunner, WhisperSegment, WhisperTranscription};
#[cfg(target_os = "macos")]
pub mod moonshine;
#[cfg(target_os = "macos")]
pub mod multitalker_metal;
#[cfg(target_os = "macos")]
pub mod nemotron_diar_metal;
#[cfg(target_os = "macos")]
pub mod qwen3_asr;
#[cfg(target_os = "macos")]
pub mod qwen3_asr_metal;
// The two sizing policies LIVE IN `model_io` and are re-exported here.
//
// They moved there when `crates/catalog` needed the same arithmetic to answer
// "would this install fit before I spend twenty minutes streaming it". Both
// are pure functions of an `ArchConfig` and a machine size, neither touches
// `gpu`, and `model_io` is the lowest crate that already owns `ArchConfig` --
// so the alternative was a second copy of the KV formula in a crate that
// could not see this one, which is the drift this repo has paid for before.
//
// Re-exported rather than relocated in the callers' source because every
// consumer (`crates/cli`, `crates/server`, `crates/ffi`, `crates/bench`)
// reaches them as `runtime::MaxContext` and `runtime::ExpertCacheSlots`, and
// this is where a reader of the decode engine expects to find them named.
#[cfg(target_os = "macos")]
pub use model_io::{
    committed_breakdown, committed_breakdown_with_residency, committed_breakdown_with_wiring,
    committed_bytes, gdn_state_bytes, kv_bytes_for_context, kv_bytes_for_context_with,
    largest_context_within, largest_context_within_with, resolve_max_context,
    resolve_max_context_with, session_pool_bytes, session_pool_bytes_with, CommittedBytes,
    ContextCap, ContextFloorUnmet, ContextOverCap, ContextPlan, ContextRefused, ContextTooLarge,
    ExpertCacheSlots, ExpertResidency, ExpertSlotWiring, GuardBudget, KvQuant, LoadGuard,
    LoadPolicy, MaxContext, ResolvedExpertResidency, CONTEXT_BUDGET_FRACTION, CONTEXT_GRANULARITY,
    CONTEXT_RESERVE_BYTES, HEADROOM_FRACTION, HEADROOM_RESERVE_BYTES, MAX_SUPPORTED_CONTEXT,
};
#[cfg(target_os = "macos")]
pub use model_io::{Qwen4MtpBytes, Qwen4MtpRefused};

#[cfg(target_os = "macos")]
pub use dflash_tree::{
    dflash_best_first_tree, dflash_tree_accept, dflash_tree_slot_parents, DflashTreeNode,
};
pub use draft_lattice::DflashLattice;
pub use error::RuntimeError;
#[cfg(target_os = "macos")]
pub use families::qwen::{chip_is_m4_or_newer, hardware_supports_ane_prefill, AnePrefillMode};
/// Whether this runtime was built with the `ane-prefill` feature. A host asks
/// here rather than reading its own feature flag, because cargo feature
/// unification can turn the runtime's on without the host's.
pub const ANE_PREFILL_BUILT: bool = cfg!(feature = "ane-prefill");
pub use families::qwen::{
    install_has_dflash, install_has_mtp_head, DflashDraftPolicy, DraftPolicies, MtpDraftPolicy,
    DFLASH_BLOCK, DFLASH_SERVING_BLOCK, DFLASH_SERVING_BLOCK_TILE, MOE_SPECULATION_BLOCKER_MARKER,
    VISION_SPECULATION_BLOCKER_MARKER,
};
#[cfg(target_os = "macos")]
pub use families::qwen4::{Qwen4MtpProbe, Qwen4MtpState, Qwen4RecurrentState};
/// Static dispatch and command-buffer counts (`TURBOSPARK_LAUNCH_COUNT=1`),
/// re-exported so a caller holding a runner needs no `gpu` dependency.
#[cfg(target_os = "macos")]
pub use gpu::launch_count;
#[cfg(target_os = "macos")]
pub use gpu::submit_probe;
#[cfg(target_os = "macos")]
pub use gpu::MetalCompilationStats;
#[cfg(target_os = "macos")]
pub use hidden_trunk::{HiddenTrunk, PrefixSnapshot, TrunkRow};
#[cfg(target_os = "macos")]
pub use int4_strips::{set_int4_strips, Int4Strips, Int4StripsOutcome};
pub use power::{
    committed_memory_bytes, low_power_mode_enabled, memory_cap, memory_pressure, physical_memory,
    rate_control_for, recommended_max_working_set, resolve_profile, stepped_cap, thermal_cap,
    thermal_level, MemoryPressure, PowerProfile, RateControl, ThermalLevel, CRITICAL_TOK_PER_SEC,
    READING_SPEED_TOK_PER_SEC, SERIOUS_TOK_PER_SEC,
};
pub use producer::{
    ChunkedPrefillRunner, LogitProducer, ScriptedLogitProducer, SpeculativeProducer,
};
pub use raw_completion::{
    run_raw_completion, run_raw_completion_cancellable, run_raw_completion_chunked,
    run_raw_completion_chunked_cancellable, CancelFlag, RawDecodeProgress, RawDecodeResult,
    StopReason,
};
#[cfg(target_os = "macos")]
pub use real_forward::{
    dispatch_profile_report, PhaseCounters, RealForwardError, RealForwardRunner, RollbackPoint,
};
#[cfg(target_os = "macos")]
pub use real_forward_api::IdleProbeAction;
#[cfg(target_os = "macos")]
pub use real_forward_init::{
    effective_expert_slot_wiring, install_resident_experts_supported, kv_quant_from_env,
    mapped_residency_refusal, mapped_residency_supported, resident_experts_decision,
    resident_residency_supported, resolve_expert_residency, resolve_expert_residency_for_install,
    set_expert_slot_wiring, ExpertSlotWiringOutcome,
};
#[cfg(target_os = "macos")]
pub use startup::{ExpertPrefetchStats, StartupStats};
// The drafter/speculation policy, shared by `turbospark-check` and
// `turbospark-server`. It lived in the CLI until the server needed the same
// three decisions in the same order; see `speculation_policy`'s own header
// for why it is here rather than copied.
#[cfg(target_os = "macos")]
pub use speculation_policy::{
    draft_policies, install_speculation_blocker, pace_speculation, resolve_drafter,
    resolve_open_context, resolve_speculation, DrafterChoice, OpenContextPlan, Speculation,
    SpeculationPlan, SpeculativeDrafter,
};
pub use speculative::{
    run_raw_completion_speculative, run_raw_completion_speculative_adaptive,
    run_raw_completion_speculative_adaptive_cancellable,
    run_raw_completion_speculative_cancellable, run_raw_completion_speculative_with_depth,
    DEFAULT_SPECULATION_BLOCK,
};
pub use speculative_adaptive::{
    AdaptiveDepth, AdaptiveParams, DepthControl, DepthCosts, EstimateParams, EstimatedDepth,
};
#[cfg(target_os = "macos")]
pub use steering::{family_dispatches_steering, SteeringPolicy, SteeringVector, MAX_STEER_ROWS};
pub use turn_stream::{TurnEvent, TurnSplitter};

// Token id width consumed from the core primitives, keeping the dependency
// edge live and documenting the interchange type this crate uses throughout.
pub use foundation::TokenId;

#[cfg(target_os = "macos")]
pub mod ace_flash;
#[cfg(target_os = "macos")]
pub mod ace_flash_lm;
#[cfg(target_os = "macos")]
pub mod ace_flash_song;
#[cfg(target_os = "macos")]
pub mod ace_step15;
#[cfg(target_os = "macos")]
pub mod fish_drama3;
#[cfg(target_os = "macos")]
pub mod fish_drama3_codec;
#[cfg(target_os = "macos")]
pub mod fish_drama3_tower;
#[cfg(target_os = "macos")]
pub mod fluid_speech;
#[cfg(target_os = "macos")]
pub mod kokoro;
#[cfg(target_os = "macos")]
pub mod megatts3;
#[cfg(target_os = "macos")]
pub mod music3;
#[cfg(target_os = "macos")]
pub mod omnivoice;
#[cfg(target_os = "macos")]
pub mod voice_isolator;
#[cfg(target_os = "macos")]
pub mod voice_isolator_live;
#[cfg(target_os = "macos")]
pub use kokoro::KokoroRunner;
pub use music3::{DispatchStat, Music3Runner};

/// Core ML pipelines (Parakeet, EmbeddingGemma2, Unlimited OCR).
#[cfg(target_os = "macos")]
pub mod coreml;
/// Process-wide exclusion shared by text, image and audio hosts.
pub mod heavy;
#[cfg(target_os = "macos")]
pub mod native_audio;
/// Unlimited-OCR-2 on Metal: a whole document read.
#[cfg(target_os = "macos")]
pub mod unlimited_ocr2_reader;
