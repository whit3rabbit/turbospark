//! `tslab`: the evaluator behind kernel and method experiments.
//!
//! Every decision in this repo about a kernel arm (Steel against scalar
//! prefill, the MMA8 verify tile, the routed batch, the ANE split, slot counts,
//! residency) used to be measured by a one-off script that re-implemented arm
//! rotation, host checks, provenance and stats. This crate is the one copy:
//!
//! - `tslab profile`: per-family prefill and decode phase breakdown.
//! - `tslab ab`: interleaved fresh-process A/B with a statistical verdict and
//!   quality and memory gates.
//! - `tslab kernel`: microbenches at shapes derived from the install's
//!   `ArchConfig`, with c(M) fits.
//! - `tslab ane-plan`: where Core ML would place a program.
//! - `tslab tree-replay`: whether a tree verify would accept more than the
//!   chain at equal rows, for an install's MTP or DFlash2 drafter.
//! - `tslab pinned`: the verified kernel settings pinned from the compared
//!   engines (`crates/lab/pinned/`), listable and inspectable.
//! - `tslab run-experiment`: the fixed evaluator an autoresearch loop calls
//!   (`program.md` beside this crate is that loop's instructions).
//!
//! The orchestrator decides; `tslab-worker` only measures, one fresh process
//! per run, so process-cached knobs (`OnceLock` env reads) are safe by
//! construction. Results go to an append-only ledger (`ledger.rs`).
//!
//! The portable half (stats, ledger, spec, knob table, gates) builds on every
//! host so its tests run anywhere. Everything that touches a model, a Metal
//! device or `pmset` is macOS-only.

// The Music 3 corpus (`kernel/music3_grid.rs`) is included by path from
// crates/gpu/examples, which names the crate `turbospark_gpu`.
#[cfg(target_os = "macos")]
extern crate gpu as turbospark_gpu;

pub mod args;
pub mod atomic;
pub mod audio_kind;
pub mod bench;
pub mod census;
pub mod dash;
pub mod export;
pub mod family_profile;
pub mod fit;
pub mod gates;
pub mod golden;
pub mod inventory;
pub mod kl_stats;
pub mod knobs;
pub mod ledger;
pub mod lock;
pub mod logit_trace;
pub mod moe_cache_replay;
pub mod out;
pub mod paths;
pub mod pinned;
pub mod projection;
pub mod report_md;
pub mod round_cost;
pub mod schema;
pub mod series;
pub mod serve_bench;
pub mod spec;
pub mod stats;
pub mod viz;
pub mod workload;

#[cfg(target_os = "macos")]
pub mod ane;
#[cfg(target_os = "macos")]
pub mod checks;
#[cfg(target_os = "macos")]
pub mod cli;
#[cfg(target_os = "macos")]
pub mod depth_replay;
#[cfg(target_os = "macos")]
pub mod energy;
#[cfg(target_os = "macos")]
pub mod experiment;
#[cfg(target_os = "macos")]
pub mod families;
#[cfg(target_os = "macos")]
pub mod functional;
#[cfg(target_os = "macos")]
pub mod gpu_pstate;
#[cfg(target_os = "macos")]
pub mod host;
#[cfg(target_os = "macos")]
pub mod hybrid_replay;
#[cfg(target_os = "macos")]
pub mod image_stage;
#[cfg(target_os = "macos")]
pub mod integrity;
#[cfg(target_os = "macos")]
pub mod kernel;
#[cfg(target_os = "macos")]
pub mod orchestrate;
#[cfg(target_os = "macos")]
pub mod phases;
#[cfg(target_os = "macos")]
pub mod provenance;
#[cfg(target_os = "macos")]
pub mod report;
#[cfg(target_os = "macos")]
pub mod sweep;
#[cfg(target_os = "macos")]
pub mod trace;
#[cfg(target_os = "macos")]
pub mod tree_replay;
#[cfg(target_os = "macos")]
pub mod worker;
#[cfg(target_os = "macos")]
pub mod worker_audio;
#[cfg(target_os = "macos")]
pub mod workflow;
#[cfg(target_os = "macos")]
pub mod xengine;
