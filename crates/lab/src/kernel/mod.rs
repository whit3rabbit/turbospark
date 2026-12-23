//! `tslab kernel`: microbenches at the install's own shapes.
//!
//! Each bench takes its shapes from the install (the `ArchConfig` in a text
//! install's manifest, the `config.json` of an audio one), so the same
//! command answers "which arm wins at which M" for any family without
//! editing constants. A bench implements [`KernelBench`] and returns a
//! [`BenchResult`]; this module ledgers it as `kernel_curve`, prints it, and
//! puts it in the `--json` envelope, so a new bench needs no reader code.
//!
//! Benches run in this process (no worker): they touch no model weights, and
//! one Metal context serves every arm. The machine lock and host guard still
//! apply, because a GPU microbench is as sensitive to a neighbour as a model
//! run is. The lab's own knob overlay does not reach a bench (it calls the
//! kernels directly), but env reads inside the gpu crate, such as
//! `TURBOSPARK_ATTN_DECODE_KERNEL`, still apply to the process.

pub mod ane_handoff;
pub mod ane_matmul;
pub mod attn_decode;
pub mod gdn_delta;
pub mod gdn_trajectory;
pub mod int4_matmul;
pub mod int8_matmul;
pub mod moe_kquant;
pub mod moe_routed;
pub mod music3_grid;
pub mod qkv_concurrent;
pub mod qsa_indexer;
pub mod routes;
pub mod rows_attn;
pub mod support;
pub mod tile_pin;
pub mod verify_ladder;
pub mod vision_encode;
pub mod whisper_linear;

pub use crate::fit;

use std::path::PathBuf;

use serde_json::{json, Value};

use crate::args::Args;
use crate::bench::{print_result, BenchResult};
use crate::host::{eligibility, HostMonitor};
use crate::ledger::Ledger;
use crate::lock::MachineLock;
use crate::paths::{experiment_dir, lab_dir};

pub(crate) fn parse_list<T: std::str::FromStr>(s: &str, what: &str) -> Result<Vec<T>, String> {
    s.split(',')
        .map(|v| v.trim().parse().map_err(|_| format!("{what} {v:?}")))
        .collect()
}

/// What a bench measures against: the install it was pointed at.
pub struct Subject {
    pub dir: PathBuf,
    /// `ModelFamily::as_str` for a text install, `config.json` `model_type`
    /// for an audio one.
    pub family: String,
    pub arch: Option<model_io::ArchConfig>,
    /// An audio install's parsed `config.json`.
    pub audio_config: Option<Value>,
    /// The resident index's matmul shapes, or why it could not be read.
    pub inventory: Result<Vec<crate::inventory::Shape>, String>,
}

/// One matmul shape a bench should time: the install's own tensors that
/// share it (`roles`, `count`), or the config-derived fallback.
#[derive(Debug, Clone, PartialEq)]
pub struct MatShape {
    pub rows: usize,
    pub cols: usize,
    pub roles: Vec<String>,
    /// Tensors of this shape one decode token runs (0 when unknown).
    pub count: usize,
}

impl MatShape {
    pub fn case(&self, source: &str) -> Case {
        Case {
            label: format!("{}x{}", self.rows, self.cols),
            params: json!({"rows": self.rows, "cols": self.cols, "roles": self.roles,
                           "count": self.count, "shape_source": source}),
        }
    }
}

/// The install's matmul shapes of one resident dtype, from the resident
/// index when it reads, else from `fallback`. Embedding tables are lookups,
/// not matmuls, unless the head is tied to them. Widths the resident kernels
/// cannot take (not a multiple of 64) are dropped.
pub fn matmul_shapes(
    subject: &Subject,
    dtype: u8,
    fallback: impl FnOnce() -> Vec<(usize, usize)>,
) -> (Vec<MatShape>, &'static str) {
    let tied = subject.arch.as_ref().is_some_and(|a| a.tie_word_embeddings);
    let (mut out, source) = match &subject.inventory {
        Ok(inv) => (
            inv.iter()
                .filter(|s| s.dtype == dtype)
                .filter_map(|s| {
                    let roles: Vec<String> = s
                        .roles
                        .iter()
                        .filter(|r| tied || !r.contains("embed_tokens"))
                        .cloned()
                        .collect();
                    // A shape shared by the embedding and the head keeps the
                    // head: one GEMV per token, not two.
                    let embeds = s.roles.len() - roles.len();
                    (!roles.is_empty()).then(|| MatShape {
                        rows: s.rows,
                        cols: s.cols,
                        count: s.count.saturating_sub(embeds).max(1),
                        roles,
                    })
                })
                .collect::<Vec<_>>(),
            "resident_index",
        ),
        Err(_) => (
            fallback()
                .into_iter()
                .map(|(rows, cols)| MatShape {
                    rows,
                    cols,
                    roles: Vec::new(),
                    count: 0,
                })
                .collect(),
            "arch_config",
        ),
    };
    out.retain(|s| s.rows > 0 && s.cols > 0 && s.cols % 64 == 0);
    out.sort_by_key(|s| (s.rows, s.cols));
    out.dedup_by_key(|s| (s.rows, s.cols));
    (out, source)
}

impl Subject {
    /// The install at `model`, or, for `shape:<family>`, that family's
    /// baseline architecture with no install behind it. A kernel bench reads
    /// no weights, so it can run where the model is not installed; a bench
    /// that needs the files fails on the missing directory.
    pub fn open(model: &str) -> Result<Self, String> {
        if let Some(name) = model.strip_prefix("shape:") {
            let family = model_io::ModelFamily::parse(name)
                .ok_or_else(|| format!("--model shape:{name}: unknown family"))?;
            let mut arch = model_io::known_architecture(family);
            arch.family = family;
            return Ok(Self {
                dir: PathBuf::from(model),
                family: family.as_str().to_string(),
                arch: Some(arch),
                audio_config: None,
                inventory: Err("a shape subject has no install".into()),
            });
        }
        let dir = catalog::resolve_model_arg(model);
        if dir.join("manifest.json").is_file() {
            let arch = repack::peek_manifest_arch(&dir)?;
            return Ok(Self {
                family: arch.family.as_str().to_string(),
                arch: Some(arch),
                audio_config: None,
                inventory: crate::inventory::load(&dir),
                dir,
            });
        }
        let config = dir.join("config.json");
        let text = std::fs::read_to_string(&config).map_err(|e| {
            format!(
                "{}: neither a text install (manifest.json) nor an audio one (config.json): {e}",
                dir.display()
            )
        })?;
        let cfg: Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", config.display()))?;
        Ok(Self {
            family: crate::audio_kind::model_type(&cfg).unwrap_or_else(|| "unknown_audio".into()),
            arch: None,
            audio_config: Some(cfg),
            inventory: Err("an audio install has no resident index".into()),
            dir,
        })
    }

    pub fn arch(&self) -> Result<&model_io::ArchConfig, String> {
        self.arch
            .as_ref()
            .ok_or_else(|| format!("{} is not a text install", self.family))
    }
}

/// One case a bench runs: a label unique within the bench for this install,
/// and the bench's own parameters for it.
#[derive(Debug, Clone)]
pub struct Case {
    pub label: String,
    pub params: Value,
}

#[derive(Debug, Clone)]
pub struct BenchOpts {
    /// The M (row) sweep for row-shaped benches.
    pub rows: Vec<usize>,
    /// The KV-length sweep for attention benches.
    pub contexts: Vec<u32>,
    /// Measured repetitions after the discarded first one.
    pub reps: usize,
    /// Record the FNV-1a of each point's output bits.
    pub hash: bool,
    /// `verify_ladder`: an experiment whose speculative runs supply measured
    /// verify ms per round.
    pub verify_from: Option<String>,
    /// `ane_matmul`: the directory of Core ML sweep programs
    /// (`gen_ane_sweep_programs.py`), `--programs`.
    pub ane_programs: Option<PathBuf>,
    /// `ane_handoff`: the ANE prefill program directory (else the runtime's
    /// search list).
    pub ane_dir: Option<PathBuf>,
    /// `ane_handoff`: spinner threads for the contended points (0: quiet
    /// points only).
    pub contend: usize,
    /// The one case label the command runs, `--case`.
    pub case: Option<String>,
    /// `vision_encode`: a tower-only `.gturbo-vision` sidecar to attach to a
    /// text-only trunk, `--vision-sidecar`.
    pub vision_sidecar: Option<PathBuf>,
}

impl Default for BenchOpts {
    /// The command line's defaults.
    fn default() -> Self {
        Self {
            rows: vec![1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
            contexts: vec![512, 2048, 8192, 16384, 32768],
            reps: 5,
            hash: false,
            verify_from: None,
            ane_programs: None,
            ane_dir: None,
            contend: 0,
            case: None,
            vision_sidecar: None,
        }
    }
}

pub trait KernelBench: Sync {
    fn name(&self) -> &'static str;
    /// One line for `tslab kernel --list`.
    fn describe(&self) -> &'static str;
    /// The bench's own command-line values (`--<name> VALUE`). A given one
    /// reaches the bench as the string `case.params[name]`.
    fn flags(&self) -> &'static [&'static str] {
        &[]
    }
    /// The cases this bench runs on `subject`, or why it cannot run there.
    /// An `Err` is a coverage answer ("no MLA kernel"), not a failure.
    fn cases(&self, subject: &Subject, opts: &BenchOpts) -> Result<Vec<Case>, String>;
    fn run(
        &self,
        context: &mut gpu::MetalContext,
        subject: &Subject,
        case: &Case,
        opts: &BenchOpts,
    ) -> Result<BenchResult, String>;
}

/// Every bench, in the order `--bench all` runs them.
pub fn registry() -> Vec<&'static dyn KernelBench> {
    vec![
        &int4_matmul::Int4Matmul,
        &int8_matmul::Int8Matmul,
        &attn_decode::AttnDecode,
        &attn_decode::AttnDecodeGemma4,
        &attn_decode::AttnDecodeQwen4,
        &gdn_delta::GdnDelta,
        &gdn_trajectory::GdnTrajectory,
        &rows_attn::RowsAttn,
        &moe_routed::MoeRouted,
        &moe_kquant::MoeKquant,
        &qkv_concurrent::QkvConcurrent,
        &qsa_indexer::QsaIndexer,
        &verify_ladder::VerifyLadder,
        &music3_grid::Music3Grid,
        &whisper_linear::WhisperLinear,
        &ane_matmul::AneMatmul,
        &ane_handoff::AneHandoff,
        &vision_encode::VisionEncode,
    ]
}

/// The arm labels a registered bench emits, for the benches whose arms are a
/// fixed list. `knobs::LANES` names arms by label, and `tests/knob_registry.rs`
/// holds those names to this list so a renamed arm cannot leave a lane
/// pointing at nothing.
pub fn arm_labels(bench: &str) -> Option<Vec<String>> {
    match bench {
        "int4_matmul" => Some(int4_matmul::ARMS.iter().map(|a| a.label()).collect()),
        "int8_matmul" => Some(int8_matmul::ARMS.iter().map(|a| a.to_string()).collect()),
        "attn_decode" | "attn_decode_gemma4" | "attn_decode_qwen4" => {
            Some(attn_decode::ARMS.iter().map(|a| a.to_string()).collect())
        }
        "gdn_delta" => Some(gdn_delta::ARMS.iter().map(|a| a.to_string()).collect()),
        "moe_routed" => Some(moe_routed::ARMS.iter().map(|a| a.to_string()).collect()),
        "moe_kquant" => Some(moe_kquant::ARMS.iter().map(|a| a.to_string()).collect()),
        "qkv_concurrent" => Some(qkv_concurrent::ARMS.iter().map(|a| a.to_string()).collect()),
        "qsa_indexer" => Some(qsa_indexer::ARMS.iter().map(|a| a.to_string()).collect()),
        _ => None,
    }
}

pub fn by_name(name: &str) -> Option<&'static dyn KernelBench> {
    registry().into_iter().find(|b| b.name() == name)
}

/// Which benches apply to `subject`, and why the others do not.
pub fn coverage(subject: &Subject) -> Vec<(String, Result<usize, String>)> {
    registry()
        .into_iter()
        .map(|b| {
            (
                b.name().to_string(),
                b.cases(subject, &BenchOpts::default()).map(|c| c.len()),
            )
        })
        .collect()
}

/// Run one case, and refuse its numbers if a command buffer on `context`
/// did not finish: the waits return normally on an aborted one. A bench on
/// its own context checks for itself (`music3_grid`'s waits are checked,
/// `vision_encode` goes through the runtime's).
fn run_case(
    bench: &dyn KernelBench,
    context: &mut gpu::MetalContext,
    subject: &Subject,
    case: &Case,
    opts: &BenchOpts,
) -> Result<BenchResult, String> {
    let result = bench.run(context, subject, case, opts)?;
    match context.fault() {
        Some(fault) => Err(format!("{} {}: {fault}", bench.name(), case.label)),
        None => Ok(result),
    }
}

pub fn kernel_cmd(mut args: Args) -> Result<(), String> {
    if args.flag("--list") {
        args.finish()?;
        for b in registry() {
            crate::say!("{:<16} {}", b.name(), b.describe());
        }
        return Ok(());
    }
    let model = args.required("--model")?;
    let experiment = args
        .take("--experiment")?
        .unwrap_or_else(|| "kernel".into());
    let bench = args.take("--bench")?.unwrap_or_else(|| "all".into());
    let rows: Vec<usize> = parse_list(
        &args
            .take("--rows")?
            .unwrap_or_else(|| "1,2,4,8,16,32,64,128,256,512".into()),
        "rows",
    )?;
    let contexts: Vec<u32> = parse_list(
        &args
            .take("--contexts")?
            .unwrap_or_else(|| "512,2048,8192,16384,32768".into()),
        "context",
    )?;
    let reps: usize = args.parsed("--reps", 5)?;
    let hash = args.flag("--hash");
    let verify_from = args.take("--verify-from")?;
    let ane_programs = args.take("--programs")?.map(PathBuf::from);
    let ane_dir = args.take("--ane-dir")?.map(PathBuf::from);
    let contend: usize = args.parsed("--contend", 0)?;
    let vision_sidecar = args.take("--vision-sidecar")?.map(PathBuf::from);
    // Bench-owned values, each taken only by the benches that declare it.
    let mut extra: Vec<(&'static str, String)> = Vec::new();
    for name in registry().iter().flat_map(|b| b.flags()) {
        if let Some(v) = args.take(&format!("--{name}"))? {
            extra.push((name, v));
        }
    }
    // `--shape RxC` predates `--case`; both select one case label.
    let only_case = match (args.take("--case")?, args.take("--shape")?) {
        (Some(c), _) | (None, Some(c)) => Some(c),
        (None, None) => None,
    };
    let rules = crate::cli::host_rules_from(&mut args)?;
    args.finish()?;
    if rows.contains(&0) || reps == 0 {
        return Err("rows and reps must be positive".into());
    }
    let benches: Vec<&dyn KernelBench> = if bench == "all" {
        registry()
    } else {
        bench
            .split(',')
            .map(|n| {
                by_name(n).ok_or_else(|| {
                    let names: Vec<_> = registry().iter().map(|b| b.name()).collect();
                    format!("--bench {n:?}: one of {} or all", names.join(", "))
                })
            })
            .collect::<Result<_, _>>()?
    };
    for (name, _) in &extra {
        if !benches.iter().any(|b| b.flags().contains(name)) {
            return Err(format!("--{name}: no selected bench takes it"));
        }
    }
    let opts = BenchOpts {
        rows,
        contexts,
        reps,
        hash,
        verify_from,
        ane_programs,
        ane_dir,
        contend,
        case: only_case,
        vision_sidecar,
    };

    let subject = Subject::open(&model)?;
    let lab = lab_dir();
    let _lock = MachineLock::acquire(&lab, &format!("tslab kernel {experiment}"))?;
    let ledger = Ledger::open(&experiment_dir(&lab, &experiment)?)?;
    let mut context = gpu::MetalContext::new().map_err(|e| e.to_string())?;
    let provenance = crate::provenance::collect();
    let mut monitor = HostMonitor::new();
    // Modeled energy per case (IOReport, whole machine). A host without the
    // counters runs without the column.
    let meter = match crate::energy::EnergyMeter::open() {
        Ok(m) => Some(m),
        Err(reason) => {
            eprintln!("tslab kernel: no energy meter ({reason})");
            None
        }
    };
    eprintln!(
        "tslab kernel: {} ({}), ledger {}",
        subject.dir.display(),
        subject.family,
        ledger.path().display()
    );

    let record = |result: &BenchResult,
                  samples: Vec<crate::host::HostSample>,
                  energy: Option<crate::energy::EnergyDelta>| {
        let (eligible, reasons) = eligibility(&samples, &rules);
        if !eligible {
            crate::say!("  DIRTY: {}", reasons.join("; "));
        }
        if let Some(e) = &energy {
            crate::say!(
                "  energy over the case: {:.2} J (gpu {:.2}, ane {:.2}, cpu {:.2}; modeled whole machine)",
                e.total_j,
                e.by_block.get("gpu").copied().unwrap_or(0.0),
                e.by_block.get("ane").copied().unwrap_or(0.0),
                e.by_block.get("cpu").copied().unwrap_or(0.0)
            );
        }
        ledger.append(
            "kernel_curve",
            json!({"model": subject.dir.display().to_string(), "family": subject.family,
                   "bench": result.bench, "case": result.case, "hashed": opts.hash,
                   "eligible": eligible, "reasons": reasons, "result": result,
                   "exactness_hints": crate::bench::exactness_hints(result),
                   "energy": energy, "provenance": provenance}),
        )
    };

    let mut ran = 0;
    for b in benches {
        let cases = match b.cases(&subject, &opts) {
            Ok(c) => c,
            Err(why) => {
                crate::say!("{}: not run on {}: {why}", b.name(), subject.family);
                continue;
            }
        };
        for mut case in cases {
            if opts.case.as_deref().is_some_and(|c| c != case.label) {
                continue;
            }
            for (name, value) in &extra {
                if b.flags().contains(name) {
                    case.params[*name] = json!(value);
                }
            }
            let before = monitor.sample(None);
            let e0 = meter.as_ref().and_then(|m| m.read().ok());
            let result = run_case(b, &mut context, &subject, &case, &opts)?;
            let e1 = meter.as_ref().and_then(|m| m.read().ok());
            let after = monitor.sample(None);
            let energy = match (e0, e1) {
                (Some(a), Some(b)) => crate::energy::delta(&a, &b),
                _ => None,
            };
            print_result(&result);
            let eligible_samples = vec![before, after];
            // The tower bench's per-page stage table rides beside its curve.
            if let Some(payload) = vision_encode::ledger_payload(&result) {
                let (eligible, reasons) = eligibility(&eligible_samples, &rules);
                ledger.append(
                    "vision_encode",
                    json!({"model": subject.dir.display().to_string(), "family": subject.family,
                           "eligible": eligible, "reasons": reasons, "hashed": opts.hash,
                           "vision": payload, "provenance": provenance}),
                )?;
            }
            record(&result, eligible_samples, energy)?;
            ran += 1;
        }
    }
    if ran == 0 {
        return Err(format!(
            "no bench case ran on {} (see the reasons above, or check --case)",
            subject.family
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_case_with_an_unfinished_command_buffer_is_an_error() {
        let mut context = gpu::MetalContext::new().expect("Metal device");
        let subject = Subject::open("shape:llama").unwrap();
        let case = MatShape {
            rows: 256,
            cols: 1024,
            roles: Vec::new(),
            count: 0,
        }
        .case("test");
        let opts = BenchOpts {
            rows: vec![1],
            reps: 1,
            ..BenchOpts::default()
        };
        let bench = &int4_matmul::Int4Matmul;
        run_case(bench, &mut context, &subject, &case, &opts).expect("a sound case");
        context.inject_fault_after(1);
        let e = run_case(bench, &mut context, &subject, &case, &opts).unwrap_err();
        assert!(e.contains("int4_matmul") && e.contains("256x1024"), "{e}");
    }
}
