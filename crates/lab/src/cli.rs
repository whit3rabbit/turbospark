//! `tslab` subcommands.

use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::{json, Value};

use crate::args::{parse_arm, parse_env, parse_prompt, parse_residency, parse_slots, Args};
use crate::host::HostRules;
use crate::lock::MachineLock;
use crate::orchestrate::{run_ab, Outcome, Session};
use crate::paths::lab_dir;
use crate::report;
use crate::schema::{CmdOutput, Envelope, RecordRef};
use crate::stats;
use crate::workload::{Arm, Metric, OpenParams, PromptSource, Workload};

const USAGE: &str = "\
tslab: the evaluator for kernel and method experiments (macOS).

  tslab profile --model M [workload] [--slots auto,16,32] [--residency streamed,mapped]
                [--arm NAME[@SLOTS/RESIDENCY][:KEY=V,...]]... [--env KEY=V]... [--rounds 3] [--experiment NAME]
                [--dispatch-probe 0,4,8,16 | --standin attn,mlp,gdn]   (L1 / L4: their own arms, need --decode)
  tslab ab      --model M [workload] --baseline NAME[:KEY=V,...] --candidate NAME[:KEY=V,...]
                [--null] [--metric prefill_tok_s|decode_tok_s|prefill_s|peak_bytes|followup_ttft_s|audio_run_s|rtf]
                [--min-effect 0.02] [--pairs 3] [--max-pairs 6] [--noninferior 0.02] [--experiment NAME]
                (arm modifiers: ~mtp:2, ~hog:N, ~ballast:GIB, ~cold)
  tslab sweep   --model M (--sweep ID|all [--dir DIR] | --sweep-file F | --baseline A --candidate B [--candidate C]...)
                [workload] [--metric M] [--min-effect 0.02] [--pairs 3] [--max-pairs 6] [--fail-on-loss] [--gate] [--enforce-memory] [--guard METRIC[:0.02]] [--experiment NAME]
                (every candidate against the one baseline, each a paired A/B; profile sweeps from `tslab family`)
  tslab gate    --spec SPEC.json [--base REV] [--decode-trace] [--noise-arms]
                (loads the model: takes minutes. A spec that decodes is also gated on a
                 teacher-forced decode trace; --decode-trace forces one)
  tslab run-experiment --spec SPEC.json [--base REV]
  tslab confirm --spec SPEC.json [--base REV]
  tslab kernel  --model M [--bench NAME[,NAME]|all] [--rows 1,2,4,...] [--contexts 512,...]
                [--case LABEL] [--reps 5] [--hash] [--verify-from EXP] [--experiment NAME]
                [--ane-dir DIR] [--contend N]      (ane_handoff, built with ane-prefill)
                [--vision-sidecar DIR]             (vision_encode on a text-only trunk)
  tslab kernel  --list                             (the registered benches)
  tslab hash-diff --experiment A --against B      (exit 3 when any hashed output changed,
                 4 when points of A have no counterpart in B)
  tslab project --knob NAME|--bench B --default ARM --mode ARM
                --curves EXP | --default-from A --mode-from B      (kernel_curve experiments)
                [--x 1] [--shapes LABEL,...] [--min-rows N] [--counts LABEL=N,...] [--scale S] [--dispatches N --us-per-dispatch X | --probe-from EXP]
                --base-ms X | --base-from EXP[:ARM] [--base-metric decode_tok_s|prefill_tok_s]
                | --round-from EXP --width W [--round-source DRAFTER] [--flags L] [--kv N] [--phase verify]
                [--floor-from EXP] [--share-from EXP --block gdn|mlp|attn] [--experiment NAME]
                (price a kernel mode from curves before any model run; no GPU work)
  tslab calibrate --projection EXP[:ID] (--verdict EXP[:ID] | --measured X --source TEXT)
                [--metric decode_tok_s] [--invert] [--experiment NAME]   |   --all
                (join a projection to the verdict that followed; --all lists every miss and the bias)
  tslab tree-replay --model M --drafter mtp|dflash [--prompt ...]... [--generate 512]
                [--depth 8|7] [--blocks 2,4,DEPTH] [--serve-block 2] [--top-k 4] [--slots 16] [--experiment NAME]
  tslab xengine-kl --model M --gguf FILE.gguf [--llama-cpp LLAMA_SRC] [--install-env KEY] [--experiment NAME]
                (this port against llama.cpp on the same GGUF: logit_dump, then scripts/kld_llamacpp.py
                 with llama.cpp's shape and backend floors; --llama-cpp names a source build for a
                 family the Homebrew bottle predates, such as Inkling 2)
  tslab ane-plan --path PROGRAM.mlpackage|MANIFEST_DIR [--units ane|all|gpu|cpu] [--function NAME]
  tslab expert-census --model M [workload] [host] [--experiment NAME]
                (one router capture run, then how experts repeat within batches, the union per
                 batch against slot counts, and the routed sub-batch replay; a MoE install)
  tslab moe-cache-replay (--capture PATH [--capture PATH]... | --from-experiment EXP | --model M [--routes uniform|zipf:<s>])
                [--slots 16,32,64,96] [--budget-gib G,...] [--policies P,...] [--verify-widths 2,4,8]
                [--skip N[,N...]]  (prompt tokens that fill the cache uncounted, one per capture)
                [--prefill-tokens 512] [--decode-tokens 128] [--layer-skew 0.0] [--expert-bytes N]
                [--experiment NAME]  (offline CPU replay: per-layer and global policies, the optimum, verify sharing)
  tslab chain-capture --model M [--prompt ...]... [--tokens 512] [--depth 8] [--experiment NAME]
  tslab depth-replay [--experiment NAME] [--costs flag_off,flag_on,ledger:EXP[@FLAGS][~SOURCE][#KV]] [--tokens 512] [--top 10]
  tslab hybrid-replay [--experiment NAME] [--costs flag_on,ledger:EXP[@FLAGS][~SOURCE][#KV]] [--tokens 512]
                [--ngram 4] [--lookup-draft 8] [--tuned 3,1,1,2] [--cap 7]
                (prompt lookup over the MTP chain, replayed on a chain capture that kept its ids)
  tslab ledger  --experiment NAME [--kind run|verdict|...]
  tslab trace   --model M [workload] [--arm NAME[:KEY=V,...]] [--record-s 10] [--experiment NAME]
                (Metal System Trace of the arm's measured work; never quotable)
  tslab workflow NAME|--plan PLAN.json [--model M] [--experiment E] [--var KEY=V]...
                [--step ID] [--from ID] [--resume RUN] [--dry-run]   (--list, --print NAME)
  tslab capabilities --model M                    (what tslab can measure on this install, tags, what to set first)
  tslab family  [--model M | --family F] [--findings] [--sweeps] [--dir DIR]
                (the family profile: recommended settings, sweeps, findings with provenance, open questions)
  tslab inventory --model M                       (the install's weight shapes by dtype)
  tslab pinned  [--repo kapitsa|omlx|mlx-serve|inferrax] [--class C] [--id ID] [--dir PATH]
                (the verified kernel settings pinned from the compared engines)
  tslab knobs
  tslab export  --experiment A[,B]|--all [--kind K[,K]] [--format jsonl|json|csv] [--redact-paths]
                [--out PATH [--force]]            (ledgers as tslab/1 series)
  tslab report  --experiment A[,B]|--all --html OUT.html [--title T] [--kind K] [--redact-paths] [--force]
  tslab sanity  --model M [--file golden.json] [--arm SPEC] [--decode 512] [--tools] [--needle all|4096,16384]
                [--candidate SPEC]                 (exact golden answers, tool calls, needle grid; exit 1 on a miss,
                 or with --candidate on any case it loses against --arm)
  tslab noise   --model M [--runs 5] [--arm SPEC] [--prompt ...] [--decode 128]  (run-to-run output spread)
  tslab floor   --model M [--arm SPEC]             (the arm against itself, kept per family; gate prints the margin)
  tslab quant-ab --ref M --base M --cand M [--cand M]   (installs on one reference's ids: no worse KL at no more bytes)
  tslab launch-count --model M [--arm SPEC]... [--decode 32] [--us-per-dispatch X]  (unquotable)
  tslab idle-gap --model M [--arm SPEC]            (does a 0.5-8 s idle gap cost the next token?)
  tslab spec-rounds --model M --arm NAME~mtp:4 [--synth-len 1.5,2,3] [--decode 256]
                (per round verify time by run age, expert reads per committed token, and costs at a
                 forced acceptance; synthetic output is wrong by design)
  tslab image-stage --model INSTALL --fixtures DIR [--against EXPERIMENT]
                (each image denoise step from the reference's latent; exit 3 when a step's bits changed)
  tslab anchor  --model M --file anchors.json [--update]   (greedy digests per family and toolchain; exit 3 on change)
  tslab release-gate --base-worker PATH --model M... [--declared FILE] [--metric decode_tok_s] [--pairs 3]
  tslab type1   [--trials 20000]                   (false WIN and LOSS rates from stored null calibrations)
  tslab serve-bench (--server URL [--pid P] | --server-bin PATH --model M) [--sizes short,4k,16k] [--seeds 3]
                [--max-tokens 512] [--burst 4] [--arrival closed|periodic|poisson --rate R] [--slo-first-output-s S]
  tslab soak    (same target flags) [--duration 3600] [--concurrency 3] [--disconnect-pct 10] [--stall-s 180]
  tslab schema                                     (the JSON Schema of everything tslab writes)
  tslab serve   [--port 7878] [--bind 127.0.0.1] [--lab DIR] [--open]
                (read-only dashboard over every ledger: experiments, compare, verdicts, sweeps,
                 families, and a JSON API under /api; never takes the machine lock)

workload: [--prompt protocol:ID|messages:PATH|text:PATH|corpus:N|chat:PATH]... [--decode N]
          [--chunk N|off] [--context N]
          or, for an audio install: --audio-job JOB.json (see workloads/audio/)
host:     [--max-foreign-cpu 150] [--max-single-cpu 90] [--allow-battery]
          [--max-compressions N] [--max-swap-growth-mib N] [--require-full-power] [--require-normal-pressure]
          [--timeout-min 60] [--quiet-wait-min 5] [--min-free-gb 10]
          (--quiet-wait-min 0 measures on a busy host; --min-free-gb 0 skips the disk check)

--base REV: the commit the experiment's diff is checked against (default: main).
  An experiment tree that merges in the lab itself needs --base <that merge commit>.
exit codes (run-experiment, confirm): 0 keep, 3 discard, 4 inconclusive (do not revert),
  1 error (an unknown command or a bad flag is an error), 2 no arguments (usage printed;
  --help exits 0).
--json (any command, anywhere on the line): stdout is exactly one tslab/1 envelope
  {schema, command, ok, exit_code, decision?, records, result, warnings, error?};
  tables and progress go to stderr.

Results: $TURBOSPARK_LAB_DIR, else $TURBOSPARK_HOME/lab, else ~/.turbospark/lab.
KEY is a TURBOSPARK_* name or a knob short name (tslab knobs lists them).";

pub fn main() -> i32 {
    let mut argv: Vec<String> = std::env::args().skip(1).collect();
    // `--json` is global: it may sit anywhere on the line.
    let json_out = {
        let before = argv.len();
        argv.retain(|a| a != "--json");
        argv.len() != before
    };
    crate::out::set_json(json_out);
    if argv.is_empty() || argv[0] == "--help" || argv[0] == "-h" {
        crate::say!("{USAGE}");
        return if argv.is_empty() { 2 } else { 0 };
    }
    let cmd = argv.remove(0);
    let result = dispatch(&cmd, Args::new(argv));
    finish(&cmd, result, json_out)
}

/// Print the outcome and return the exit code. Under `--json` stdout gets
/// exactly one envelope; otherwise an error goes to stderr as before.
pub fn finish(cmd: &str, result: Result<CmdOutput, String>, json_out: bool) -> i32 {
    let appended = crate::ledger::take_appended();
    let result = result.map(|mut out| {
        if out.result.is_null() {
            out.result = summarize_appended(&appended);
        }
        out
    });
    let code = match &result {
        Ok(out) => out.code,
        Err(e) => {
            eprintln!("tslab {cmd}: {e}");
            1
        }
    };
    if json_out {
        let refs = appended.into_iter().map(|(r, _)| r).collect();
        let envelope = Envelope::new(cmd, &result, refs);
        match serde_json::to_string(&envelope) {
            Ok(line) => println!("{line}"),
            Err(e) => {
                eprintln!("tslab {cmd}: envelope: {e}");
                return 1;
            }
        }
    }
    code
}

/// Every command `dispatch` knows, which a workflow step may name.
pub const COMMANDS: &[&str] = &[
    "profile",
    "ab",
    "ledger",
    "knobs",
    "pinned",
    "schema",
    "hash-diff",
    "project",
    "calibrate",
    "export",
    "report",
    "inventory",
    "capabilities",
    "family",
    "sweep",
    "serve",
    "trace",
    "gate",
    "run-experiment",
    "confirm",
    "kernel",
    "ane-plan",
    "expert-census",
    "moe-cache-replay",
    "chain-capture",
    "depth-replay",
    "hybrid-replay",
    "tree-replay",
    "xengine-kl",
    "sanity",
    "noise",
    "floor",
    "quant-ab",
    "launch-count",
    "idle-gap",
    "spec-rounds",
    "image-stage",
    "anchor",
    "release-gate",
    "type1",
    "serve-bench",
    "soak",
];

/// Run one command in this process. `tslab workflow` calls this for each
/// step, so a step and the same command typed alone are one code path.
pub fn dispatch(cmd: &str, args: Args) -> Result<CmdOutput, String> {
    let unit = |r: Result<(), String>| r.map(|()| CmdOutput::ok(Value::Null));
    match cmd {
        "profile" => unit(profile(args)),
        "ab" => unit(ab(args)),
        "ledger" => ledger(args),
        "knobs" => knobs_cmd(args),
        "pinned" => pinned_cmd(args),
        "schema" => schema_cmd(args),
        "hash-diff" => hash_diff_cmd(args),
        "project" => crate::projection::project_cmd(args),
        "calibrate" => crate::projection::calibrate_cmd(args),
        "export" => crate::export::export_cmd(args),
        "inventory" => inventory_cmd(args),
        "capabilities" => crate::families::capabilities_cmd(args),
        "family" => crate::families::family_cmd(args),
        "sweep" => crate::sweep::sweep_cmd(args),
        "serve" => crate::dash::serve_cmd(args),
        "trace" => crate::trace::trace_cmd(args),
        "workflow" => crate::workflow::workflow_cmd(args),
        "report" => crate::export::report_cmd(args),
        "gate" => crate::experiment::gate_cmd(args),
        "run-experiment" => crate::experiment::run_experiment_cmd(args),
        "confirm" => crate::experiment::confirm_cmd(args),
        "kernel" => unit(crate::kernel::kernel_cmd(args)),
        "ane-plan" => unit(crate::ane::ane_plan_cmd(args)),
        "expert-census" => unit(crate::census::census_cmd(args)),
        "moe-cache-replay" => crate::moe_cache_replay::moe_cache_replay_cmd(args),
        "chain-capture" => unit(crate::depth_replay::chain_capture_cmd(args)),
        "depth-replay" => unit(crate::depth_replay::depth_replay_cmd(args)),
        "hybrid-replay" => unit(crate::hybrid_replay::hybrid_replay_cmd(args)),
        "tree-replay" => unit(crate::tree_replay::tree_replay_cmd(args)),
        "xengine-kl" => unit(crate::xengine::xengine_kl_cmd(args)),
        "sanity" => crate::checks::sanity_cmd(args),
        "noise" => crate::checks::noise_cmd(args),
        "floor" => crate::checks::floor_cmd(args),
        "quant-ab" => crate::checks::quant_ab_cmd(args),
        "launch-count" => crate::checks::launch_count_cmd(args),
        "idle-gap" => crate::checks::idle_gap_cmd(args),
        "spec-rounds" => crate::checks::spec_rounds_cmd(args),
        "image-stage" => crate::image_stage::image_stage_cmd(args),
        "anchor" => crate::checks::anchor_cmd(args),
        "release-gate" => crate::checks::release_gate_cmd(args),
        "type1" => crate::checks::type1_cmd(args),
        "serve-bench" => crate::serve_bench::serve_bench_cmd(args),
        "soak" => crate::serve_bench::soak_cmd(args),
        other => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
}

/// The default envelope payload: what the command appended, by kind. A run
/// record carries the worker's whole record and host samples, so only its
/// headline fields are repeated here; the ledger has the rest by id.
fn summarize_appended(appended: &[(RecordRef, Value)]) -> Value {
    let mut by_kind: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for (r, rec) in appended {
        let v = if r.kind == "run" {
            json!({"id": rec["id"], "arm": rec["arm"], "round": rec["round"],
                   "warmup": rec["warmup"], "status": rec["status"],
                   "eligible": rec["eligible"], "reasons": rec["reasons"],
                   "totals": rec["totals"], "wall_s": rec["wall_s"]})
        } else {
            rec.clone()
        };
        by_kind.entry(r.kind.clone()).or_default().push(v);
    }
    json!({ "by_kind": by_kind })
}

pub fn workload_from(args: &mut Args) -> Result<Workload, String> {
    let mut prompts: Vec<PromptSource> = args
        .take_all("--prompt")?
        .iter()
        .map(|p| parse_prompt(p))
        .collect::<Result<_, _>>()?;
    // `--audio-job PATH`: an audio install's job as JSON (`AudioJob`, see
    // crates/lab/workloads/audio/). It replaces the text prompts.
    let audio = match args.take("--audio-job")? {
        Some(path) => {
            let text =
                std::fs::read_to_string(&path).map_err(|e| format!("--audio-job {path}: {e}"))?;
            Some(serde_json::from_str(&text).map_err(|e| format!("--audio-job {path}: {e}"))?)
        }
        None => None,
    };
    if audio.is_some() && !prompts.is_empty() {
        return Err("--audio-job replaces --prompt: give one or the other".into());
    }
    if prompts.is_empty() && audio.is_none() {
        prompts.push(PromptSource::Protocol("long-synthesis".into()));
    }
    let prefill_chunk = match args.take("--chunk")?.as_deref() {
        None => Some(128),
        Some("off") => None,
        Some(v) => Some(v.parse().map_err(|_| format!("--chunk {v:?}"))?),
    };
    Ok(Workload {
        prompts,
        decode_tokens: args.parsed("--decode", 0usize)?,
        prefill_chunk,
        max_context: args.parsed("--context", 4096u32)?,
        speculation: None,
        audio,
    })
}

pub fn host_rules_from(args: &mut Args) -> Result<HostRules, String> {
    let d = HostRules::default();
    let quiet_wait_min: f64 = args.parsed("--quiet-wait-min", d.quiet_wait_s / 60.0)?;
    if !quiet_wait_min.is_finite() || quiet_wait_min < 0.0 {
        return Err(format!(
            "--quiet-wait-min {quiet_wait_min}: a number of minutes, 0 or more"
        ));
    }
    Ok(HostRules {
        max_total_cpu_percent: args.parsed("--max-foreign-cpu", d.max_total_cpu_percent)?,
        max_single_cpu_percent: args.parsed("--max-single-cpu", d.max_single_cpu_percent)?,
        sustained_s: d.sustained_s,
        require_ac: !args.flag("--allow-battery"),
        // Minutes on the command line, seconds in the rule.
        quiet_wait_s: 60.0 * quiet_wait_min,
        min_free_gb: args.parsed("--min-free-gb", d.min_free_gb)?,
        max_compressions_delta: opt_parsed(args, "--max-compressions")?,
        max_swap_growth_mib: opt_parsed(args, "--max-swap-growth-mib")?,
        require_full_power: args.flag("--require-full-power"),
        require_normal_pressure: args.flag("--require-normal-pressure"),
    })
}

fn opt_parsed<T: std::str::FromStr>(args: &mut Args, flag: &str) -> Result<Option<T>, String> {
    args.take(flag)?
        .map(|v| v.parse().map_err(|_| format!("{flag}: cannot parse {v:?}")))
        .transpose()
}

fn common_env(args: &mut Args) -> Result<BTreeMap<String, String>, String> {
    args.take_all("--env")?
        .iter()
        .map(|kv| parse_env(kv))
        .collect()
}

pub fn timeout_from(args: &mut Args) -> Result<Duration, String> {
    Ok(Duration::from_secs(
        60 * args.parsed("--timeout-min", 60u64)?,
    ))
}

fn parse_metric(s: &str) -> Result<Metric, String> {
    serde_json::from_value(json!(s)).map_err(|_| format!("metric {s:?}"))
}

fn profile(mut args: Args) -> Result<(), String> {
    let model = args.required("--model")?;
    let experiment = args
        .take("--experiment")?
        .unwrap_or_else(|| "profile".into());
    let workload = workload_from(&mut args)?;
    let rules = host_rules_from(&mut args)?;
    let timeout = timeout_from(&mut args)?;
    let rounds: usize = args.parsed("--rounds", 3)?;
    let common = common_env(&mut args)?;
    let slots: Vec<String> = args
        .take("--slots")?
        .unwrap_or_else(|| "auto".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let residencies: Vec<String> = args
        .take("--residency")?
        .unwrap_or_else(|| "auto".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let custom = args.take_all("--arm")?;
    let probe: Option<Vec<usize>> = args
        .take("--dispatch-probe")?
        .map(|v| crate::kernel::parse_list(&v, "--dispatch-probe"))
        .transpose()?;
    let standin: Option<Vec<String>> = args
        .take("--standin")?
        .map(|v| v.split(',').map(|b| b.trim().to_string()).collect());
    args.finish()?;

    let mut arms = Vec::new();
    let open_one = || -> Result<OpenParams, String> {
        Ok(OpenParams {
            slots: parse_slots(&slots[0])?,
            residency: parse_residency(&residencies[0])?,
        })
    };
    if probe.is_some() || standin.is_some() {
        if !custom.is_empty() || probe.is_some() == standin.is_some() {
            return Err(
                "--dispatch-probe and --standin each build their own arms: give one, without --arm"
                    .into(),
            );
        }
        if workload.decode_tokens < 8 {
            return Err("probe and stand-in arms price decode: give --decode 8 or more".into());
        }
        let open = open_one()?;
        let arm = |name: String, env: Option<(&str, String)>| {
            let mut e = common.clone();
            if let Some((k, v)) = env {
                e.insert(k.to_string(), v);
            }
            Arm {
                name,
                env: e,
                open,
                speculation: None,
                expect_engaged: Vec::new(),
                contention: None,
                ballast_gib: None,
                cold: false,
            }
        };
        if let Some(ns) = &probe {
            for &n in ns {
                // N = 0 is the baseline: the variable unset, not set to 0.
                let env = (n > 0).then(|| ("TURBOSPARK_DISPATCH_PROBE", n.to_string()));
                arms.push(arm(format!("probe{n}"), env));
            }
            if !ns.contains(&0) || ns.len() < 2 {
                return Err(
                    "--dispatch-probe needs 0 and at least one other count, e.g. 0,4,8".into(),
                );
            }
        }
        if let Some(blocks) = &standin {
            arms.push(arm("base".into(), None));
            for b in blocks {
                if !matches!(b.as_str(), "attn" | "mlp" | "gdn") {
                    return Err(format!("--standin {b:?}: attn, mlp or gdn"));
                }
                arms.push(arm(
                    format!("standin_{b}"),
                    Some(("TURBOSPARK_STANDIN", b.clone())),
                ));
            }
        }
    } else if custom.is_empty() {
        for s in &slots {
            for r in &residencies {
                let open = OpenParams {
                    slots: parse_slots(s)?,
                    residency: parse_residency(r)?,
                };
                arms.push(Arm {
                    name: format!("s{s}-{r}"),
                    env: common.clone(),
                    open,
                    speculation: None,
                    expect_engaged: Vec::new(),
                    contention: None,
                    ballast_gib: None,
                    cold: false,
                });
            }
        }
    } else {
        if slots.len() > 1 || residencies.len() > 1 {
            return Err("with --arm, give at most one --slots and one --residency".into());
        }
        let open = OpenParams {
            slots: parse_slots(&slots[0])?,
            residency: parse_residency(&residencies[0])?,
        };
        for a in &custom {
            arms.push(parse_arm(a, open, &common)?);
        }
    }

    let lab = lab_dir();
    let _lock = MachineLock::acquire(&lab, &format!("tslab profile {experiment}"))?;
    let session = Session::new(&lab, &experiment, &model, rules, timeout)?;
    eprintln!(
        "tslab profile: {} arm(s), {} round(s) after a warmup round; ledger {}",
        arms.len(),
        rounds,
        session.ledger.path().display()
    );
    let outcomes = session.run_rounds(&arms, &workload, rounds)?;
    let names: Vec<String> = arms.iter().map(|a| a.name.clone()).collect();
    let summary = report::print_profile(&names, &outcomes);
    session.ledger.append(
        "profile_summary",
        json!({"model": model, "workload": workload, "arms": arms, "summary": summary}),
    )?;
    // Probe and stand-in arms are unquotable by design, which keeps them out
    // of the profile's clean medians. The fits read the runs the host guard
    // passed instead: ok, measured, and no reason but that one.
    let decode_ms = |arm: &str| {
        let tok_s: Vec<f64> = outcomes
            .iter()
            .filter(|o| o.arm == arm && !o.warmup && host_clean(o))
            .filter_map(|o| o.record["totals"]["decode_tok_s"].as_f64())
            .filter(|t| *t > 0.0)
            .collect();
        (!tok_s.is_empty()).then(|| 1e3 / stats::median(&tok_s))
    };
    if let Some(ns) = &probe {
        let layers = crate::kernel::Subject::open(&model)?
            .arch()?
            .num_layers
            .max(1) as usize;
        let rec = dispatch_probe_fit(ns, layers, decode_ms)?;
        crate::say!(
            "  dispatch probe: {:.2} us per chained dispatch (fit over {} arms, {} layers; max residual {:.1}%)",
            rec["us_per_chained_dispatch"].as_f64().unwrap_or(f64::NAN),
            ns.len(),
            layers,
            rec["fit"]["max_rel_residual"].as_f64().unwrap_or(f64::NAN) * 100.0
        );
        session.ledger.append(
            "dispatch_probe",
            json!({"model": model, "workload": workload, "quotable": false, "result": rec,
                   "points": rec["points"], "us_per_chained_dispatch": rec["us_per_chained_dispatch"]}),
        )?;
    }
    if let Some(blocks) = &standin {
        let base = decode_ms("base").ok_or("the base arm has no clean decode reading")?;
        let mut out = serde_json::Map::new();
        for b in blocks {
            let Some(ms) = decode_ms(&format!("standin_{b}")) else {
                crate::say!("  stand-in {b}: no clean decode reading");
                continue;
            };
            let block = base - ms;
            crate::say!(
                "  stand-in {b}: {block:.3} ms per token in place ({:.1}% of {base:.3})",
                100.0 * block / base
            );
            out.insert(
                b.clone(),
                json!({"ms_per_token": block, "share": block / base, "standin_ms": ms}),
            );
        }
        session.ledger.append(
            "standin",
            json!({"model": model, "workload": workload, "quotable": false,
                   "base_ms_per_token": base, "blocks": out}),
        )?;
    }
    Ok(())
}

/// A run the host guard and the worker passed, whose only blemish is an
/// unquotable switch. Measurement hooks need these; verdicts never use them.
pub fn host_clean(o: &Outcome) -> bool {
    o.status == "ok"
        && o.reasons
            .iter()
            .all(|r| r.ends_with("perturbs timing; run is not quotable"))
}

/// Fit decode ms per token against the chained dispatches the probe adds
/// (N per dense layer per token). The slope is the price of one dispatch
/// on the dependency chain (evaluator item L1).
pub fn dispatch_probe_fit(
    ns: &[usize],
    layers: usize,
    decode_ms: impl Fn(&str) -> Option<f64>,
) -> Result<Value, String> {
    let mut points = Vec::new();
    for &n in ns {
        if let Some(ms) = decode_ms(&format!("probe{n}")) {
            points.push(json!({"n": n, "added_dispatches": n * layers, "ms_per_token": ms}));
        }
    }
    let xy: Vec<(f64, f64)> = points
        .iter()
        .map(|p| {
            (
                p["added_dispatches"].as_f64().unwrap(),
                p["ms_per_token"].as_f64().unwrap(),
            )
        })
        .collect();
    let fit = crate::fit::fit_affine(&xy)
        .ok_or("the probe needs clean decode readings at two or more counts")?;
    Ok(json!({"points": points, "layers": layers, "fit": fit,
              "us_per_chained_dispatch": fit.b * 1e3}))
}

/// An install's directory in one spelling, for comparing `--model` values:
/// an alias, a relative path and an absolute one can name the same install.
fn install_dir(model: &str) -> std::path::PathBuf {
    let dir = catalog::resolve_model_arg(model);
    dir.canonicalize().unwrap_or(dir)
}

/// The install a calibration measured: its `model`, or for a record from
/// before that field, the worker records of its pairs.
fn calibrated_install(session: &Session, r: &Value) -> Option<std::path::PathBuf> {
    if let Some(m) = r["model"].as_str() {
        return Some(install_dir(m));
    }
    let ids = r["pairs"].as_array()?.iter().filter_map(Value::as_array);
    ids.flatten().filter_map(Value::as_str).find_map(|id| {
        let path = session.exp_dir.join("runs").join(format!("{id}.json"));
        let record: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
        Some(install_dir(record["model_dir"].as_str()?))
    })
}

/// The latest null calibration for the same install, workload and metric in
/// this experiment: (effect floor, peak-footprint noise in bytes). A record
/// whose install cannot be told is used only when there is nothing better,
/// and says so: ignoring it would lower an old ledger's floor to the default.
pub fn null_floor(
    session: &Session,
    workload: &Workload,
    metric: Metric,
) -> Result<(f64, u64), String> {
    let w = serde_json::to_value(workload).map_err(|e| e.to_string())?;
    let m = serde_json::to_value(metric).map_err(|e| e.to_string())?;
    let want = install_dir(&session.model);
    let read = |r: &Value| {
        (
            r["floor"].as_f64().unwrap_or(0.0),
            r["memory_noise"].as_f64().unwrap_or(0.0) as u64,
        )
    };
    let mut unnamed = None;
    for r in session.ledger.of_kind("null_calibration")?.iter().rev() {
        if r["workload"] != w || r["metric"] != m || !usable_null(r) {
            continue;
        }
        match calibrated_install(session, r) {
            Some(dir) if dir == want => return Ok(read(r)),
            Some(_) => {}
            None if unnamed.is_none() => unnamed = Some(r.clone()),
            None => {}
        }
    }
    let Some(r) = unnamed else {
        return Ok((0.0, 0));
    };
    eprintln!(
        "warning: null calibration {} does not say which install it measured; its floor is used. \
         Run `tslab ab --null` again for {}",
        r["id"].as_str().unwrap_or("?"),
        session.model
    );
    Ok(read(&r))
}

/// A calibration with fewer pairs than a verdict needs measures no spread:
/// one pair has a MAD of zero, which would read as a perfectly quiet host.
pub fn usable_null(record: &Value) -> bool {
    record["improvements"]
        .as_array()
        .is_some_and(|v| v.len() >= stats::MIN_PAIRS)
}

fn median_peak(outcomes: &[&Outcome]) -> Option<f64> {
    let v: Vec<f64> = outcomes
        .iter()
        .filter(|o| o.eligible)
        .filter_map(|o| o.record["peak_footprint_bytes"].as_f64())
        .collect();
    (!v.is_empty()).then(|| stats::median(&v))
}

/// Pairs whose two arms decoded different tokens on any prompt. A speed ratio
/// between them compares different work, and between plain and speculative
/// greedy decode it also means the two did not run the same path.
fn diverged_pairs(pairs: &[(Outcome, Outcome)]) -> usize {
    let digests = |o: &Outcome| -> Vec<Value> {
        o.record["prompts"]
            .as_array()
            .map(|ps| ps.iter().map(|p| p["decode_digest"].clone()).collect())
            .unwrap_or_default()
    };
    pairs
        .iter()
        .filter(|(a, b)| digests(a) != digests(b))
        .count()
}

/// Peak-footprint comparison between the arms' clean runs.
pub fn memory_check(pairs: &[(Outcome, Outcome)], requested: Option<u64>, noise: u64) -> Value {
    let a: Vec<&Outcome> = pairs.iter().map(|p| &p.0).collect();
    let b: Vec<&Outcome> = pairs.iter().map(|p| &p.1).collect();
    match (median_peak(&a), median_peak(&b)) {
        (Some(pa), Some(pb)) => {
            let allowance = crate::gates::memory_allowance(pa as u64, requested, noise) as f64;
            json!({
                "baseline_peak": pa,
                "candidate_peak": pb,
                "growth": pb - pa,
                "allowance": allowance,
                "passed": pb - pa <= allowance,
            })
        }
        _ => json!({"passed": false, "reason": "no clean peak readings"}),
    }
}

fn ab(mut args: Args) -> Result<(), String> {
    let model = args.required("--model")?;
    let experiment = args.take("--experiment")?.unwrap_or_else(|| "ab".into());
    let workload = workload_from(&mut args)?;
    let rules = host_rules_from(&mut args)?;
    let timeout = timeout_from(&mut args)?;
    let common = common_env(&mut args)?;
    let open = OpenParams {
        slots: parse_slots(&args.take("--slots")?.unwrap_or_else(|| "auto".into()))?,
        residency: parse_residency(&args.take("--residency")?.unwrap_or_else(|| "auto".into()))?,
    };
    let null = args.flag("--null");
    let baseline = parse_arm(
        &args
            .take("--baseline")?
            .unwrap_or_else(|| "baseline".into()),
        open,
        &common,
    )?;
    let candidate = if null {
        if args.take("--candidate")?.is_some() {
            return Err("--null runs the baseline against itself; drop --candidate".into());
        }
        Arm {
            name: format!("{}-again", baseline.name),
            ..baseline.clone()
        }
    } else {
        parse_arm(&args.required("--candidate")?, open, &common)?
    };
    let metric = parse_metric(
        &args
            .take("--metric")?
            .unwrap_or_else(|| "prefill_tok_s".into()),
    )?;
    let requested_effect: f64 = args.parsed("--min-effect", stats::MIN_EFFECT_FLOOR)?;
    let min_pairs: usize = args.parsed("--pairs", stats::MIN_PAIRS)?;
    let max_pairs: usize = args.parsed("--max-pairs", 6)?;
    // `--noninferior LIMIT`: also ask "not worse than LIMIT?" (LAB-05).
    let noninferior: Option<f64> = opt_parsed(&mut args, "--noninferior")?;
    args.finish()?;
    if let Some(limit) = noninferior {
        if !(0.0..=stats::MAX_NONINFERIORITY_LIMIT).contains(&limit)
            || min_pairs < stats::NONINFERIORITY_PAIRS
        {
            return Err(format!(
                "--noninferior takes 0..={} and needs --pairs >= {} declared up front",
                stats::MAX_NONINFERIORITY_LIMIT,
                stats::NONINFERIORITY_PAIRS
            ));
        }
    }
    // The command-line form of the spec's one-knob lint (LAB-07).
    let differs = crate::spec::arm_differences(&baseline, &candidate);
    if !null && differs.len() > 1 {
        eprintln!(
            "warning: the arms differ in more than one thing ({}); this A/B cannot attribute a result",
            differs.join(", ")
        );
    }
    if min_pairs < stats::MIN_PAIRS || max_pairs < min_pairs {
        return Err(format!(
            "--pairs must be >= {} and --max-pairs >= --pairs",
            stats::MIN_PAIRS
        ));
    }

    let lab = lab_dir();
    let _lock = MachineLock::acquire(&lab, &format!("tslab ab {experiment}"))?;
    let session = Session::new(&lab, &experiment, &model, rules, timeout)?;
    let (floor, memory_noise) = if null {
        (0.0, 0)
    } else {
        null_floor(&session, &workload, metric)?
    };
    let min_effect = requested_effect.max(floor);
    let baseline_route = session.baseline_route(&baseline, &workload)?;
    eprintln!(
        "tslab ab: {} vs {}, metric {metric:?}, effect floor {:.2}% (null floor {:.2}%)",
        baseline.name,
        candidate.name,
        min_effect.max(stats::MIN_EFFECT_FLOOR) * 100.0,
        floor * 100.0
    );
    let crate::orchestrate::AbRun {
        verdict,
        pairs,
        stopped,
    } = run_ab(
        &session, &baseline, &candidate, &workload, metric, min_effect, min_pairs, max_pairs, None,
    )?;
    let memory = memory_check(&pairs, None, memory_noise);
    let run_ids: Vec<(String, String)> = pairs
        .iter()
        .map(|(a, b)| (a.run_id.clone(), b.run_id.clone()))
        .collect();
    report::print_verdict(
        &format!("{} vs {}", baseline.name, candidate.name),
        &verdict,
    );
    crate::say!("  memory: {memory}");
    let diverged = diverged_pairs(&pairs);
    if diverged > 0 {
        crate::say!(
            "  warning: the arms decoded different text in {diverged} of {} clean pairs",
            pairs.len()
        );
    }
    report::print_buckets(&report::bucket_table(&pairs));
    let not_worse =
        noninferior.map(|limit| stats::decide_noninferior(&verdict.improvements, limit));
    if let Some(r) = &not_worse {
        crate::say!(
            "  non-inferiority: {:?} (one-sided bounds {:+.2}% to {:+.2}%, limit {:.2}%)",
            r.result,
            r.lower * 100.0,
            r.upper * 100.0,
            r.limit * 100.0
        );
    }
    if let Some(why) = &stopped {
        crate::say!("  stopped early: {why}");
    }
    if null && verdict.improvements.len() < stats::MIN_PAIRS {
        crate::say!(
            "  no null floor recorded: {} clean pairs, a calibration needs {}",
            verdict.improvements.len(),
            stats::MIN_PAIRS
        );
    } else if null {
        let floor = stats::null_floor(&verdict.improvements);
        // Twice the identical arms' peak gap is what this host's peak
        // reading cannot resolve.
        let memory_noise = 2.0 * memory["growth"].as_f64().unwrap_or(0.0).abs();
        crate::say!(
            "  null floor for this workload and metric: {:.2}% (2 x MAD); later ab runs of this install in this experiment use it",
            floor * 100.0
        );
        session.ledger.append(
            "null_calibration",
            json!({"model": model, "workload": workload, "metric": metric, "arm": baseline,
                   "improvements": verdict.improvements, "floor": floor,
                   "memory_noise": memory_noise, "pairs": run_ids}),
        )?;
    } else {
        session.ledger.append(
            "verdict",
            json!({"model": model, "workload": workload, "metric": metric,
                   "baseline": baseline, "candidate": candidate, "verdict": verdict,
                   "null_floor": floor, "memory": memory, "pairs": run_ids,
                   "noninferiority": not_worse,
                   "baseline_route": baseline_route,
                   "methodology": crate::orchestrate::methodology(&workload, crate::worker::Mode::Timing),
                   "buckets": report::bucket_table(&pairs)}),
        )?;
    }
    Ok(())
}

fn ledger(mut args: Args) -> Result<CmdOutput, String> {
    let experiment = args.required("--experiment")?;
    let kind = args.take("--kind")?;
    args.finish()?;
    let dir = crate::paths::experiment_dir(&lab_dir(), &experiment)?;
    let ledger = crate::ledger::Ledger::open(&dir)?;
    let mut out = Vec::new();
    for rec in ledger.read_all()? {
        if kind.as_deref().is_some_and(|k| rec["kind"] != k) {
            continue;
        }
        let brief = match rec["kind"].as_str() {
            Some("run") => format!(
                "{} {} round {} {} eligible={} prefill_tok_s={}",
                rec["arm"],
                if rec["warmup"] == true {
                    "warmup"
                } else {
                    "measured"
                },
                rec["round"],
                rec["status"],
                rec["eligible"],
                rec["totals"]["prefill_tok_s"]
            ),
            Some("verdict") => format!(
                "{} vs {}: {} median {}",
                rec["baseline"]["name"],
                rec["candidate"]["name"],
                rec["verdict"]["verdict"],
                rec["verdict"]["median"]
            ),
            Some("kernel_curve") => format!(
                "{} {} eligible={}",
                rec["result"]["bench"].as_str().unwrap_or("?"),
                rec["result"]["case"]
                    .as_str()
                    .map(str::to_string)
                    .unwrap_or_else(|| format!(
                        "{}x{}",
                        rec["result"]["rows"], rec["result"]["cols"]
                    )),
                rec["eligible"]
            ),
            Some("experiment" | "confirm") => format!(
                "{} {}",
                rec["decision"].as_str().unwrap_or("?"),
                rec["reason"].as_str().unwrap_or("")
            ),
            _ => String::new(),
        };
        crate::say!(
            "{} {:<16} {brief}",
            rec["id"].as_str().unwrap_or("?"),
            rec["kind"].as_str().unwrap_or("?")
        );
        out.push(rec);
    }
    Ok(CmdOutput::ok(
        json!({"experiment": experiment, "records": out}),
    ))
}

fn knobs_cmd(args: Args) -> Result<CmdOutput, String> {
    args.finish()?;
    for k in crate::knobs::KNOBS {
        crate::say!(
            "{:<22} {:<34} {:<26} {:?}/{:?}{}",
            k.name,
            k.env,
            k.values.join("|"),
            k.read_at,
            k.exactness,
            if k.quotable { "" } else { " (unquotable)" }
        );
    }
    crate::say!();
    crate::say!("kernel modes (docs/KERNEL_MODES.md): the bench that prices each, and how");
    for l in crate::knobs::LANES {
        let how = match l.compare {
            crate::knobs::Compare::Arms { baseline, lane } => {
                format!("{baseline} -> {lane}")
            }
            crate::knobs::Compare::Process { arm, baseline_env } => {
                format!("{arm} across processes, baseline with {baseline_env}")
            }
        };
        crate::say!("{:<22} {:<14} {how}", l.knob, l.bench);
    }
    Ok(CmdOutput::ok(
        json!({"knobs": crate::knobs::KNOBS, "lanes": crate::knobs::LANES}),
    ))
}

/// `tslab schema`: the JSON Schema of everything tslab writes.
fn schema_cmd(args: Args) -> Result<CmdOutput, String> {
    args.finish()?;
    let doc: Value = serde_json::from_str(crate::schema::SCHEMA_DOC).map_err(|e| e.to_string())?;
    if !crate::out::json_mode() {
        crate::say!("{}", crate::schema::SCHEMA_DOC.trim_end());
    }
    Ok(CmdOutput::ok(json!({
        "schema": crate::schema::SCHEMA,
        "kinds": crate::schema::KINDS.iter().map(|(k, d)| json!({"kind": k, "holds": d})).collect::<Vec<_>>(),
        "document": doc,
    })))
}

/// The bench results of one experiment's eligible-or-not `kernel_curve`
/// records that carry the version-1 shape (older ones have no hashes).
pub fn bench_results(experiment: &str) -> Result<Vec<crate::bench::BenchResult>, String> {
    let dir = crate::paths::experiment_dir(&lab_dir(), experiment)?;
    Ok(crate::ledger::Ledger::open(&dir)?
        .of_kind("kernel_curve")?
        .into_iter()
        .filter_map(|r| serde_json::from_value(r["result"].clone()).ok())
        .collect())
}

/// `tslab hash-diff`: did any kernel's output bits change between two
/// hashed `tslab kernel --hash` runs (two builds, or two arms' env)?
fn hash_diff_cmd(mut args: Args) -> Result<CmdOutput, String> {
    let before = args.required("--experiment")?;
    let after = args.required("--against")?;
    args.finish()?;
    let (a, b) = (bench_results(&before)?, bench_results(&after)?);
    // A case that ran more than once in one experiment: the latest wins.
    let latest = |v: Vec<crate::bench::BenchResult>| {
        let mut m: BTreeMap<(String, String), crate::bench::BenchResult> = BTreeMap::new();
        for r in v {
            m.insert((r.bench.clone(), r.case.clone()), r);
        }
        m.into_values().collect::<Vec<_>>()
    };
    let (a, b) = (latest(a), latest(b));
    let (changes, compared, unmatched, missing) = crate::bench::hash_diff(&a, &b);
    if compared == 0 {
        return Err(format!(
            "no hashed points in common between {before} and {after}; run both with tslab kernel --hash"
        ));
    }
    for c in &changes {
        crate::say!(
            "CHANGED {} {} {} x={}: {} -> {}",
            c.bench,
            c.case,
            c.arm,
            c.x,
            c.before,
            c.after
        );
    }
    crate::say!(
        "{} of {compared} hashed points changed ({unmatched} only in {after})",
        changes.len()
    );
    if missing > 0 {
        crate::say!(
            "NOT COMPARED: {missing} hashed points of {before} have no counterpart in {after} \
             (an arm it no longer serves, or fewer cases or --rows)"
        );
    }
    let rec = json!({"experiment": before, "against": after, "compared": compared,
                     "unmatched": unmatched, "missing": missing, "changes": changes,
                     "identical": changes.is_empty() && missing == 0});
    let lab = lab_dir();
    crate::ledger::Ledger::open(&crate::paths::experiment_dir(&lab, &after)?)?
        .append("hash_diff", rec.clone())?;
    // Exit 3, like a discard: a script gating a bit-exact change branches
    // on it without parsing. Exit 4 when nothing changed but points of the
    // baseline were not there to compare: that is no evidence either way.
    let code = if !changes.is_empty() {
        crate::experiment::EXIT_DISCARD
    } else if missing > 0 {
        crate::experiment::EXIT_INCONCLUSIVE
    } else {
        0
    };
    Ok(CmdOutput::with_code(code, rec))
}

/// `tslab inventory`: every distinct weight shape the install binds, by
/// dtype, with how many tensors share it. The shapes the matmul benches and
/// the verify ladder use.
fn inventory_cmd(mut args: Args) -> Result<CmdOutput, String> {
    let model = args.required("--model")?;
    args.finish()?;
    let dir = catalog::resolve_model_arg(&model);
    let shapes = crate::inventory::load(&dir)?;
    for s in &shapes {
        crate::say!(
            "{:<12} {:>7} x {:<7} x{:<4} {}",
            s.dtype_name,
            s.rows,
            s.cols,
            s.count,
            s.roles.join(", ")
        );
    }
    Ok(CmdOutput::ok(
        json!({"model": dir.display().to_string(), "shapes": shapes}),
    ))
}

/// List or inspect the pinned kernel settings (`crates/lab/pinned/`).
/// The embedded set is the verified baseline. `--dir` loads a sweep
/// directory instead, and `--dir` plus `--id` shows one entry from it.
/// The matched entries are the envelope's `result` under the global `--json`.
fn pinned_cmd(mut args: Args) -> Result<CmdOutput, String> {
    let dir = args.take("--dir")?;
    let repo = args.take("--repo")?;
    let class = args.take("--class")?;
    let id = args.take("--id")?;
    args.finish()?;
    if let Some(r) = &repo {
        if !crate::pinned::REPOS.contains(&r.as_str()) {
            return Err(format!(
                "repo {r:?} is not one of {:?}",
                crate::pinned::REPOS
            ));
        }
    }
    let set = match &dir {
        Some(d) => crate::pinned::PinnedSet::load_dir(std::path::Path::new(d))?,
        None => crate::pinned::PinnedSet::embedded()?,
    };
    set.validate()?;
    let mut matches: Vec<_> = set
        .entries()
        .iter()
        .filter(|e| repo.as_deref().is_none_or(|r| e.repo == r))
        .filter(|e| class.as_deref().is_none_or(|c| e.kernel_class == c))
        .filter(|e| id.as_deref().is_none_or(|i| e.id == i))
        .collect();
    if let Some(want) = &id {
        if matches.is_empty() {
            return Err(format!("no pinned entry with id {want:?} in this set"));
        }
    }
    matches.sort_by(|a, b| a.id.cmp(&b.id));
    for entry in &matches {
        let model = entry.primary_model();
        crate::say!(
            "{:<28} {:<18} {:<10} {:>3} settings  {} {} [{}]",
            entry.id,
            entry.kernel_class,
            entry.source.license,
            entry.settings.len(),
            model.name,
            model.quant,
            model.machine,
        );
    }
    Ok(CmdOutput::ok(json!({"pinned": matches})))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_one_pair_calibration_is_not_a_floor() {
        assert!(!usable_null(&json!({"improvements": [-0.14]})));
        assert!(!usable_null(&json!({"improvements": [0.0, 0.0]})));
        assert!(usable_null(&json!({"improvements": [0.0, 0.01, -0.01]})));
        assert!(!usable_null(&json!({})));
    }

    use super::*;

    fn outcome(status: &str, reasons: &[&str]) -> Outcome {
        Outcome {
            run_id: "r".into(),
            arm: "a".into(),
            round: 1,
            warmup: false,
            record: Value::Null,
            status: status.into(),
            eligible: reasons.is_empty(),
            reasons: reasons.iter().map(|r| r.to_string()).collect(),
        }
    }

    /// The bug this exists for: probe arms are unquotable, so the fit that
    /// read only eligible runs never had a reading to fit.
    #[test]
    fn unquotable_alone_is_host_clean_but_a_busy_host_is_not() {
        let unq = "TURBOSPARK_DISPATCH_PROBE perturbs timing; run is not quotable";
        assert!(host_clean(&outcome("ok", &[])));
        assert!(host_clean(&outcome("ok", &[unq])));
        assert!(!host_clean(&outcome(
            "ok",
            &[unq, "foreign CPU over 150% for 5s or more"]
        )));
        assert!(!host_clean(&outcome("refused", &[unq])));
    }

    #[test]
    fn the_probe_slope_is_microseconds_per_added_dispatch() {
        // 64 layers, 2 us per added dispatch: +4 per layer is +256
        // dispatches, +0.512 ms per token.
        let ms = |arm: &str| match arm {
            "probe0" => Some(40.0),
            "probe4" => Some(40.512),
            "probe8" => Some(41.024),
            _ => None,
        };
        let r = dispatch_probe_fit(&[0, 4, 8], 64, ms).unwrap();
        assert!(
            (r["us_per_chained_dispatch"].as_f64().unwrap() - 2.0).abs() < 1e-9,
            "{r}"
        );
        assert_eq!(r["points"][2]["added_dispatches"], 512);
        assert!(dispatch_probe_fit(&[0, 4], 64, |_| None).is_err());
    }
}

#[cfg(test)]
mod null_floor_tests {
    use super::*;

    #[test]
    fn a_calibration_sets_the_floor_of_its_own_install_only() {
        let lab = std::env::temp_dir().join(format!("tslab-null-{}", crate::ledger::new_id()));
        let session = |model: &str| {
            let rules = HostRules {
                min_free_gb: 0.0,
                ..HostRules::default()
            };
            Session::new(&lab, "ab", model, rules, Duration::from_secs(1)).unwrap()
        };
        let workload = Workload {
            prompts: vec![PromptSource::Corpus(8)],
            decode_tokens: 0,
            prefill_chunk: None,
            max_context: 512,
            speculation: None,
            audio: None,
        };
        let metric = Metric::PrefillTokS;
        let floor = |model: &str| null_floor(&session(model), &workload, metric).unwrap();
        let s = session("/nonexistent/a");
        let add = |model: Option<&str>, floor: f64, noise: f64, pairs: Value| {
            let mut r = json!({"workload": workload, "metric": metric, "floor": floor,
                               "memory_noise": noise, "improvements": [0.0, 0.01, -0.01],
                               "pairs": pairs});
            if let Some(m) = model {
                r["model"] = json!(m);
            }
            s.ledger.append("null_calibration", r).unwrap();
        };
        add(Some("/nonexistent/a"), 0.03, 64.0, json!([]));
        add(Some("/nonexistent/b"), 0.09, 354.0, json!([]));
        assert_eq!(floor("/nonexistent/a"), (0.03, 64));
        assert_eq!(floor("/nonexistent/b"), (0.09, 354));
        assert_eq!(floor("/nonexistent/c"), (0.0, 0));

        // A record from before `model` was written names its install through
        // the worker records of its pairs.
        std::fs::write(
            s.exp_dir.join("runs/r1.json"),
            r#"{"model_dir": "/nonexistent/d"}"#,
        )
        .unwrap();
        add(None, 0.05, 10.0, json!([["r1", "r2"]]));
        assert_eq!(floor("/nonexistent/d"), (0.05, 10));
        assert_eq!(floor("/nonexistent/c"), (0.0, 0));

        // With those gone too, the record still holds a floor up: dropping it
        // would loosen every old ledger to the 2% default.
        add(None, 0.07, 20.0, json!([["gone", "gone"]]));
        assert_eq!(floor("/nonexistent/c"), (0.07, 20));
        assert_eq!(floor("/nonexistent/a"), (0.03, 64));
        std::fs::remove_dir_all(&lab).unwrap();
    }

    #[test]
    fn a_quiet_wait_that_is_no_duration_is_refused() {
        let rules = |v: &str| {
            host_rules_from(&mut Args::new(vec![
                "--quiet-wait-min".to_string(),
                v.to_string(),
            ]))
        };
        for bad in ["inf", "-inf", "NaN", "-1"] {
            let e = rules(bad).expect_err(bad);
            assert!(e.contains("--quiet-wait-min"), "{e}");
        }
        assert_eq!(rules("0").unwrap().quiet_wait_s, 0.0);
        assert_eq!(rules("5").unwrap().quiet_wait_s, 300.0);
    }
}

#[cfg(test)]
mod divergence_tests {
    use super::*;

    fn outcome(digest: &str) -> Outcome {
        Outcome {
            run_id: String::new(),
            arm: String::new(),
            round: 1,
            warmup: false,
            record: json!({"prompts": [{"decode_digest": "a"}, {"decode_digest": digest}]}),
            status: "ok".into(),
            eligible: true,
            reasons: Vec::new(),
        }
    }

    #[test]
    fn a_difference_on_a_later_prompt_counts_its_pair() {
        let pairs = [(outcome("b"), outcome("b")), (outcome("b"), outcome("c"))];
        assert_eq!(diverged_pairs(&pairs), 1);
        assert_eq!(diverged_pairs(&pairs[..1]), 0);
    }
}
