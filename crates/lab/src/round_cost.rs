//! Evaluator item L7 (`docs/MLX_SERVE_KERNELS.md`): speculative round costs
//! measured in the runs themselves, keyed by (install, verify width, KV
//! bucket, flags), so `tslab depth-replay` prices a round from this host's
//! ledger instead of two constants read off a doc table.
//!
//! The runtime's `[spec-stats] ms/round` line is a per-call average over
//! that call's rounds, by phase. A call is one prompt of a run; the first
//! call of every run is the worker's warm pass and is dropped. Adaptive
//! arms move the width every round, so they carry no single width and are
//! skipped. Across records, readings over three times the median are
//! dropped as spikes, the rule mlx-serve's planner uses.
//!
//! Portable: JSON in, JSON and tables out.

use std::collections::BTreeMap;

use serde_json::{json, Value};

/// The power of two at or above `tokens`: KV buckets of 1K, 2K, 4K, ...
pub fn kv_bucket(tokens: u64) -> u64 {
    tokens.max(1).next_power_of_two().max(1024)
}

/// Which round-shaping flags an arm set, as one stable label.
pub fn flags_label(env: &Value) -> String {
    let keys = [
        "TURBOSPARK_INT4_MMA8",
        "TURBOSPARK_GDN_LAZY_TAPE",
        "TURBOSPARK_INT4_STRIPS",
        "TURBOSPARK_QWEN4_VERIFY_MMA",
    ];
    let set: Vec<String> = keys
        .iter()
        .filter_map(|k| env[*k].as_str().map(|v| format!("{k}={v}")))
        .collect();
    if set.is_empty() {
        "default".into()
    } else {
        // `+`, not `,`: `--costs` lists are comma separated.
        set.join("+")
    }
}

/// The `round_cost` payloads one speculative run yields: one per measured
/// call. `run` is the orchestrator's ledger payload (arm env, speculation,
/// spec_stats) and `record` the worker's record (prompts, manifest hash).
pub fn from_run(run: &Value, record: &Value) -> Vec<Value> {
    let spec = &run["speculation"];
    let Some(block) = spec["block"].as_u64() else {
        return Vec::new();
    };
    if spec["adaptive"] == true || run["warmup"] == true || run["status"] != "ok" {
        return Vec::new();
    }
    let calls = run["spec_stats"].as_array().cloned().unwrap_or_default();
    // A chat is one prompt record but one speculative call per turn. A turn's
    // `prompt_tokens` is its full context, reused prefix included.
    let per_call: Vec<&Value> = record["prompts"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|p| match p["turns"].as_array() {
            Some(turns) => turns.iter().collect(),
            None => vec![p],
        })
        .collect();
    let mut out = Vec::new();
    for (i, call) in calls.iter().skip(1).enumerate() {
        let Some(phases) = call["ms_per_round"].as_object() else {
            continue;
        };
        let total: f64 = phases.values().filter_map(Value::as_f64).sum();
        if total <= 0.0 {
            continue;
        }
        // A call with no record has no known context, so no bucket.
        let Some(p) = per_call.get(i) else {
            continue;
        };
        let context =
            p["prompt_tokens"].as_u64().unwrap_or(0) + p["decode_tokens"].as_u64().unwrap_or(0);
        out.push(json!({
            "model": run["model"], "manifest_sha256": record["manifest_sha256"],
            "family": record["family"], "drafter": spec["drafter"],
            "block": block, "width": block + 1, "kv_bucket": kv_bucket(context),
            "flags": flags_label(&run["arm_env"]), "ms_per_round": total,
            "phases": phases, "rounds": call["rounds"], "n": 1,
            "committed_per_round": call["committed_per_round"],
            "run_id": run["run_id"], "eligible": run["eligible"],
        }));
    }
    out
}

/// The install a record was measured on: its manifest hash, or the model as
/// typed when the record has none.
fn install(r: &Value) -> &str {
    r["manifest_sha256"]
        .as_str()
        .or_else(|| r["model"].as_str())
        .unwrap_or("?")
}

/// The eligible records of one flags label and, when given, one KV bucket
/// and verify width. They must come from ONE drafter on ONE install: a
/// median over two prices neither. `source` picks one out of a mixed
/// experiment: `~`-separated terms, each a drafter name, a model as typed or
/// eight or more characters of a manifest hash. Empty picks everything.
pub fn select<'a>(
    records: &'a [Value],
    flags: &str,
    kv: Option<u64>,
    width: Option<u64>,
    source: &str,
) -> Result<Vec<&'a Value>, String> {
    let matches = |r: &Value, term: &str| {
        r["drafter"] == term
            || r["model"] == term
            || (term.len() >= 8 && install(r).starts_with(term))
    };
    let picked: Vec<&Value> = records
        .iter()
        .filter(|r| r["eligible"] == true && r["flags"] == flags)
        .filter(|r| kv.is_none_or(|k| r["kv_bucket"].as_u64() == Some(k)))
        .filter(|r| width.is_none_or(|w| r["width"].as_u64() == Some(w)))
        .filter(|r| {
            source
                .split('~')
                .filter(|t| !t.is_empty())
                .all(|t| matches(r, t))
        })
        .collect();
    let sources: BTreeMap<(&str, &str), &str> = picked
        .iter()
        .map(|r| {
            let drafter = r["drafter"].as_str().unwrap_or("?");
            ((drafter, install(r)), r["model"].as_str().unwrap_or("?"))
        })
        .collect();
    if sources.len() > 1 {
        let names: Vec<String> = sources
            .iter()
            .map(|((drafter, id), model)| {
                // A hash is recognizable cut short; a path is not.
                let id: &str = if id == model {
                    id
                } else {
                    &id[..id.len().min(12)]
                };
                format!("{drafter}~{id} ({model})")
            })
            .collect();
        return Err(format!(
            "the round_cost records mix {}; pick one source (ledger:EXP~{} or --round-source)",
            names.join(", "),
            names[0].split(' ').next().unwrap_or_default()
        ));
    }
    Ok(picked)
}

/// Measured ms per round by depth (block), from the records [`select`]
/// picks. Spikes over 3x the per-depth median dropped.
pub fn by_depth(
    records: &[Value],
    flags: &str,
    kv: Option<u64>,
    source: &str,
) -> Result<BTreeMap<usize, (f64, usize)>, String> {
    let mut groups: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    for r in select(records, flags, kv, None, source)? {
        if let (Some(b), Some(ms)) = (r["block"].as_u64(), r["ms_per_round"].as_f64()) {
            groups.entry(b as usize).or_default().push(ms);
        }
    }
    Ok(groups
        .into_iter()
        .filter_map(|(d, v)| {
            let m = crate::stats::median(&v);
            let kept: Vec<f64> = v.into_iter().filter(|x| *x <= 3.0 * m).collect();
            (!kept.is_empty()).then(|| (d, (crate::stats::median(&kept), kept.len())))
        })
        .collect())
}

/// Depths 1..=`max_depth` priced from measured depths: measured ones as
/// read, the rest on the least-squares line through them (modeled).
/// Needs two measured depths.
pub fn fill(
    measured: &BTreeMap<usize, (f64, usize)>,
    max_depth: usize,
) -> Result<BTreeMap<usize, f64>, String> {
    let pts: Vec<(f64, f64)> = measured
        .iter()
        .map(|(d, (ms, _))| (*d as f64, *ms))
        .collect();
    let fit = crate::fit::fit_affine(&pts).ok_or_else(|| {
        format!(
            "round costs measured at {} depth(s); the replay needs two (run speculative arms at two blocks with TURBOSPARK_SPEC_STATS=1)",
            pts.len()
        )
    })?;
    Ok((1..=max_depth)
        .filter_map(|d| {
            let ms = measured.get(&d).map_or_else(|| fit.at(d as f64), |m| m.0);
            (ms > 0.0).then_some((d, ms))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(block: u64, verify: f64, eligible: bool) -> Value {
        json!({"speculation": {"drafter": "mtp", "block": block, "adaptive": false},
               "warmup": false, "status": "ok", "eligible": eligible, "run_id": "r",
               "arm_env": {"TURBOSPARK_SPEC_STATS": "1"},
               "spec_stats": [
                   {"ms_per_round": {"draft": 1.0, "verify": 1.0}},
                   {"rounds": 50.0, "ms_per_round": {"draft": 10.0, "verify": verify}}]})
    }

    #[test]
    fn a_run_yields_one_cost_per_measured_call() {
        let rec = json!({"prompts": [{"prompt_tokens": 1500, "decode_tokens": 64}],
                         "manifest_sha256": "abc"});
        let c = from_run(&run(2, 50.0, true), &rec);
        assert_eq!(c.len(), 1, "the warm call is dropped");
        assert_eq!(c[0]["width"], 3);
        assert_eq!(c[0]["kv_bucket"], 2048);
        assert_eq!(c[0]["ms_per_round"], 60.0);
        assert_eq!(c[0]["flags"], "default");
        let mut adaptive = run(4, 50.0, true);
        adaptive["speculation"]["adaptive"] = json!(true);
        assert!(from_run(&adaptive, &rec).is_empty());
    }

    #[test]
    fn depths_fill_from_two_measured_and_spikes_drop() {
        let rec = json!({"prompts": [{"prompt_tokens": 100, "decode_tokens": 64}]});
        let mut rows: Vec<Value> = Vec::new();
        for (b, v) in [(2, 57.0), (2, 58.0), (2, 500.0), (4, 120.0)] {
            rows.extend(from_run(&run(b, v, true), &rec));
        }
        rows.extend(from_run(&run(4, 1.0, false), &rec));
        let m = by_depth(&rows, "default", None, "").unwrap();
        assert_eq!(m[&2].1, 2, "the 3x spike is dropped");
        assert_eq!(m[&4], (130.0, 1), "the dirty run is not counted");
        let filled = fill(&m, 8).unwrap();
        assert_eq!(filled[&4], 130.0);
        assert!((filled[&3] - (filled[&2] + filled[&4]) / 2.0).abs() < 1e-9);
        assert!(fill(&by_depth(&rows[..1], "default", None, "").unwrap(), 8).is_err());
    }

    fn cost(drafter: &str, model: &str, sha: Option<&str>, ms: f64) -> Value {
        json!({"drafter": drafter, "model": model, "manifest_sha256": sha, "block": 2,
               "width": 3, "flags": "default", "kv_bucket": 1024, "eligible": true,
               "ms_per_round": ms})
    }

    /// `new-family` writes MTP and DFlash2 rounds at the same block into one
    /// experiment: a median over both prices neither.
    #[test]
    fn costs_of_two_drafters_or_installs_are_not_pooled() {
        let (a, b) = ("aaaaaaaa1111", "bbbbbbbb2222");
        let drafters = [
            cost("mtp", "m", Some(a), 60.0),
            cost("dflash", "m", Some(a), 120.0),
        ];
        let e = by_depth(&drafters, "default", None, "").unwrap_err();
        assert!(e.contains("mtp") && e.contains("dflash"), "{e}");
        let only = by_depth(&drafters, "default", None, "dflash").unwrap();
        assert_eq!(only[&2], (120.0, 1));

        let installs = [
            cost("mtp", "m", Some(a), 60.0),
            cost("mtp", "n", Some(b), 90.0),
        ];
        assert!(by_depth(&installs, "default", None, "").is_err());
        let only = by_depth(&installs, "default", None, "mtp~bbbbbbbb").unwrap();
        assert_eq!(only[&2], (90.0, 1));

        // Without a manifest hash the model string tells installs apart.
        let (m, n) = ("/Users/x/models/m.gturbo", "/Users/x/models/n.gturbo");
        let unhashed = [cost("mtp", m, None, 60.0), cost("mtp", n, None, 90.0)];
        // The source the error suggests must itself pick one.
        let e = by_depth(&unhashed, "default", None, "").unwrap_err();
        assert!(e.contains(&format!("ledger:EXP~mtp~{m} ")), "{e}");
        assert_eq!(
            by_depth(&unhashed, "default", None, n).unwrap()[&2],
            (90.0, 1)
        );
        // Records another filter drops do not make a mix.
        let mut dirty = cost("dflash", "m", Some(a), 120.0);
        dirty["eligible"] = json!(false);
        let rows = [cost("mtp", "m", Some(a), 60.0), dirty];
        assert_eq!(by_depth(&rows, "default", None, "").unwrap()[&2], (60.0, 1));
    }

    #[test]
    fn a_switch_that_changes_the_verify_round_is_in_the_label() {
        for k in ["TURBOSPARK_INT4_STRIPS", "TURBOSPARK_QWEN4_VERIFY_MMA"] {
            assert_eq!(flags_label(&json!({k: "1"})), format!("{k}=1"));
        }
    }

    /// A chat makes one speculative call per turn but writes one prompt.
    #[test]
    fn a_chats_turns_are_priced_at_their_own_context() {
        let call = json!({"ms_per_round": {"verify": 50.0}});
        let mut r = run(2, 50.0, true);
        r["spec_stats"] = json!([call, call, call, call, call, call]);
        let rec = json!({"prompts": [
            {"prompt_tokens": 6400, "decode_tokens": 192, "turns": [
                {"prompt_tokens": 6000, "reused_tokens": 0, "decode_tokens": 64},
                {"prompt_tokens": 6200, "reused_tokens": 6000, "decode_tokens": 64},
                {"prompt_tokens": 6400, "reused_tokens": 6200, "decode_tokens": 64}]},
            {"prompt_tokens": 1500, "decode_tokens": 64}]});
        let buckets: Vec<u64> = from_run(&r, &rec)
            .iter()
            .map(|c| c["kv_bucket"].as_u64().unwrap())
            .collect();
        assert_eq!(
            buckets,
            [8192, 8192, 8192, 2048],
            "the fifth measured call has no prompt, so it has no context to record"
        );
    }
}
