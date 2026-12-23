//! `tslab workflow --step`, `--from` and `--resume` over a plan of commands
//! that need no model and no GPU, through the binary.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

/// `b` needs `a`; `d` needs `c`, whose `when` never holds without a model.
fn plan(dir: &Path) -> PathBuf {
    let path = dir.join("plan.json");
    let step = |id: &str, needs: &[&str], when: &[&str]| json!({"id": id, "command": "knobs", "needs": needs, "when": when});
    let plan = json!({"name": "p", "steps": [
        step("a", &[], &[]), step("b", &["a"], &[]),
        step("c", &[], &["drafter"]), step("d", &["c"], &[])]});
    std::fs::write(&path, plan.to_string()).unwrap();
    path
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tslab-workflow-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The exit code and the `--json` envelope of `tslab workflow --plan P ARGS`.
fn workflow(dir: &Path, args: &[&str]) -> (i32, Value) {
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_tslab"))
        .args(["workflow", "--json", "--plan"])
        .arg(plan(dir))
        .args(args)
        .env("TURBOSPARK_LAB_DIR", dir.join("lab"))
        .output()
        .expect("run tslab");
    let text = String::from_utf8_lossy(&out.stdout);
    let env = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{e}: {text}{}", String::from_utf8_lossy(&out.stderr)));
    (out.status.code().unwrap(), env)
}

fn statuses(envelope: &Value) -> Vec<(String, String)> {
    envelope["result"]["steps"]
        .as_array()
        .unwrap_or_else(|| panic!("no steps in {envelope}"))
        .iter()
        .map(|s| {
            let text = |k: &str| s[k].as_str().unwrap().to_string();
            (text("step"), text("status"))
        })
        .collect()
}

fn status(envelope: &Value, step: &str) -> String {
    let all = statuses(envelope);
    all.iter().find(|s| s.0 == step).unwrap().1.clone()
}

#[test]
fn a_resumed_run_can_run_one_step_whose_need_already_finished() {
    let dir = scratch("resume");
    let (code, first) = workflow(&dir, &["--step", "a"]);
    assert_eq!((code, status(&first, "a").as_str()), (0, "ok"), "{first}");
    let run = first["result"]["run"].as_str().unwrap().to_string();
    for select in ["--step", "--from"] {
        let (code, dry) = workflow(&dir, &["--resume", &run, select, "b", "--dry-run"]);
        assert_eq!(code, 0, "{dry}");
        assert_eq!(status(&dry, "a"), "done", "{select}: {dry}");
        assert_eq!(status(&dry, "b"), "planned", "{select}: {dry}");
    }
    let (code, second) = workflow(&dir, &["--resume", &run, "--step", "b"]);
    assert_eq!((code, status(&second, "b").as_str()), (0, "ok"), "{second}");
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_selected_step_whose_need_never_ran_is_an_error() {
    let dir = scratch("missing");
    for select in ["--step", "--from"] {
        let (code, env) = workflow(&dir, &[select, "b"]);
        assert_eq!(code, 1, "{select}: {env}");
        let e = env["error"].to_string();
        assert!(e.contains("needs a") && e.contains("--resume"), "{e}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_unknown_step_id_is_an_error() {
    let dir = scratch("unknown");
    for select in ["--step", "--from"] {
        let (code, env) = workflow(&dir, &[select, "z"]);
        assert_eq!(code, 1, "{select}: {env}");
        assert!(env["error"].to_string().contains("\\\"z\\\""), "{env}");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Resuming cannot supply a need that this install's `when` rules out, so
/// that stays a skip, as in a whole run.
#[test]
fn a_need_this_install_rules_out_still_skips() {
    let dir = scratch("when");
    let (code, whole) = workflow(&dir, &[]);
    assert_eq!(code, 0, "{whole}");
    let want = [("a", "ok"), ("b", "ok"), ("c", "skipped"), ("d", "skipped")];
    assert_eq!(statuses(&whole), want.map(|(a, b)| (a.into(), b.into())));
    let (code, one) = workflow(&dir, &["--step", "d"]);
    assert_eq!((code, status(&one, "d").as_str()), (0, "skipped"), "{one}");
    std::fs::remove_dir_all(&dir).unwrap();
}
