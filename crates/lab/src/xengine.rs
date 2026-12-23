//! `tslab xengine-kl`: this port against llama.cpp on the SAME GGUF bytes,
//! the two-step flow `.claude/docs/cross-engine-kl.md` documents, as one
//! command. Step 1 runs `bench/tests/logit_dump.rs` on the install (its
//! family's `TURBOSPARK_*_INSTALL_DIR`), step 2 replays the dump's ids through
//! llama.cpp with `scripts/kld_llamacpp.py`, which also runs llama.cpp's own
//! shape floor (batched against cached) and backend floor (CPU against
//! Metal). tslab adds nothing to the numerics: it picks the env var, takes
//! the machine lock, and writes the report beside the experiment's ledger.
//!
//! Needs the checkout (it runs `cargo test` and the script from the source
//! tree tslab was built from), `uv`, and for a family the Homebrew bottle
//! predates (Inkling 2) a llama.cpp source build named by `--llama-cpp`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::args::Args;

/// The `logit_dump` env var for an install's family, or None when the dump
/// has no arm for it.
pub fn dump_env_for(family: model_io::ModelFamily) -> Option<&'static str> {
    use model_io::ModelFamily as F;
    Some(match family {
        F::Inkling2Loop => "TURBOSPARK_INKLING2_INSTALL_DIR",
        F::Gemma4 => "TURBOSPARK_GEMMA4_INSTALL_DIR",
        F::Deepseek2 => "TURBOSPARK_DSV2_INSTALL_DIR",
        F::GptOss => "TURBOSPARK_GPTOSS_INSTALL_DIR",
        F::Flint => "TURBOSPARK_FLINT_INSTALL_DIR",
        _ => return None,
    })
}

pub fn xengine_kl_cmd(mut args: Args) -> Result<(), String> {
    let model = args.required("--model")?;
    let gguf = PathBuf::from(args.required("--gguf")?);
    let llama = args.take("--llama-cpp")?.map(PathBuf::from);
    let env_override = args.take("--install-env")?;
    let experiment = args
        .take("--experiment")?
        .unwrap_or_else(|| "xengine-kl".into());
    args.finish()?;
    let dir = catalog::resolve_model_arg(&model);
    let arch = repack::peek_manifest_arch(&dir)?;
    let install_env = match env_override {
        Some(e) => e,
        None => dump_env_for(arch.family)
            .ok_or_else(|| {
                format!(
                    "logit_dump has no arm for family {}; pass --install-env TURBOSPARK_..._INSTALL_DIR",
                    arch.family.as_str()
                )
            })?
            .to_string(),
    };
    if !gguf.is_file() {
        return Err(format!("{} is not a file", gguf.display()));
    }
    let root = crate::provenance::source_root();
    let lab = crate::paths::lab_dir();
    let _lock = crate::lock::MachineLock::acquire(&lab, &format!("tslab xengine-kl {experiment}"))?;
    let out = crate::paths::experiment_dir(&lab, &experiment)?.join("xengine");
    let port = out.join("port");
    clear_dump(&port)?;

    crate::say!("tslab xengine-kl: dumping this port's logits ({install_env})");
    run(
        &mut dump_command(
            root,
            &install_env,
            &dir,
            &port,
            std::env::vars_os().map(|v| v.0),
        ),
        "logit_dump",
    )?;
    check_dump(&port, &dir, &install_env)?;

    crate::say!("tslab xengine-kl: replaying the ids through llama.cpp");
    let mut kl = Command::new("uv");
    kl.current_dir(root)
        .args([
            "run",
            "--python",
            "3.12",
            "--with",
            "numpy",
            "scripts/kld_llamacpp.py",
        ])
        .arg(&gguf)
        .arg(&port)
        .env("TURBOSPARK_LLAMACPP_DIR", out.join("llamacpp"));
    if let Some(l) = &llama {
        kl.env("TURBOSPARK_LLAMACPP_PREFIX", l);
    }
    let report = kl.output().map_err(|e| format!("uv: {e}"))?;
    if !report.status.success() {
        return Err(format!(
            "kld_llamacpp.py failed: {}",
            String::from_utf8_lossy(&report.stderr)
                .lines()
                .last()
                .unwrap_or("")
        ));
    }
    let text = String::from_utf8_lossy(&report.stdout).to_string();
    let path = out.join("report.json");
    std::fs::write(&path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("kld_llamacpp.py output: {e}"))?;
    let line = |label: &str, k: &serde_json::Value| {
        let f = &k["forward"];
        crate::say!(
            "  {label:28} mean KL {:.5}  median {:.5}  p99 {:.4}  top-1 {:.3}",
            f["mean"].as_f64().unwrap_or(f64::NAN),
            f["median"].as_f64().unwrap_or(f64::NAN),
            f["p99"].as_f64().unwrap_or(f64::NAN),
            k["top1_agreement"].as_f64().unwrap_or(f64::NAN)
        );
    };
    crate::say!("tslab xengine-kl: {} rows ({})", v["rows"], path.display());
    if let Some(obj) = v["vs_llamacpp_cached"].as_object() {
        for (name, arm) in obj {
            line(&format!("this port ({name})"), &arm["kl"]);
        }
    }
    line("llama.cpp shape floor", &v["kl_shape_floor"]);
    line("llama.cpp backend floor", &v["kl_backend_floor"]);
    Ok(())
}

/// Make `port` ready for a new dump. `logit_dump` exits 0 without writing
/// when it finds no install, and the last run's files would then be replayed.
fn clear_dump(port: &Path) -> Result<(), String> {
    std::fs::create_dir_all(port).map_err(|e| format!("{}: {e}", port.display()))?;
    for name in ["meta.json", "logits.f16"] {
        let path = port.join(name);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(format!("{}: {e}", path.display()))
            }
            _ => {}
        }
    }
    Ok(())
}

/// The `logit_dump` run for `dir`. `inherited` is this process's variable
/// names: `logit_dump` walks the first install variable it finds, in its own
/// order, so one exported for a model gate would replace `dir`, and its other
/// dump switches would change what is dumped.
fn dump_command(
    root: &Path,
    install_env: &str,
    dir: &Path,
    port: &Path,
    inherited: impl Iterator<Item = OsString>,
) -> Command {
    let mut cmd = Command::new("cargo");
    cmd.current_dir(root).args([
        "test",
        "-p",
        "turbospark-bench",
        "--test",
        "logit_dump",
        "--release",
        "--",
        "--ignored",
        "--nocapture",
    ]);
    for key in inherited {
        let name = key.to_string_lossy();
        let other_install = name.starts_with("TURBOSPARK_") && name.ends_with("_INSTALL_DIR");
        if other_install || name.starts_with("TURBOSPARK_LOGIT_DUMP_") {
            cmd.env_remove(&key);
        }
    }
    cmd.env(install_env, dir)
        .env("TURBOSPARK_LOGIT_DUMP_DIR", port);
    cmd
}

/// The dump in `port` must be of `dir`.
fn check_dump(port: &Path, dir: &Path, install_env: &str) -> Result<(), String> {
    let path = port.join("meta.json");
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "logit_dump wrote no {} ({e}); it may not read {install_env}",
            path.display()
        )
    })?;
    let meta: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let want = dir.display().to_string();
    if meta["install"] != want.as_str() {
        return Err(format!(
            "logit_dump walked {}, not {want}: the KL would be another install's",
            meta["install"]
        ));
    }
    Ok(())
}

fn run(cmd: &mut Command, what: &str) -> Result<(), String> {
    // `--json` owns stdout: progress goes to stderr.
    let status = cmd
        .stdout(std::io::stderr())
        .status()
        .map_err(|e| format!("{what}: {e}"))?;
    status
        .success()
        .then_some(())
        .ok_or_else(|| format!("{what} exited with {status}"))
}

/// Unused outside tests; keeps the path helpers honest about where the
/// script lives.
pub fn script_path(root: &Path) -> PathBuf {
    root.join("scripts").join("kld_llamacpp.py")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `logit_dump` walks the first install variable it finds set, so one a
    /// model gate exported would win over the one tslab sets.
    #[test]
    fn the_dump_sees_only_the_install_variable_tslab_sets() {
        let inkling = "TURBOSPARK_INKLING2_INSTALL_DIR";
        let inherited = [
            "PATH",
            "TURBOSPARK_GEMMA4_INSTALL_DIR",
            inkling,
            "TURBOSPARK_LOGIT_DUMP_IDS",
            "TURBOSPARK_LOGIT_DUMP_COLD",
        ];
        let cmd = dump_command(
            Path::new("/src"),
            inkling,
            Path::new("/m/ink"),
            Path::new("/out"),
            inherited.iter().map(OsString::from),
        );
        let envs: std::collections::BTreeMap<_, _> = cmd
            .get_envs()
            .map(|(k, v)| (k.to_str().unwrap(), v.map(|v| v.to_str().unwrap())))
            .collect();
        assert_eq!(envs.get(inkling), Some(&Some("/m/ink")));
        assert_eq!(envs.get("TURBOSPARK_LOGIT_DUMP_DIR"), Some(&Some("/out")));
        for gone in [
            "TURBOSPARK_GEMMA4_INSTALL_DIR",
            "TURBOSPARK_LOGIT_DUMP_IDS",
            "TURBOSPARK_LOGIT_DUMP_COLD",
        ] {
            assert_eq!(envs.get(gone), Some(&None), "{gone} must be removed");
        }
        assert!(!envs.contains_key("PATH"), "the rest is inherited");
    }

    #[test]
    fn a_dump_that_is_stale_or_of_another_install_is_refused() {
        let port = std::env::temp_dir().join(format!("tslab-xengine-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&port);
        clear_dump(&port).unwrap();
        let (dir, env) = (Path::new("/m/a"), "TURBOSPARK_FLINT_INSTALL_DIR");
        std::fs::write(port.join("meta.json"), r#"{"install": "/m/a"}"#).unwrap();
        std::fs::write(port.join("logits.f16"), [0u8; 4]).unwrap();
        check_dump(&port, dir, env).unwrap();
        let e = check_dump(&port, Path::new("/m/b"), env).unwrap_err();
        assert!(e.contains("/m/a") && e.contains("/m/b"), "{e}");
        // The next run starts without it, so a dump test that skipped (an
        // unknown --install-env) leaves nothing to replay.
        clear_dump(&port).unwrap();
        assert!(!port.join("logits.f16").exists());
        let e = check_dump(&port, dir, env).unwrap_err();
        assert!(e.contains(env), "{e}");
        std::fs::remove_dir_all(&port).unwrap();
    }

    /// The child half of `a_childs_stdout_goes_to_stderr`: does nothing in an
    /// ordinary run.
    #[test]
    fn stdout_helper() {
        if std::env::var_os("TSLAB_XENGINE_STDOUT_HELPER").is_some() {
            run(Command::new("/bin/echo").arg("child-output-marker"), "echo").unwrap();
        }
    }

    /// Under `--json`, stdout is exactly one envelope, so a child must not
    /// write to it. Only a separate process can show what reaches stdout.
    #[test]
    fn a_childs_stdout_goes_to_stderr() {
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["xengine::tests::stdout_helper", "--exact", "--nocapture"])
            .env("TSLAB_XENGINE_STDOUT_HELPER", "1")
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        let (o, e) = (
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert!(o.contains("1 passed"), "the helper did not run: {o}");
        assert!(!o.contains("child-output-marker"), "{o}");
        assert!(e.contains("child-output-marker"), "{e}");
    }

    #[test]
    fn every_dump_arm_tslab_names_exists_in_logit_dump() {
        let src = std::fs::read_to_string(
            crate::provenance::source_root().join("crates/bench/tests/logit_dump.rs"),
        )
        .unwrap();
        for f in model_io::ModelFamily::ALL {
            if let Some(env) = dump_env_for(f) {
                assert!(src.contains(env), "logit_dump has no {env} arm ({f:?})");
            }
        }
        assert!(script_path(crate::provenance::source_root()).is_file());
    }
}
