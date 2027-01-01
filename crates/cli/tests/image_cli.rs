//! Offline contract tests for `turbospark-image`.
//!
//! These tests stop before opening a model. The packed end-to-end gates live
//! under `crates/image/tests` and are ignored until a pinned image install is
//! supplied, while malformed requests and output safety must stay cheap.

use std::process::Command;

fn bin() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_turbospark-image"));
    command.env(
        "TURBOSPARK_HOME",
        std::env::temp_dir().join(format!("turbospark-image-cli-{}", std::process::id())),
    );
    command
}

fn run(args: &[&str]) -> (i32, String, String) {
    let output = bin().args(args).output().expect("image binary runs");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).to_string(),
        String::from_utf8_lossy(&output.stderr).to_string(),
    )
}

#[test]
fn help_identifies_native_default_and_reference_escape_hatch() {
    let (code, stdout, _) = run(&["--help"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("native Metal"), "{stdout}");
    assert!(stdout.contains("--backend native|reference"), "{stdout}");
    assert!(stdout.contains("never overwritten"), "{stdout}");
}

#[test]
fn invalid_request_is_rejected_before_model_io() {
    for (flag, value, expected) in [
        ("--width", "500", "image dimensions"),
        ("--steps", "8", "unsupported image request envelope"),
    ] {
        let (code, _, stderr) = run(&[
            "generate",
            "--model",
            "/does/not/exist",
            "--prompt",
            "a lighthouse",
            "--output",
            "/tmp/image-cli-invalid.png",
            flag,
            value,
            "--backend",
            "reference",
        ]);
        assert_eq!(code, 1, "{flag}: {stderr}");
        assert!(stderr.contains(expected), "{flag}: {stderr}");
        assert!(
            !stderr.contains("failed to read image manifest"),
            "{stderr}"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn alternate_dimensions_pass_native_preflight_before_model_io() {
    let (code, _, stderr) = run(&[
        "generate",
        "--model",
        "/does/not/exist",
        "--prompt",
        "a lighthouse",
        "--output",
        "/tmp/image-cli-alternate-size.png",
        "--width",
        "768",
        "--height",
        "1024",
        "--backend",
        "native",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("failed to read image manifest"), "{stderr}");
    assert!(!stderr.contains("image dimensions"), "{stderr}");
}

#[test]
fn reference_backend_rejects_alternate_dimensions_before_model_io() {
    let (code, _, stderr) = run(&[
        "generate",
        "--model",
        "/does/not/exist",
        "--prompt",
        "a lighthouse",
        "--output",
        "/tmp/image-cli-reference-size.png",
        "--width",
        "768",
        "--height",
        "1024",
        "--backend",
        "reference",
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("reference image backend only supports 1024x1024"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("failed to read image manifest"),
        "{stderr}"
    );
}

#[test]
fn a_missing_output_directory_is_refused_before_model_io() {
    let missing = std::env::temp_dir().join(format!("image-no-dir-{}", std::process::id()));
    let output = missing.join("image.png");
    let generate = |output: &str| {
        run(&[
            "generate",
            "--model",
            "/does/not/exist",
            "--prompt",
            "a lighthouse",
            "--output",
            output,
        ])
    };
    let (code, _, stderr) = generate(output.to_str().unwrap());
    assert_eq!(code, 1);
    assert!(
        stderr.contains("output parent is not a directory")
            && stderr.contains(missing.to_str().unwrap()),
        "{stderr}"
    );
    // A bare name passes, and the model is what is missing.
    let (_, _, stderr) = generate("image-cli-bare-name.png");
    assert!(stderr.contains("failed to read image manifest"), "{stderr}");
}

#[test]
fn pack_takes_a_bare_output_name() {
    let dir = std::env::temp_dir().join(format!("image-pack-bare-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("source")).unwrap();
    let output = bin()
        .current_dir(&dir)
        .args(["pack", "--source", "source", "--output", "my.gturbo"])
        .args(["--model-id", "a/b", "--model-revision", "r"])
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    let stderr = String::from_utf8_lossy(&output.stderr);
    // The empty source is refused, which is past the output checks.
    assert!(!stderr.contains("output parent"), "{stderr}");
    assert!(stderr.contains("source"), "{stderr}");
}

#[test]
fn overwrite_is_refused_before_model_io() {
    let path = std::env::temp_dir().join(format!(
        "turbospark-image-existing-{}.png",
        std::process::id()
    ));
    std::fs::write(&path, b"keep this file").expect("write sentinel");
    let (code, _, stderr) = run(&[
        "generate",
        "--model",
        "/does/not/exist",
        "--prompt",
        "a lighthouse",
        "--output",
        path.to_str().expect("temporary path is UTF-8"),
        "--backend",
        "reference",
    ]);
    assert_eq!(code, 1);
    assert!(
        stderr.contains("refusing to overwrite existing output"),
        "{stderr}"
    );
    assert_eq!(
        std::fs::read(&path).expect("read sentinel"),
        b"keep this file"
    );
    std::fs::remove_file(path).expect("remove sentinel");
}

#[cfg(not(target_os = "macos"))]
#[test]
fn native_backend_is_refused_without_macOS_before_model_io() {
    let (code, _, stderr) = run(&[
        "generate",
        "--model",
        "/does/not/exist",
        "--prompt",
        "a lighthouse",
        "--output",
        "/tmp/image-cli-no-device.png",
    ]);
    assert_eq!(code, 1);
    assert!(stderr.contains("requires macOS Metal"), "{stderr}");
    assert!(
        !stderr.contains("failed to read image manifest"),
        "{stderr}"
    );
}

/// A family the Rust runtime cannot run says so, in place of a missing-tensor
/// error from deep inside the text encoder.
#[test]
fn an_app_only_family_is_refused_by_name() {
    let root = std::env::temp_dir().join(format!("image-cli-app-only-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let manifest = |model_id: &str| {
        serde_json::json!({
            "magic": "turbospark.image", "version": 1, "capability": "text-to-image",
            "source": {"model_id": model_id, "model_revision": "r"},
            "supported": {"width": 1024, "height": 1024, "batch": 1, "scheduler_steps": 8,
                "transformer_forwards": 8, "guidance_scale": 1.0, "prompt_max_tokens": 512,
                "latent_shape": [1, 16, 128, 128]},
            "components": {}, "files": [], "verification": {}, "resource_envelope": {}
        })
        .to_string()
    };
    let generate = |model_id: &str| {
        std::fs::write(root.join("manifest.json"), manifest(model_id)).unwrap();
        let output = root.join("out.png");
        run(&[
            "generate",
            "--model",
            root.to_str().unwrap(),
            "--prompt",
            "a cat",
            "--output",
            output.to_str().unwrap(),
            "--backend",
            "reference",
        ])
    };
    let (code, _, stderr) = generate("mflux-community/anima-turbo-mflux-q8");
    assert_eq!(code, 1);
    assert!(
        stderr.contains("(anima-turbo) runs only in the TurboSpark app"),
        "{stderr}"
    );
    let (_, _, stderr) = generate("Tongyi-MAI/Z-Image-Turbo");
    assert!(!stderr.contains("runs only in"), "{stderr}");
    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn pulling_an_app_only_image_model_is_refused_before_download() {
    let home = std::env::temp_dir().join(format!("image-pull-app-only-{}", std::process::id()));
    let output = Command::new(env!("CARGO_BIN_EXE_turbospark-model"))
        .args(["pull-image", "--alias", "anima-turbo-mlx-8bit"])
        .env("TURBOSPARK_HOME", &home)
        // A refusal that came too late would try this dead proxy, not the Hub.
        .env("HTTPS_PROXY", "http://127.0.0.1:9")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success());
    assert!(stderr.contains("download it there"), "{stderr}");
    let _ = std::fs::remove_dir_all(&home);
}
