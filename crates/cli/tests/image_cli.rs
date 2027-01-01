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

fn manifest(model_id: &str) -> String {
    serde_json::json!({
        "magic": "turbospark.image", "version": 1, "capability": "text-to-image",
        "source": {"model_id": model_id, "model_revision": "r"},
        "supported": {"width": 1024, "height": 1024, "batch": 1, "scheduler_steps": 8,
            "transformer_forwards": 8, "guidance_scale": 1.0, "prompt_max_tokens": 512,
            "latent_shape": [1, 16, 128, 128]},
        "components": {}, "files": [], "verification": {}, "resource_envelope": {}
    })
    .to_string()
}

/// A family the Rust runtime cannot run says so, in place of a missing-tensor
/// error from deep inside the text encoder.
#[test]
fn an_app_only_family_is_refused_by_name() {
    let root = std::env::temp_dir().join(format!("image-cli-app-only-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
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
        stderr.contains("(anima-turbo) cannot run on this backend"),
        "{stderr}"
    );
    let (_, _, stderr) = generate("Tongyi-MAI/Z-Image-Turbo");
    assert!(!stderr.contains("cannot run on this backend"), "{stderr}");
    std::fs::remove_dir_all(&root).unwrap();
}

/// A LoRA must never be dropped without a word, so a model that cannot use
/// one refuses it.
#[test]
fn a_lora_is_refused_for_other_models() {
    let root = std::env::temp_dir().join(format!("image-cli-lora-{}", std::process::id()));
    std::fs::create_dir_all(&root).unwrap();
    let lora = root.join("flat.safetensors");
    std::fs::write(&lora, b"x").unwrap();
    for backend in ["native", "reference"] {
        let (code, _, stderr) = run(&[
            "generate",
            "--model",
            "/nonexistent/z.gturbo",
            "--prompt",
            "a cat",
            "--output",
            root.join("out.png").to_str().unwrap(),
            "--backend",
            backend,
            "--lora",
            lora.to_str().unwrap(),
        ]);
        assert_eq!(code, 1);
        #[cfg(target_os = "macos")]
        assert!(stderr.contains("--lora needs an installed"), "{stderr}");
        #[cfg(not(target_os = "macos"))]
        assert!(
            stderr.contains("--lora needs") || backend == "native",
            "{stderr}"
        );
    }
    std::fs::remove_dir_all(&root).unwrap();
}

/// `generate` hands an MLX-only model to the helper: its source folder and
/// the model's own step count go in, and the PNG lands at the output path.
#[cfg(target_os = "macos")]
#[test]
fn an_mlx_only_model_is_drawn_by_the_helper() {
    use std::os::unix::fs::PermissionsExt;
    let root = std::env::temp_dir().join(format!("image-cli-mlx-{}", std::process::id()));
    let install = root.join("pic.gturbo");
    let source = root.join(".pic.r.image-source");
    std::fs::create_dir_all(&install).unwrap();
    std::fs::write(
        install.join("manifest.json"),
        manifest("mflux-community/anima-turbo-mflux-q8"),
    )
    .unwrap();
    let helper = root.join("helper.sh");
    let script = |body: &str| {
        std::fs::write(&helper, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let output = root.join("out.png");
    let generate = |extra: &[&str]| {
        let out = bin()
            .env("TURBOSPARK_IMAGE_MLX_BIN", &helper)
            .args(["generate", "--model", install.to_str().unwrap()])
            .args(["--prompt", "a cat", "--seed", "7"])
            .args(["--output", output.to_str().unwrap()])
            .args(extra)
            .output()
            .unwrap();
        (
            out.status.code(),
            String::from_utf8_lossy(&out.stderr).to_string(),
        )
    };
    // The last argument is the path to write.
    let draw = format!(
        "echo \"$@\" > '{}'; echo progress transformer 1 8; for out; do :; done; printf png > \"$out\"",
        root.join("args").display()
    );
    script(&draw);

    let (code, stderr) = generate(&[]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("has no source weights"), "{stderr}");
    std::fs::create_dir_all(&source).unwrap();

    let (code, stderr) = generate(&["--steps", "9"]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("supports only 8 steps"), "{stderr}");
    let (code, stderr) = generate(&["--width", "500"]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("image dimensions"), "{stderr}");
    assert!(
        !root.join("args").exists(),
        "the helper ran on a bad request"
    );

    let (code, stderr) = generate(&[]);
    assert_eq!(code, Some(0), "{stderr}");
    assert_eq!(std::fs::read(&output).unwrap(), b"png");
    let args = std::fs::read_to_string(root.join("args")).unwrap();
    let expected = format!(
        "--family anima-turbo --source {} --prompt a cat --width 1024 --height 1024 --steps 8 --seed 7",
        source.display()
    );
    assert!(args.starts_with(&expected), "{args}");

    // LoRAs reach the helper strength first. A colon in a file name is part of
    // the name, and a bad value never starts the helper.
    std::fs::remove_file(&output).unwrap();
    let plain = root.join("flat.safetensors");
    let colon = root.join("a:2");
    std::fs::write(&plain, b"x").unwrap();
    std::fs::write(&colon, b"x").unwrap();
    let plain_half = format!("{}:0.5", plain.display());
    let (code, stderr) = generate(&["--lora", &plain_half, "--lora", colon.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{stderr}");
    let args = std::fs::read_to_string(root.join("args")).unwrap();
    let expected = format!(
        "--lora 0.5:{} --lora 1:{} --family",
        plain.display(),
        colon.display()
    );
    assert!(args.starts_with(&expected), "{args}");
    std::fs::remove_file(&output).unwrap();
    std::fs::remove_file(root.join("args")).unwrap();
    for (value, message) in [
        (format!("{}:9", plain.display()), "between -4 and 4"),
        (format!("{}:nan", plain.display()), "between -4 and 4"),
        (format!("{}:strong", plain.display()), "not a number"),
        (format!("{}.missing", plain.display()), "no LoRA file"),
    ] {
        let (code, stderr) = generate(&["--lora", &value]);
        assert_eq!(code, Some(1));
        assert!(stderr.contains(message), "{value}: {stderr}");
    }
    let nine = [["--lora", plain.to_str().unwrap()]; 9].concat();
    let (code, stderr) = generate(&nine);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("at most 8"), "{stderr}");
    assert!(!root.join("args").exists(), "the helper ran on a bad LoRA");

    // Z-Image needs the helper only for a LoRA, and has its own fix when the
    // install came from `turbospark pull`. Qwen-Image Turbo always needs it.
    let become_model =
        |id: &str| std::fs::write(install.join("manifest.json"), manifest(id)).unwrap();
    become_model("andrevp/Z-Image-Turbo-MLX-4bit");
    let (_, stderr) = generate(&[]);
    assert!(
        !root.join("args").exists(),
        "the helper drew a plain image: {stderr}"
    );
    let (code, stderr) = generate(&["--lora", plain.to_str().unwrap()]);
    assert_eq!(code, Some(0), "{stderr}");
    let args = std::fs::read_to_string(root.join("args")).unwrap();
    assert!(args.contains("--family z-image --source"), "{args}");
    assert!(args.contains("--steps 9"), "{args}");
    std::fs::remove_file(&output).unwrap();
    std::fs::remove_dir(&source).unwrap();
    let (_, stderr) = generate(&["--lora", plain.to_str().unwrap()]);
    assert!(
        stderr.contains("install it in the TurboSpark app"),
        "{stderr}"
    );
    std::fs::create_dir(&source).unwrap();
    become_model("Sawfwair/Qwen-Image-2.1-Turbo-MLX-Mixed-4bit");
    let (code, stderr) = generate(&["--height", "1008"]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("multiples of 32"), "{stderr}");
    let (code, stderr) = generate(&[]);
    assert_eq!(code, Some(0), "{stderr}");
    let args = std::fs::read_to_string(root.join("args")).unwrap();
    assert!(
        args.contains("--family qwen-image-2.1-turbo --source"),
        "{args}"
    );
    std::fs::remove_file(&output).unwrap();
    become_model("mflux-community/anima-turbo-mflux-q8");
    std::fs::write(&output, b"png").unwrap();

    // A helper that fails is an error, its output is shown, and nothing stays.
    std::fs::remove_file(&output).unwrap();
    script("echo MLX error: no kernels; exit 255");
    let (code, stderr) = generate(&[]);
    assert_eq!(code, Some(1));
    assert!(stderr.contains("MLX error: no kernels"), "{stderr}");
    assert!(!output.exists());
    let left = std::fs::read_dir(&root)
        .unwrap()
        .filter(|entry| {
            let name = entry.as_ref().unwrap().file_name();
            name.to_string_lossy().starts_with(".turbospark-mlx")
        })
        .count();
    assert_eq!(left, 0);
    std::fs::remove_dir_all(&root).unwrap();
}
