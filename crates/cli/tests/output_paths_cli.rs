//! The audio and image commands check where they will write before they open a
//! model, and never write over the recording they read.

use std::path::{Path, PathBuf};
use std::process::Command;

fn temp(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("output-paths-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // The commands print the path as given, so compare against a real one.
    dir.canonicalize().unwrap()
}

/// Each command with everything but its output and its recording. The model
/// does not exist, so an answer about paths came before any model work.
const COMMANDS: [(&str, &str, &[&str], &str); 4] = [
    (
        "clone",
        env!("CARGO_BIN_EXE_turbospark-clone"),
        &["speak", "--model", "/no/model", "--text", "hi", "--consent"],
        "--reference",
    ),
    (
        "speak",
        env!("CARGO_BIN_EXE_turbospark-speak"),
        &[
            "--model",
            "/no/model",
            "--text",
            "hi",
            "--consent",
            "--reference-text",
            "words",
        ],
        "--reference",
    ),
    (
        "music",
        env!("CARGO_BIN_EXE_turbospark-music"),
        &[
            "generate",
            "--model",
            "/no/model",
            "--caption",
            "folk",
            "--lyrics",
            "[instrumental]",
        ],
        "--source",
    ),
    (
        "enhance",
        env!("CARGO_BIN_EXE_turbospark-enhance"),
        &["--model", "/no/model"],
        "--input",
    ),
];

fn run(bin: &str, home: &Path, args: &[&str], extra: &[&str]) -> (Option<i32>, String) {
    let output = Command::new(bin)
        .env("TURBOSPARK_HOME", home)
        .current_dir(home)
        .args(args)
        .args(extra)
        .output()
        .unwrap();
    (
        output.status.code(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// A readable WAV: one tenth of a second of mono silence at 24 kHz.
fn recording(path: &Path) -> Vec<u8> {
    let bytes = audio::write_wav_i16(&audio::Waveform::mono(24_000, vec![0.0; 2_400]).unwrap());
    std::fs::write(path, &bytes).unwrap();
    bytes
}

#[test]
fn a_missing_output_directory_is_refused_before_the_model() {
    let dir = temp("missing");
    recording(&dir.join("take.wav"));
    for (name, bin, args, input) in COMMANDS {
        let base = [input, "take.wav", "--output"];
        let to = |output: &'static str| [&base[..], &[output]].concat();
        let (code, stderr) = run(bin, &dir, args, &to("songs/out.wav"));
        assert_eq!(code, Some(1), "{name}: {stderr}");
        assert!(
            stderr.contains("output parent is not a directory: songs"),
            "{name}: {stderr}"
        );
        // An existing folder is no file name either.
        let (code, stderr) = run(bin, &dir, args, &to("."));
        assert_eq!(code, Some(1), "{name}: {stderr}");
        assert!(stderr.contains("output is a directory"), "{name}: {stderr}");
        // What an unset shell variable passes.
        let (code, stderr) = run(bin, &dir, args, &to(""));
        assert!(matches!(code, Some(1 | 2)), "{name}: {stderr}");
        assert!(stderr.contains("empty"), "{name}: {stderr}");
        // A bare name is fine, so what fails next is the model.
        let (code, stderr) = run(bin, &dir, args, &to("out.wav"));
        assert_eq!(code, Some(1), "{name}: {stderr}");
        assert!(stderr.contains("/no/model"), "{name}: {stderr}");
    }
    let (name, bin, args, _) = COMMANDS[3];
    let extra = ["--input", "take.wav", "--output", "out.wav"];
    let background = [&extra[..], &["--background", "songs/bg.wav"]].concat();
    let (code, stderr) = run(bin, &dir, args, &background);
    assert_eq!(code, Some(1), "{name}: {stderr}");
    assert!(
        stderr.contains("output parent is not a directory: songs"),
        "{name}: {stderr}"
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(unix)]
#[test]
fn an_output_that_is_the_recording_is_refused_however_it_is_spelled() {
    let dir = temp("same");
    let take = dir.join("take.wav");
    let bytes = recording(&take);
    std::os::unix::fs::symlink(&take, dir.join("link.wav")).unwrap();
    std::fs::hard_link(&take, dir.join("hard.wav")).unwrap();
    std::fs::create_dir(dir.join("sub")).unwrap();
    let absolute = take.to_str().unwrap();
    for (name, bin, args, input) in COMMANDS {
        for output in [
            "take.wav",
            "./take.wav",
            absolute,
            "sub/../take.wav",
            "link.wav",
            "hard.wav",
        ] {
            let extra = [input, "take.wav", "--output", output];
            let (code, stderr) = run(bin, &dir, args, &extra);
            assert_eq!(code, Some(2), "{name} {output}: {stderr}");
            assert!(
                stderr.contains(&format!("differ from {input}")),
                "{name} {output}: {stderr}"
            );
        }
    }
    let (_, bin, args, _) = COMMANDS[3];
    for (output, background, message) in [
        ("out.wav", "./take.wav", "differ from --input"),
        ("out.wav", "sub/../out.wav", "differ from --output"),
    ] {
        let extra = ["--input", "take.wav", "--output", output];
        let extra = [&extra[..], &["--background", background]].concat();
        let (code, stderr) = run(bin, &dir, args, &extra);
        assert_eq!(code, Some(2), "{background}: {stderr}");
        assert!(stderr.contains(message), "{background}: {stderr}");
    }
    assert_eq!(
        std::fs::read(&take).unwrap(),
        bytes,
        "the recording changed"
    );
    let _ = std::fs::remove_dir_all(dir);
}

/// A take drawn without --seed can be made again only if its seed is known,
/// so it is shown before anything that can fail or be interrupted.
#[test]
fn speak_names_its_seed_before_the_model_opens() {
    let dir = temp("seed");
    let model = dir.join("model");
    std::fs::create_dir(&model).unwrap();
    std::fs::write(model.join("config.json"), r#"{"model_type":"fish_drama3"}"#).unwrap();
    let args = ["--model", "model", "--text", "hi", "--output", "out.wav"];
    let bin = env!("CARGO_BIN_EXE_turbospark-speak");
    let (code, stderr) = run(bin, &dir, &args, &["--seed", "4711"]);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code, Some(1), "the model is a stub: {stderr}");
    assert!(stderr.lines().any(|line| line == "seed 4711"), "{stderr}");
}

#[test]
fn pull_image_takes_a_bare_out_name() {
    let dir = temp("pull-image");
    std::fs::create_dir(dir.join("source")).unwrap();
    let revision = "0".repeat(40);
    let (code, stderr) = run(
        env!("CARGO_BIN_EXE_turbospark-model"),
        &dir,
        &["pull-image", "--source", "source", "--alias", "x"],
        &[
            "--model-id",
            "a/b",
            "--model-revision",
            &revision,
            "--out",
            "my.gturbo",
        ],
    );
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(code, Some(1), "{stderr}");
    // The empty source is refused, which is past the output checks.
    assert!(!stderr.contains("output parent"), "{stderr}");
    assert!(stderr.contains("source"), "{stderr}");
}
