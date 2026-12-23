#![cfg(target_os = "macos")]
//! `TURBOSPARK_RESID_CAPTURE` under chunked prefill keeps the LAST PROMPT
//! TOKEN's residual, the one the sequential walk keeps.
//!
//! The capture takes the first pass that needs logits and then disarms. Every
//! chunk ends on such a pass, so a driver that does not ask whether the chunk
//! ends the prompt records token `chunk - 1` of a longer prompt. That file has
//! the right shape and a plausible residual from the wrong place, and
//! `scripts/extract_direction.py` averages it in without a word.
//!
//! The variable is read at open, so one test does every family in turn, and
//! the arms behind a `OnceLock` switch run in a child process.

use std::path::{Path, PathBuf};

use half::f16;
use model_io::ArchConfig;
use turbospark_repack::{
    build_synthetic_dense_llama_install, build_synthetic_flint_install,
    build_synthetic_gemma4_real_install, build_synthetic_gpt_oss_gguf,
    build_synthetic_lfm3_mlx_install, build_synthetic_llama_real_install,
    build_synthetic_muse_glimmer_install, build_synthetic_muse_glimmer_install_with_dflash,
    build_synthetic_qwen_gdn_dense_install_at_bits,
    build_synthetic_qwen_gdn_dense_install_with_dflash, build_synthetic_qwen_gdn_moe_install,
    build_synthetic_spark_install, parse_gguf_header, peek_manifest_arch,
    write_gguf_install_streamed, MemoryRangeSource, SyntheticGptOssShape,
    GGUF_DEFAULT_MAX_HEADER_BYTES,
};
use turbospark_runtime::{
    ChunkedPrefillRunner, DflashDraftPolicy, DraftPolicies, LogitProducer, MtpDraftPolicy,
    RealForwardRunner, SpeculativeProducer,
};

const CAPTURE: &str = "TURBOSPARK_RESID_CAPTURE";
/// Three chunks, the last one partial.
const PROMPT: usize = 20;
const CHUNK: usize = 8;

type Build = fn(&Path) -> ArchConfig;

struct Case {
    name: &'static str,
    build: Build,
    drafter: bool,
}

fn gpt_oss(dir: &Path) -> ArchConfig {
    let (bytes, _) = build_synthetic_gpt_oss_gguf(SyntheticGptOssShape::default());
    let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse");
    let source = MemoryRangeSource::new(&bytes);
    write_gguf_install_streamed(dir, &header, &source, "gptoss", |_| {}).expect("install")
}

fn plain(name: &'static str, build: Build) -> Case {
    Case {
        name,
        build,
        drafter: false,
    }
}

fn cases() -> Vec<Case> {
    vec![
        // Already right before the others, and the shape they now follow.
        plain("gemma4", |d| {
            build_synthetic_gemma4_real_install(d, 256, 2, 16, 4, 8, "g4").expect("install")
        }),
        plain("gpt-oss", gpt_oss),
        plain("llama-dense", |d| {
            build_synthetic_dense_llama_install(d, 64, 2, "mistral").expect("install")
        }),
        plain("llama-moe", |d| {
            build_synthetic_llama_real_install(d, 64, 2, 8, "mixtral").expect("install")
        }),
        plain("qwen-dense", |d| {
            build_synthetic_qwen_gdn_dense_install_at_bits(d, 128, 4, "qwen35", 4)
                .expect("install");
            peek_manifest_arch(d).expect("peeks")
        }),
        plain("qwen-moe", |d| {
            build_synthetic_qwen_gdn_moe_install(d, 128, 4, 8, "qwen36").expect("install")
        }),
        plain("spark", |d| {
            build_synthetic_spark_install(d, 64, 4, "spark").expect("install")
        }),
        plain("muse", |d| {
            build_synthetic_muse_glimmer_install(d, 64, 4, "muse").expect("install")
        }),
        plain("flint", |d| {
            build_synthetic_flint_install(d, 64, "flint").expect("install")
        }),
        plain("lfm3", |d| {
            build_synthetic_lfm3_mlx_install(d, 64, 4, "lfm3", 64).expect("install")
        }),
        Case {
            name: "muse-dflash",
            build: |d| {
                build_synthetic_muse_glimmer_install_with_dflash(d, 64, 8, "muse").expect("install")
            },
            drafter: true,
        },
        Case {
            name: "qwen-dense-dflash",
            // The drafter's mask token and its trunk taps set both sizes.
            build: |d| {
                build_synthetic_qwen_gdn_dense_install_with_dflash(d, 248_100, 64, "q", 4)
                    .expect("install");
                peek_manifest_arch(d).expect("peeks")
            },
            drafter: true,
        },
    ]
}

#[derive(Clone, Copy, PartialEq)]
enum Walk {
    Sequential,
    Chunked,
}

/// Runs the prompt with the capture on and returns `(positions, residuals)`
/// from the files the drop writes.
fn capture(
    root: &Path,
    dir: &Path,
    arch: &ArchConfig,
    case: &Case,
    walk: Walk,
) -> (String, Vec<u8>) {
    let out = root.join("resid.json");
    std::env::set_var(CAPTURE, &out);
    let policies = DraftPolicies {
        mtp: MtpDraftPolicy::Off,
        dflash: match case.drafter && walk == Walk::Chunked {
            true => DflashDraftPolicy::Fixed(2),
            false => DflashDraftPolicy::Off,
        },
    };
    let runner =
        RealForwardRunner::open_with_options_and_speculation(dir, arch.clone(), 512, 8, policies);
    std::env::remove_var(CAPTURE);
    let mut runner = runner.expect("opens");
    // The arms that reproduce the sequential bits.
    runner.set_prefill_steel(false);
    runner.set_prefill_rows_attention(false);

    let tokens: Vec<i32> = (0..PROMPT as i32).map(|i| (i * 7 + 3) % 60).collect();
    let mut logits = vec![f16::from_f32(0.0); arch.vocab_size as usize];
    let last = PROMPT - 1;
    match walk {
        Walk::Sequential => {
            for (i, &t) in tokens.iter().enumerate() {
                if i == last {
                    runner.produce(t, i, &mut logits).expect("produce");
                } else {
                    runner.produce_prefill(t, i, &mut logits).expect("prefill");
                }
            }
        }
        Walk::Chunked => {
            for start in (0..PROMPT).step_by(CHUNK) {
                let end = (start + CHUNK).min(PROMPT);
                let span = &tokens[start..end];
                if case.drafter {
                    runner.prefill_chunk_priming_drafter(
                        span,
                        start,
                        &mut logits,
                        tokens.get(end).copied(),
                    )
                } else {
                    runner.prefill_chunk_with_status(span, start, &mut logits, end == PROMPT)
                }
                .expect("chunk");
            }
        }
    }
    // One more pass: the snapshot is the prompt's, not the last one run.
    if !case.drafter {
        runner.produce(1, PROMPT, &mut logits).expect("decode");
    }
    drop(runner);
    let header: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&out).expect("a header")).expect("JSON");
    let data = std::fs::read(out.with_extension("f32")).expect("a sidecar");
    let _ = std::fs::remove_file(&out);
    (header["positions"].to_string(), data)
}

#[test]
fn a_chunked_prompt_captures_its_last_token() {
    let root: PathBuf =
        std::env::temp_dir().join(format!("turbospark-resid-chunked-{}", std::process::id()));
    let mut wrong = Vec::new();
    for case in cases() {
        let dir = root.join(case.name);
        std::fs::create_dir_all(&dir).expect("create");
        let arch = (case.build)(&dir);
        let want = capture(&root, &dir, &arch, &case, Walk::Sequential);
        assert_eq!(want.0, format!("[{}]", PROMPT - 1), "{}", case.name);
        let got = capture(&root, &dir, &arch, &case, Walk::Chunked);
        if got.0 != want.0 {
            wrong.push(format!("{}: positions {}", case.name, got.0));
        } else if got.1 != want.1 {
            wrong.push(format!("{}: residuals differ from the walk's", case.name));
        }
    }
    let _ = std::fs::remove_dir_all(&root);
    assert!(wrong.is_empty(), "want position {}: {wrong:#?}", PROMPT - 1);
}

/// The families whose chunk entry point has a one-token-at-a-time fallback
/// behind a switch that is read once per process.
#[test]
fn the_sequential_fallbacks_capture_the_last_token_too() {
    let out = std::process::Command::new(std::env::current_exe().expect("this binary"))
        .args([
            "--exact",
            "a_chunked_prompt_captures_its_last_token",
            "--nocapture",
        ])
        .env("TURBOSPARK_FLINT_CHUNKED_PREFILL", "0")
        .env("TURBOSPARK_LFM3_CHUNKED_PREFILL", "0")
        .output()
        .expect("runs itself");
    let text = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{text}");
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("1 passed"),
        "the child ran the test"
    );
}
