#![cfg(target_os = "macos")]
//! A chunked prefill whose expert read fails must not return while a routed
//! pass it committed is still running.
//!
//! With two slot banks the drivers read token `t + 1`'s experts while token
//! `t`'s pass runs over the other bank. The slots are host memory behind
//! no-copy Metal buffers, so Metal does not keep them alive: a caller that
//! drops the runner on the error frees memory the GPU is reading. The driver
//! has to hold the pass with `CommittedPass::waiting_on_drop`.
//!
//! Counted rather than raced: `passes_dropped_unwaited` counts every pass
//! dropped without a wait, however fast the GPU was. A layer's experts are
//! cut off at every expert boundary in turn, over several prompts, so some
//! pair lets a first token through and fails a later one.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use turbospark_repack::{
    build_synthetic_flint_install, build_synthetic_gpt_oss_gguf,
    build_synthetic_llama_real_install, build_synthetic_qwen4_exp_decode_install,
    build_synthetic_qwen_gdn_moe_install, parse_gguf_header, write_gguf_install_streamed,
    MemoryRangeSource, SyntheticGptOssShape, GGUF_DEFAULT_MAX_HEADER_BYTES,
};
use turbospark_runtime::{ChunkedPrefillRunner, RealForwardRunner};

/// One micro-batch, so nothing but the routed loop's own pass can be pending.
const TOKENS: i32 = 16;
const CONTEXT: usize = 512;
const PROMPTS: i32 = 6;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-in-flight-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn blobs(dir: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir.join("packed_experts"))
        .expect("a MoE install has packed experts")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.extension().is_some_and(|e| e == "bin"))
        .collect();
    found.sort();
    found
}

/// Cuts `family`'s last expert blob at every expert boundary and prefills.
/// `arm` picks the driver path under test.
fn check(
    family: &str,
    slots: usize,
    build: impl Fn(&Path) -> model_io::ArchConfig,
    arm: impl Fn(&mut RealForwardRunner),
) {
    let dir = TempDir::new(family);
    let arch = build(&dir.0);
    let experts = arch.num_experts as u64;
    let blob = blobs(&dir.0).pop().expect("at least one layer");
    let whole = std::fs::read(&blob).expect("the blob");
    let mut failures = 0;
    for kept in 0..=experts {
        for seed in 0..PROMPTS {
            std::fs::write(&blob, &whole).expect("restore");
            let mut runner =
                RealForwardRunner::open_with_options(&dir.0, arch.clone(), CONTEXT, slots)
                    .expect("opens");
            arm(&mut runner);
            // After the open, which checks every length: the streamer keeps
            // the file open, so it reads this cut.
            std::fs::OpenOptions::new()
                .write(true)
                .open(&blob)
                .and_then(|f| f.set_len(whole.len() as u64 / experts * kept))
                .expect("truncate");

            let tokens: Vec<i32> = (0..TOKENS)
                .map(|i| (i * (7 + 2 * seed) + 3 + seed) % 60)
                .collect();
            let mut logits = vec![f16::from_f32(0.0); arch.vocab_size as usize];
            let before = runner.passes_dropped_unwaited();
            let result = runner.prefill_chunk(&tokens, 0, &mut logits);
            let dropped = runner.passes_dropped_unwaited() - before;
            if kept == experts {
                result.expect("the whole blob prefills");
            } else if result.is_err() {
                failures += 1;
                assert_eq!(
                    dropped, 0,
                    "{family}, prompt {seed}, {kept} of {experts} experts readable: the failed \
                     prefill left {dropped} routed pass(es) running over the expert slots"
                );
            }
        }
    }
    assert!(failures > 1, "{family}: only {failures} cuts failed a read");
}

fn per_token(runner: &mut RealForwardRunner) {
    runner.set_batched_gemv_prefill(false);
    runner.set_routed_batch_prefill(false);
    runner.set_routed_pipeline(true);
}

fn read_ahead(runner: &mut RealForwardRunner) {
    runner.set_batched_gemv_prefill(true);
    runner.set_routed_batch_prefill(true);
    runner.set_routed_batch_overlap(true);
}

#[test]
fn flint_waits_for_its_routed_pass_when_a_read_fails() {
    check(
        "flint",
        8,
        |dir| build_synthetic_flint_install(dir, 64, "flint-toy").expect("install"),
        per_token,
    );
}

#[test]
fn llama_moe_waits_for_its_routed_pass_when_a_read_fails() {
    check(
        "llama-moe",
        4,
        |dir| build_synthetic_llama_real_install(dir, 64, 2, 8, "tiny-mixtral").expect("install"),
        per_token,
    );
}

fn gpt_oss(dir: &Path, shape: SyntheticGptOssShape) -> model_io::ArchConfig {
    let (bytes, _) = build_synthetic_gpt_oss_gguf(shape);
    let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("parse");
    let source = MemoryRangeSource::new(&bytes);
    write_gguf_install_streamed(dir, &header, &source, "gptoss", |_| {}).expect("install")
}

#[test]
fn gpt_oss_waits_for_its_routed_pass_when_a_read_fails() {
    check(
        "gpt-oss",
        4,
        |dir| gpt_oss(dir, SyntheticGptOssShape::default()),
        per_token,
    );
}

fn qwen_moe(dir: &Path, experts: i64) -> model_io::ArchConfig {
    build_synthetic_qwen_gdn_moe_install(dir, 128, 4, experts, "tiny-qwen36").expect("install")
}

#[test]
fn qwen_moe_waits_for_its_routed_pass_when_a_read_fails() {
    check("qwen-moe", 16, |dir| qwen_moe(dir, 32), per_token);
}

/// Several sub-batches per layer need more experts than one argument buffer
/// binds, hence 128.
#[test]
fn qwen_moe_waits_for_its_read_ahead_when_a_read_fails() {
    check("qwen-moe-ahead", 64, |dir| qwen_moe(dir, 128), read_ahead);
}

fn qwen4(dir: &Path) -> model_io::ArchConfig {
    build_synthetic_qwen4_exp_decode_install(dir, 2048, "qwen4").expect("install")
}

#[test]
fn qwen4_waits_for_its_routed_pass_when_a_read_fails() {
    check("qwen4", 16, qwen4, per_token);
}
