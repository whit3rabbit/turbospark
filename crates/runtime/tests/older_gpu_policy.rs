//! The handling for GPUs older than Apple9 (`gpu::GpuPolicy`), run on this
//! device: splitting a prefill chunk over several command buffers changes no
//! bit of its logits or of the state it leaves, for each family that encodes
//! a chunk in one buffer, and multi-row attention falls back to the per-row
//! loop when the compiled kernel allows too few threads.
//!
//! Inkling 2 splits too but has no synthetic install.
//! `real_forward_inkling2_prefill` covers it on a real one, under
//! `TURBOSPARK_PREFILL_LAYERS_PER_BUFFER`.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use gpu::GpuPolicy;
use half::f16;
use model_io::ArchConfig;
use turbospark_repack as repack;
use turbospark_runtime::{
    launch_count, ChunkedPrefillRunner, DraftPolicies, ExpertCacheSlots, LogitProducer,
    RealForwardRunner, SteeringPolicy,
};

const VOCAB: i64 = 64;
const LAYERS: i64 = 8;
const LAYERS_PER_BUFFER: usize = 3;

/// The launch counters are process-wide, so the cases here take turns.
fn alone() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    let guard = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    std::env::set_var("TURBOSPARK_LAUNCH_COUNT", "1");
    assert!(launch_count::enabled());
    guard
}

fn open(name: &str, build: impl FnOnce(&Path) -> ArchConfig) -> RealForwardRunner {
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "turbospark-older-gpu-{name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let arch = build(&dir);
    let runner = RealForwardRunner::open_with_slot_policy_speculation_steering_and_sessions(
        &dir,
        arch,
        4096,
        ExpertCacheSlots::Fixed(16),
        DraftPolicies::off(),
        SteeringPolicy::off(),
        1,
    )
    .expect(name);
    let _ = std::fs::remove_dir_all(&dir);
    runner
}

/// A vision pass must report a dispatch over the pipeline's thread limit as
/// an error. `commit_and_wait` and `commit` panic on one, and no GPU here
/// compiles a kernel that low, so the sources are what can be checked.
#[test]
fn no_vision_tower_commits_a_pass_that_would_panic() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vision");
    let mut found = Vec::new();
    let mut files = 0;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") {
            continue;
        }
        files += 1;
        let text = std::fs::read_to_string(&path).unwrap();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim_start();
            if line.starts_with("#[cfg(test)]") || line.starts_with("#[cfg(all(test") {
                break;
            }
            let panics = [".commit_and_wait()", ".commit()"];
            if !line.starts_with("//") && panics.iter().any(|call| line.contains(call)) {
                found.push(format!("{}:{}", path.display(), i + 1));
            }
        }
    }
    assert!(files > 10, "read {files} files from {}", dir.display());
    assert!(found.is_empty(), "use commit_checked: {found:#?}");
}

/// Prefills `rows` tokens as one chunk, then decodes one more. Returns both
/// rows' bits and the command buffers the chunk took.
fn run(runner: &mut RealForwardRunner, rows: usize) -> (Vec<u16>, u64) {
    let tokens: Vec<i32> = (0..rows as i32)
        .map(|i| (i * 7 + 3) % VOCAB as i32)
        .collect();
    runner.reset();
    let (mut chunk, mut next) = (
        vec![f16::ZERO; runner.vocab_size()],
        vec![f16::ZERO; runner.vocab_size()],
    );
    let _ = launch_count::take();
    runner
        .prefill_chunk(&tokens, 0, &mut chunk)
        .expect("prefill");
    let buffers = launch_count::take().command_buffers;
    runner.produce(5, rows, &mut next).expect("decode");
    let bits = chunk.iter().chain(&next).map(|v| v.to_bits()).collect();
    (bits, buffers)
}

#[test]
fn splitting_a_chunk_over_command_buffers_moves_no_bit() {
    let _turn = alone();
    type Build = fn(&Path) -> ArchConfig;
    let families: [(&str, Build); 6] = [
        ("qwen", |dir| {
            repack::build_synthetic_qwen_gdn_dense_install_at_bits(dir, VOCAB, LAYERS, "split", 4)
                .expect("qwen builds")
        }),
        ("qwen2", |dir| {
            repack::build_synthetic_qwen2_install(dir, VOCAB, LAYERS, "split")
                .expect("qwen2 builds")
        }),
        ("gemma4", |dir| {
            repack::build_synthetic_gemma4_dense_real_install(dir, VOCAB, LAYERS, 8, "split")
                .expect("gemma4 builds")
        }),
        ("museglimmer", |dir| {
            repack::build_synthetic_muse_glimmer_install(dir, VOCAB, LAYERS, "split")
                .expect("muse builds")
        }),
        ("lfm3", |dir| {
            repack::build_synthetic_lfm3_mlx_install(dir, VOCAB, LAYERS, "split", 128)
                .expect("lfm3 builds")
        }),
        ("spark", |dir| {
            repack::build_synthetic_spark_install(dir, VOCAB, LAYERS, "split")
                .expect("spark builds")
        }),
    ];
    for (name, build) in families {
        let mut runner = open(name, build);
        // Spark refuses the batched arm.
        let arms: &[bool] = if name == "spark" {
            &[false]
        } else {
            &[true, false]
        };
        for &batched in arms {
            runner.set_batched_gemv_prefill(batched);
            let mut policy = GpuPolicy::for_family(9);
            runner.set_gpu_policy(policy);
            let (whole, one) = run(&mut runner, 8);
            assert!(
                whole.iter().any(|&bits| bits != whole[0]),
                "{name}: degenerate logits"
            );
            policy.prefill_layers_per_buffer = Some(LAYERS_PER_BUFFER);
            runner.set_gpu_policy(policy);
            let (split, several) = run(&mut runner, 8);
            let arm = format!("{name}, batched {batched}");
            assert_eq!((one, several), (1, 3), "{arm}: command buffers");
            assert_eq!(split, whole, "{arm}: logits");
        }
    }
}

/// The two attention paths sum in different orders, so equality with the loop
/// shows which one ran.
#[test]
fn multi_row_attention_falls_back_when_the_threads_do_not_fit() {
    let _turn = alone();
    let mut runner = open("rows", |dir| {
        repack::build_synthetic_qwen_gdn_dense_install_with_dflash_wide_heads(
            dir, VOCAB, LAYERS, "rows", 4,
        )
        .expect("wide-head qwen builds")
    });
    const ROWS: usize = 48;
    let mut policy = GpuPolicy::for_family(9);
    runner.set_gpu_policy(policy);
    let (multi_row, _) = run(&mut runner, ROWS);
    runner.set_prefill_rows_attention(false);
    let (per_row, _) = run(&mut runner, ROWS);
    assert_ne!(
        multi_row, per_row,
        "this fixture cannot tell the paths apart"
    );
    runner.set_prefill_rows_attention(true);

    policy.check_attention_threads = true;
    runner.set_gpu_policy(policy);
    assert_eq!(run(&mut runner, ROWS).0, multi_row, "the kernel fits here");

    // A fresh scratch, as an install opened on the older GPU would build.
    runner.set_prefill_rows_attention(false);
    run(&mut runner, ROWS);
    runner.set_prefill_rows_attention(true);
    policy.simulated_thread_limit = Some(32);
    runner.set_gpu_policy(policy);
    assert_eq!(run(&mut runner, ROWS).0, per_row, "the fallback");
}
