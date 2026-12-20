#![cfg(target_os = "macos")]
//! `--kv-bits` on Qwen2, whose K projection bias can dominate the key row.
//!
//! The codec's error is relative to the row's norm. On Qwen2.5-7B layer 0 one
//! head's K bias has norm 467 against under 10 in most layers, so quantizing
//! the biased row drowned the attention scores and the model repeated one
//! word. The other Qwen2 fixtures write a K bias near 0.01 and cannot see it.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use model_io::{ExpertCacheSlots, KvQuant, KV_RECENT_FIRST_ROWS, KV_RECENT_WINDOW};
use turbospark_repack::build_synthetic_qwen2_install_with_key_bias;
use turbospark_runtime::{
    ChunkedPrefillRunner, DraftPolicies, LogitProducer, RealForwardRunner, SteeringPolicy,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const VOCAB: i64 = 128;
/// The last layer is never quantized, so two layers is one quantized layer and
/// its error reaches the logits without a second one's on top.
const LAYERS: i64 = 2;
const CONTEXT: usize = 2048;
/// Rows a quantized cache also holds in FP16. A walk shorter than this reads
/// no packed row, and would pass whatever the codec did.
const HELD: usize = KV_RECENT_FIRST_ROWS + KV_RECENT_WINDOW;
const KV4: KvQuant = KvQuant::TurboQuant {
    k_bits: 4,
    v_bits: 4,
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-real-forward-qwen2-kv-quant-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn open_runner(dir: &Path, key_bias: f32, kv_quant: KvQuant) -> RealForwardRunner {
    let arch =
        build_synthetic_qwen2_install_with_key_bias(dir, VOCAB, LAYERS, "tiny-qwen2", key_bias)
            .expect("qwen2 install builds");
    RealForwardRunner::open_with_kv_quant(
        dir,
        arch,
        CONTEXT,
        ExpertCacheSlots::Fixed(4),
        DraftPolicies::off(),
        SteeringPolicy::off(),
        1,
        kv_quant,
    )
    .expect("qwen2 install opens")
}

fn tokens(count: usize) -> Vec<i32> {
    (0..count)
        .map(|i| ((i * 37 + i * i * 11 + 5) % VOCAB as usize) as i32)
        .collect()
}

/// Logits after each of `tokens` from `start` on, walked one at a time.
fn walk(runner: &mut RealForwardRunner, tokens: &[i32], start: usize) -> Vec<Vec<f32>> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &token)| {
            let mut head = vec![f16::from_f32(0.0); VOCAB as usize];
            runner.produce(token, start + i, &mut head).unwrap();
            head.iter().map(|v| v.to_f32()).collect()
        })
        .collect()
}

fn prefill(runner: &mut RealForwardRunner, tokens: &[i32], start: usize) -> Vec<f32> {
    let mut head = vec![f16::from_f32(0.0); VOCAB as usize];
    runner.prefill_chunk(tokens, start, &mut head).unwrap();
    head.iter().map(|v| v.to_f32()).collect()
}

/// `b`'s distance from `a`, as a share of `a`'s norm, averaged over rows. A
/// maximum saturates: these weights are random, so some row is always far off.
fn mean_error(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    let total: f32 = a
        .iter()
        .zip(b)
        .map(|(x, y)| norm(&mut x.iter().zip(y).map(|(p, q)| p - q)) / norm(&mut x.iter().copied()))
        .sum();
    total / a.len() as f32
}

/// A quantized cache's mean logit error over positions that read packed rows.
fn kv_error(key_bias: f32, quant: KvQuant) -> f32 {
    let ids = tokens(2 * HELD);
    let (a, b) = (TempDir::new(), TempDir::new());
    let fp16 = walk(&mut open_runner(&a.0, key_bias, KvQuant::Off), &ids, 0);
    let kv4 = walk(&mut open_runner(&b.0, key_bias, quant), &ids, 0);
    mean_error(&fp16[HELD + HELD / 2..], &kv4[HELD + HELD / 2..])
}

#[test]
fn a_large_key_bias_does_not_grow_the_quantization_error() {
    let small = kv_error(0.01, KV4);
    let large = kv_error(100.0, KV4);
    println!("kv4 logit error: K bias 0.01 -> {small}, K bias 100 -> {large}");
    assert!(small > 0.004, "packed rows must be read: {small}");
    assert!(
        large < small * 2.0,
        "K bias 100 moved the logits by {large}, K bias 0.01 by {small}"
    );
}

/// The wider width has to buy accuracy, or it only costs memory.
#[test]
fn six_bits_is_closer_to_fp16_than_four() {
    let kv6 = KvQuant::parse("6").unwrap();
    let (four, six) = (kv_error(40.0, KV4), kv_error(40.0, kv6));
    println!("logit error: 4 bits {four}, 6 bits {six}");
    assert!(six > 0.0 && six < four / 2.0, "6 bits {six}, 4 bits {four}");
}

/// The same rows are read from FP16 or packed storage depending on how long
/// ago they were written, so a replay, and a prompt no longer than the FP16
/// rows, must land on the walk's own bits.
#[test]
fn replay_and_short_chunked_prefill_match_the_token_walk() {
    let dir = TempDir::new();
    let mut runner = open_runner(&dir.0, 40.0, KV4);
    let ids = tokens(HELD + 90);
    let first = walk(&mut runner, &ids, 0);
    runner.reset();
    assert_eq!(first, walk(&mut runner, &ids, 0), "replay after reset");

    runner.reset();
    prefill(&mut runner, &ids[..7], 0);
    let chunked = prefill(&mut runner, &ids[7..12], 7);
    assert_eq!(chunked, first[11], "chunked prefill");
}

/// Batched prefill over a wrapped ring of FP16 rows, entered at positions that
/// do not line up with it. The rows a batch overwrites are read packed one
/// batch early, so this is a bound and not equality.
#[test]
fn batched_prefill_across_the_ring_stays_close_to_the_token_walk() {
    let dir = TempDir::new();
    let mut runner = open_runner(&dir.0, 40.0, KV4);
    let ids = tokens(3 * HELD);
    let walked = walk(&mut runner, &ids, 0);
    let mut batched = Vec::new();
    for cut in [HELD + 1, HELD + 77, 2 * HELD + 30, 3 * HELD] {
        runner.reset();
        prefill(&mut runner, &ids[..33], 0);
        batched.push((cut, prefill(&mut runner, &ids[33..cut], 33)));
    }
    for (cut, got) in &batched {
        let error = mean_error(&walked[cut - 1..*cut], std::slice::from_ref(got));
        println!("batched prefill to {cut}: {error}");
        assert!(error < 0.05, "prefill to {cut} moved the logits by {error}");
    }
}
