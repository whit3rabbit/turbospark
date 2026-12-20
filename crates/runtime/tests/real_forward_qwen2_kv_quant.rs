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
use model_io::{ExpertCacheSlots, KvQuant};
use turbospark_repack::build_synthetic_qwen2_install_with_key_bias;
use turbospark_runtime::{
    ChunkedPrefillRunner, DraftPolicies, LogitProducer, RealForwardRunner, SteeringPolicy,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const VOCAB: i64 = 128;
/// The last layer is never quantized, so two layers is one quantized layer and
/// its error reaches the logits without a second one's on top.
const LAYERS: i64 = 2;
const TOKENS: [i32; 12] = [5, 9, 2, 7, 1, 3, 8, 4, 6, 0, 11, 13];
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
        64,
        ExpertCacheSlots::Fixed(4),
        DraftPolicies::off(),
        SteeringPolicy::off(),
        1,
        kv_quant,
    )
    .expect("qwen2 install opens")
}

/// Logits after every token of [`TOKENS`], walked one at a time.
fn walk(runner: &mut RealForwardRunner) -> Vec<Vec<f32>> {
    runner.reset();
    TOKENS
        .iter()
        .enumerate()
        .map(|(position, &token)| {
            let mut head = vec![f16::from_f32(0.0); VOCAB as usize];
            runner.produce(token, position, &mut head).unwrap();
            head.iter().map(|v| v.to_f32()).collect()
        })
        .collect()
}

/// Mean over positions of the 4-bit cache's logit error, as a share of the
/// FP16 logits' norm. A maximum saturates: these weights are random, so some
/// position is always far off.
fn kv4_error(key_bias: f32) -> f32 {
    let (a, b) = (TempDir::new(), TempDir::new());
    let fp16 = walk(&mut open_runner(&a.0, key_bias, KvQuant::Off));
    let kv4 = walk(&mut open_runner(&b.0, key_bias, KV4));
    let norm = |v: &mut dyn Iterator<Item = f32>| v.map(|x| x * x).sum::<f32>().sqrt();
    let total: f32 = fp16
        .iter()
        .zip(&kv4)
        .map(|(x, y)| norm(&mut x.iter().zip(y).map(|(p, q)| p - q)) / norm(&mut x.iter().copied()))
        .sum();
    total / TOKENS.len() as f32
}

/// Measured 0.21 and 0.22 as shipped, and 0.22 and 0.91 with the bias
/// quantized inside the row.
#[test]
fn a_large_key_bias_does_not_grow_the_quantization_error() {
    let small = kv4_error(0.01);
    let large = kv4_error(100.0);
    println!("kv4 logit error: K bias 0.01 -> {small}, K bias 100 -> {large}");
    assert!(small > 0.0, "the quantized path must engage");
    assert!(
        large < small * 2.0,
        "K bias 100 moved the logits by {large}, K bias 0.01 by {small}"
    );
}

/// The angle row is rotated in place, so a chunk and a replay after `reset`
/// must each rewrite it rather than rotate what is already there.
#[test]
fn chunked_prefill_and_replay_match_the_token_walk() {
    let dir = TempDir::new();
    let mut runner = open_runner(&dir.0, 40.0, KV4);
    let first = walk(&mut runner);
    assert_eq!(first, walk(&mut runner), "replay after reset");

    runner.reset();
    let mut head = vec![f16::from_f32(0.0); VOCAB as usize];
    runner.prefill_chunk(&TOKENS[..7], 0, &mut head).unwrap();
    runner.prefill_chunk(&TOKENS[7..], 7, &mut head).unwrap();
    let chunked: Vec<f32> = head.iter().map(|v| v.to_f32()).collect();
    assert_eq!(&chunked, first.last().unwrap(), "chunked prefill");
}
