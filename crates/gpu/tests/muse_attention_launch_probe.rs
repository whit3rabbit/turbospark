//! Synthetic GPU timing of one-row decode attention at Muse Glimmer's shape
//! (head_dim 128, 32 Q heads over 2 KV heads): the barrier kernel against the
//! GQA-shared partial at several (simdgroups, chunks, unroll) launches.
//! `gqa_launch` was swept at Qwen3.8's shape
//! (`qwen38_attention_decode_probe.rs`), so this asks whether Muse wants
//! another one.
//!
//! Each sample is one command buffer over 16 distinct layer K/V buffers, arms
//! interleaved per repetition in rotating order, first round discarded.
//! Diagnostic only: synthetic K/V, no model, and not a frozen row.
//!
//! ```sh
//! cargo test -p turbospark-gpu --release --test muse_attention_launch_probe -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use half::f16;
use turbospark_gpu::{
    autorelease_pool, encode_attention_decode, encode_attention_decode_gqa, AttentionScratch,
    MetalContext,
};

const HEAD_DIM: u32 = 128;
const NUM_Q_HEADS: u32 = 32;
const NUM_KV_HEADS: u32 = 2;
const LAYERS: usize = 16;
const REPS: usize = 11;
const RING: u32 = 2176;
/// (sequence length, first position attended, ring): the full layers' linear
/// cache, then a sliding layer's wrapped ring.
const SPANS: [(u32, u32, u32); 6] = [
    (200, 0, 0),
    (1024, 0, 0),
    (2916, 868, RING),
    (2916, 0, 0),
    (6000, 0, 0),
    (12_000, 0, 0),
];
/// `None` is the barrier kernel, the second entry the production launch.
const ARMS: [Option<(u32, u32, u32)>; 9] = [
    None,
    Some((8, 8, 4)),
    Some((8, 4, 4)),
    Some((8, 16, 4)),
    Some((8, 8, 2)),
    Some((4, 8, 4)),
    Some((4, 16, 4)),
    Some((16, 4, 4)),
    Some((16, 8, 4)),
];

#[test]
#[ignore = "performance probe on a real Metal device; run explicitly"]
fn muse_decode_attention_time_by_launch() {
    let mut context = MetalContext::new().expect("Metal device");
    let max_seq = SPANS.iter().map(|s| s.0).max().unwrap() as usize;
    let kv_width = (NUM_KV_HEADS * HEAD_DIM) as usize;
    let q_width = (NUM_Q_HEADS * HEAD_DIM) as usize;
    let halfs = |n: usize, f: &dyn Fn(f32) -> f32| -> Vec<u8> {
        (0..n)
            .flat_map(|i| f16::from_f32(f(i as f32)).to_bits().to_le_bytes())
            .collect()
    };
    let q = context.new_buffer_with_data(&halfs(q_width, &|i| (i * 0.019).sin() * 0.5));
    let kv: Vec<_> = (0..LAYERS)
        .map(|layer| {
            let phase = layer as f32 * 0.37;
            let n = max_seq * kv_width;
            (
                context.new_buffer_with_data(&halfs(n, &|i| (i * 0.0007 + phase).cos() * 0.3)),
                context
                    .new_buffer_with_data(&halfs(n, &|i| 0.7 + (i * 0.0011 + phase).sin() * 0.3)),
            )
        })
        .collect();
    let out = context.new_output_buffer((q_width * 2) as u64);
    let scratch = AttentionScratch::new(&context, NUM_Q_HEADS, HEAD_DIM);
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for (seq_len, kv_start, ring) in SPANS {
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); ARMS.len()];
        for rep in 0..=REPS {
            for turn in 0..ARMS.len() {
                let arm = (turn + rep) % ARMS.len();
                let seconds = autorelease_pool(|| {
                    let pass = context.begin_pass();
                    for (k, v) in &kv {
                        let (q, out) = ((&q, 0), (&out, 0));
                        let (hd, nq, nkv) = (HEAD_DIM, NUM_Q_HEADS, NUM_KV_HEADS);
                        match ARMS[arm] {
                            None => encode_attention_decode(
                                &mut context,
                                &pass,
                                q,
                                k,
                                v,
                                &scratch,
                                out,
                                hd,
                                nq,
                                nkv,
                                seq_len,
                                kv_start,
                                ring,
                                scale,
                                None,
                            ),
                            Some((simdgroups, chunks, unroll)) => encode_attention_decode_gqa(
                                &mut context,
                                &pass,
                                q,
                                k,
                                v,
                                &scratch,
                                out,
                                hd,
                                nq,
                                nkv,
                                seq_len,
                                kv_start,
                                ring,
                                scale,
                                None,
                                simdgroups,
                                chunks,
                                unroll,
                            ),
                        }
                        .expect("encode");
                    }
                    pass.commit_and_wait_with_gpu_time()
                });
                if rep > 0 {
                    samples[arm].push(seconds * 1e6 / LAYERS as f64);
                }
            }
        }
        println!("seq {seq_len}, from {kv_start}, ring {ring}: us per layer, median (min)");
        for (arm, times) in ARMS.iter().zip(&mut samples) {
            times.sort_by(f64::total_cmp);
            let label = arm.map_or("barrier".to_string(), |a| format!("gqa {a:?}"));
            println!(
                "  {label:<16} {:>8.1} ({:>8.1})",
                times[times.len() / 2],
                times[0]
            );
        }
    }
}
