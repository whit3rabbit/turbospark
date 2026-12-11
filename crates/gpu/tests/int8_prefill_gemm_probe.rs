//! Synthetic GPU timing of the INT8-affine prefill GEMM
//! (`dequant_int8_gemm_simd`, up to 16 rows per dispatch) at Lumine2 / Qwen3.5-9B's
//! projection shapes, against M separate INT8 GEMVs (the per-token arm's
//! cost for the same M rows), at M = 2 to 16, at each row block the kernel accepts.
//!
//! Each sample is one command buffer over two distinct weight copies so a
//! matrix is never still cache-resident. Arms are interleaved per
//! repetition and the first round is discarded. Diagnostic only: synthetic
//! weights, not a frozen benchmark row. Run explicitly:
//!
//! ```sh
//! cargo test -p turbospark-gpu --release --test int8_prefill_gemm_probe -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use half::{bf16, f16};
use turbospark_gpu::{
    autorelease_pool, encode_dequant_int8_gemm_resident_blocked, encode_dequant_int8_gemv_resident,
    Int8ResidentMatrix, MetalContext,
};

/// (name, output rows, input width) of Qwen3.5-9B's projections.
const SHAPES: [(&str, usize, usize); 5] = [
    ("ffn gate/up", 12288, 4096),
    ("ffn down", 4096, 12288),
    ("attn q+gate / gdn qkv", 8192, 4096),
    ("o / out_proj / z", 4096, 4096),
    ("attn k/v", 1024, 4096),
];
const BATCHES: [usize; 5] = [2, 4, 8, 12, 16];
const MAX_BATCH: usize = 16;
const COPIES: usize = 2;
const REPS: usize = 5;

#[derive(Clone, Copy, Debug)]
enum Arm {
    Gemv16,
    Gemm { row_block: usize },
}

fn blob(rows: usize, cols: usize, seed: u64) -> (Vec<u8>, u64, u64) {
    let mut state = seed | 1;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32
    };
    let groups = rows * cols / 64;
    let mut out: Vec<u8> = (0..rows * cols).map(|_| next() as u8).collect();
    let scales = out.len() as u64;
    for _ in 0..groups {
        out.extend_from_slice(&bf16::from_f32(0.001).to_bits().to_le_bytes());
    }
    let biases = out.len() as u64;
    for _ in 0..groups {
        out.extend_from_slice(&bf16::from_f32(-0.1).to_bits().to_le_bytes());
    }
    (out, scales, biases)
}

#[test]
#[ignore = "performance probe on a real Metal device; run explicitly"]
fn int8_prefill_gemm_time_at_qwen35_9b_shapes() {
    let mut context = MetalContext::new().expect("Metal device");
    for (name, rows, cols) in SHAPES {
        let copies: Vec<_> = (0..COPIES)
            .map(|i| {
                let (data, scales, biases) = blob(rows, cols, 0xC0FFEE + i as u64);
                (context.new_buffer_with_data(&data), scales, biases)
            })
            .collect();
        let x_values: Vec<u8> = (0..MAX_BATCH * cols)
            .flat_map(|i| {
                f16::from_f32(((i % 13) as f32 - 6.0) / 64.0)
                    .to_bits()
                    .to_le_bytes()
            })
            .collect();
        let x = context.new_buffer_with_data(&x_values);
        let y = context.new_output_buffer((MAX_BATCH * rows * 2) as u64);
        println!(
            "{name} ({rows} x {cols}), {:.1} MB of weights",
            (rows * cols) as f64 / 1e6
        );
        for batch in BATCHES {
            let arms = [
                Arm::Gemv16,
                Arm::Gemm { row_block: 1 },
                Arm::Gemm { row_block: 2 },
                Arm::Gemm { row_block: 4 },
            ];
            let mut samples = vec![Vec::new(); arms.len()];
            for rep in 0..=REPS {
                for (a, &arm) in arms.iter().enumerate() {
                    let t = autorelease_pool(|| {
                        let pass = context.begin_pass();
                        for (buffer, scales, biases) in &copies {
                            let w = Int8ResidentMatrix {
                                buffer,
                                weights_offset: 0,
                                scales_offset: *scales,
                                biases_offset: *biases,
                                rows,
                                cols,
                            };
                            match arm {
                                Arm::Gemv16 => {
                                    for b in 0..batch {
                                        encode_dequant_int8_gemv_resident(
                                            &mut context,
                                            &pass,
                                            &w,
                                            (&x, (b * cols * 2) as u64),
                                            (&y, (b * rows * 2) as u64),
                                        )
                                        .expect("gemv encodes");
                                    }
                                }
                                Arm::Gemm { row_block } => {
                                    encode_dequant_int8_gemm_resident_blocked(
                                        &mut context,
                                        &pass,
                                        &w,
                                        (&x, 0),
                                        (&y, 0),
                                        batch,
                                        row_block,
                                    )
                                    .expect("gemm encodes")
                                }
                            }
                        }
                        pass.commit_and_wait_with_gpu_time()
                    });
                    if rep > 0 {
                        samples[a].push(t * 1e3 / COPIES as f64);
                    }
                }
            }
            let median = |s: &mut Vec<f64>| {
                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                s[s.len() / 2]
            };
            let base = median(&mut samples[0]);
            let flops = 2.0 * batch as f64 * rows as f64 * cols as f64;
            for (arm, s) in arms.iter().zip(samples.iter_mut()) {
                let m = median(s);
                println!(
                    "  M={batch:>2} {arm:?}: {m:.3} ms ({:.2} TFLOPS, {:.2}x the GEMVs)",
                    flops / (m * 1e-3) / 1e12,
                    base / m
                );
            }
        }
    }
}
