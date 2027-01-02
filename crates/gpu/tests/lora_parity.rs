//! `encode_lora_delta` against an FP64 reference at SkyCUA's shapes: a square
//! projection, the widest input, the widest output, and a one-row batch.
#![cfg(target_os = "macos")]

use half::{bf16, f16};
use turbospark_gpu::{
    autorelease_pool, encode_lora_delta, read_half_buffer, LoraFactors, LoraScratch, MetalContext,
};

fn stream(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed;
    move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

#[test]
fn the_delta_matches_an_fp64_reference() {
    let mut context = MetalContext::new().expect("Metal device");
    for (rows, cols, rank, batch) in [
        (5120usize, 5120usize, 64usize, 3usize),
        (17408, 5120, 64, 2),
        (5120, 17408, 64, 2),
        (12288, 5120, 64, 1),
        (130, 192, 16, 65),
    ] {
        let mut next = stream((rows * 31 + cols) as u64);
        // Weights at a real adapter's size, so the delta stays near 1.
        let amp = 1.0 / (cols as f32).sqrt();
        let a: Vec<bf16> = (0..rank * cols)
            .map(|_| bf16::from_f32(next() * amp))
            .collect();
        let b: Vec<bf16> = (0..rows * rank)
            .map(|_| bf16::from_f32(next() * 0.5))
            .collect();
        let x: Vec<f16> = (0..batch * cols)
            .map(|_| f16::from_f32(next() * 4.0))
            .collect();
        // One row past the batch must stay untouched.
        let y: Vec<f16> = (0..(batch + 1) * rows)
            .map(|_| f16::from_f32(next()))
            .collect();
        let scale = 2.0f32;
        let bits = |v: &[f16]| -> Vec<u16> { v.iter().map(|x| x.to_bits()).collect() };
        let bbits = |v: &[bf16]| -> Vec<u16> { v.iter().map(|x| x.to_bits()).collect() };
        // Non-zero offsets, as one shared factor buffer has them.
        let mut factors = vec![0u16; 8];
        factors.extend(bbits(&a));
        let b_offset = factors.len() * 2;
        factors.extend(bbits(&b));
        let weights = context.new_buffer_with_data(&factors);
        let xb = context.new_buffer_with_data(&bits(&x));
        let yb = context.new_buffer_with_data(&bits(&y));
        let scratch = LoraScratch::new(&context, batch, rank, rows, cols);
        autorelease_pool(|| {
            let pass = context.begin_pass();
            encode_lora_delta(
                &mut context,
                &pass,
                LoraFactors {
                    a: (&weights, 16),
                    b: (&weights, b_offset as u64),
                    rank,
                    rows,
                    cols,
                },
                (&xb, 0),
                (&yb, 0),
                &scratch,
                batch,
                scale,
            )
            .expect("encode");
            pass.commit_and_wait();
        });
        let got = read_half_buffer(&yb, y.len());
        let mut worst = 0.0f64;
        let mut moved = 0.0f64;
        for m in 0..batch {
            let low: Vec<f64> = (0..rank)
                .map(|r| {
                    (0..cols)
                        .map(|c| a[r * cols + c].to_f64() * x[m * cols + c].to_f64())
                        .sum()
                })
                .collect();
            for n in 0..rows {
                let delta: f64 = (0..rank).map(|r| b[n * rank + r].to_f64() * low[r]).sum();
                let want = y[m * rows + n].to_f64() + f64::from(scale) * delta;
                // Half rounding is relative above 1.
                worst = worst.max((got[m * rows + n].to_f64() - want).abs() / want.abs().max(1.0));
                moved = moved.max(delta.abs());
            }
        }
        assert!(
            moved > 0.5,
            "{rows} x {cols}: the delta is too small to test"
        );
        assert!(worst < 6e-4, "{rows} x {cols}: {worst}");
        assert_eq!(
            bits(&got[batch * rows..]),
            bits(&y[batch * rows..]),
            "past the batch"
        );
    }
}

#[test]
fn a_shape_the_tile_cannot_step_is_refused() {
    assert!(LoraFactors::supported(64, 5120, 17408));
    assert!(!LoraFactors::supported(8, 5120, 5120));
    assert!(!LoraFactors::supported(64, 5120, 5121));
}
