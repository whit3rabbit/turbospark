#![cfg(target_os = "macos")]
//! Parity for the Metal 4 tensor-op INT4 GEMM
//! (`encode_dequant_int4_gemm_tensorop`, `docs/designs/tensor-ops.md`).
//!
//! Same bar as the Steel parity test: an FP64 CPU reference within
//! `0.005 x max |row|`, because the operands are rounded to FP16 and the
//! tensor op reduces in its own order. Every case also runs Steel on the same
//! inputs where Steel fits, so a regression that moves both the same way does
//! not pass on the reference alone. Output buffers are sentinel-filled so a
//! masked store that skips a cell or spills past the end shows.
//!
//! On M4 `matmul2d` runs as shader code; on M5-class GPUs it runs on the
//! matrix units. This test is the first item of the M5 gate. On an OS that
//! cannot compile Metal 4 it reports and returns.

use half::{bf16, f16};
use turbospark_gpu::{
    autorelease_pool, encode_dequant_int4_gemm_steel, encode_dequant_int4_gemm_tensorop,
    read_half_buffer, steel_supports, tensorop_available, tensorop_supports, Int4ResidentMatrix,
    MetalContext, SteelTile,
};

fn lcg(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed | 1;
    move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 33
    }
}

struct Fixture {
    blob: Vec<u8>,
    weights_offset: usize,
    scales_offset: usize,
    biases_offset: usize,
    rows: usize,
    cols: usize,
}

/// `pad` leading bytes put the weights at that offset; 2 reproduces the
/// resident layout's 2-byte (not 4-byte) alignment.
fn fixture(rows: usize, cols: usize, pad: usize) -> Fixture {
    let mut next = lcg(0x7E45 ^ (rows * 31 + cols) as u64);
    let groups = rows * cols / 64;
    let mut blob = vec![0u8; pad];
    let weights_offset = blob.len();
    blob.extend((0..rows * cols / 2).map(|_| next() as u8));
    let scales_offset = blob.len();
    for _ in 0..groups {
        let s = 0.004 + (next() % 1000) as f32 * 2.6e-5;
        blob.extend_from_slice(&bf16::from_f32(s).to_bits().to_le_bytes());
    }
    let biases_offset = blob.len();
    for _ in 0..groups {
        let b = -0.12 + (next() % 1000) as f32 * 2.4e-4;
        blob.extend_from_slice(&bf16::from_f32(b).to_bits().to_le_bytes());
    }
    Fixture {
        blob,
        weights_offset,
        scales_offset,
        biases_offset,
        rows,
        cols,
    }
}

fn activations(batch: usize, cols: usize) -> Vec<f16> {
    let mut next = lcg(0xAC7 ^ (batch * 7 + cols) as u64);
    (0..batch * cols)
        .map(|_| f16::from_f32(((next() % 2001) as f32 - 1000.0) / 2000.0))
        .collect()
}

fn reference(fx: &Fixture, x: &[f16], batch: usize) -> Vec<f64> {
    let bf = |offset: usize| {
        bf16::from_bits(u16::from_le_bytes([fx.blob[offset], fx.blob[offset + 1]])).to_f64()
    };
    let mut y = vec![0.0f64; batch * fx.rows];
    for r in 0..fx.rows {
        for b in 0..batch {
            let mut acc = 0.0f64;
            for c in 0..fx.cols {
                let byte = fx.blob[fx.weights_offset + (r * fx.cols + c) / 2];
                let q = if c % 2 == 0 { byte & 15 } else { byte >> 4 } as f64;
                let g = (r * fx.cols + c) / 64;
                let w = q * bf(fx.scales_offset + 2 * g) + bf(fx.biases_offset + 2 * g);
                acc += w * x[b * fx.cols + c].to_f64();
            }
            y[b * fx.rows + r] = acc;
        }
    }
    y
}

fn bytes(v: &[f16]) -> Vec<u8> {
    v.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect()
}

/// Worst `|got - want| / max |want row|` over every output row.
fn worst_row_error(got: &[f16], want: &[f64], rows: usize) -> f64 {
    want.chunks(rows)
        .zip(got.chunks(rows))
        .map(|(w, g)| {
            let scale = w.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-6);
            w.iter()
                .zip(g)
                .map(|(a, b)| (b.to_f64() - a).abs() / scale)
                .fold(0.0, f64::max)
        })
        .fold(0.0, f64::max)
}

const BOUND: f64 = 0.005;
const SENTINEL: u8 = 0xFF;
/// Bytes past the output the kernel must leave alone.
const TAIL: usize = 64;

/// `None` when this OS cannot build the Metal 4 pipeline.
fn context() -> Option<MetalContext> {
    let mut context = MetalContext::new().expect("Metal device");
    if tensorop_available(&mut context) {
        Some(context)
    } else {
        eprintln!("tensor-op parity skipped: Metal 4 tensor ops do not compile on this OS");
        None
    }
}

fn check(rows: usize, cols: usize, pad: usize, batches: &[usize]) {
    let Some(mut context) = context() else {
        return;
    };
    let fx = fixture(rows, cols, pad);
    let buffer = context.new_buffer_with_data(&fx.blob);
    let matrix = Int4ResidentMatrix {
        buffer: &buffer,
        weights_offset: fx.weights_offset as u64,
        scales_offset: fx.scales_offset as u64,
        biases_offset: fx.biases_offset as u64,
        rows,
        cols,
    };
    assert!(tensorop_supports(&matrix), "{rows}x{cols} must fit");
    for &batch in batches {
        let x = activations(batch, cols);
        let want = reference(&fx, &x, batch);
        let x_buf = context.new_buffer_with_data(&bytes(&x));
        let out_bytes = batch * rows * 2;
        let y = context.new_buffer_with_data(&vec![SENTINEL; out_bytes + TAIL]);
        autorelease_pool(|| {
            let pass = context.begin_pass();
            encode_dequant_int4_gemm_tensorop(
                &mut context,
                &pass,
                &matrix,
                (&x_buf, 0),
                (&y, 0),
                batch,
            )
            .expect("tensor-op encodes");
            pass.commit_and_wait();
        });
        let got = read_half_buffer(&y, batch * rows);
        assert!(
            got.iter().all(|v| v.to_f32().is_finite()),
            "{rows}x{cols} batch {batch}: non-finite output (an unwritten sentinel cell?)"
        );
        // SAFETY of the read: the buffer is shared, the pass has completed.
        let tail =
            unsafe { std::slice::from_raw_parts((y.contents() as *const u8).add(out_bytes), TAIL) };
        assert!(
            tail.iter().all(|&b| b == SENTINEL),
            "{rows}x{cols} batch {batch}: stored past the output"
        );
        let err = worst_row_error(&got, &want, rows);
        assert!(
            err < BOUND,
            "{rows}x{cols} pad {pad} batch {batch}: worst row error {err}"
        );

        let tile = SteelTile::M32K32N32;
        if steel_supports(&matrix, tile) {
            let steel_y = context.new_output_buffer(out_bytes as u64);
            autorelease_pool(|| {
                let pass = context.begin_pass();
                encode_dequant_int4_gemm_steel(
                    &mut context,
                    &pass,
                    &matrix,
                    (&x_buf, 0),
                    (&steel_y, 0),
                    batch,
                    tile,
                )
                .expect("steel encodes");
                pass.commit_and_wait();
            });
            let steel = read_half_buffer(&steel_y, batch * rows);
            let as_f64: Vec<f64> = steel.iter().map(|v| v.to_f64()).collect();
            // Same operands, different summation order: the two should agree
            // far more closely than either agrees with the FP64 reference.
            let diff = worst_row_error(&got, &as_f64, rows);
            assert!(
                diff < BOUND,
                "{rows}x{cols} batch {batch}: tensor-op and Steel differ by {diff}"
            );
        }
    }
}

#[test]
fn small_shapes_and_ragged_batches_match_the_reference() {
    check(64, 128, 0, &[1, 5, 32, 33]);
}

#[test]
fn wider_batches_match_the_reference() {
    check(256, 512, 0, &[16, 64, 70]);
}

#[test]
fn a_qwen38_width_input_matches_the_reference() {
    check(128, 5120, 0, &[3, 64]);
}

#[test]
fn a_two_byte_aligned_weight_offset_matches_the_reference() {
    check(128, 1024, 2, &[16, 40]);
}

#[test]
fn output_rows_that_are_not_a_whole_tile_are_masked() {
    // 48 is Qwen3.8's GDN a/b; 40 and 17 are other remainders.
    check(48, 5120, 0, &[1, 16, 33]);
    check(40, 256, 0, &[7]);
    check(17, 128, 2, &[32]);
}

#[test]
fn shapes_the_kernel_cannot_serve_are_reported() {
    let context = MetalContext::new().expect("Metal device");
    let buffer = context.new_buffer_with_data(&[0u8; 64]);
    let matrix = |rows, cols| Int4ResidentMatrix {
        buffer: &buffer,
        weights_offset: 0,
        scales_offset: 0,
        biases_offset: 0,
        rows,
        cols,
    };
    assert!(tensorop_supports(&matrix(48, 5120)));
    assert!(!tensorop_supports(&matrix(64, 96)));
    assert!(!tensorop_supports(&matrix(0, 64)));
}
