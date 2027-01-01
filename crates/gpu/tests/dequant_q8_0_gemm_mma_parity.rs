//! Holds `dequant_q8_0_gemm_mma` (the matrix-unit Q8_0 GEMM behind
//! `TURBOSPARK_QWEN4_PREFILL_Q8_MMA`) to its contract on real Metal. It is
//! NOT bit-identical to the GEMV, so the contract is:
//!
//! 1. Error against an f64 reference within one FP16 rounding step of each
//!    row's largest output, like the scalar GEMV it replaces.
//! 2. A token row's bits do not depend on the batch width or on the other
//!    rows: B rows at once equal each row run alone, at every width. That is
//!    what makes a prompt's result independent of how it was chunked.
//! 3. It is a different kernel from the GEMV (some bit differs), so the
//!    first two checks are not passing on the scalar path by accident.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_gpu::{
    dequant_q8_0_gemm_mma_resident, dequant_q8_0_gemv_resident, KQuantBatchType,
    KQuantResidentMatrix, MetalContext, Q8_0ResidentMatrix, MAX_BATCH_ROWS,
};

fn lcg(seed: u32) -> impl FnMut() -> u32 {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s
    }
}

fn activations(n: usize, seed: u32) -> Vec<f16> {
    let mut next = lcg(seed);
    (0..n)
        .map(|_| f16::from_f32(((next() >> 8) as f32 / (1u32 << 23) as f32) - 1.0))
        .collect()
}

/// A small finite f16 super-scale, so no block decodes to Inf or NaN (random
/// bytes would, and a NaN compares unequal to itself bit for bit only by
/// luck).
fn scale_bytes(next: &mut impl FnMut() -> u32) -> [u8; 2] {
    let v = 0.001 + (next() % 1000) as f32 * 0.00002;
    f16::from_f32(v).to_le_bytes()
}

/// `m` rows of random K-quant blocks with sane super-scales patched in.
/// Every other byte (sub-scales, mins, quants) is uniformly random, which
/// covers the split 6-bit scales of Q4_K and the signed scales of Q6_K.
fn random_rows(kind: KQuantBatchType, m: usize, n: usize, seed: u32) -> Vec<u8> {
    let (block_bytes, block_elems, scale_at): (usize, usize, &[usize]) = match kind {
        KQuantBatchType::Q4K => (144, 256, &[0, 2]),
        KQuantBatchType::Q5K => (176, 256, &[0, 2]),
        KQuantBatchType::Q6K => (210, 256, &[208]),
        KQuantBatchType::Q8_0 => (34, 32, &[0]),
        KQuantBatchType::Q4_1 => (20, 32, &[0, 2]),
    };
    let mut next = lcg(seed);
    let blocks = m * n / block_elems;
    let mut out = Vec::with_capacity(blocks * block_bytes);
    for _ in 0..blocks {
        let mut blk: Vec<u8> = (0..block_bytes).map(|_| next() as u8).collect();
        for &at in scale_at {
            blk[at..at + 2].copy_from_slice(&scale_bytes(&mut next));
        }
        out.extend_from_slice(&blk);
    }
    assert_eq!(out.len(), m * kind.row_bytes(n));
    out
}

/// `y[m] = sum_n W[m, n] * x[n]` in f64 straight from the Q8_0 blocks.
fn reference(w: &[u8], x: &[f16], m: usize, n: usize) -> Vec<f64> {
    let row_bytes = n / 32 * 34;
    (0..m)
        .map(|r| {
            let row = &w[r * row_bytes..(r + 1) * row_bytes];
            let mut acc = 0.0f64;
            for (b, blk) in row.chunks_exact(34).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f64();
                for k in 0..32 {
                    acc += d * f64::from(blk[2 + k] as i8) * x[b * 32 + k].to_f64();
                }
            }
            acc
        })
        .collect()
}

/// The largest error over a row, relative to that row's largest |output|.
fn worst_row_relative(got: &[f16], want: &[f64]) -> f64 {
    let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .map(|(g, w)| (g.to_f64() - w).abs() / scale)
        .fold(0.0, f64::max)
}

/// Returns whether any output bit differs from the GEMV's.
fn check(context: &mut MetalContext, m: usize, n: usize, seed: u32) -> bool {
    let bytes = random_rows(KQuantBatchType::Q8_0, m, n, seed);
    let buffer = context.new_buffer_with_data(&bytes);
    let w = KQuantResidentMatrix {
        buffer: &buffer,
        weights_offset: 0,
        rows: m,
        cols: n,
        kind: KQuantBatchType::Q8_0,
    };
    let gemv_w = Q8_0ResidentMatrix {
        buffer: &buffer,
        weights_offset: 0,
        rows: m,
        cols: n,
    };
    let x = activations(MAX_BATCH_ROWS * n, seed ^ 0x5eed);
    let alone: Vec<Vec<f16>> = (0..MAX_BATCH_ROWS)
        .map(|t| dequant_q8_0_gemm_mma_resident(context, &w, &x[t * n..(t + 1) * n], 1).unwrap())
        .collect();

    let mut differs_from_gemv = false;
    for t in 0..MAX_BATCH_ROWS {
        let row_x = &x[t * n..(t + 1) * n];
        let want = reference(&bytes, row_x, m, n);
        let err = worst_row_relative(&alone[t], &want);
        let gemv = dequant_q8_0_gemv_resident(context, &gemv_w, row_x).unwrap();
        let gemv_err = worst_row_relative(&gemv, &want);
        assert!(
            err < 2e-3,
            "{m}x{n} row {t}: worst error {err:.3e} of the row max (GEMV {gemv_err:.3e})"
        );
        differs_from_gemv |= gemv
            .iter()
            .zip(&alone[t])
            .any(|(a, b)| a.to_bits() != b.to_bits());
    }
    for batch in 1..=MAX_BATCH_ROWS {
        let got = dequant_q8_0_gemm_mma_resident(context, &w, &x[..batch * n], batch).unwrap();
        for t in 0..batch {
            let row = &got[t * m..(t + 1) * m];
            let same = row
                .iter()
                .zip(&alone[t])
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(
                same,
                "{m}x{n} batch {batch} row {t}: differs from the row alone"
            );
        }
    }
    differs_from_gemv
}

#[test]
fn q8_0_mma_is_accurate_and_width_independent() {
    let mut context = MetalContext::new().expect("Metal device");
    // A projection-sized matrix, a row count that leaves a partial
    // simdgroup and threadgroup, the hyper-connection inject's four rows,
    // and a one-block K.
    // At small K the FP16 output rounding can hide the summation order, so
    // the different-kernel check is over the whole set, not per shape.
    let mut differs = false;
    for (m, n, seed) in [(1024, 2048, 1), (37, 512, 2), (4, 8192, 3), (40, 32, 4)] {
        differs |= check(&mut context, m, n, seed);
    }
    assert!(
        differs,
        "every output bit equals the GEMV's: the MMA kernel did not run"
    );
}
