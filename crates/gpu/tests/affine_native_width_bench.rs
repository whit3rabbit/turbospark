//! Prices MLX affine 3-, 5- and 6-bit projections read at their own width
//! (`dequant_affine_bits_simd`, by row block) against the lossless INT4 /
//! INT8 group-64 rewrite (`reexpressed_affine_bits` in `crates/repack`), at
//! Muse Glimmer's shapes. The values are checked before any ratio is printed.
//!
//! Each timed pass is queued behind a primer, so it never runs on a cold
//! device, and the rewrite is timed twice per round as the null.
//!
//! ```sh
//! cargo test -p turbospark-gpu --test affine_native_width_bench --release -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use half::{bf16, f16};
use turbospark_gpu::{
    autorelease_pool, encode_dequant_affine_bits_resident_blocked,
    encode_dequant_int4_gemm_resident, encode_dequant_int4_gemv_resident,
    encode_dequant_int8_gemm_resident, encode_dequant_int8_gemv_resident, read_buffer_f16,
    AffineBitsMatrix, Int4ResidentMatrix, Int8ResidentMatrix, MetalBuffer, MetalContext,
    PassEncoder,
};

const SHAPES: [(usize, usize); 2] = [(19968, 6656), (6656, 19968)];
/// Every width OptiQ uses that has no kernel of its own.
const WIDTHS: [(u32, u32); 5] = [(3, 64), (5, 64), (5, 128), (6, 64), (6, 128)];
const BATCHES: [usize; 5] = [1, 2, 4, 8, 16];
const ROUNDS: usize = 9;

/// One matrix in one buffer: codes, scales, biases.
struct Matrix {
    buffer: MetalBuffer,
    scales: u64,
    biases: u64,
    bits: u32,
    group: u32,
}

struct Fixture {
    native: Matrix,
    rewrite: Matrix,
    x: MetalBuffer,
    rows: usize,
    cols: usize,
}

fn matrix(
    context: &MetalContext,
    codes: &[u8],
    planes: [&[u16]; 2],
    bits: u32,
    group: u32,
    cols: usize,
) -> Matrix {
    let mut out = Vec::with_capacity(codes.len() * bits as usize / 8);
    for row in codes.chunks(cols) {
        for run in row.chunks(8) {
            let v = run
                .iter()
                .enumerate()
                .fold(0u64, |v, (i, &q)| v | (u64::from(q) << (i as u32 * bits)));
            out.extend_from_slice(&v.to_le_bytes()[..bits as usize]);
        }
    }
    let scales = out.len() as u64;
    out.extend(planes[0].iter().flat_map(|v| v.to_le_bytes()));
    let biases = out.len() as u64;
    out.extend(planes[1].iter().flat_map(|v| v.to_le_bytes()));
    Matrix {
        buffer: context.new_buffer_with_data(&out),
        scales,
        biases,
        bits,
        group,
    }
}

fn fixture(context: &MetalContext, rows: usize, cols: usize, bits: u32, group: u32) -> Fixture {
    let mut state = 0x9e37_79b9_7f4a_7c15u64 ^ u64::from(bits);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as u32
    };
    let codes: Vec<u8> = (0..rows * cols)
        .map(|_| (next() & ((1 << bits) - 1)) as u8)
        .collect();
    let groups = rows * cols / group as usize;
    let levels = ((1u32 << bits) - 1) as f32;
    let (mut s, mut b) = (Vec::new(), Vec::new());
    for _ in 0..groups {
        let span = 0.01 + (next() % 100) as f32 * 1e-4;
        s.push(bf16::from_f32(span / levels).to_bits());
        b.push(bf16::from_f32(-span / 2.0).to_bits());
    }
    // The stored form: every group-64 half repeats its source group's scale.
    let wide = |p: &[u16]| -> Vec<u16> {
        p.iter()
            .flat_map(|&v| std::iter::repeat_n(v, group as usize / 64))
            .collect()
    };
    let to = if bits <= 4 { 4 } else { 8 };
    let x: Vec<u8> = (0..16 * cols)
        .flat_map(|_| {
            f16::from_f32((next() % 2000) as f32 / 1000.0 - 1.0)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    Fixture {
        native: matrix(context, &codes, [&s, &b], bits, group, cols),
        rewrite: matrix(context, &codes, [&wide(&s), &wide(&b)], to, 64, cols),
        x: context.new_buffer_with_data(&x),
        rows,
        cols,
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Rewrite,
    /// Output rows a SIMD group owns.
    Native(usize),
}

fn encode(
    context: &mut MetalContext,
    pass: &PassEncoder,
    fx: &Fixture,
    arm: Arm,
    batch: usize,
    y: &MetalBuffer,
) {
    let (x, rows, cols) = ((&fx.x as &MetalBuffer, 0u64), fx.rows, fx.cols);
    if arm == Arm::Rewrite {
        let m = &fx.rewrite;
        macro_rules! matrix {
            ($t:ident) => {
                $t {
                    buffer: &m.buffer,
                    weights_offset: 0,
                    scales_offset: m.scales,
                    biases_offset: m.biases,
                    rows,
                    cols,
                }
            };
        }
        return match (m.bits, batch) {
            (4, 1) => encode_dequant_int4_gemv_resident(
                context,
                pass,
                &matrix!(Int4ResidentMatrix),
                x,
                (y, 0),
            ),
            (4, b) => encode_dequant_int4_gemm_resident(
                context,
                pass,
                &matrix!(Int4ResidentMatrix),
                x,
                (y, 0),
                b,
            ),
            (_, 1) => encode_dequant_int8_gemv_resident(
                context,
                pass,
                &matrix!(Int8ResidentMatrix),
                x,
                (y, 0),
            ),
            (_, b) => encode_dequant_int8_gemm_resident(
                context,
                pass,
                &matrix!(Int8ResidentMatrix),
                x,
                (y, 0),
                b,
            ),
        }
        .expect("encodes");
    }
    let m = &fx.native;
    let w = AffineBitsMatrix {
        buffer: &m.buffer,
        weights_offset: 0,
        scales_offset: m.scales,
        biases_offset: m.biases,
        rows,
        cols,
        bits: m.bits,
        group_size: m.group as usize,
    };
    let Arm::Native(row_block) = arm else {
        unreachable!("the rewrite returned above")
    };
    encode_dequant_affine_bits_resident_blocked(context, pass, &w, x, (y, 0), batch, row_block)
        .expect("encodes");
}

/// The native read computes what the rewrite does. Bit for bit at 3-bit
/// group 64, whose lane partition is the INT4 kernel's.
fn check(context: &mut MetalContext, fx: &Fixture, batch: usize, arms: &[Arm]) {
    let n = batch * fx.rows;
    let mut run = |arm| {
        let y = context.new_output_buffer((n * 2) as u64);
        let pass = context.begin_pass();
        encode(context, &pass, fx, arm, batch, &y);
        pass.commit_and_wait();
        read_buffer_f16(&y, 0, n)
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<f32>>()
    };
    let want = run(Arm::Rewrite);
    let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(scale > 0.0);
    for &arm in arms.iter().filter(|a| **a != Arm::Rewrite) {
        let got = run(arm);
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(worst <= 2e-3 * scale, "{arm:?}: {worst} against {scale}");
        if fx.native.bits == 3 {
            assert_eq!(got, want);
        }
    }
}

#[test]
#[ignore = "performance probe on a real Metal device; run explicitly"]
fn native_widths_against_the_stored_rewrite() {
    let mut context = MetalContext::new().expect("Metal device");
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for (rows, cols) in SHAPES {
        for (bits, group) in WIDTHS {
            let fx = fixture(&context, rows, cols, bits, group);
            for batch in BATCHES {
                let y = context.new_output_buffer((batch * rows * 2) as u64);
                let (calls, primers) = if batch == 1 { (4, 12) } else { (2, 4) };
                // The rewrite leads and trails, so its spread is the null.
                let mut arms = vec![Arm::Rewrite, Arm::Native(1)];
                if batch > 1 {
                    arms.extend([Arm::Native(2), Arm::Native(4)]);
                }
                arms.push(Arm::Rewrite);
                check(&mut context, &fx, batch, &arms);
                let last = arms.len() - 1;
                let mut ms = vec![Vec::new(); arms.len()];
                let mut ratio = vec![Vec::new(); arms.len()];
                for round in 0..=ROUNDS {
                    let mut t = vec![0.0; arms.len()];
                    for j in 0..=last {
                        let a = if round % 2 == 0 { j } else { last - j };
                        t[a] = autorelease_pool(|| {
                            let primer = context.begin_pass();
                            for _ in 0..primers {
                                encode(&mut context, &primer, &fx, Arm::Rewrite, batch, &y);
                            }
                            let primer = primer.commit();
                            let pass = context.begin_pass();
                            for _ in 0..calls {
                                encode(&mut context, &pass, &fx, arms[a], batch, &y);
                            }
                            let t = pass.commit_and_wait_with_gpu_time() * 1e3 / calls as f64;
                            primer.wait();
                            t
                        });
                    }
                    if round > 0 {
                        let base = (t[0] + t[last]) / 2.0;
                        for a in 0..=last {
                            ms[a].push(t[a]);
                            ratio[a].push(t[a] / if a == last { t[0] } else { base });
                        }
                    }
                }
                print!(
                    "{rows:>5}x{cols:<5} {bits}b g{group:<3} B{batch:<2} int{} {:.3} ms",
                    fx.rewrite.bits,
                    median(&mut ms[0])
                );
                for a in 1..last {
                    print!(" | {:?} {:.2}x", arms[a], median(&mut ratio[a]));
                }
                println!(" | null {:.3}", median(&mut ratio[last]));
            }
        }
    }
}
