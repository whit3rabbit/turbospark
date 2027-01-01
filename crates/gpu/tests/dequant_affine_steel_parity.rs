//! Holds the 5-, 6-, 8-bit and Q4_1 Steel tile to the definition: an f64
//! product built from the codes, never from a kernel. Every row, group and
//! block has its own scale and bias, so a wrong stride, group step or code
//! order moves a value. The tile rounds each weight to FP16, hence a bound
//! and not equality, and the same bound the INT4 tile is held to.

#![cfg(target_os = "macos")]

use half::{bf16, f16};
use turbospark_gpu::{
    affine_steel_supports, encode_dequant_affine_steel, read_buffer_f16, AffineSteelCodes,
    AffineSteelMatrix, MetalContext,
};

const BOUND: f64 = 0.005;

/// What to build. `bits` 0 is Q4_1, whose group is its 32-code block.
#[derive(Clone, Copy, Debug)]
struct Shape {
    bits: u32,
    group: usize,
    rows: usize,
    cols: usize,
}

struct Fixture {
    /// Two pad bytes, then the codes: resident tensors are only 2-aligned.
    blob: Vec<u8>,
    codes: AffineSteelCodes,
    weights: Vec<f64>,
}

fn rng(seed: u64) -> impl FnMut() -> u32 {
    let mut s = seed | 1;
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as u32
    }
}

fn fixture(f: Shape) -> Fixture {
    let mut next = rng(0x9e37_79b9_7f4a_7c15 ^ ((f.cols as u64) << 8) ^ u64::from(f.bits));
    let width = if f.bits == 0 { 4 } else { f.bits };
    let q: Vec<u32> = (0..f.rows * f.cols)
        .map(|_| next() & ((1 << width) - 1))
        .collect();
    let groups = f.rows * f.cols / f.group;
    let top = ((1 << width) - 1) as f32;
    let mut plane = |base: f32| -> Vec<f32> {
        (0..groups)
            .map(|_| base * (1.0 + (next() % 100) as f32 / 50.0))
            .collect()
    };
    let (scales, biases) = (plane(0.2 / top), plane(-0.1));
    let mut blob = vec![0xAAu8; 2];
    if f.bits == 0 {
        let (s, b): (Vec<_>, Vec<_>) = (
            scales.iter().map(|v| f16::from_f32(*v)).collect(),
            biases.iter().map(|v| f16::from_f32(*v)).collect(),
        );
        for (g, block) in q.chunks(32).enumerate() {
            blob.extend(s[g].to_bits().to_le_bytes());
            blob.extend(b[g].to_bits().to_le_bytes());
            blob.extend((0..16).map(|i| (block[i] | block[i + 16] << 4) as u8));
        }
        let weights = (q.iter().enumerate())
            .map(|(i, &c)| f64::from(c) * s[i / 32].to_f64() + b[i / 32].to_f64())
            .collect();
        return Fixture {
            blob,
            codes: AffineSteelCodes::Q4_1,
            weights,
        };
    }
    for row in q.chunks(f.cols) {
        let (mut acc, mut held) = (0u32, 0);
        for &c in row {
            acc |= c << held;
            held += f.bits;
            while held >= 8 {
                blob.push(acc as u8);
                acc >>= 8;
                held -= 8;
            }
        }
        assert_eq!(held, 0);
    }
    let to_bf = |v: &[f32]| -> Vec<bf16> { v.iter().map(|v| bf16::from_f32(*v)).collect() };
    let (s, b) = (to_bf(&scales), to_bf(&biases));
    let scales_offset = blob.len() as u64;
    blob.extend(s.iter().flat_map(|v| v.to_bits().to_le_bytes()));
    let biases_offset = blob.len() as u64;
    blob.extend(b.iter().flat_map(|v| v.to_bits().to_le_bytes()));
    let weights = (q.iter().enumerate())
        .map(|(i, &c)| f64::from(c) * s[i / f.group].to_f64() + b[i / f.group].to_f64())
        .collect();
    Fixture {
        blob,
        codes: AffineSteelCodes::Mlx {
            bits: f.bits,
            group_size: f.group,
            scales_offset,
            biases_offset,
        },
        weights,
    }
}

fn check(context: &mut MetalContext, f: Shape, batches: &[usize]) {
    let fx = fixture(f);
    let buffer = context.new_buffer_with_data(&fx.blob);
    let w = AffineSteelMatrix {
        buffer: &buffer,
        weights_offset: 2,
        rows: f.rows,
        cols: f.cols,
        codes: fx.codes,
    };
    assert!(affine_steel_supports(&w), "{f:?} must fit");
    for &batch in batches {
        let mut next = rng(0xdead_beef ^ batch as u64);
        let x: Vec<f16> = (0..batch * f.cols)
            .map(|_| f16::from_f32((next() % 2000) as f32 / 1000.0 - 1.0))
            .collect();
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
        let x_buf = context.new_buffer_with_data(&bytes);
        // One guard row past the batch: a masked row must not be written.
        let guard = vec![0x5Au8; (batch + 1) * f.rows * 2];
        let y = context.new_buffer_with_data(&guard);
        let pass = context.begin_pass();
        encode_dequant_affine_steel(context, &pass, &w, (&x_buf, 0), (&y, 0), batch).unwrap();
        pass.commit_and_wait();
        let got = read_buffer_f16(&y, 0, (batch + 1) * f.rows);
        for b in 0..batch {
            let want: Vec<f64> = (0..f.rows)
                .map(|r| {
                    (0..f.cols)
                        .map(|c| fx.weights[r * f.cols + c] * x[b * f.cols + c].to_f64())
                        .sum()
                })
                .collect();
            let scale = want.iter().fold(1e-6f64, |m, v| m.max(v.abs()));
            for (r, v) in want.iter().enumerate() {
                let g = got[b * f.rows + r].to_f64();
                assert!(
                    (g - v).abs() / scale < BOUND,
                    "{f:?} batch {batch} at ({b}, {r}): {g} against {v}"
                );
            }
        }
        assert!(
            got[batch * f.rows..].iter().all(|v| v.to_bits() == 0x5A5A),
            "{f:?} batch {batch} wrote past its rows"
        );
    }
}

#[test]
fn every_width_and_group_matches_the_definition() {
    let mut context = MetalContext::new().expect("Metal device");
    for (bits, group) in [
        (5, 64),
        (5, 128),
        (6, 64),
        (6, 128),
        (8, 64),
        (8, 128),
        (0, 32),
    ] {
        // 32 rows is one tile, 96 is three, and 128 and 640 columns cross
        // one group and several.
        for (rows, cols) in [(32, 128), (96, 640)] {
            let f = Shape {
                bits,
                group,
                rows,
                cols,
            };
            check(&mut context, f, &[1, 31, 32, 33, 64]);
        }
    }
}

#[test]
fn shapes_the_tile_cannot_serve_are_reported() {
    let context = MetalContext::new().expect("Metal device");
    let buffer = context.new_buffer_with_data(&[0u8; 64]);
    let fits = |rows, cols, weights_offset, bits, group_size| {
        let codes = if bits == 0 {
            AffineSteelCodes::Q4_1
        } else {
            AffineSteelCodes::Mlx {
                bits,
                group_size,
                scales_offset: 0,
                biases_offset: 0,
            }
        };
        affine_steel_supports(&AffineSteelMatrix {
            buffer: &buffer,
            weights_offset,
            rows,
            cols,
            codes,
        })
    };
    assert!(fits(32, 128, 0, 5, 64) && fits(32, 32, 0, 0, 32));
    assert!(!fits(48, 128, 0, 5, 64), "a partial output tile");
    assert!(!fits(32, 64, 0, 5, 128), "a partial group");
    assert!(!fits(32, 48, 0, 0, 32), "a partial Q4_1 block");
    assert!(!fits(32, 128, 1, 8, 64), "an odd offset");
    assert!(!fits(32, 128, 0, 3, 64), "a width with no loader");
    assert!(!fits(32, 128, 0, 5, 32), "a group with no loader");
}
