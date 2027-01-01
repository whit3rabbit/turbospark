//! Holds `dequant_affine_bits_simd` to the definition and to itself: one-row
//! results against an f64 reference built from the codes, and every batch
//! width and row block bit-identical to one-row calls. Rows, scales and
//! biases all differ, so a wrong stride or group lookup moves a value.

#![cfg(target_os = "macos")]

use half::{bf16, f16};
use turbospark_gpu::{
    encode_dequant_affine_bits_resident, encode_dequant_affine_bits_resident_blocked,
    read_buffer_f16, AffineBitsMatrix, MetalBuffer, MetalContext,
};

struct Fixture {
    buffer: MetalBuffer,
    at: [u64; 3],
    x: MetalBuffer,
    want: Vec<f64>,
}

const BATCH: usize = 16;
/// Not a multiple of the 32 rows a threadgroup covers at row block 4.
const ROWS: usize = 37;

fn fixture(context: &MetalContext, cols: usize, bits: u32, group: usize) -> Fixture {
    let mut state = 0x1234_5678_9abc_def1u64 ^ (cols as u64) << 8 ^ u64::from(bits);
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as u32
    };
    let codes: Vec<u32> = (0..ROWS * cols)
        .map(|_| next() & ((1 << bits) - 1))
        .collect();
    let mut plane = |base: f32| -> Vec<bf16> {
        (0..ROWS * cols / group)
            .map(|_| bf16::from_f32(base * (1.0 + (next() % 100) as f32 / 50.0)))
            .collect()
    };
    let (s, b) = (plane(0.01), plane(-0.05));
    // Two bytes before the matrix: resident tensors are only 2-aligned.
    let mut out = vec![0xAAu8; 2];
    for row in codes.chunks(cols) {
        let (mut acc, mut held) = (0u32, 0);
        for &q in row {
            acc |= q << held;
            held += bits;
            while held >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                held -= 8;
            }
        }
        assert_eq!(held, 0);
    }
    out.resize(out.len().next_multiple_of(2), 0);
    let scales = out.len() as u64;
    out.extend(s.iter().flat_map(|v| v.to_bits().to_le_bytes()));
    let biases = out.len() as u64;
    out.extend(b.iter().flat_map(|v| v.to_bits().to_le_bytes()));
    let x: Vec<f16> = (0..BATCH * cols)
        .map(|_| f16::from_f32((next() % 2000) as f32 / 1000.0 - 1.0))
        .collect();
    let want = (0..BATCH * ROWS)
        .map(|i| {
            let (bi, r) = (i / ROWS, i % ROWS);
            (0..cols)
                .map(|c| {
                    let g = r * (cols / group) + c / group;
                    let w = f64::from(codes[r * cols + c]) * f64::from(s[g].to_f32())
                        + f64::from(b[g].to_f32());
                    w * f64::from(x[bi * cols + c].to_f32())
                })
                .sum()
        })
        .collect();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect();
    Fixture {
        buffer: context.new_buffer_with_data(&out),
        at: [2, scales, biases],
        x: context.new_buffer_with_data(&bytes),
        want,
    }
}

#[test]
fn every_batch_and_row_block_matches_one_row_and_the_definition() {
    let mut context = MetalContext::new().expect("Metal device");
    // 64 and 192 are all tail, 640 is blocks plus a tail, 1024 has none.
    for cols in [64usize, 128, 192, 640, 1024] {
        for bits in [3u32, 5, 6] {
            for group in [64usize, 128] {
                if cols % group != 0 {
                    continue;
                }
                let fx = fixture(&context, cols, bits, group);
                let w = AffineBitsMatrix {
                    buffer: &fx.buffer,
                    weights_offset: fx.at[0],
                    scales_offset: fx.at[1],
                    biases_offset: fx.at[2],
                    rows: ROWS,
                    cols,
                    bits,
                    group_size: group,
                };
                let label = format!("{bits} bits, group {group}, {cols} cols");
                let y = context.new_output_buffer((BATCH * ROWS * 2) as u64);
                let pass = context.begin_pass();
                for bi in 0..BATCH {
                    encode_dequant_affine_bits_resident(
                        &mut context,
                        &pass,
                        &w,
                        (&fx.x, (bi * cols * 2) as u64),
                        (&y, (bi * ROWS * 2) as u64),
                        1,
                    )
                    .expect("encodes");
                }
                pass.commit_and_wait();
                let one = read_buffer_f16(&y, 0, BATCH * ROWS);
                for (i, (got, want)) in one.iter().zip(&fx.want).enumerate() {
                    let got = f64::from(got.to_f32());
                    // FP16's own step at this size, plus FP32 rounding.
                    let bound = want.abs() * 6e-4 + 2e-4;
                    assert!(
                        (got - want).abs() <= bound,
                        "{label} [{i}]: {got} vs {want}"
                    );
                }
                for batch in [1usize, 2, 3, 5, 8, 16] {
                    for row_block in 1..=4 {
                        let y = context.new_output_buffer((batch * ROWS * 2) as u64);
                        let pass = context.begin_pass();
                        encode_dequant_affine_bits_resident_blocked(
                            &mut context,
                            &pass,
                            &w,
                            (&fx.x, 0),
                            (&y, 0),
                            batch,
                            row_block,
                        )
                        .expect("encodes");
                        pass.commit_and_wait();
                        assert_eq!(
                            read_buffer_f16(&y, 0, batch * ROWS),
                            one[..batch * ROWS],
                            "{label}: batch {batch}, row block {row_block}"
                        );
                    }
                }
            }
        }
    }
}
