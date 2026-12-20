//! Packed rows read back by `kv_dequantize_tq`, against `turbospark_compute::kv_quant::dequantize_row`.
#![cfg(target_os = "macos")]

use half::{bf16, f16};
use model_io::KvQuant;
use turbospark_compute::kv_quant::{
    codebook, corrected_norm, dequantize_row, midpoints, quantize_row, sign_vector, KEY_SEED,
};
use turbospark_gpu::{
    encode_kv_quantize_tq, encode_kv_unpack_rows, read_buffer_bytes, write_buffer_bytes,
    KvQuantTables, KvRowSource, MetalContext, TqKeyBias,
};

fn unit(i: usize, salt: u64) -> f32 {
    let mut z = (i as u64)
        .wrapping_add(salt)
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn half_bytes(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(|x| f16::from_f32(x).to_le_bytes()).collect()
}

#[test]
fn decoded_rows_match_the_cpu_codec_and_stay_in_range() {
    const HEADS: usize = 3;
    const ROWS: usize = 5;
    const FIRST: usize = 2;
    let mut context = MetalContext::new().expect("metal");
    for dim in [32usize, 64, 128, 256, 512] {
        for (width, bits) in [("2", 2u8), ("3", 3), ("4", 4), ("6", 6)] {
            for split in [false, true] {
                let quant = KvQuant::parse(width).unwrap();
                let tables = KvQuantTables::new(context.device(), dim, quant).expect("tables");
                let signs = sign_vector(dim, KEY_SEED);
                let book = codebook(dim, bits);
                let mids = midpoints(&book);

                let mut packed = Vec::new();
                let mut want = Vec::new();
                let bias: Vec<f32> = (0..HEADS * dim)
                    .map(|i| bf16::from_f32(unit(i, 9) * 20.0).to_f32())
                    .collect();
                let angles: Vec<f32> = (0..ROWS * dim)
                    .map(|i| f16::from_f32(unit(i, 11)).to_f32())
                    .collect();
                for r in 0..ROWS {
                    for h in 0..HEADS {
                        let base = (r * HEADS + h) * dim;
                        let x: Vec<f32> = (0..dim).map(|d| unit(base + d, 2) * 3.0).collect();
                        let row = quantize_row(&x, &signs, &mids, bits);
                        packed.extend_from_slice(&row.norm.to_le_bytes());
                        row.words
                            .iter()
                            .for_each(|w| packed.extend_from_slice(&w.to_le_bytes()));
                        let mut y = dequantize_row(&row, &signs, &book, bits, dim);
                        if split {
                            let (b, a) = (&bias[h * dim..], &angles[r * dim..]);
                            let n = dim / 2;
                            for i in 0..n {
                                y[i] += b[i] * a[i] - b[i + n] * a[i + n];
                                y[i + n] += b[i] * a[i + n] + b[i + n] * a[i];
                            }
                        }
                        want.extend(y);
                    }
                }

                let buffer = |context: &MetalContext, bytes: &[u8]| {
                    let b = context.new_output_buffer(bytes.len() as u64);
                    write_buffer_bytes(&b, 0, bytes);
                    b
                };
                let src = buffer(&context, &packed);
                let dst = buffer(&context, &vec![0xAB; ROWS * HEADS * dim * 2]);
                let bias_buf = buffer(
                    &context,
                    &bias
                        .iter()
                        .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                let angle_buf = buffer(&context, &half_bytes(angles.iter().copied()));

                let pass = context.begin_pass();
                encode_kv_unpack_rows(
                    &mut context,
                    &pass,
                    KvRowSource {
                        buffer: &src,
                        first: FIRST as u32,
                        packed: Some(&tables.k),
                    },
                    &dst,
                    dim as u32,
                    HEADS as u32,
                    FIRST as u32,
                    (ROWS - FIRST - 1) as u32,
                    split.then_some(TqKeyBias {
                        bias: (&bias_buf, 0),
                        angles: (&angle_buf, 0),
                    }),
                )
                .expect("encodes");
                pass.commit_and_wait();

                let row_bytes = HEADS * dim * 2;
                let got = read_buffer_bytes(&dst, 0, ROWS * row_bytes);
                let (lo, hi) = (FIRST * row_bytes, (ROWS - 1) * row_bytes);
                assert!(got[..lo].iter().chain(&got[hi..]).all(|b| *b == 0xAB));
                for i in lo / 2..hi / 2 {
                    let g = f16::from_le_bytes([got[2 * i], got[2 * i + 1]]).to_f32();
                    // Half precision at magnitudes up to about 40, plus the
                    // f32 sum order inside the transform.
                    assert!(
                        (g - want[i]).abs() <= 2e-4 + want[i].abs() * 6e-4,
                        "dim {dim} bits {bits} split {split} element {i}: {g} vs {}",
                        want[i]
                    );
                }
            }
        }
    }
}

/// A ring of FP16 rows is copied from wherever the source holds them.
#[test]
fn fp16_rows_are_placed_by_source_and_destination_row() {
    const HEADS: usize = 2;
    const DIM: usize = 64;
    let mut context = MetalContext::new().expect("metal");
    let source: Vec<f32> = (0..6 * HEADS * DIM)
        .map(|i| f16::from_f32(unit(i, 5) * 9.0).to_f32())
        .collect();
    let src = context.new_buffer_with_data(&half_bytes(source.iter().copied()));
    let dst = context.new_output_buffer((8 * HEADS * DIM * 2) as u64);
    write_buffer_bytes(&dst, 0, &[0; 8 * HEADS * DIM * 2]);
    let pass = context.begin_pass();
    encode_kv_unpack_rows(
        &mut context,
        &pass,
        KvRowSource {
            buffer: &src,
            first: 1,
            packed: None,
        },
        &dst,
        DIM as u32,
        HEADS as u32,
        4,
        3,
        None,
    )
    .expect("encodes");
    pass.commit_and_wait();
    let row = HEADS * DIM * 2;
    let got = read_buffer_bytes(&dst, 0, 8 * row);
    let want = half_bytes(source[HEADS * DIM..4 * HEADS * DIM].iter().copied());
    assert_eq!(&got[4 * row..7 * row], &want[..]);
    assert!(got[..4 * row]
        .iter()
        .chain(&got[7 * row..])
        .all(|b| *b == 0));
}

/// The corrected norm changes only the norm word, matches the CPU codec, and
/// makes each decoded row overlap its original fully.
#[test]
fn corrected_norms_restore_the_row_overlap() {
    const ROWS: usize = 4;
    const HEADS: usize = 2;
    let mut context = MetalContext::new().expect("metal");
    for (dim, width, bits) in [
        (64usize, "2", 2u8),
        (128, "3", 3),
        (128, "4", 4),
        (128, "6", 6),
    ] {
        let quant = KvQuant::parse(width).unwrap();
        let x: Vec<f32> = (0..ROWS * HEADS * dim)
            // The last row is zero: its overlap is 0 / 0.
            .map(|i| {
                if i < (ROWS * HEADS - 1) * dim {
                    unit(i, 2) * 3.0
                } else {
                    0.0
                }
            })
            .map(|v| f16::from_f32(v).to_f32())
            .collect();
        let src = context.new_buffer_with_data(&half_bytes(x.iter().copied()));
        let words = 1 + model_io::tq_packed_words(dim as i64, bits) as usize;
        let mut quantize = |correct: bool| {
            let mut tables = KvQuantTables::new(context.device(), dim, quant).expect("tables");
            if correct {
                tables = tables.with_corrected_norms();
            }
            let dst = context.new_output_buffer((ROWS * HEADS * words * 4) as u64);
            let pass = context.begin_pass();
            encode_kv_quantize_tq(
                &mut context,
                &pass,
                (&src, 0),
                (HEADS * dim) as u32,
                (&dst, 0),
                &tables.k,
                dim as u32,
                HEADS as u32,
                ROWS as u32,
            )
            .expect("encodes");
            pass.commit_and_wait();
            read_buffer_bytes(&dst, 0, ROWS * HEADS * words * 4)
        };
        let (plain, corrected) = (quantize(false), quantize(true));

        let signs = sign_vector(dim, KEY_SEED);
        let book = codebook(dim, bits);
        let mids = midpoints(&book);
        for r in 0..ROWS * HEADS {
            let at = r * words * 4;
            assert_eq!(
                plain[at + 4..at + words * 4],
                corrected[at + 4..at + words * 4]
            );
            let norm = f32::from_le_bytes(corrected[at..at + 4].try_into().unwrap());
            let row = &x[r * dim..(r + 1) * dim];
            if r == ROWS * HEADS - 1 {
                assert_eq!(norm, 0.0);
                continue;
            }
            let mut q = quantize_row(row, &signs, &mids, bits);
            let want = corrected_norm(row, &dequantize_row(&q, &signs, &book, bits, dim), q.norm);
            assert!((norm - want).abs() < want * 1e-4, "{norm} vs {want}");
            let square: f32 = row.iter().map(|v| v * v).sum();
            q.norm = norm;
            let decoded = dequantize_row(&q, &signs, &book, bits, dim);
            let overlap: f32 = row.iter().zip(&decoded).map(|(a, b)| a * b).sum();
            assert!(
                (overlap / square - 1.0).abs() < 1e-3,
                "{overlap} vs {square}"
            );
        }
    }
}
