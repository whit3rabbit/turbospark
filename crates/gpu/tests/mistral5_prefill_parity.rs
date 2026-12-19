//! The kernels `mistral_large5`'s chunked prefill runs, each held BIT FOR BIT
//! to the decode kernel it stands in for, on real Metal hardware. The decode
//! kernels carry the CPU references (`mistral5_moe_indexer_parity.rs`,
//! `gdp_parity.rs`).
//!
//! Shapes are the real checkpoint's unless a test says otherwise.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_gpu::{
    encode_gdp_conv_decode, encode_gdp_conv_rows, encode_moe_phase1_mxfp4_crelu2,
    encode_moe_phase2_mxfp4_sum, encode_moe_prefill_grouped_phase1_mxfp4_crelu2,
    encode_moe_prefill_grouped_phase2_mxfp4, encode_moe_prefill_grouped_sum,
    encode_router_gemv_gemma4, encode_router_int8_rows, group_mxfp4_routes, group_routes_with,
    moe_gguf_source, mxfp4_row_bytes, read_buffer_f16, read_f32_buffer, write_buffer_bytes,
    GdpShape, Int8ResidentMatrix, MetalBuffer, MetalContext, MoeExpertOffsets, MoeGroupChunk,
    MoePrefillRoute, Mxfp4Groups, RoutedBlobsBuffer, RoutedBlobsGroupedBuffer, GROUPED_MXFP4_PAIRS,
    MAX_STREAMED_EXPERTS, ROUTER_INT8_MAX_ROWS,
};

const CLAMP: f32 = 16.0;

/// Independent values in `[-1, 1)` (splitmix64 on the index).
fn unit(i: usize, salt: u64) -> f32 {
    let mut z = (i as u64)
        .wrapping_add(salt.wrapping_mul(0xA076_1D64_78BD_642F))
        .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
}

fn half_bytes(n: usize, salt: u64, scale: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| f16::from_f32(unit(i, salt) * scale).to_le_bytes())
        .collect()
}

/// BF16 values around `center`, by truncation: only the bits matter here.
fn bf16_bytes(n: usize, salt: u64, center: f32, scale: f32) -> Vec<u8> {
    (0..n)
        .flat_map(|i| (((center + unit(i, salt) * scale).to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

fn buffer(context: &MetalContext, bytes: &[u8]) -> MetalBuffer {
    let b = context.new_output_buffer(bytes.len().max(4) as u64);
    write_buffer_bytes(&b, 0, bytes);
    b
}

fn bits(b: &MetalBuffer, first: usize, n: usize) -> Vec<u16> {
    read_buffer_f16(b, first, n)
        .iter()
        .map(|x| x.to_bits())
        .collect()
}

/// `up` then `down`, no gate, as the repack walk lays an expert out.
fn expert_blob(latent: usize, inter: usize, salt: u64) -> Vec<u8> {
    let up = inter * mxfp4_row_bytes(latent);
    let down = latent * mxfp4_row_bytes(inter);
    (0..up + down)
        .map(|i| {
            let r = ((unit(i, salt) + 1.0) * 128.0) as u8;
            match (i % 17 == 0, i < up) {
                (true, true) => 122 + r % 4,
                (true, false) => 114 + r % 4,
                _ => r,
            }
        })
        .collect()
}

struct Shape {
    experts: usize,
    top_k: usize,
    rows: usize,
    latent: usize,
    inter: usize,
}

/// Row `t`'s experts, in rank order. Expert 0 is in every row, so its pairs
/// overflow one chunk; the rest scatter.
fn routes(shape: &Shape, row: usize) -> Vec<usize> {
    let others = shape.experts - 1;
    let mut out = vec![0usize];
    out.extend((1..shape.top_k).map(|i| 1 + (row * 7 + i) % others));
    // Expert 0 at a different rank in each row.
    out.rotate_right(row % shape.top_k);
    out
}

/// Every row through the decode pair, then all rows through the grouped pair
/// split over several dispatches, as a driver whose experts arrive in banks
/// runs it.
fn check_grouped_pair(shape: &Shape) {
    let &Shape {
        experts,
        top_k,
        rows,
        latent,
        inter,
    } = shape;
    let mut context = MetalContext::new().expect("Metal device");
    let blobs: Vec<MetalBuffer> = (0..experts)
        .map(|e| buffer(&context, &expert_blob(latent, inter, 100 + e as u64)))
        .collect();
    let offsets = MoeExpertOffsets {
        gate_w: 0,
        gate_s: 0,
        gate_b: 0,
        up_w: 0,
        up_s: 0,
        up_b: 0,
        down_w: (inter * mxfp4_row_bytes(latent)) as u32,
        down_s: 0,
        down_b: 0,
    };
    let x = buffer(
        &context,
        &half_bytes(rows * latent, 7, 2.0 * (768.0 / latent as f32).sqrt()),
    );
    let weights: Vec<u8> = (0..rows * top_k)
        .flat_map(|i| f16::from_f32(0.05 + unit(i, 9).abs()).to_le_bytes())
        .collect();
    let (d, f, k) = (latent as u32, inter as u32, top_k as u32);

    let mut want = Vec::new();
    let single = RoutedBlobsBuffer::new_for(
        &mut context,
        moe_gguf_source(),
        "moe_phase1_gate_up_act_mxfp4",
        false,
    )
    .expect("argument buffer");
    let acts = context.new_output_buffer((MAX_STREAMED_EXPERTS * inter * 2) as u64);
    for row in 0..rows {
        let views: Vec<(&MetalBuffer, u64)> =
            routes(shape, row).iter().map(|&e| (&blobs[e], 0)).collect();
        single
            .bind_for(
                &mut context,
                moe_gguf_source(),
                "moe_phase1_gate_up_act_mxfp4",
                false,
                &views,
            )
            .expect("bind");
        let mut padded = vec![0u8; MAX_STREAMED_EXPERTS * 2];
        padded[..top_k * 2].copy_from_slice(&weights[row * top_k * 2..][..top_k * 2]);
        let routing = buffer(&context, &padded);
        let y = context.new_output_buffer((latent * 2) as u64);
        let pass = context.begin_pass();
        views.iter().for_each(|(b, _)| pass.use_read_buffer(b));
        encode_moe_phase1_mxfp4_crelu2(
            &mut context,
            &pass,
            &single,
            &offsets,
            (&x, (row * latent * 2) as u64),
            (&acts, 0),
            d,
            f,
            k,
            CLAMP,
        )
        .expect("phase 1");
        encode_moe_phase2_mxfp4_sum(
            &mut context,
            &pass,
            &single,
            &offsets,
            (&acts, 0),
            (&routing, 0),
            (&y, 0),
            d,
            f,
            k,
        )
        .expect("phase 2");
        pass.commit_and_wait_checked().expect("decode pair");
        want.extend(bits(&y, 0, latent));
    }

    let grouped = RoutedBlobsGroupedBuffer::new(&mut context, false).expect("argument buffer");
    let views: Vec<(&MetalBuffer, u64)> = blobs.iter().map(|b| (b, 0)).collect();
    grouped.bind(&mut context, false, &views).expect("bind");
    let routing = buffer(&context, &weights);
    let nan = |n: usize| buffer(&context, &f32::NAN.to_le_bytes().repeat(n));
    let terms = nan(rows * top_k * latent);
    let acts = nan(rows * top_k * inter / 2);
    let y = nan(rows * latent / 2);
    let all: Vec<MoePrefillRoute> = (0..rows)
        .flat_map(|row| {
            routes(shape, row)
                .into_iter()
                .enumerate()
                .map(move |(rank, e)| MoePrefillRoute {
                    token: row as u32,
                    rank: rank as u32,
                    slot: e as u32,
                })
        })
        .collect();
    // Three banks of experts, the last one first: neither the bank an expert
    // arrives in nor their order may reach the sum.
    for bank in (0..3u32).rev() {
        let mine: Vec<MoePrefillRoute> =
            all.iter().filter(|r| r.slot % 3 == bank).copied().collect();
        let (chunks, pairs) = group_mxfp4_routes(&mine, k);
        // One leading dead pair and chunk, so the buffer offsets are used.
        let mut pair_bytes = u32::MAX.to_le_bytes().to_vec();
        pair_bytes.extend(pairs.iter().flat_map(|p| p.to_le_bytes()));
        let mut chunk_bytes = vec![0xFFu8; MoeGroupChunk::STRIDE_BYTES];
        chunk_bytes.extend(MoeGroupChunk::bytes(&chunks));
        let (pairs, chunk_buf) = (
            buffer(&context, &pair_bytes),
            buffer(&context, &chunk_bytes),
        );
        let groups = Mxfp4Groups {
            routed: &grouped,
            chunks: &chunks,
            chunk_buffer: (&chunk_buf, MoeGroupChunk::STRIDE_BYTES as u64),
            pairs: (&pairs, 4),
            top_k: k,
        };
        let pass = context.begin_pass();
        blobs.iter().for_each(|b| pass.use_read_buffer(b));
        encode_moe_prefill_grouped_phase1_mxfp4_crelu2(
            &mut context,
            &pass,
            groups,
            &offsets,
            (&x, 0),
            (&acts, 0),
            d,
            f,
            CLAMP,
        )
        .expect("grouped phase 1");
        encode_moe_prefill_grouped_phase2_mxfp4(
            &mut context,
            &pass,
            groups,
            &offsets,
            (&acts, 0),
            (&routing, 0),
            (&terms, 0),
            d,
            f,
        )
        .expect("grouped phase 2");
        pass.commit_and_wait_checked().expect("grouped pair");
    }
    let pass = context.begin_pass();
    encode_moe_prefill_grouped_sum(&mut context, &pass, (&terms, 0), (&y, 0), d, k, rows as u32)
        .expect("sum");
    pass.commit_and_wait_checked().expect("sum");
    let got = bits(&y, 0, rows * latent);
    assert!(want.iter().any(|&b| b != 0), "fixture output is all zero");
    for row in 0..rows {
        let at = row * latent..(row + 1) * latent;
        assert_eq!(got[at.clone()], want[at], "row {row}");
    }
}

#[test]
fn the_grouped_pair_is_the_decode_pair_at_the_real_shape() {
    check_grouped_pair(&Shape {
        experts: 13,
        top_k: 10,
        rows: 18,
        latent: 768,
        inter: 4096,
    });
}

/// Expert 0 fills two whole chunks and starts a third.
#[test]
fn an_expert_with_more_pairs_than_a_chunk_holds_loses_none() {
    for top_k in [1, 2, 9] {
        check_grouped_pair(&Shape {
            experts: 24,
            top_k,
            rows: 2 * GROUPED_MXFP4_PAIRS + 5,
            latent: 64,
            inter: 256,
        });
    }
}

#[test]
fn the_router_over_rows_is_the_decode_router_per_row() {
    const EXPERTS: usize = 512;
    const HIDDEN: usize = 3072;
    let mut context = MetalContext::new().expect("Metal device");
    let groups = EXPERTS * HIDDEN / 64;
    let codes: Vec<u8> = (0..EXPERTS * HIDDEN)
        .map(|i| ((unit(i, 1) + 1.0) * 128.0) as u8)
        .collect();
    // One buffer for all three planes, as a resident tensor has them.
    let (scales_at, biases_at) = (codes.len() as u64, (codes.len() + groups * 2) as u64);
    let planes = [
        codes,
        bf16_bytes(groups, 2, 3e-4, 1e-4),
        bf16_bytes(groups, 3, -0.04, 0.01),
    ];
    let planes = buffer(&context, &planes.concat());
    let x = buffer(&context, &half_bytes(ROUTER_INT8_MAX_ROWS * HIDDEN, 4, 1.5));
    let ones = buffer(&context, &bf16_bytes(HIDDEN, 5, 1.0, 0.0));
    let w = Int8ResidentMatrix {
        buffer: &planes,
        weights_offset: 0,
        scales_offset: scales_at,
        biases_offset: biases_at,
        rows: EXPERTS,
        cols: HIDDEN,
    };
    let one = context.new_output_buffer((EXPERTS * 4) as u64);
    for rows in [1, 2, 3, 6, 8, ROUTER_INT8_MAX_ROWS] {
        let many = context.new_output_buffer((rows * EXPERTS * 4) as u64);
        let pass = context.begin_pass();
        encode_router_int8_rows(&mut context, &pass, &w, (&x, 0), (&many, 0), rows as u32)
            .expect("router rows");
        pass.commit_and_wait_checked().expect("pass");
        let many = read_f32_buffer(&many, rows * EXPERTS);
        for row in 0..rows {
            let pass = context.begin_pass();
            encode_router_gemv_gemma4(
                &mut context,
                &pass,
                (&planes, 0),
                (&planes, scales_at),
                (&planes, biases_at),
                (&x, (row * HIDDEN * 2) as u64),
                (&ones, 0),
                (&one, 0),
                EXPERTS as u32,
                HIDDEN as u32,
            )
            .expect("router");
            pass.commit_and_wait_checked().expect("pass");
            let want = read_f32_buffer(&one, EXPERTS);
            let same = many[row * EXPERTS..][..EXPERTS]
                .iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "{rows} rows, row {row}");
        }
    }
}

/// Outputs and the carried tail, including chunks shorter than the tail.
#[test]
fn the_conv_over_rows_is_the_decode_conv_step_by_step() {
    const TAPS: usize = 4;
    const ROWS: usize = 21;
    let shape = GdpShape {
        num_heads: 24,
        key_head_dim: 128,
        value_head_dim: 64,
        householder: 3,
    };
    let c = shape.qkv_dim() as usize;
    let mut context = MetalContext::new().expect("Metal device");
    let qkv = buffer(&context, &half_bytes(ROWS * c, 11, 2.0));
    let conv_w = buffer(&context, &bf16_bytes(c * TAPS, 12, 0.1, 0.8));
    let start = half_bytes((TAPS - 1) * c, 13, 2.0);
    let run = |context: &mut MetalContext, sizes: &[usize]| {
        let tail = buffer(context, &start);
        let out = context.new_output_buffer((ROWS * c * 2) as u64);
        let mut row = 0;
        for &n in sizes {
            let at = (row * c * 2) as u64;
            let pass = context.begin_pass();
            let (tail, qkv, w, out) = ((&tail, 0), (&qkv, at), (&conv_w, 0), (&out, at));
            if n == 0 {
                encode_gdp_conv_decode(context, &pass, shape, TAPS as u32, tail, qkv, w, out)
            } else {
                encode_gdp_conv_rows(
                    context,
                    &pass,
                    shape,
                    TAPS as u32,
                    tail,
                    qkv,
                    w,
                    out,
                    n as u32,
                )
            }
            .expect("conv");
            pass.commit_and_wait_checked().expect("pass");
            row += n.max(1);
        }
        assert_eq!(row, ROWS);
        (bits(&out, 0, ROWS * c), bits(&tail, 0, (TAPS - 1) * c))
    };
    // 0 stands for one decode step.
    let want = run(&mut context, &[0; ROWS]);
    for sizes in [&[16usize, 2, 1, 1, 1][..], &[2, 2, 16, 1], &[1; ROWS]] {
        let got = run(&mut context, sizes);
        assert!(got.0 == want.0, "outputs at {sizes:?}");
        assert!(got.1 == want.1, "tail at {sizes:?}");
    }
}

/// GPU microseconds per routed pair at the real shape, by how many pairs a
/// chunk carries. Prints, asserts nothing: run with `--ignored --nocapture`.
#[test]
#[ignore = "a bench, not a check"]
fn grouped_pair_gpu_time_by_chunk_width() {
    let (latent, inter, top_k) = (768usize, 4096usize, 10u32);
    let mut context = MetalContext::new().expect("Metal device");
    let blobs: Vec<MetalBuffer> = (0..8)
        .map(|e| buffer(&context, &expert_blob(latent, inter, 100 + e)))
        .collect();
    let offsets = MoeExpertOffsets {
        gate_w: 0,
        gate_s: 0,
        gate_b: 0,
        up_w: 0,
        up_s: 0,
        up_b: 0,
        down_w: (inter * mxfp4_row_bytes(latent)) as u32,
        down_s: 0,
        down_b: 0,
    };
    let grouped = RoutedBlobsGroupedBuffer::new(&mut context, false).expect("argument buffer");
    let views: Vec<(&MetalBuffer, u64)> = blobs.iter().map(|b| (b, 0)).collect();
    grouped.bind(&mut context, false, &views).expect("bind");
    let rows = 128;
    let x = buffer(&context, &half_bytes(rows * latent, 7, 2.0));
    let routing = buffer(&context, &half_bytes(rows * top_k as usize, 9, 0.1));
    let terms = context.new_output_buffer((rows * top_k as usize * latent * 4) as u64);
    let acts = context.new_output_buffer((8 * rows * inter * 2) as u64);
    for width in [1usize, 2, 3, 4, 8, 12, 16] {
        // `rows / width` chunks per expert, every one `width` wide.
        let per_expert = rows / width;
        let all: Vec<MoePrefillRoute> = (0..8u32)
            .flat_map(|slot| {
                (0..(per_expert * width) as u32).map(move |token| MoePrefillRoute {
                    token,
                    rank: slot,
                    slot,
                })
            })
            .collect();
        let (chunks, pairs) = group_routes_with(&all, top_k, width);
        let pair_bytes: Vec<u8> = pairs.iter().flat_map(|p| p.to_le_bytes()).collect();
        let (pair_buf, chunk_buf) = (
            buffer(&context, &pair_bytes),
            buffer(&context, &MoeGroupChunk::bytes(&chunks)),
        );
        let groups = Mxfp4Groups {
            routed: &grouped,
            chunks: &chunks,
            chunk_buffer: (&chunk_buf, 0),
            pairs: (&pair_buf, 0),
            top_k,
        };
        let mut best = [f64::MAX; 2];
        for _ in 0..6 {
            for (phase, best) in best.iter_mut().enumerate() {
                let pass = context.begin_pass();
                blobs.iter().for_each(|b| pass.use_read_buffer(b));
                let (d, f) = (latent as u32, inter as u32);
                if phase == 0 {
                    encode_moe_prefill_grouped_phase1_mxfp4_crelu2(
                        &mut context,
                        &pass,
                        groups,
                        &offsets,
                        (&x, 0),
                        (&acts, 0),
                        d,
                        f,
                        CLAMP,
                    )
                } else {
                    encode_moe_prefill_grouped_phase2_mxfp4(
                        &mut context,
                        &pass,
                        groups,
                        &offsets,
                        (&acts, 0),
                        (&routing, 0),
                        (&terms, 0),
                        d,
                        f,
                    )
                }
                .expect("encode");
                *best = best.min(pass.commit_and_wait_with_gpu_time());
            }
        }
        let per_pair = best.map(|s| s * 1e6 / all.len() as f64);
        println!(
            "width {width:2}: up {:6.1} us/pair, down {:6.1} us/pair",
            per_pair[0], per_pair[1]
        );
    }
}
