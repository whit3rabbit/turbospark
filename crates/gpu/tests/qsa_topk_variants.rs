#![cfg(target_os = "macos")]
//! Parity tests for KERN-25 QSA block selection variants (`radix` and
//! `histogram`) against `turbospark_compute::select_blocks` and the baseline
//! rank kernel `encode_qsa_topk_positions`.

use turbospark_gpu::{
    encode_qsa_topk_positions, encode_qsa_topk_positions_histogram,
    encode_qsa_topk_positions_radix, read_buffer_bytes, write_buffer_bytes, MetalContext,
    QSA_TOPK_HIST2048_SCRATCH_U32S,
};

fn read_u32s(buffer: &metal::Buffer, count: usize) -> Vec<u32> {
    read_buffer_bytes(buffer, 0, count * 4)
        .chunks_exact(4)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn cpu_positions(scores: &[f32], visible: usize, block_topk: usize, compress: usize) -> Vec<u32> {
    turbospark_compute::select_blocks(scores, visible, compress, block_topk)
        .into_iter()
        .enumerate()
        .filter_map(|(position, selected)| selected.then_some(position as u32))
        .collect()
}

#[derive(Clone, Copy)]
enum Variant {
    Rank,
    Radix,
    Histogram,
}

fn run_variant(
    context: &mut MetalContext,
    variant: Variant,
    scores: &[f32],
    visible: usize,
    block_topk: usize,
    compress_ratio: usize,
) -> (Vec<u32>, u32, u32) {
    let num_blocks = visible / compress_ratio;
    assert_eq!(scores.len(), num_blocks);
    let tail = visible % compress_ratio;
    let max_positions = block_topk.min(num_blocks) * compress_ratio + tail;
    let scores_buf = if scores.is_empty() {
        context.new_output_buffer(4)
    } else {
        context.new_buffer_with_data(scores)
    };
    let ranks_buf = context.new_output_buffer((num_blocks.max(1) * 4) as u64);
    let hist_buf = context.new_output_buffer((QSA_TOPK_HIST2048_SCRATCH_U32S * 4) as u64);
    let positions_buf = context.new_output_buffer((max_positions.max(1) * 4) as u64);
    let count_buf = context.new_output_buffer(4);
    let status_buf = context.new_output_buffer(4);
    write_buffer_bytes(&status_buf, 0, &[0; 4]);

    let pass = context.begin_pass();
    match variant {
        Variant::Rank => encode_qsa_topk_positions(
            context,
            &pass,
            &scores_buf,
            &ranks_buf,
            &positions_buf,
            &count_buf,
            &status_buf,
            num_blocks as u32,
            visible as u32,
            block_topk as u32,
            compress_ratio as u32,
        ),
        Variant::Radix => encode_qsa_topk_positions_radix(
            context,
            &pass,
            &scores_buf,
            &positions_buf,
            &count_buf,
            &status_buf,
            num_blocks as u32,
            visible as u32,
            block_topk as u32,
            compress_ratio as u32,
        ),
        Variant::Histogram => encode_qsa_topk_positions_histogram(
            context,
            &pass,
            &scores_buf,
            &hist_buf,
            &positions_buf,
            &count_buf,
            &status_buf,
            num_blocks as u32,
            visible as u32,
            block_topk as u32,
            compress_ratio as u32,
        ),
    }
    .expect("QSA variant dispatch");
    pass.commit_and_wait();

    let status = read_u32s(&status_buf, 1)[0];
    let count = read_u32s(&count_buf, 1)[0];
    let positions = read_u32s(&positions_buf, count as usize);
    (positions, count, status)
}

fn assert_all_match(scores: &[f32], visible: usize, block_topk: usize, compress_ratio: usize) {
    let mut context = MetalContext::new().expect("Metal device");
    let expected = cpu_positions(scores, visible, block_topk, compress_ratio);
    for (name, variant) in [
        ("rank", Variant::Rank),
        ("radix", Variant::Radix),
        ("histogram", Variant::Histogram),
    ] {
        let (actual, count, status) = run_variant(
            &mut context,
            variant,
            scores,
            visible,
            block_topk,
            compress_ratio,
        );
        assert_eq!(status, 0, "{name}: unexpected NaN status");
        assert_eq!(count as usize, expected.len(), "{name}: count mismatch");
        assert_eq!(actual, expected, "{name}: selected positions mismatch");
    }
}

#[test]
fn radix_and_histogram_match_cpu_and_rank_on_edge_cases() {
    // Boundary ties (lower index wins) + ragged tail.
    assert_all_match(&[1.0f32, 5.0, 5.0, 0.0, 5.0, 3.0], 26, 2, 4);
    // All scores equal.
    assert_all_match(&[1.0f32; 9], 36, 3, 4);
    // Signed zeros must tie by block index.
    assert_all_match(&[-0.0f32, 0.0, -0.0, 0.0], 16, 2, 4);
    // Infinities and negative scores.
    assert_all_match(
        &[f32::NEG_INFINITY, -3.5, f32::INFINITY, 7.0, -0.5],
        21,
        2,
        4,
    );
    // block_topk == 0 (ragged tail only).
    assert_all_match(&[1.0, 2.0, 3.0], 15, 0, 4);
    // block_topk >= num_blocks (all blocks + tail).
    assert_all_match(&[0.0, 2.0, 1.0, 3.0], 18, 8, 4);
    // num_blocks == 0 (tail only).
    assert_all_match(&[], 3, 4, 4);
}

#[test]
fn radix_and_histogram_match_on_large_and_quantized_tie_distributions() {
    // 600 blocks with smooth varied scores (exercises normal top-512 selection).
    let scores_600: Vec<f32> = (0..600)
        .map(|i| ((i as f32) * 0.137).sin() * 12.0 + ((i % 17) as f32) * 0.05)
        .collect();
    assert_all_match(&scores_600, 600 * 4 + 3, 512, 4);

    // 4096 blocks with coarse quantized values (heavy boundary-bin and exact-cut ties).
    let scores_4096_ties: Vec<f32> = (0..4096)
        .map(|i| ((i * 29 + 7) % 16) as f32 * 0.25 - 1.5)
        .collect();
    assert_all_match(&scores_4096_ties, 4096 * 4 + 2, 512, 4);

    // Exact coarse-bin boundary (all 1024 top blocks in high bins, exact cut).
    let scores_exact_cut: Vec<f32> = (0..4096)
        .map(|i| if i % 8 == 0 { 100.0 } else { -10.0 })
        .collect();
    assert_all_match(&scores_exact_cut, 4096 * 4 + 1, 512, 4);
}

#[test]
fn radix_and_histogram_flag_nan_and_keep_safe_position() {
    let mut context = MetalContext::new().expect("Metal device");
    let scores = [2.0f32, f32::NAN, 3.0, 1.0, 4.0];
    let visible = 22usize;
    for (name, variant) in [("radix", Variant::Radix), ("histogram", Variant::Histogram)] {
        let (positions, count, status) = run_variant(&mut context, variant, &scores, visible, 2, 4);
        assert_eq!(status, 1, "{name}: NaN must set sticky status");
        assert_eq!(count, 1, "{name}: NaN fallback emits 1 safe position");
        assert!(
            positions[0] < visible as u32,
            "{name}: safe position in bounds"
        );
    }
}
