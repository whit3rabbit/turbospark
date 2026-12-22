//! The older-GPU RoPE path (`GpuPolicy::precise_rope`): decode's one-row
//! kernel and the row-batched one must agree bit for bit at long positions,
//! and both must track f64 trig.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_gpu::{
    encode_rope_neox_freqs, encode_rope_neox_subdim, encode_rope_neox_subdim_rows,
    half_slice_to_le_bytes, mla_rope_q_pe, read_buffer_f16, GpuPolicy, MetalContext,
};

const HEADS: usize = 4;
const HEAD_DIM: usize = 128;
const ROTARY: usize = 64;
const ROWS: usize = 8;
const ROW: usize = HEADS * HEAD_DIM;
const THETA: f32 = 1_000_000.0;
const STARTS: [u32; 4] = [0, 6_130, 32_761, 262_000];

fn input() -> Vec<f16> {
    (0..ROWS * ROW)
        .map(|i| f16::from_f32(((i * 7919 % 2003) as f32 / 1001.5 - 1.0) * 4.0))
        .collect()
}

/// `(one-row dispatches, one batched dispatch)` over the same rows.
fn subdim_both_ways(context: &mut MetalContext, start: u32) -> (Vec<f16>, Vec<f16>) {
    let data = half_slice_to_le_bytes(&input());
    let (single, batched) = (
        context.new_buffer_with_data(&data),
        context.new_buffer_with_data(&data),
    );
    let pass = context.begin_pass();
    for row in 0..ROWS as u32 {
        encode_rope_neox_subdim(
            context,
            &pass,
            (&single, u64::from(row) * ROW as u64 * 2),
            start + row,
            HEADS as u32,
            HEAD_DIM as u32,
            ROTARY as u32,
            THETA,
        )
        .expect("one row");
    }
    encode_rope_neox_subdim_rows(
        context,
        &pass,
        (&batched, 0),
        start,
        ROWS as u32,
        HEADS as u32,
        HEAD_DIM as u32,
        ROTARY as u32,
        THETA,
    )
    .expect("all rows");
    pass.commit_and_wait();
    (
        read_buffer_f16(&single, 0, ROWS * ROW),
        read_buffer_f16(&batched, 0, ROWS * ROW),
    )
}

fn frequencies() -> Vec<f32> {
    (0..ROTARY / 2)
        .map(|i| THETA.powf(-2.0 * i as f32 / ROTARY as f32))
        .collect()
}

/// One row through each kernel that reads a frequency table.
fn table_kernels(context: &mut MetalContext, position: u32) -> (Vec<f16>, Vec<f16>) {
    let row = &input()[..ROW];
    let table = frequencies();
    let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
    let frequencies = context.new_buffer_with_data(&bytes);
    let data = context.new_buffer_with_data(&half_slice_to_le_bytes(row));
    let pass = context.begin_pass();
    encode_rope_neox_freqs(
        context,
        &pass,
        (&data, 0),
        position,
        HEADS as u32,
        HEAD_DIM as u32,
        ROTARY as u32 / 2,
        (&frequencies, 0),
        1.0,
    )
    .expect("freqs");
    pass.commit_and_wait();
    let mla = mla_rope_q_pe(
        context, row, &table, HEADS, HEAD_DIM, 0, ROTARY, position, 1.0,
    )
    .expect("mla");
    (read_buffer_f16(&data, 0, ROW), mla)
}

fn context_for(family: u32) -> MetalContext {
    let mut context = MetalContext::new().expect("Metal device");
    context.set_policy(GpuPolicy::for_family(family));
    context
}

/// Largest error against f64 trig on the kernel's own f32 angle. `pairs`
/// gives the two elements pair `i` rotates.
fn error(got: &[f16], position: u32, pairs: impl Fn(usize) -> (usize, usize)) -> f64 {
    let x = input();
    let mut worst = 0f64;
    for head in 0..HEADS {
        for (i, frequency) in frequencies().into_iter().enumerate() {
            let (sin, cos) = f64::from(position as f32 * frequency).sin_cos();
            let (lo, hi) = pairs(i);
            let (lo, hi) = (head * HEAD_DIM + lo, head * HEAD_DIM + hi);
            let (a, b) = (x[lo].to_f64(), x[hi].to_f64());
            worst = worst
                .max((got[lo].to_f64() - (a * cos - b * sin)).abs())
                .max((got[hi].to_f64() - (a * sin + b * cos)).abs());
        }
    }
    worst
}

#[test]
fn an_older_gpu_rotates_decode_and_batched_rows_alike() {
    let mut context = context_for(7);
    for start in STARTS {
        let (single, batched) = subdim_both_ways(&mut context, start);
        assert_eq!(single, batched, "from position {start}");
    }
}

#[test]
fn precise_trig_is_within_half_rounding_of_f64() {
    let mut context = context_for(7);
    for position in STARTS {
        let (freqs, mla) = table_kernels(&mut context, position);
        let split = error(&freqs, position, |i| (i, HEAD_DIM / 2 + i));
        let adjacent = error(&mla, position, |i| (2 * i, 2 * i + 1));
        // Values stay under 8, where half a step of f16 is 2^-9.
        let bound = 2f64.powi(-9) * 1.01;
        assert!(
            split <= bound && adjacent <= bound,
            "{position}: {split:e} {adjacent:e}"
        );
    }
}

/// A context that already compiled the fast kernels must not serve them once
/// its policy asks for precise ones.
#[test]
fn the_policy_is_part_of_the_pipeline_key() {
    let everything = |context: &mut MetalContext| {
        STARTS.map(|start| {
            (
                subdim_both_ways(context, start),
                table_kernels(context, start),
            )
        })
    };
    let mut context = context_for(9);
    let fast = everything(&mut context);
    context.set_policy(GpuPolicy::for_family(7));
    let switched = everything(&mut context);
    assert_eq!(switched, everything(&mut context_for(7)));
    println!("fast and precise differ: {}", fast != switched);
}
