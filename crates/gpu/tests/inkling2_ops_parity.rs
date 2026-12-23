#![cfg(target_os = "macos")]
//! Parity test for `inkling2_ops.metal` (router selection, L2 clip, short
//! convolution decode, depth mix) against `turbospark_compute::inkling2`, on
//! real Metal hardware.
//!
//! Each fixture is built so the branch it tests actually runs: the correction
//! bias changes WHICH experts win, some vectors are past the clip threshold and
//! some are not, the conv runs several steps so the tail carries state, and
//! the depth-mix states differ in magnitude so the RMS norm matters.

use half::{bf16, f16};
use turbospark_compute::inkling2::{block_attn_res_mix, l2_clip, route_sigmoid, short_conv};
use turbospark_gpu::{
    encode_inkling2_bf16_gemv_multi, encode_inkling2_depth_mix, encode_inkling2_l2_clip,
    encode_inkling2_router_select, encode_inkling2_router_select_rows,
    encode_inkling2_short_conv_decode, Inkling2GemvSegment, MetalContext,
};

fn lcg(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *state
}

/// Uniform in [-1, 1).
fn unit(s: &mut u32) -> f32 {
    ((lcg(s) >> 8) as f32 / (1u32 << 23) as f32) - 1.0
}

fn f16s(v: &[f32]) -> Vec<f16> {
    v.iter().map(|&x| f16::from_f32(x)).collect()
}

fn bf16s(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn le16(v: &[f16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn leb16(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect()
}

fn le32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn read_f16(buffer: &metal::Buffer, n: usize) -> Vec<f32> {
    let ptr = buffer.contents() as *const u16;
    let bits = unsafe { std::slice::from_raw_parts(ptr, n) };
    bits.iter().map(|&b| f16::from_bits(b).to_f32()).collect()
}

fn read_u32(buffer: &metal::Buffer, n: usize) -> Vec<u32> {
    let ptr = buffer.contents() as *const u32;
    unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
}

fn assert_close(got: &[f32], want: &[f32], abs: f32, rel: f32, what: &str) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = abs.max(w.abs() * rel);
        assert!((g - w).abs() <= tol, "{what}[{i}]: got {g} want {w}");
    }
}

// --- Router ---------------------------------------------------------------

#[test]
fn router_matches_reference_and_the_bias_changes_selection() {
    let ne = 128usize;
    // Logits are a permutation of an evenly spaced grid, so sigmoid scores
    // are distinct by a margin no FP32 exp difference can cross.
    let logits: Vec<f32> = (0..ne)
        .map(|e| -3.0 + 6.0 * ((e * 37) % ne) as f32 / ne as f32)
        .collect();
    // A bias on every ninth expert pulls some low scorers into the top 8.
    let bias: Vec<f32> = (0..ne)
        .map(|e| if e % 9 == 0 { 0.37 } else { 0.0 })
        .collect();
    let (want_idx, want_w) = route_sigmoid(&logits, &bias, 8, 8.0);
    let (plain_idx, _) = route_sigmoid(&logits, &vec![0.0; ne], 8, 8.0);
    assert_ne!(
        want_idx, plain_idx,
        "fixture: the bias must change the winners"
    );

    let mut context = MetalContext::new().expect("Metal device");
    let l_buf = context.new_buffer_with_data(&le32(&logits));
    let b_buf = context.new_buffer_with_data(&le32(&bias));
    let i_buf = context.new_output_buffer(8 * 4);
    let w_buf = context.new_output_buffer(8 * 2);
    let pass = context.begin_pass();
    encode_inkling2_router_select(
        &mut context,
        &pass,
        (&l_buf, 0),
        (&b_buf, 0),
        (&i_buf, 0),
        (&w_buf, 0),
        ne as u32,
        8.0,
    )
    .expect("router");
    pass.commit_and_wait();

    let got_idx: Vec<usize> = read_u32(&i_buf, 8).iter().map(|&i| i as usize).collect();
    assert_eq!(got_idx, want_idx, "rank order");
    assert_close(&read_f16(&w_buf, 8), &want_w, 1e-3, 2e-3, "router weight");
    let total: f32 = read_f16(&w_buf, 8).iter().sum();
    assert!(
        (total - 8.0).abs() < 1e-2,
        "weights sum to route_scale: {total}"
    );
}

/// A NaN score never wins a selection step, so with fewer than eight numbers
/// some slots have no winner. They must still name a real expert: the kernel
/// reads that expert's logit and the expert blocks are addressed by the id.
#[test]
fn router_without_eight_winners_stays_in_range() {
    let ne = 128usize;
    let all_nan = vec![f32::NAN; ne];
    let mut three = all_nan.clone();
    three[5] = 1.0;
    three[64] = 2.0;
    three[127] = 0.5;
    let rows = [all_nan, three].concat();

    let mut context = MetalContext::new().expect("Metal device");
    let l_buf = context.new_buffer_with_data(&le32(&rows));
    let b_buf = context.new_buffer_with_data(&le32(&vec![0.0; ne]));
    let one_idx = context.new_output_buffer(2 * 8 * 4);
    let one_w = context.new_output_buffer(2 * 8 * 2);
    let rows_idx = context.new_output_buffer(2 * 8 * 4);
    let rows_w = context.new_output_buffer(2 * 8 * 2);
    let pass = context.begin_pass();
    for r in 0..2u64 {
        encode_inkling2_router_select(
            &mut context,
            &pass,
            (&l_buf, r * ne as u64 * 4),
            (&b_buf, 0),
            (&one_idx, r * 8 * 4),
            (&one_w, r * 8 * 2),
            ne as u32,
            8.0,
        )
        .expect("router");
    }
    encode_inkling2_router_select_rows(
        &mut context,
        &pass,
        (&l_buf, 0),
        (&b_buf, 0),
        (&rows_idx, 0),
        (&rows_w, 0),
        ne as u32,
        8.0,
        2,
    )
    .expect("router rows");
    pass.commit_and_wait();

    for (what, buffer) in [("one row", &one_idx), ("rows", &rows_idx)] {
        let idx = read_u32(buffer, 16);
        assert!(idx.iter().all(|&i| (i as usize) < ne), "{what}: {idx:?}");
        // The numbers that exist still win, best first.
        assert_eq!(idx[8..11], [64, 5, 127], "{what}");
    }
}

#[test]
fn router_refuses_fewer_experts_than_top_k() {
    let mut context = MetalContext::new().expect("Metal device");
    let buf = context.new_buffer_with_data(&[0u8; 64]);
    let pass = context.begin_pass();
    let r = encode_inkling2_router_select(
        &mut context,
        &pass,
        (&buf, 0),
        (&buf, 0),
        (&buf, 0),
        (&buf, 0),
        7,
        8.0,
    );
    pass.commit_and_wait();
    assert!(r.is_err());
}

// --- L2 clip --------------------------------------------------------------

fn run_l2_clip(n_vec: usize, dim: usize, threshold: f32, post: f32, scale_stride: Option<usize>) {
    let mut s = 91u32;
    // Vector v has magnitude growing with v, so the early ones sit under the
    // threshold and the later ones are clipped.
    let x: Vec<f32> = (0..n_vec * dim)
        .map(|i| unit(&mut s) * (0.2 + 0.25 * (i / dim) as f32) * 2.0)
        .collect();
    let x16 = f16s(&x);
    let x_r: Vec<f32> = x16.iter().map(|v| v.to_f32()).collect();
    let scale = scale_stride.map(|stride| {
        let len = if stride == 0 { dim } else { n_vec * dim };
        let v: Vec<f32> = (0..len)
            .map(|_| 0.75 + 0.5 * (unit(&mut s) + 1.0) / 2.0)
            .collect();
        (bf16s(&v), stride)
    });

    let mut want = Vec::new();
    let (mut clipped, mut kept) = (0, 0);
    for v in 0..n_vec {
        let row = &x_r[v * dim..(v + 1) * dim];
        let sc: Option<Vec<f32>> = scale.as_ref().map(|(b, stride)| {
            let off = v * stride;
            b[off..off + dim].iter().map(|x| x.to_f32()).collect()
        });
        let scaled: Vec<f32> = match &sc {
            Some(c) => row.iter().zip(c).map(|(a, b)| a * b).collect(),
            None => row.to_vec(),
        };
        let norm = scaled.iter().map(|a| a * a).sum::<f32>().sqrt();
        if norm > threshold {
            clipped += 1;
        } else {
            kept += 1;
        }
        want.extend(
            l2_clip(row, sc.as_deref(), threshold)
                .iter()
                .map(|y| y * post),
        );
    }
    assert!(
        clipped > 0 && kept > 0,
        "fixture: both branches ({clipped}/{kept})"
    );

    let mut context = MetalContext::new().expect("Metal device");
    let x_buf = context.new_buffer_with_data(&le16(&x16));
    let s_buf = scale
        .as_ref()
        .map(|(b, _)| context.new_buffer_with_data(&leb16(b)));
    let pass = context.begin_pass();
    encode_inkling2_l2_clip(
        &mut context,
        &pass,
        (&x_buf, 0),
        s_buf
            .as_ref()
            .zip(scale.as_ref())
            .map(|(b, (_, stride))| ((b, 0u64), *stride as u32)),
        n_vec as u32,
        dim as u32,
        threshold,
        post,
    )
    .expect("l2 clip");
    pass.commit_and_wait();
    assert_close(&read_f16(&x_buf, n_vec * dim), &want, 2e-3, 2e-3, "l2 clip");
}

/// q: 24 heads of 128, per-head scale, the qk threshold, a full-attention tau.
#[test]
fn l2_clip_q_heads_with_per_vector_scale_and_tau() {
    run_l2_clip(24, 128, 22.627_417, 1.3, Some(128));
}

/// r: 16-wide relative states, one shared scale, the rel threshold.
#[test]
fn l2_clip_rel_with_shared_scale() {
    run_l2_clip(24, 16, 8.0, 1.0, Some(0));
}

/// k: no scale.
#[test]
fn l2_clip_without_scale() {
    run_l2_clip(8, 128, 22.627_417, 1.0, None);
}

// --- Short conv -----------------------------------------------------------

fn run_short_conv(ch: usize, taps: usize, heads: Option<usize>, steps: usize) {
    let mut s = 17u32;
    let rows: Vec<Vec<f32>> = (0..steps)
        .map(|_| {
            f16s(&(0..ch).map(|_| unit(&mut s)).collect::<Vec<_>>())
                .iter()
                .map(|v| v.to_f32())
                .collect()
        })
        .collect();
    let tail0: Vec<Vec<f32>> = (0..taps - 1)
        .map(|_| {
            f16s(&(0..ch).map(|_| unit(&mut s)).collect::<Vec<_>>())
                .iter()
                .map(|v| v.to_f32())
                .collect()
        })
        .collect();
    let w = bf16s(
        &(0..ch * taps)
            .map(|_| unit(&mut s) * 0.8)
            .collect::<Vec<_>>(),
    );
    let w_r: Vec<f32> = w.iter().map(|v| v.to_f32()).collect();
    let dyn_rows: Option<Vec<f16>> = heads.map(|h| {
        f16s(
            &(0..steps * h * taps)
                .map(|_| unit(&mut s) * 0.6)
                .collect::<Vec<_>>(),
        )
    });
    let dyn_r: Option<Vec<f32>> = dyn_rows
        .as_ref()
        .map(|d| d.iter().map(|v| v.to_f32()).collect());

    let mut tail = tail0.clone();
    let want = short_conv(&rows, &w_r, taps, &mut tail, dyn_r.as_deref().zip(heads));

    let mut context = MetalContext::new().expect("Metal device");
    let flat_tail: Vec<f32> = tail0.iter().flatten().copied().collect();
    let tail_buf = context.new_buffer_with_data(&le16(&f16s(&flat_tail)));
    let w_buf = context.new_buffer_with_data(&leb16(&w));
    let x_bufs: Vec<metal::Buffer> = rows
        .iter()
        .map(|r| context.new_buffer_with_data(&le16(&f16s(r))))
        .collect();
    let out_bufs: Vec<metal::Buffer> = (0..steps)
        .map(|_| context.new_output_buffer((ch * 2) as u64))
        .collect();
    let dyn_bufs: Option<Vec<metal::Buffer>> = dyn_rows.as_ref().zip(heads).map(|(d, h)| {
        d.chunks_exact(h * taps)
            .map(|c| context.new_buffer_with_data(&le16(c)))
            .collect()
    });
    // One step per pass: each step reads the tail the previous one wrote.
    for t in 0..steps {
        let pass = context.begin_pass();
        encode_inkling2_short_conv_decode(
            &mut context,
            &pass,
            (&x_bufs[t], 0),
            (&tail_buf, 0),
            (&w_buf, 0),
            dyn_bufs
                .as_ref()
                .zip(heads)
                .map(|(b, h)| ((&b[t], 0u64), h as u32)),
            (&out_bufs[t], 0),
            ch as u32,
            taps as u32,
        )
        .expect("short conv");
        pass.commit_and_wait();
    }
    for t in 0..steps {
        assert_close(
            &read_f16(&out_bufs[t], ch),
            &want[t],
            2e-3,
            2e-3,
            &format!("conv step {t}"),
        );
    }
    let want_tail: Vec<f32> = tail.iter().flatten().copied().collect();
    assert_eq!(
        read_f16(&tail_buf, ch * (taps - 1)),
        want_tail,
        "tail after {steps} steps"
    );
}

/// SWA K/V and the MLP / post-o-proj convs: static taps, K = 4.
#[test]
fn static_short_conv_over_several_steps() {
    run_short_conv(1024, 4, None, 6);
}

/// Full-attention K/V: per-token per-kv-head taps on top, 8 kv heads.
#[test]
fn dynamic_short_conv_over_several_steps() {
    run_short_conv(1024, 4, Some(8), 6);
}

// --- Depth mix ------------------------------------------------------------

#[test]
fn depth_mix_matches_reference() {
    let (n_states, n_q, h) = (5usize, 3usize, 2304usize);
    let mut s = 4242u32;
    // State magnitudes differ by up to 5x: without the RMS norm the largest
    // state would dominate both the scores and the sum.
    let states: Vec<Vec<f32>> = (0..n_states)
        .map(|k| {
            let v: Vec<f32> = (0..h)
                .map(|_| unit(&mut s) * (0.3 + 0.35 * k as f32))
                .collect();
            f16s(&v).iter().map(|x| x.to_f32()).collect()
        })
        .collect();
    let queries: Vec<Vec<f32>> = (0..n_q)
        .map(|_| {
            // F32, the checkpoint's own query dtype.
            (0..h).map(|_| unit(&mut s) * 0.15).collect::<Vec<f32>>()
        })
        .collect();
    // Bias query 0 toward state 1 so its softmax is peaked, not uniform.
    let mut queries = queries;
    for (q, st) in queries[0].iter_mut().zip(&states[1]) {
        *q += st / 0.65 * 0.5;
    }
    let want: Vec<f32> = block_attn_res_mix(&states, &queries).concat();

    let mut context = MetalContext::new().expect("Metal device");
    let st_buf = context.new_buffer_with_data(&le16(&f16s(&states.concat())));
    let q_buf = context.new_buffer_with_data(&le32(&queries.concat()));
    let out_buf = context.new_output_buffer((n_q * h * 2) as u64);
    let pass = context.begin_pass();
    encode_inkling2_depth_mix(
        &mut context,
        &pass,
        (&st_buf, 0),
        (&q_buf, 0),
        (&out_buf, 0),
        n_states as u32,
        n_q as u32,
        h as u32,
    )
    .expect("depth mix");
    pass.commit_and_wait();
    let got = read_f16(&out_buf, n_q * h);
    assert_close(&got, &want, 3e-3, 3e-3, "depth mix");
    // The output of a uniform mix of normed random states is small; a peaked
    // one is near a single normed state (unit RMS). Prove query 0 is peaked.
    let rms0 = (want[..h].iter().map(|v| v * v).sum::<f32>() / h as f32).sqrt();
    assert!(rms0 > 0.8, "fixture: query 0 should be peaked, rms {rms0}");
}

#[test]
fn depth_mix_refuses_too_many_states() {
    let mut context = MetalContext::new().expect("Metal device");
    let buf = context.new_buffer_with_data(&[0u8; 64]);
    let pass = context.begin_pass();
    let r = encode_inkling2_depth_mix(
        &mut context,
        &pass,
        (&buf, 0),
        (&buf, 0),
        (&buf, 0),
        17,
        1,
        16,
    );
    pass.commit_and_wait();
    assert!(r.is_err());
}

// --- Relative bias table and decode attention -----------------------------

use turbospark_compute::inkling2::{attention_decode, rel_bias_table};
use turbospark_gpu::{
    encode_inkling2_attention_decode, encode_inkling2_rel_table, Inkling2AttnShape,
};

fn read_f32(buffer: &metal::Buffer, n: usize) -> Vec<f32> {
    let ptr = buffer.contents() as *const f32;
    unsafe { std::slice::from_raw_parts(ptr, n) }.to_vec()
}

/// One query at `pos` over `first..=pos`, Mini head shapes. `sink_scale`
/// sets how much the sink competes with the positions.
fn run_attention(n_pos: usize, first: usize, extent: usize, sink_scale: f32) {
    run_attention_ring(n_pos, first, extent, sink_scale, n_pos);
}

/// [`run_attention`] with the K/V rows stored in a `ring`-row buffer
/// (position `kp` at row `kp % ring`), as a sliding-window slot keeps them.
/// Rows outside the window hold a large poison value, so reading one of them
/// instead of the window's row moves the output far past the tolerance.
fn run_attention_ring(n_pos: usize, first: usize, extent: usize, sink_scale: f32, ring: usize) {
    let (heads, kv_heads, hd, d_rel) = (24usize, 8usize, 128usize, 16usize);
    let pos = n_pos - 1;
    let mut s = 1234u32 + n_pos as u32;
    let r16 = f16s(&(0..heads * d_rel).map(|_| unit(&mut s)).collect::<Vec<_>>());
    let proj = bf16s(
        &(0..d_rel * extent)
            .map(|_| unit(&mut s) * 0.6)
            .collect::<Vec<_>>(),
    );
    // q and k near the clip radius so scores span a few nats.
    let q16 = f16s(
        &(0..heads * hd)
            .map(|_| unit(&mut s) * 0.35)
            .collect::<Vec<_>>(),
    );
    let k16 = f16s(
        &(0..n_pos * kv_heads * hd)
            .map(|_| unit(&mut s) * 0.35)
            .collect::<Vec<_>>(),
    );
    let v16 = f16s(
        &(0..n_pos * kv_heads * hd)
            .map(|_| unit(&mut s))
            .collect::<Vec<_>>(),
    );
    // FP16, as the BF16 sink-projection GEMV writes them.
    let sinks16 = f16s(
        &(0..heads)
            .map(|h| sink_scale * (h as f32 / heads as f32 - 0.3))
            .collect::<Vec<_>>(),
    );
    let sinks: Vec<f32> = sinks16.iter().map(|x| x.to_f32()).collect();
    let f = |v: &[f16]| v.iter().map(|x| x.to_f32()).collect::<Vec<f32>>();
    let proj_r: Vec<f32> = proj.iter().map(|x| x.to_f32()).collect();
    let table = rel_bias_table(&f(&r16), &proj_r, heads, d_rel, extent);
    let want = attention_decode(
        &f(&q16),
        &f(&k16),
        &f(&v16),
        &table,
        &sinks,
        first,
        pos,
        heads,
        kv_heads,
        hd,
        extent,
    );

    let mut context = MetalContext::new().expect("Metal device");
    let r_buf = context.new_buffer_with_data(&le16(&r16));
    let p_buf = context.new_buffer_with_data(&leb16(&proj));
    let t_buf = context.new_output_buffer((heads * extent * 4) as u64);
    let q_buf = context.new_buffer_with_data(&le16(&q16));
    let kvd = kv_heads * hd;
    let to_ring = |x: &[f16]| {
        let mut r = vec![f16::from_f32(30.0); ring * kvd];
        for kp in first..=pos {
            r[(kp % ring) * kvd..(kp % ring + 1) * kvd]
                .copy_from_slice(&x[kp * kvd..(kp + 1) * kvd]);
        }
        r
    };
    let k_buf = context.new_buffer_with_data(&le16(&to_ring(&k16)));
    let v_buf = context.new_buffer_with_data(&le16(&to_ring(&v16)));
    let s_buf = context.new_buffer_with_data(&le16(&sinks16));
    let o_buf = context.new_output_buffer((heads * hd * 2) as u64);
    let shape = Inkling2AttnShape {
        heads: heads as u32,
        kv_heads: kv_heads as u32,
        head_dim: hd as u32,
        extent: extent as u32,
        ring: ring as u32,
    };
    let pass = context.begin_pass();
    encode_inkling2_rel_table(
        &mut context,
        &pass,
        (&r_buf, 0),
        (&p_buf, 0),
        (&t_buf, 0),
        heads as u32,
        d_rel as u32,
        extent as u32,
    )
    .expect("rel table");
    encode_inkling2_attention_decode(
        &mut context,
        &pass,
        (&q_buf, 0),
        (&k_buf, 0),
        (&v_buf, 0),
        (&t_buf, 0),
        (&s_buf, 0),
        (&o_buf, 0),
        first as u32,
        pos as u32,
        shape,
    )
    .expect("attention");
    pass.commit_and_wait();
    assert_close(
        &read_f32(&t_buf, heads * extent),
        &table,
        1e-4,
        1e-4,
        "rel table",
    );
    assert_close(
        &read_f16(&o_buf, heads * hd),
        &want,
        2e-3,
        2e-3,
        "attention",
    );
}

/// Full layer: every position, some past the bias extent.
#[test]
fn attention_full_with_positions_past_the_extent() {
    run_attention(40, 0, 16, 2.0);
}

/// SWA layer: a window that starts after position 0.
#[test]
fn attention_sliding_window() {
    run_attention(70, 30, 64, 2.0);
}

/// A sliding-window slot past its first wrap: the Mini's 1024-row ring at
/// position 2600, so the window `1577..=2600` straddles the ring's end.
#[test]
fn attention_sliding_window_ring_after_wrapping() {
    run_attention_ring(2601, 2601 - 1024, 1024, 2.0, 1024);
}

/// A full slot at a long position: 1500 positions against the Mini's
/// 1024-distance bias extent, so the oldest 476 get no bias.
#[test]
fn attention_full_long_context_past_the_mini_extent() {
    run_attention(1500, 0, 1024, 2.0);
}

/// Fewer positions than SIMD groups (the first token among them): the empty
/// groups must not contribute.
#[test]
fn attention_with_fewer_positions_than_groups() {
    run_attention(1, 0, 16, 2.0);
    run_attention(5, 0, 16, 2.0);
}

/// A sink that dominates: if the kernel dropped it, every output would be
/// several times too large.
#[test]
fn attention_dominant_sink() {
    run_attention(12, 0, 16, 12.0);
}

// --- Loop controller, composed from the flow's own kernels --------------------

use turbospark_compute::inkling2::loop_control;
use turbospark_gpu::{
    encode_bf16_gemv_resident, encode_inkling2_control_combine, encode_inkling2_copy_half,
    encode_rms_norm_no_scale, Bf16ResidentMatrix,
};

/// The controller exactly as the decode flow composes it: two no-scale RMS
/// norms into one [cur; msg] buffer, the rank-r down GEMV, the gain and forget
/// GEMVs, then the combine. Held to `loop_control`, so a wrong half of the
/// concat, a swapped gain/forget or a missing tanh all fail.
#[test]
fn controller_composition_matches_loop_control() {
    let (h, rank) = (256usize, 16usize);
    let mut s = 77u32;
    let cur16 = f16s(&(0..h).map(|_| unit(&mut s) * 2.0).collect::<Vec<_>>());
    let msg16 = f16s(&(0..h).map(|_| unit(&mut s) * 0.5).collect::<Vec<_>>());
    let down = bf16s(
        &(0..rank * 2 * h)
            .map(|_| unit(&mut s) * 0.08)
            .collect::<Vec<_>>(),
    );
    let gain = bf16s(
        &(0..h * rank)
            .map(|_| unit(&mut s) * 0.4)
            .collect::<Vec<_>>(),
    );
    let forget = bf16s(
        &(0..h * rank)
            .map(|_| unit(&mut s) * 0.4)
            .collect::<Vec<_>>(),
    );
    let f = |v: &[f16]| v.iter().map(|x| x.to_f32()).collect::<Vec<f32>>();
    let fb = |v: &[bf16]| v.iter().map(|x| x.to_f32()).collect::<Vec<f32>>();
    let want = loop_control(
        &f(&cur16),
        &f(&msg16),
        &fb(&down),
        &fb(&gain),
        &fb(&forget),
        rank,
    );

    let mut context = MetalContext::new().expect("Metal device");
    let cur = context.new_buffer_with_data(&le16(&cur16));
    let msg = context.new_buffer_with_data(&le16(&msg16));
    let w_down = context.new_buffer_with_data(&leb16(&down));
    let w_gain = context.new_buffer_with_data(&leb16(&gain));
    let w_forget = context.new_buffer_with_data(&leb16(&forget));
    let cat = context.new_output_buffer((2 * h * 2) as u64);
    let gate = context.new_output_buffer((rank * 2) as u64);
    let g = context.new_output_buffer((h * 2) as u64);
    let fo = context.new_output_buffer((h * 2) as u64);
    let out = context.new_output_buffer((h * 2) as u64);
    let pass = context.begin_pass();
    encode_rms_norm_no_scale(&mut context, &pass, (&cur, 0), (&cat, 0), h as u32, 1e-6).unwrap();
    encode_rms_norm_no_scale(
        &mut context,
        &pass,
        (&msg, 0),
        (&cat, (h * 2) as u64),
        h as u32,
        1e-6,
    )
    .unwrap();
    fn m(b: &metal::Buffer, rows: usize, cols: usize) -> Bf16ResidentMatrix<'_> {
        Bf16ResidentMatrix {
            buffer: b,
            weights_offset: 0,
            rows,
            cols,
        }
    }
    encode_bf16_gemv_resident(
        &mut context,
        &pass,
        &m(&w_down, rank, 2 * h),
        (&cat, 0),
        (&gate, 0),
    )
    .unwrap();
    encode_bf16_gemv_resident(
        &mut context,
        &pass,
        &m(&w_gain, h, rank),
        (&gate, 0),
        (&g, 0),
    )
    .unwrap();
    encode_bf16_gemv_resident(
        &mut context,
        &pass,
        &m(&w_forget, h, rank),
        (&gate, 0),
        (&fo, 0),
    )
    .unwrap();
    encode_inkling2_control_combine(
        &mut context,
        &pass,
        (&cur, 0),
        (&msg, 0),
        (&g, 0),
        (&fo, 0),
        (&out, 0),
        h as u32,
    )
    .unwrap();
    pass.commit_and_wait();
    assert_close(&read_f16(&out, h), &want, 1e-2, 1e-2, "controller");
    // The controller must actually move the state, or the test proves nothing.
    let moved = want
        .iter()
        .zip(f(&cur16))
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        moved > 0.1,
        "fixture: controller barely changes cur ({moved})"
    );
}

#[test]
fn copy_half_copies_a_row_into_an_offset() {
    let mut context = MetalContext::new().expect("Metal device");
    let src16 = f16s(&(0..300).map(|i| i as f32 * 0.5).collect::<Vec<_>>());
    let src = context.new_buffer_with_data(&le16(&src16));
    let dst = context.new_buffer_with_data(&le16(&vec![f16::from_f32(-1.0); 800]));
    let pass = context.begin_pass();
    encode_inkling2_copy_half(&mut context, &pass, (&src, 0), (&dst, 200 * 2), 300).unwrap();
    pass.commit_and_wait();
    let got = read_f16(&dst, 800);
    assert!(got[..200].iter().all(|&v| v == -1.0) && got[500..].iter().all(|&v| v == -1.0));
    assert_eq!(&got[200..500], &f(&src16)[..]);
    fn f(v: &[f16]) -> Vec<f32> {
        v.iter().map(|x| x.to_f32()).collect()
    }
}

// --- Multi-segment BF16 GEMV ------------------------------------------------

/// Three matrices of different shapes in one weights buffer at uneven (but
/// 8-aligned) offsets, three inputs, outputs at a non-zero offset: each
/// segment must read its own matrix and input and write only its own rows.
#[test]
fn bf16_gemv_multi_matches_reference_per_segment() {
    let mut context = MetalContext::new().expect("Metal device");
    let mut seed = 99u32;
    // (rows, cols, input): attention-input widths of the Mini, a tiny head
    // count, and a wider o-proj-like input.
    let shapes = [(37usize, 2304usize, 0usize), (5, 2304, 1), (300, 2048, 2)];
    let col_max = 2304;
    let xs: Vec<Vec<f16>> = (0..3)
        .map(|_| {
            f16s(
                &(0..col_max)
                    .map(|_| unit(&mut seed) - 0.5)
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let mut wbytes = vec![0u8; 24];
    let mut mats = Vec::new();
    for &(rows, cols, _) in &shapes {
        let w = bf16s(
            &(0..rows * cols)
                .map(|_| unit(&mut seed) - 0.5)
                .collect::<Vec<_>>(),
        );
        mats.push((wbytes.len() as u64, w.clone()));
        wbytes.extend_from_slice(&leb16(&w));
        wbytes.extend_from_slice(&[0u8; 8]);
    }
    let w_buf = context.new_buffer_with_data(&wbytes);
    let x_bufs: Vec<_> = xs
        .iter()
        .map(|x| context.new_buffer_with_data(&le16(x)))
        .collect();
    // Outputs are NaN-filled so a skipped row cannot pass as zero.
    let pad = 4usize;
    let y_bufs: Vec<_> = shapes
        .iter()
        .map(|&(rows, _, _)| context.new_buffer_with_data(&le16(&vec![f16::NAN; rows + 2 * pad])))
        .collect();
    let segs: Vec<Inkling2GemvSegment<'_>> = shapes
        .iter()
        .enumerate()
        .map(|(i, &(rows, cols, x))| Inkling2GemvSegment {
            w_offset: mats[i].0,
            rows: rows as u32,
            cols: cols as u32,
            x,
            y: (&y_bufs[i], (pad * 2) as u64),
        })
        .collect();
    let xs_bind: Vec<_> = x_bufs.iter().map(|b| (b, 0u64)).collect();
    let pass = context.begin_pass();
    encode_inkling2_bf16_gemv_multi(&mut context, &pass, &w_buf, &xs_bind, &segs).expect("encode");
    pass.commit_and_wait();
    for (i, &(rows, cols, x)) in shapes.iter().enumerate() {
        let want: Vec<f32> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| mats[i].1[r * cols + c].to_f64() * xs[x][c].to_f64())
                    .sum::<f64>() as f32
            })
            .collect();
        let all = read_f16(&y_bufs[i], rows + 2 * pad);
        assert_close(
            &all[pad..pad + rows],
            &want,
            2e-3,
            2e-3,
            &format!("segment {i}"),
        );
        assert!(
            all[..pad]
                .iter()
                .chain(&all[pad + rows..])
                .all(|v| v.is_nan()),
            "segment {i} wrote outside its rows"
        );
    }
}

#[test]
fn bf16_gemv_multi_refuses_out_of_contract_shapes() {
    let mut context = MetalContext::new().expect("Metal device");
    let w = context.new_buffer_with_data(&[0u8; 4096]);
    let x = context.new_buffer_with_data(&[0u8; 4096]);
    let y = context.new_buffer_with_data(&[0u8; 4096]);
    let seg = |cols: u32, w_offset: u64, xi: usize| Inkling2GemvSegment {
        w_offset,
        rows: 4,
        cols,
        x: xi,
        y: (&y, 0),
    };
    let pass = context.begin_pass();
    let xs = [(&x, 0u64)];
    for bad in [
        vec![seg(6, 0, 0)],
        vec![seg(8, 4, 0)],
        vec![seg(8, 0, 1)],
        vec![seg(8, 0, 0); 9],
        vec![],
    ] {
        assert!(encode_inkling2_bf16_gemv_multi(&mut context, &pass, &w, &xs, &bad).is_err());
    }
    assert!(
        encode_inkling2_bf16_gemv_multi(&mut context, &pass, &w, &[(&x, 2)], &[seg(8, 0, 0)])
            .is_err()
    );
    pass.commit_and_wait();
}
