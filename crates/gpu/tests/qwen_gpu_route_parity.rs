//! `qwen_router_softmax_topk_bind` against the host rule it replaces
//! (`runtime::real_forward_dispatch::router_topk_gemma4`, copied below since
//! it is crate-private there): the same experts in the same slot order, ties
//! to the lower index, slots past top_k padded with the last pick, and the
//! same f16 weights. The resident Qwen decode keeps its greedy stream only if
//! every one of those holds.
#![cfg(target_os = "macos")]

use half::f16;
use turbospark_gpu::{qwen_router_topk_bind, MetalContext, MAX_STREAMED_EXPERTS};

/// `router_topk_gemma4` with a per-expert scale of 1.0, as Qwen calls it.
fn host_rule(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let selected: Vec<usize> = order.into_iter().take(k).collect();
    let max = logits[selected[0]];
    let exps: Vec<f32> = selected.iter().map(|&i| (logits[i] - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let weights = exps.iter().map(|e| e / sum * 1.0).collect();
    (selected, weights)
}

/// Deterministic pseudo-random logits in roughly [-4, 4].
fn logits(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) * 8.0 - 4.0
        })
        .collect()
}

/// Asserts the selection and padding exactly, and each weight within one f16
/// ulp of the host's. Returns how many weights were one ulp off: Metal's
/// `precise::exp` is not bit-identical to the host libm `expf`, so a weight
/// whose f32 value sits at an f16 rounding midpoint can round the other way.
/// Measured 4 of 32,000 on the 256/8 shape (2026-12-12).
fn check(context: &mut MetalContext, logits: &[f32], k: usize, label: &str) -> usize {
    let mut off = 0;
    let (want_sel, want_w) = host_rule(logits, k);
    let (got_sel, got_w) =
        qwen_router_topk_bind(context, logits, k as u32).expect("GPU route encodes");
    for slot in 0..MAX_STREAMED_EXPERTS {
        let want = want_sel[slot.min(k - 1)] as u64;
        assert_eq!(got_sel[slot], want, "{label}: slot {slot} expert");
        let want_weight = if slot < k {
            f16::from_f32(want_w[slot])
        } else {
            f16::from_f32(0.0)
        };
        let ulps = (i32::from(got_w[slot].to_bits()) - i32::from(want_weight.to_bits())).abs();
        assert!(
            ulps <= 1 && (slot < k || ulps == 0),
            "{label}: slot {slot} weight {} vs {}",
            got_w[slot],
            want_weight
        );
        off += usize::from(ulps != 0);
    }
    off
}

#[test]
fn matches_host_rule_on_qwen36_shape() {
    let mut context = MetalContext::new().expect("Metal device available on this machine");
    let mut off = 0;
    for seed in 0..4000 {
        off += check(
            &mut context,
            &logits(256, seed),
            8,
            &format!("256/8 seed {seed}"),
        );
    }
    // 32,000 weights; a rate above 0.1% means the kernel's arithmetic moved,
    // not the exp rounding this bound was measured against.
    assert!(off <= 32, "{off} of 32000 weights one ulp off");
}

#[test]
fn matches_host_rule_on_other_shapes() {
    let mut context = MetalContext::new().expect("Metal device available on this machine");
    for (n, k) in [
        (128, 8),
        (60, 4),
        (33, 2),
        (512, 10),
        (256, 16),
        (8, 8),
        (1, 1),
    ] {
        for seed in 0..8 {
            check(
                &mut context,
                &logits(n, seed),
                k,
                &format!("{n}/{k} seed {seed}"),
            );
        }
    }
}

#[test]
fn ties_go_to_the_lower_index() {
    let mut context = MetalContext::new().expect("Metal device available on this machine");
    // Every value repeated across lanes and within a lane, so both the lane
    // scan and the cross-lane reduction must break ties by index.
    let tied: Vec<f32> = (0..256).map(|i| ((i * 7) % 5) as f32 * 0.5).collect();
    check(&mut context, &tied, 8, "tied");
    let flat = vec![0.25f32; 256];
    check(&mut context, &flat, 8, "flat");
}

#[test]
fn refuses_out_of_range_shapes() {
    let mut context = MetalContext::new().expect("Metal device available on this machine");
    assert!(qwen_router_topk_bind(&mut context, &logits(600, 1), 8).is_err());
    assert!(qwen_router_topk_bind(&mut context, &logits(256, 1), 0).is_err());
    assert!(qwen_router_topk_bind(&mut context, &logits(256, 1), 17).is_err());
    assert!(qwen_router_topk_bind(&mut context, &logits(4, 1), 8).is_err());
}
