//! Repaint helpers against upstream's formulas; the end-to-end run is in
//! `pipeline_tests.rs`.

use super::repaint::{
    boundary_blend, injection_steps, linspace_inner, waveform_splice, Repaint, RepaintConfig,
};

fn region(start: f64, end: f64, strength: f64) -> Repaint {
    Repaint {
        start_seconds: start,
        end_seconds: end,
        strength,
    }
}

#[test]
fn strength_sets_upstream_balanced_config() {
    let config = |s| region(1.0, 2.0, s).config();
    let want = |r, f, w| RepaintConfig {
        injection_ratio: r,
        crossfade_frames: f,
        wav_crossfade_seconds: w,
    };
    // round(12.5) is 12 in Python, round(17.5) is 18.
    assert_eq!(config(0.5), want(0.5, 12, 0.025));
    assert_eq!(config(0.3), want(0.7, 18, 0.05 * (1.0 - 0.3)));
    assert_eq!(config(0.0), want(1.0, 25, 0.05));
    assert_eq!(config(1.0), want(0.0, 0, 0.0));
}

#[test]
fn injection_steps_round_ties_to_even() {
    assert_eq!(injection_steps(0.5, 8), 4);
    assert_eq!(injection_steps(0.7, 8), 6);
    assert_eq!(injection_steps(0.5625, 8), 4);
    assert_eq!(injection_steps(0.6875, 8), 6);
    assert_eq!(injection_steps(0.0, 8), 0);
    assert_eq!(injection_steps(1.0, 8), 8);
}

#[test]
fn latent_region_floors_and_clamps() {
    // 7.5 s is frame 187.5, floored.
    assert_eq!(region(4.0, 7.5, 0.5).latent_region(300), (100, 187));
    assert_eq!(region(0.0, 700.0, 0.5).latent_region(300), (0, 300));
    // A start at or past the end keeps one frame.
    assert_eq!(region(12.0, 12.01, 0.5).latent_region(300), (299, 300));
    assert_eq!(region(1.0, 1.01, 0.5).latent_region(300), (25, 26));
}

#[test]
fn right_padding_reaches_the_region_end() {
    assert_eq!(
        region(10.0, 15.0, 0.5).right_padding(12 * 48_000),
        3 * 48_000
    );
    assert_eq!(region(1.0, 5.0, 0.5).right_padding(12 * 48_000), 0);
}

#[test]
fn check_refuses_bad_regions() {
    assert!(region(1.0, 2.0, 0.5).check(10.0).is_ok());
    // Extending from the very end is allowed.
    assert!(region(10.0, 20.0, 0.5).check(10.0).is_ok());
    for bad in [
        region(-1.0, 2.0, 0.5),
        region(2.0, 2.0, 0.5),
        region(3.0, 2.0, 0.5),
        region(10.5, 12.0, 0.5),
        region(1.0, 601.0, 0.5),
        region(1.0, f64::NAN, 0.5),
        region(1.0, 2.0, 1.5),
        region(1.0, 2.0, f64::NAN),
    ] {
        assert!(bad.check(10.0).is_err(), "{bad:?}");
    }
}

/// Bits of `torch.linspace(s, e, n + 2)[1:-1]` from torch 2.15 on CPU.
#[test]
fn linspace_matches_torch_bits() {
    let bits = |v: Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(linspace_inner(0.0, 1.0, 1)), [0x3f00_0000]);
    assert_eq!(
        bits(linspace_inner(0.0, 1.0, 2)),
        [0x3eaa_aaab, 0x3f2a_aaaa]
    );
    assert_eq!(
        bits(linspace_inner(1.0, 0.0, 2)),
        [0x3f2a_aaaa, 0x3eaa_aaab]
    );
    assert_eq!(
        bits(linspace_inner(0.0, 1.0, 8)),
        [
            0x3de3_8e39,
            0x3e63_8e39,
            0x3eaa_aaab,
            0x3ee3_8e39,
            0x3f0e_38e4,
            0x3f2a_aaab,
            0x3f47_1c72,
            0x3f63_8e39
        ]
    );
    let up = bits(linspace_inner(0.0, 1.0, 25));
    assert_eq!(up[12], 0x3eff_ffff);
    assert_eq!(up[24], 0x3f76_2762);
    let down = bits(linspace_inner(1.0, 0.0, 25));
    assert_eq!(down[12], 0x3f00_0000);
    assert_eq!(down[6], 0x3f3b_13b1);
}

#[test]
fn boundary_blend_keeps_source_outside_and_ramps_the_edges() {
    let (frames, width) = (12, 2);
    let clean: Vec<f32> = (0..frames * width).map(|i| -(i as f32) - 1.0).collect();
    let gen: Vec<f32> = (0..frames * width).map(|i| i as f32 + 100.0).collect();
    let mut x = gen.clone();
    boundary_blend(&mut x, &clean, width, (5, 8), 2);
    let ramp_up = linspace_inner(0.0, 1.0, 2);
    let ramp_down = linspace_inner(1.0, 0.0, 2);
    let mask = [
        0.0,
        0.0,
        0.0,
        ramp_up[0],
        ramp_up[1],
        1.0,
        1.0,
        1.0,
        ramp_down[0],
        ramp_down[1],
        0.0,
        0.0,
    ];
    for (i, v) in x.iter().enumerate() {
        let m: f32 = mask[i / width];
        assert_eq!(*v, m * gen[i] + (1.0 - m) * clean[i], "value {i}");
    }
    assert_eq!(x[0], clean[0]);
    assert_eq!(x[12], gen[12]);
    // No crossfade or a region over every frame: untouched.
    let mut y = gen.clone();
    boundary_blend(&mut y, &clean, width, (5, 8), 0);
    assert_eq!(y, gen);
    boundary_blend(&mut y, &clean, width, (0, frames), 3);
    assert_eq!(y, gen);
    // A ramp is cut at the edges of the latent.
    let mut z = gen.clone();
    boundary_blend(&mut z, &clean, width, (1, 11), 4);
    assert_eq!(z[0], 0.5 * gen[0] + 0.5 * clean[0]);
    assert_eq!(z[2 * 11], 0.5 * gen[22] + 0.5 * clean[22]);
}

#[test]
fn waveform_splice_keeps_source_outside_and_the_longer_tail() {
    // 48 kHz: the region 1 s .. 2 s with a 1 ms (48 sample) crossfade.
    let (pred_n, src_n) = (3 * 48_000 + 100, 3 * 48_000);
    let pred: Vec<f32> = (0..2 * pred_n).map(|i| (i % 97) as f32 * 0.01).collect();
    let src: Vec<f32> = (0..2 * src_n).map(|i| -((i % 89) as f32) * 0.01).collect();
    let mut out = pred.clone();
    let r = region(1.0, 2.0, 0.5);
    waveform_splice(&mut out, pred_n, &src, src_n, &r, 0.001).unwrap();
    let ramp = linspace_inner(0.0, 1.0, 48);
    for c in 0..2 {
        let (p, s, o) = (c * pred_n, c * src_n, c * pred_n);
        assert_eq!(out[o + 10], src[s + 10]);
        assert_eq!(out[o + 47_000], src[s + 47_000]);
        let at = 48_000 - 48 + 5;
        let m = ramp[5];
        assert_eq!(out[o + at], m * pred[p + at] + (1.0 - m) * src[s + at]);
        assert_eq!(out[o + 60_000], pred[p + 60_000]);
        assert_eq!(out[o + 2 * 48_000 + 100], src[s + 2 * 48_000 + 100]);
        // The prediction's tail past the source is kept.
        assert_eq!(out[o + src_n + 50], pred[p + src_n + 50]);
    }
    // A region over the whole overlap leaves the prediction alone.
    let mut whole = pred.clone();
    waveform_splice(
        &mut whole,
        pred_n,
        &src,
        src_n,
        &region(0.0, 5.0, 0.5),
        0.01,
    )
    .unwrap();
    assert_eq!(whole, pred);
    // Channel counts must agree.
    assert!(waveform_splice(&mut out, pred_n, &src[..src_n], src_n, &r, 0.0).is_err());
}
