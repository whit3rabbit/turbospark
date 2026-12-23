//! Nucleus sampling with top-k off ranks a short prefix before it sorts the
//! whole vocabulary. The surviving set must equal the full-sort reference on a
//! narrow nucleus, on one wider than the prefix, and on a flat tie.

use foundation::{LogitValue, LogitsView};
use turbospark_selection::truncation::{
    rank_indices, softmax, truncate_by_min_p, truncate_by_probability_mass,
};
use turbospark_selection::{shaped_distribution, ShapingConfig};

fn check(scores: &[f32], top_p: Option<f64>, min_p: f64) -> usize {
    let raw: Vec<LogitValue> = scores.iter().map(|&s| LogitValue::from_f32(s)).collect();
    let rounded: Vec<f32> = raw.iter().map(|v| v.to_f32()).collect();
    let probs = softmax(&rounded);
    let ranked = rank_indices(&probs);
    let massed = truncate_by_probability_mass(&ranked, &probs, top_p);
    // Unnormalized like the live path, so a score on the cut rounds alike.
    let max = rounded.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = rounded.iter().map(|&s| (s as f64 - max).exp()).collect();
    let want = truncate_by_min_p(&massed, &ranked, &exps, Some(min_p));
    let config = ShapingConfig::new(1.0, 0, top_p, 1.0, Some(1))
        .and_then(|c| c.with_min_p(min_p))
        .unwrap();
    let got = shaped_distribution(LogitsView::new(&raw), &config, &[], 0).unwrap();
    let got: Vec<usize> = got.support().iter().map(|&i| i as usize).collect();
    assert_eq!(got, want, "top_p {top_p:?} min_p {min_p}");
    got.len()
}

/// Peaked, spread and flat score vectors over 5,000 candidates.
fn fixtures() -> [Vec<f32>; 3] {
    let n = 5000usize;
    let peaked: Vec<f32> = (0..n)
        .map(|i| {
            if i % 97 == 3 {
                12.0 - (i % 13) as f32 * 0.25
            } else {
                0.0
            }
        })
        .collect();
    let spread: Vec<f32> = (0..n)
        .map(|i| ((i * 7919) % 4001) as f32 / 1000.0)
        .collect();
    [peaked, spread, vec![1.0f32; n]]
}

#[test]
fn prefix_ranking_matches_the_full_sort() {
    for scores in &fixtures() {
        for top_p in [0.01, 0.5, 0.9, 0.99, 1.0] {
            check(scores, Some(top_p), 0.0);
        }
    }
}

/// Min-p with top-k off ranks only the candidates that can pass it. The
/// support and its order must still be the full sort's.
#[test]
fn min_p_ranking_matches_the_full_sort() {
    let mut widest_partial = 0;
    for scores in &fixtures() {
        for min_p in [1e-9, 0.01, 0.05, 0.5] {
            for top_p in [None, Some(0.9), Some(1.0)] {
                let kept = check(scores, top_p, min_p);
                if kept < scores.len() {
                    widest_partial = widest_partial.max(kept);
                }
            }
        }
    }
    // More than the 256-entry nucleus prefix, so the wide case really ran.
    assert!(widest_partial > 256, "{widest_partial}");
}
