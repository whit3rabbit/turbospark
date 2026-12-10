use super::*;

/// Feeds `n` rounds that accept everything offered at the current depth.
fn full_accepts(c: &mut AdaptiveDepth, n: usize) {
    for _ in 0..n {
        let d = c.depth();
        c.observe(d, d);
    }
}

#[test]
fn starts_at_the_floor() {
    assert_eq!(AdaptiveDepth::new(2, 8).depth(), 2);
}

#[test]
fn degenerate_bounds_collapse_without_a_zero_depth() {
    // cap below floor: the cap wins, so a fixed request stays fixed.
    assert_eq!(AdaptiveDepth::new(4, 2).depth(), 2);
    // zeros never produce a round that proposes nothing.
    assert_eq!(AdaptiveDepth::new(0, 0).depth(), 1);
    let mut c = AdaptiveDepth::new(3, 3);
    full_accepts(&mut c, 50);
    assert_eq!(c.depth(), 3, "floor == cap never moves");
}

#[test]
fn the_tile_cap_holds_the_block_to_one_verify_pass() {
    // An 8-row tile: block 7 verifies 8 rows in one pass, block 8 needs two.
    assert_eq!(AdaptiveDepth::tile_cap(8, Some(8)), 7);
    assert_eq!(
        AdaptiveDepth::tile_cap(4, Some(8)),
        4,
        "a cap under the tile is untouched"
    );
    assert_eq!(AdaptiveDepth::tile_cap(8, None), 8, "no tile, no clamp");
    assert_eq!(
        AdaptiveDepth::tile_cap(8, Some(1)),
        1,
        "a one-row tile still leaves a round"
    );
    let mut c = AdaptiveDepth::new(2, AdaptiveDepth::tile_cap(8, Some(8)));
    full_accepts(&mut c, 200);
    assert_eq!(
        c.depth(),
        7,
        "the controller never climbs past the clamped cap"
    );
}

#[test]
fn climbs_after_exactly_the_threshold_streak() {
    let mut c = AdaptiveDepth::new(2, 8);
    let need = AdaptiveDepth::climb_threshold(2);
    full_accepts(&mut c, need - 1);
    assert_eq!(c.depth(), 2, "one short of the streak must not climb");
    full_accepts(&mut c, 1);
    assert_eq!(c.depth(), 3);
}

#[test]
fn no_later_step_climbs_easier_than_the_first() {
    // The barrier is the whole point: prose should stay pinned at the floor,
    // and a deeper step must never be cheaper to reach than the first.
    let from_floor = AdaptiveDepth::climb_threshold(2);
    assert!(
        from_floor >= 8,
        "the first climb must need a long clean run"
    );
    for depth in 3..=8 {
        assert!(
            from_floor >= AdaptiveDepth::climb_threshold(depth),
            "depth {depth} climbs easier than the barrier"
        );
    }
}

#[test]
fn a_miss_resets_the_climb_streak() {
    let mut c = AdaptiveDepth::new(2, 8);
    let need = AdaptiveDepth::climb_threshold(2);
    full_accepts(&mut c, need - 1);
    c.observe(2, 1);
    full_accepts(&mut c, need - 1);
    assert_eq!(c.depth(), 2, "the streak must restart after a miss");
    full_accepts(&mut c, 1);
    assert_eq!(c.depth(), 3);
}

#[test]
fn never_exceeds_the_cap() {
    let mut c = AdaptiveDepth::new(2, 5);
    full_accepts(&mut c, 500);
    assert_eq!(c.depth(), 5);
}

#[test]
fn pressure_drops_one_step_and_resets() {
    let mut c = AdaptiveDepth::new(2, 8);
    full_accepts(&mut c, 500);
    assert_eq!(c.depth(), 8);
    // One-token misses, so the budget is counted in rounds: it must not drop
    // one round early, and must drop on the round that reaches it.
    let budget = AdaptiveDepth::drop_pressure(8);
    for _ in 0..budget - 1 {
        c.observe(8, 7);
        assert_eq!(c.depth(), 8, "dropped before the budget was reached");
    }
    c.observe(8, 7);
    assert_eq!(c.depth(), 7);
    // Pressure restarted: a single one-token miss at 7 must not drop again.
    assert!(AdaptiveDepth::drop_pressure(7) > 1);
    c.observe(7, 6);
    assert_eq!(c.depth(), 7);
}

#[test]
fn a_total_miss_above_the_floor_drops_at_once() {
    // The strict half of the retune: one bad round is enough.
    let mut c = AdaptiveDepth::new(2, 8);
    full_accepts(&mut c, 500);
    c.observe(8, 0);
    assert_eq!(c.depth(), 7);
}

#[test]
fn a_full_accept_clears_accumulated_pressure() {
    let mut c = AdaptiveDepth::new(2, 8);
    full_accepts(&mut c, 500);
    // One round short of the budget, cleared by a clean round, then again:
    // without the reset the second batch would carry the first one's
    // pressure across the line.
    let short = AdaptiveDepth::drop_pressure(8) - 1;
    assert!(
        short >= 1,
        "the budget must be more than one token for this"
    );
    for _ in 0..short {
        c.observe(8, 7);
    }
    c.observe(8, 8);
    for _ in 0..short {
        c.observe(8, 7);
    }
    assert_eq!(c.depth(), 8);
}

#[test]
fn no_pressure_builds_at_the_floor() {
    let mut c = AdaptiveDepth::new(2, 8);
    for _ in 0..1000 {
        c.observe(2, 0);
    }
    assert_eq!(c.depth(), 2, "cannot fall below the floor");
    // Old misses must not be charged to the first deep round after a climb.
    full_accepts(&mut c, AdaptiveDepth::climb_threshold(2));
    assert_eq!(c.depth(), 3);
    c.observe(3, 2);
    assert_eq!(c.depth(), 3, "one stale-pressure miss dropped the depth");
}

#[test]
fn an_empty_round_is_not_a_signal() {
    let mut c = AdaptiveDepth::new(2, 8);
    let need = AdaptiveDepth::climb_threshold(2);
    full_accepts(&mut c, need - 1);
    c.observe(0, 0);
    assert_eq!(c.depth(), 2, "an empty round must not complete a streak");
    full_accepts(&mut c, 1);
    assert_eq!(c.depth(), 3);
}

#[test]
fn accepted_beyond_offered_is_clamped_not_trusted() {
    let mut c = AdaptiveDepth::new(2, 8);
    c.observe(2, 99);
    assert_eq!(c.climb, 1, "treated as a full accept, not as a miss");
}

#[test]
fn a_prose_like_stream_stays_at_the_floor() {
    // The acceptance the doc measured on prose (single-step ~0.9, with a
    // miss every few rounds) must not walk the controller upward.
    let mut c = AdaptiveDepth::new(2, 12);
    for round in 0..600 {
        if round % 4 == 3 {
            c.observe(2, 1);
        } else {
            c.observe(2, 2);
        }
    }
    assert_eq!(c.depth(), 2);
}

#[test]
fn a_perfect_stream_reaches_the_cap_and_a_collapse_returns_to_the_floor() {
    let mut c = AdaptiveDepth::new(2, 10);
    full_accepts(&mut c, 500);
    assert_eq!(c.depth(), 10);
    for _ in 0..500 {
        let d = c.depth();
        c.observe(d, 0);
    }
    assert_eq!(c.depth(), 2);
}

#[test]
fn a_stream_that_misses_every_eighth_round_never_leaves_the_floor() {
    // Seven clean rounds then a miss is ~94% round-level acceptance, which
    // looks good and is exactly the code-like stream the first iteration
    // climbed on and lost 39 percent with. The streak never reaches 8.
    let mut c = AdaptiveDepth::new(2, 8);
    for round in 0..800 {
        if round % 8 == 7 {
            c.observe(2, 1);
        } else {
            c.observe(2, 2);
        }
    }
    assert_eq!(c.depth(), 2);
}

#[test]
fn default_params_are_the_shipped_tuning() {
    let p = AdaptiveParams::default();
    for depth in 0..=12 {
        assert_eq!(
            p.climb(depth),
            AdaptiveDepth::climb_threshold(depth),
            "depth {depth}"
        );
    }
    assert_eq!(p.drop, AdaptiveDepth::drop_pressure(8));
}

#[test]
fn params_parse_and_refuse() {
    assert_eq!(
        AdaptiveParams::parse("8,6,4,2"),
        Some(AdaptiveParams::default())
    );
    assert_eq!(
        AdaptiveParams::parse(" 3, 2,1 ,1"),
        Some(AdaptiveParams {
            climb_low: 3,
            climb_mid: 2,
            climb_high: 1,
            drop: 1
        })
    );
    for bad in ["", "8,6,4", "8,6,4,2,1", "0,6,4,2", "a,6,4,2", "-1,6,4,2"] {
        assert_eq!(AdaptiveParams::parse(bad), None, "{bad:?} accepted");
    }
}

#[test]
fn custom_params_change_when_the_controller_climbs() {
    let quick = AdaptiveParams {
        climb_low: 2,
        climb_mid: 2,
        climb_high: 2,
        drop: 1,
    };
    let mut c = AdaptiveDepth::with_params(2, 8, quick);
    full_accepts(&mut c, 2);
    assert_eq!(c.depth(), 3, "a streak of 2 climbs under the quick tuning");
    // One missed token drops at once with drop = 1.
    c.observe(3, 2);
    assert_eq!(c.depth(), 2);
}

// -- EstimatedDepth: the priced controller with depth 0 as its floor.

/// The exact-verify table the qwen4_exp head ships (`families/qwen4/mtp.rs`),
/// copied so these tests pin the decision boundary they were written for.
fn exact_costs() -> DepthCosts {
    DepthCosts::new(1.0, vec![2.1, 2.3, 3.2]).unwrap()
}

/// Feeds `n` rounds at whatever depth the controller picks, accepting each
/// proposal at position `i` iff `keep(i)`; plain rounds are reported as such.
/// Returns how many of those rounds were plain.
fn run_estimate(c: &mut EstimatedDepth, n: usize, keep: impl Fn(usize, usize) -> bool) -> usize {
    let mut plain = 0;
    for round in 0..n {
        let d = c.depth();
        if d == 0 {
            c.observe_plain();
            plain += 1;
            continue;
        }
        let accepted = (0..d).take_while(|&i| keep(round, i)).count();
        c.observe(d, accepted);
    }
    plain
}

#[test]
fn depth_costs_refuse_an_unpriced_or_nonsense_table() {
    assert!(DepthCosts::new(1.0, vec![]).is_none(), "no drafting depth");
    assert!(
        DepthCosts::new(0.0, vec![2.0]).is_none(),
        "free plain round"
    );
    assert!(DepthCosts::new(1.0, vec![2.0, f64::NAN]).is_none());
    assert!(DepthCosts::new(1.0, vec![2.0, -1.0]).is_none());
    let c = DepthCosts::new(1.0, vec![2.0, 3.0]).unwrap();
    assert_eq!(c.round_cost(0), 1.0);
    assert_eq!(c.round_cost(2), 3.0);
    assert_eq!(c.max_depth(), 2);
}

#[test]
fn the_estimate_cap_is_clamped_to_the_priced_table_and_never_to_zero() {
    assert_eq!(EstimatedDepth::new(8, exact_costs()).cap(), 3);
    assert_eq!(EstimatedDepth::new(2, exact_costs()).cap(), 2);
    assert_eq!(
        EstimatedDepth::new(0, exact_costs()).cap(),
        1,
        "a cap of 0 would open a drafter for nothing"
    );
    // A perfect stream climbs no further than the clamped cap.
    let mut c = EstimatedDepth::new(8, DepthCosts::new(1.0, vec![1.1, 1.2, 1.3]).unwrap());
    run_estimate(&mut c, 200, |_, _| true);
    assert_eq!(c.depth(), 3);
}

#[test]
fn the_prior_starts_a_run_drafting() {
    // Prior 0.8: E(2) = 2.44 against a cost of 2.3, so the first round
    // drafts and has something to learn from.
    assert_eq!(EstimatedDepth::new(3, exact_costs()).depth(), 2);
}

/// Independent per-position acceptance at rate `p`, from a fixed-seed
/// xorshift so a test sees a Bernoulli stream and not an arithmetic pattern
/// (whose positions correlate).
fn bernoulli(p: f64, seed: u64) -> impl Fn(usize, usize) -> bool {
    move |round, i| {
        let mut x = seed ^ ((round as u64) << 8 | i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        for _ in 0..3 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
        }
        ((x >> 11) as f64 / (1u64 << 53) as f64) < p
    }
}

#[test]
fn chat_like_acceptance_falls_to_depth_zero_and_code_like_stays_drafting() {
    // Per-position acceptance from docs/QWEN4_EXP.md's five-prompt sweep at
    // exact block 2: chat about 0.6 (2.02 committed, a loss), code about
    // 0.9 (2.70, a win).
    for seed in 1..=8u64 {
        let mut chat = EstimatedDepth::new(3, exact_costs());
        let plain = run_estimate(&mut chat, 200, bernoulli(0.6, seed));
        assert!(
            plain > 150,
            "seed {seed}: chat-like stream drafted: {plain} of 200 plain"
        );

        let mut code = EstimatedDepth::new(3, exact_costs());
        let plain = run_estimate(&mut code, 200, bernoulli(0.9, seed));
        assert!(
            plain < 50,
            "seed {seed}: code-like stream fell to plain: {plain} of 200"
        );
        assert_ne!(
            code.depth(),
            3,
            "seed {seed}: exact depth 3 does not pay at 0.9"
        );
    }
}

#[test]
fn exact_depth_one_never_pays_but_matrix_unit_depth_one_can() {
    // Exact: a depth-1 round costs 2.1 plain steps and commits at most 2.
    let mut c = EstimatedDepth::new(1, exact_costs());
    run_estimate(&mut c, 100, |_, _| true);
    assert_eq!(c.best(0), 0, "a perfect depth-1 exact round still loses");
    // A cheaper verify: depth 1 at 1.6 pays from 0.6 acceptance.
    let mut c = EstimatedDepth::new(1, DepthCosts::new(1.0, vec![1.6]).unwrap());
    run_estimate(&mut c, 100, |_, _| true);
    assert_eq!(c.best(0), 1);
}

#[test]
fn depth_zero_probes_and_backs_off_then_recovers() {
    let p = EstimateParams::default();
    let mut c = EstimatedDepth::new(2, exact_costs());
    // One total miss from the prior is enough to leave drafting.
    assert_eq!(c.depth(), 2);
    c.observe(2, 0);
    assert_eq!(c.best(0), 0);
    // Exactly probe_min plain rounds, then a probe at the best drafting depth.
    for _ in 0..p.probe_min {
        assert_eq!(c.depth(), 0);
        c.observe_plain();
    }
    assert_eq!(c.depth(), 2, "the probe drafts at the best depth above 0");
    c.observe(2, 0);
    // A failed probe doubles the interval.
    for _ in 0..2 * p.probe_min {
        assert_eq!(c.depth(), 0, "probed again before the doubled interval");
        c.observe_plain();
    }
    assert_ne!(c.depth(), 0);
    // A stream that turns perfect: successful probes keep the interval at
    // probe_min and the estimate climbs back out of depth 0.
    let plain = run_estimate(&mut c, 400, |_, _| true);
    assert!(c.depth() > 0, "never recovered");
    assert!(plain < 100, "{plain} plain rounds before recovering");
}

#[test]
fn the_estimate_ignores_empty_rounds_and_unobserved_positions() {
    let mut c = EstimatedDepth::new(3, exact_costs());
    let before = c.estimates().to_vec();
    c.observe(0, 0);
    assert_eq!(
        c.estimates(),
        &before[..],
        "an empty round moved the estimate"
    );
    // A miss at position 0 says nothing about positions 1 and 2.
    c.observe(3, 0);
    assert!(c.estimates()[0] < before[0]);
    assert_eq!(&c.estimates()[1..], &before[1..]);
    // Accepted beyond offered is clamped by the offer.
    c.observe(1, 5);
    assert_eq!(&c.estimates()[1..], &before[1..]);
}
