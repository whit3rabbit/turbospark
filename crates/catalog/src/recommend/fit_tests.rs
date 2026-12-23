use super::*;
use model_io::{known_architecture, ModelFamily};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;
/// The development machine every frozen row in `models.json` was measured
/// on (36 GB, see `CLAUDE.local.md`).
const M4_MAX: u64 = 36 * GIB;
/// What `turbospark-bench`'s protocol pins, and therefore the
/// configuration every frozen peak was taken in.
const PROTOCOL_SLOTS: model_io::ExpertCacheSlots = model_io::ExpertCacheSlots::Fixed(16);
/// The tier every case below was written under, and the one every frozen row
/// in `models.json` was measured under. Named rather than
/// `LoadGuard::default()` at each site so a future change to the default is a
/// visible edit here rather than a silent re-interpretation of these numbers.
const DEFAULT_GUARD: model_io::LoadGuard = model_io::LoadGuard::Relaxed;

/// Gemma 4 26B-A4B, the install every frozen row in `docs/BENCHMARKS.md` and
/// every guard case below is stated against.
fn gemma4_shape() -> Shape {
    Shape {
        install_bytes: 13_000_000_000,
        expert_stride: Some(3_355_443),
        arch: Some(arch(ModelFamily::Gemma4)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    }
}

fn arch(family: ModelFamily) -> ArchConfig {
    known_architecture(family)
}

/// **THE ACCURACY GATE, and it is the reason this model is allowed to
/// print a number at all.**
///
/// Three installs have a frozen `phys_footprint` peak in `models.json`
/// and between them they cover all three shapes this engine has: a
/// streamed MoE, a dense safetensors install and a dense GGUF one. What
/// is compared is the COUNTED terms only -- slot cache plus KV -- because
/// the mapped weights are in this model's `mapped` and out of
/// `phys_footprint` (Gotcha 40), so comparing totals would be comparing
/// two different quantities and agreeing would be the surprise.
///
/// The residual in each case is process baseline and host scratch, which
/// the estimate deliberately does not try to predict: the two oracle
/// comments that do the same arithmetic by hand call it ~253 MiB
/// (qwen38) and ~349 MiB (muse_glimmer). So the assertion is that the
/// model's terms sit UNDER the measured peak and within 500 MiB of it.
/// A model that overshot would be the serious failure -- it would refuse
/// installs that run.
///
/// **EVERY ROW PINS `Fixed(16)` AND THAT IS THE POINT.** The protocol
/// pins `PROTOCOL_EXPERT_CACHE_SLOTS` for the reason AGENTS.md Gotcha 35
/// states, so every frozen peak is a peak at 16 slots -- while `Auto`
/// resolves Gemma 4 to 32 on this machine, which is 3.0 GiB of slot cache
/// against 1.5. Passing `Auto` here reads as a 55% overestimate and is
/// really two different configurations being compared. The 32-slot arm
/// below is what checks the model at the count a recommendation will
/// actually use.
#[test]
fn the_counted_terms_reproduce_the_three_frozen_peaks() {
    // gemma4: 30 layers, ~3.2 MiB per expert, 16 slots at the protocol.
    // Peak 2,175 MiB.
    let gemma = Shape {
        install_bytes: 13_000_000_000,
        expert_stride: Some(3_355_443),
        arch: Some(arch(ModelFamily::Gemma4)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    // qwen38-27b: dense, so no slot cache at all. Peak 661 MiB, of which
    // the oracle attributes 256 MiB to KV at 4,096.
    let qwen38 = Shape {
        install_bytes: 15_132_916_736,
        expert_stride: None,
        arch: Some(arch(ModelFamily::QwenGdnDense)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    // mistral7b: dense GGUF at 8,192, where the oracle attributes
    // 1,024 MiB of the 1,203 MiB peak to KV.
    let mistral = Shape {
        install_bytes: 4_371_570_688,
        expert_stride: None,
        arch: Some(arch(ModelFamily::Llama)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };

    for (name, shape, context, peak_mib, slot_cache_expected) in [
        ("gemma4", &gemma, 4096u32, 2175u64, true),
        ("qwen38-27b", &qwen38, 4096, 661, false),
        ("mistral7b", &mistral, 8192, 1203, false),
    ] {
        let f = fit(shape, M4_MAX, context, PROTOCOL_SLOTS, DEFAULT_GUARD);
        assert_eq!(
            f.slot_cache_bytes > 0,
            slot_cache_expected,
            "{name}: a dense install has no slot cache and an MoE one must have"
        );
        let counted_terms = f.counted;
        let peak = peak_mib * MIB;
        assert!(
            counted_terms <= peak,
            "{name}: estimated {} MiB of counted terms against a measured peak of {peak_mib} MiB -- \
             an OVERestimate refuses installs that run",
            counted_terms / MIB
        );
        assert!(
            peak - counted_terms < 500 * MIB,
            "{name}: {} MiB of counted terms leaves {} MiB unexplained against the \
             measured {peak_mib} MiB peak, which is more than process baseline covers",
            counted_terms / MIB,
            (peak - counted_terms) / MIB
        );
    }
}

/// The same gate at the slot count a RECOMMENDATION resolves to, which on
/// this machine is now ABOVE the protocol's 16 -- and, since `qwen4_exp`'s
/// Phase 4 widened `ALLOWED_CACHE_SLOTS` past its old 32-slot ceiling, above
/// 32 too.
///
/// `docs/DECODE_BUDGET.md`'s slot sweep measured Gemma 4 at 3,728 and
/// 3,654 MiB at 32, against 2,109-2,180 at 16 -- so the two arms together
/// say the model tracks the slot cache rather than happening to land near
/// one frozen number. Without this arm, the 16-slot assertion above would
/// pass just as well with the slot term deleted entirely on the two dense
/// rows, and the one MoE row would carry the whole claim.
///
/// **The bound above 32 slots is DERIVED, not a second real measurement** --
/// nobody has run a memory oracle above 32 slots (this port's
/// `ALLOWED_CACHE_SLOTS` only grew past it for `qwen4_exp`'s Phase 4), and
/// `model-io` Gotcha 9's own rule is that a peak measured at one slot count
/// does not apply at another. Rather than hand-computing what one extra slot
/// costs (`fit.rs`'s `bytes_per_slot` is `stride * arch.num_layers`, and this
/// fixture's `arch()` helper does not have to agree with real Gemma 4's 30),
/// the per-slot cost is read back from `pinned.slot_cache_bytes / 16` --
/// this test's OWN 16-slot call through the same code path -- so the
/// derivation cannot silently disagree with what `fit()` actually computes.
#[test]
fn the_estimate_tracks_the_slot_count_a_recommendation_resolves_to() {
    let gemma = Shape {
        install_bytes: 13_000_000_000,
        expert_stride: Some(3_355_443),
        arch: Some(arch(ModelFamily::Gemma4)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    let auto = fit(
        &gemma,
        M4_MAX,
        4096,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD,
    );
    let pinned = fit(&gemma, M4_MAX, 4096, PROTOCOL_SLOTS, DEFAULT_GUARD);
    let model_io::ExpertCacheSlots::Fixed(pinned_slots) = PROTOCOL_SLOTS else {
        panic!("PROTOCOL_SLOTS must be Fixed for this ratio to mean anything")
    };
    assert!(
        auto.slots > 32,
        "this machine has headroom past the old 32-slot ceiling; got {}",
        auto.slots
    );
    // The slot term scales EXACTLY with slot count, KV untouched -- the
    // property that licenses deriving a bound above 32 from the 32-slot
    // measurement at all.
    assert_eq!(
        auto.slot_cache_bytes,
        pinned.slot_cache_bytes / pinned_slots as u64 * auto.slots as u64
    );
    assert_eq!(auto.kv_bytes, pinned.kv_bytes);

    let per_slot_bytes = pinned.slot_cache_bytes / pinned_slots as u64;
    let measured_at_32 = 3654 * MIB;
    let extra_slots = auto.slots as u64 - 32;
    let derived = measured_at_32 + extra_slots * per_slot_bytes;
    let counted_terms = auto.counted;
    assert!(
        counted_terms <= derived && derived - counted_terms < 500 * MIB,
        "at {} slots: {} MiB of counted terms against a derived {} MiB (32-slot measured \
         3,654 MiB plus {extra_slots} more slots' stride)",
        auto.slots,
        counted_terms / MIB,
        derived / MIB
    );
}

/// The slot cache is what a fit is made of on an MoE install, and the
/// number it multiplies is the per-layer expert stride rather than the
/// model size. Mixtral is the case: correct, smaller than Gemma 4 by
/// parameter count, and it wants 54.5 GiB of pinned cache at 16 slots
/// (AGENTS.md Gotcha 36).
#[test]
fn a_coarse_grained_moe_is_refused_on_the_slot_cache_and_not_on_its_size() {
    let mixtral = Shape {
        install_bytes: 29_000_000_000,
        expert_stride: Some(108 * MIB + 900 * 1024),
        arch: Some(arch(ModelFamily::Llama)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    let f = fit(
        &mixtral,
        M4_MAX,
        4096,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD,
    );
    assert_eq!(f.verdict, FitVerdict::Refused);
    assert!(
        f.slot_cache_bytes > 50 * GIB,
        "the slot cache is the term that refuses it: {} GiB",
        f.slot_cache_bytes / GIB
    );
    // And the refusal is not just "the install is big": the same install
    // size split 128 ways instead of 8 fits comfortably.
    let fine_grained = Shape {
        expert_stride: Some(3_355_443),
        ..mixtral.clone()
    };
    assert!(fit(
        &fine_grained,
        M4_MAX,
        4096,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD
    )
    .verdict
    .runs());
}

/// A recommendation quotes the slot count the open takes, family cap included.
#[test]
fn mistral_large5_is_fitted_at_its_slot_cap() {
    let shape = |family| Shape {
        install_bytes: 55_098_946_075,
        expert_stride: Some(3_342_336),
        arch: Some(ArchConfig {
            family,
            ..arch(ModelFamily::MistralLarge5)
        }),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    let slots = |family, policy| fit(&shape(family), M4_MAX, 4096, policy, DEFAULT_GUARD).slots;
    let auto = model_io::ExpertCacheSlots::Auto;
    let fixed = model_io::ExpertCacheSlots::Fixed(64);
    assert!(slots(ModelFamily::Gemma4, auto) > 32, "the cap is idle");
    assert_eq!(slots(ModelFamily::MistralLarge5, auto), 32);
    assert_eq!(slots(ModelFamily::MistralLarge5, fixed), 64);
}

/// **A 13 GB install on a 16 GB machine RUNS**, and a fit model that
/// refused it would contradict the slot policy's own floor, which exists
/// for exactly that machine. It streams: what the engine allocates fits,
/// and the install does not.
#[test]
fn a_large_install_on_a_small_machine_streams_rather_than_being_refused() {
    let gemma = Shape {
        install_bytes: 13_000_000_000,
        expert_stride: Some(3_355_443),
        arch: Some(arch(ModelFamily::Gemma4)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    assert_eq!(
        fit(
            &gemma,
            16 * GIB,
            4096,
            model_io::ExpertCacheSlots::Auto,
            DEFAULT_GUARD
        )
        .verdict,
        FitVerdict::Streams
    );
    // The same install on a machine with room for all of it.
    assert_eq!(
        fit(
            &gemma,
            64 * GIB,
            4096,
            model_io::ExpertCacheSlots::Auto,
            DEFAULT_GUARD
        )
        .verdict,
        FitVerdict::Resident
    );
}

/// A measured row REPLACES the estimate rather than being averaged with
/// it or checked against it, and it is labelled so a caller cannot print
/// one as the other.
#[test]
fn a_measured_peak_wins_over_the_estimate() {
    let shape = Shape {
        install_bytes: 13_000_000_000,
        expert_stride: Some(3_355_443),
        arch: Some(arch(ModelFamily::Gemma4)),
        measured_counted: Some(2175 * MIB),
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    let f = fit(
        &shape,
        M4_MAX,
        4096,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD,
    );
    assert_eq!(f.counted, 2175 * MIB);
    assert_eq!(f.counted_source, CountedSource::Measured);
}

/// **AN UNKNOWN SHAPE IS UNKNOWN, NEVER ZERO.** A catalog row nobody has
/// probed has no `ArchConfig`, and treating its missing KV and slot cache
/// as zero would report the cheapest possible fit for the model about
/// which the least is known -- which is the inverse of its real rank, the
/// same failure the probe's unsized ggml types were rendering as 0 bytes.
#[test]
fn an_unprobed_row_reports_unknown_rather_than_a_free_fit() {
    let bare = Shape {
        install_bytes: 13_000_000_000,
        ..Shape::default()
    };
    let f = fit(
        &bare,
        M4_MAX,
        4096,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD,
    );
    assert_eq!(f.verdict, FitVerdict::Unknown);
    assert_eq!(f.counted_source, CountedSource::Unknown);
    assert!(!f.verdict.runs(), "unknown must never rank as a fit");
    assert_eq!(f.largest_context, 0);
}

/// **The case that makes this file discriminate its own constants.**
/// Every assertion above clears its boundary by a wide margin, so
/// `TIGHT_FRACTION` and the reserve could both be silently wrong. A
/// machine sized so the counted terms land just under and just over 90%
/// of the budget is the one input where either changes the answer -- the
/// same discipline `expert_cache_policy`'s own boundary case states.
#[test]
fn the_tight_threshold_decides_the_verdict_at_the_boundary() {
    let shape = Shape {
        // Zero, so the KV is the ONLY term and the threshold is what the
        // assertions below are testing rather than an install size.
        install_bytes: 0,
        expert_stride: None,
        arch: Some(arch(ModelFamily::Llama)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    // Llama's KV at 8,192 is exactly 1,024 MiB (the mistral oracle's own
    // subtraction). Budget is `physical - 4 GiB`, so a 5 GiB machine has
    // 1 GiB of budget and the KV is 100% of it.
    let f = fit(
        &shape,
        5 * GIB,
        8192,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD,
    );
    assert_eq!(f.kv_bytes, GIB);
    assert_eq!(f.verdict, FitVerdict::Tight);
    // Widen the budget past the 90% line and it is an ordinary fit;
    // narrow it below the KV and it is refused.
    assert_eq!(
        fit(
            &shape,
            6 * GIB,
            8192,
            model_io::ExpertCacheSlots::Auto,
            DEFAULT_GUARD
        )
        .verdict,
        FitVerdict::Resident
    );
    assert_eq!(
        fit(
            &shape,
            4 * GIB + 512 * MIB,
            8192,
            model_io::ExpertCacheSlots::Auto,
            DEFAULT_GUARD
        )
        .verdict,
        FitVerdict::Refused
    );
}

/// The headroom column is the other half of the answer: not "does 8,192
/// fit" but "how much would". It comes from the same bisection
/// `--max-context auto` uses, so the number a recommendation prints is
/// the number the engine will accept.
#[test]
fn the_largest_context_is_the_one_the_engine_would_resolve() {
    let dense = Shape {
        install_bytes: 4_371_570_688,
        expert_stride: None,
        arch: Some(arch(ModelFamily::Llama)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    let f = fit(
        &dense,
        M4_MAX,
        8192,
        model_io::ExpertCacheSlots::Auto,
        DEFAULT_GUARD,
    );
    assert!(
        f.largest_context > 8192,
        "a 36 GB machine affords more than the protocol window: {}",
        f.largest_context
    );
    assert_eq!(
        f.largest_context,
        model_io::largest_context_within(&arch(ModelFamily::Llama), f.budget - f.resident_bytes),
        "and it is the engine's own answer, not a second formula"
    );
}

/// **THE CROSS-CRATE PIN.** `model_io` owns the tiers and cannot import this
/// crate to state what `Relaxed`'s tight threshold should be; this crate no
/// longer reads its own constant. So the two copies are held together here,
/// and this is the case that reddens if either moves alone.
#[test]
fn the_default_guard_reproduces_the_frozen_thresholds() {
    let b = DEFAULT_GUARD.budget();
    assert_eq!(b.tight_fraction, TIGHT_FRACTION);
    assert_eq!(b.reserve_bytes, model_io::CONTEXT_RESERVE_BYTES);
    assert_eq!(DEFAULT_GUARD, model_io::LoadGuard::default());
}

/// A tighter tier reserves more, so the same candidate on the same machine
/// crosses from comfortable to tight to refused without anything about the
/// candidate changing.
#[test]
fn a_tighter_guard_walks_one_candidate_down_the_ladder() {
    let gemma = gemma4_shape();
    // 13 GiB is where the tiers actually separate for this install: its
    // allocation is ~1.8 GiB (1.5 of slot cache at 16 slots plus KV), so
    // Strict's 12 GiB reserve leaves 1 GiB and refuses while Relaxed's 4 GiB
    // reserve leaves 9 and does not. Picked by arithmetic rather than by
    // taste -- a machine large enough for every tier proves nothing.
    let verdict = |guard| fit(&gemma, 13 * GIB, 4096, PROTOCOL_SLOTS, guard).verdict;
    assert!(verdict(model_io::LoadGuard::Off).runs());
    assert!(verdict(model_io::LoadGuard::Relaxed).runs());
    assert!(verdict(model_io::LoadGuard::Balanced).runs());
    assert_eq!(verdict(model_io::LoadGuard::Strict), FitVerdict::Refused);
}

/// `Off` still TIERS -- a caller wants to know a fit is tight even when
/// nothing will stop them -- and only declines to REFUSE.
#[test]
fn off_never_refuses_but_still_reports_the_tier() {
    let gemma = gemma4_shape();
    for machine in [4 * GIB, 8 * GIB, 20 * GIB, 64 * GIB] {
        let f = fit(
            &gemma,
            machine,
            4096,
            PROTOCOL_SLOTS,
            model_io::LoadGuard::Off,
        );
        assert_ne!(
            f.verdict,
            FitVerdict::Refused,
            "off refused on a {machine}-byte machine"
        );
    }
    // And the tiering is still live: a machine barely larger than the
    // allocation reports Tight rather than Resident.
    let counted = fit(
        &gemma,
        64 * GIB,
        4096,
        PROTOCOL_SLOTS,
        model_io::LoadGuard::Off,
    )
    .counted;
    let snug = fit(
        &gemma,
        counted + counted / 20,
        4096,
        PROTOCOL_SLOTS,
        model_io::LoadGuard::Off,
    );
    assert_eq!(snug.verdict, FitVerdict::Tight);
}

/// `Custom`'s ceiling refuses regardless of headroom: it is the user naming
/// an allocation they do not want exceeded, not a second estimate of what the
/// machine holds. The machine here has room to spare either way.
#[test]
fn a_custom_ceiling_refuses_independently_of_headroom() {
    let gemma = gemma4_shape();
    let baseline = fit(&gemma, M4_MAX, 4096, PROTOCOL_SLOTS, DEFAULT_GUARD);
    assert!(baseline.verdict.runs());
    let under = fit(
        &gemma,
        M4_MAX,
        4096,
        PROTOCOL_SLOTS,
        model_io::LoadGuard::Custom {
            max_counted_bytes: baseline.counted - 1,
        },
    );
    assert_eq!(under.verdict, FitVerdict::Refused);
    let over = fit(
        &gemma,
        M4_MAX,
        4096,
        PROTOCOL_SLOTS,
        model_io::LoadGuard::Custom {
            max_counted_bytes: baseline.counted + 1,
        },
    );
    assert_eq!(over.verdict, baseline.verdict);
}

/// The tier travels ON the fit, so a caller that substitutes a measured peak
/// and re-derives the verdict cannot silently apply a different one.
#[test]
fn the_fit_remembers_which_tier_produced_it() {
    for guard in [
        model_io::LoadGuard::Off,
        model_io::LoadGuard::Relaxed,
        model_io::LoadGuard::Strict,
    ] {
        assert_eq!(
            fit(&gemma4_shape(), M4_MAX, 4096, PROTOCOL_SLOTS, guard).guard,
            guard
        );
    }
}

/// **THE LADDER'S WHOLE REASON FOR EXISTING IS THAT KV IS NOT LINEAR IN THE
/// WINDOW**, so the guard is a comparison between two families rather than a
/// number for one. A dense install grows with every layer; Gemma 4's 25
/// sliding-window layers of 30 are rings capped at `sliding_window + 128` and
/// stop growing past it, so only its 5 full layers keep costing.
///
/// Measured 4,096 -> 131,072 on the shipped baselines: Mistral 7B 512 MiB to
/// 16,384 (32x, exactly the context ratio) against Gemma 4's 305 to 2,785
/// (9x). A caller multiplying its own 4,096 figure by 32 is 3.5x high on
/// Gemma, which refuses a configuration that runs.
#[test]
fn the_context_ladder_is_not_linear_and_the_two_families_prove_it() {
    let ratio = |family: model_io::ModelFamily| {
        let arch = model_io::known_architecture(family);
        let shape = Shape {
            install_bytes: 4 * GIB,
            expert_stride: None,
            arch: Some(arch),
            measured_counted: None,
            mtp_draft: None,
            resident_experts: ResidentExperts::No,
        };
        let rungs = context_ladder(
            &shape,
            96 * GIB,
            model_io::ExpertCacheSlots::Fixed(16),
            model_io::LoadGuard::Off,
            None,
        );
        let at = |c: u32| {
            rungs
                .iter()
                .find(|r| r.context == c)
                .unwrap_or_else(|| panic!("{c} is a standard rung"))
                .kv_bytes as f64
        };
        at(131_072) / at(4_096)
    };

    let dense = ratio(model_io::ModelFamily::Llama);
    let sliding = ratio(model_io::ModelFamily::Gemma4);

    // A model with no sliding-window layers tracks the context ratio exactly.
    assert!(
        (dense - 32.0).abs() < 0.01,
        "a fully-attentive model is linear in the window, got {dense}"
    );
    // Gemma's rings cap it far below that. The bound is loose on purpose:
    // the POINT is that a linear model is badly wrong, not the third digit.
    assert!(
        sliding < 12.0,
        "sliding-window layers must stop growing, got {sliding}"
    );
    assert!(
        dense / sliding > 2.5,
        "the two families must not be interchangeable, got {dense} vs {sliding}"
    );
}

/// The ladder folds in the checkpoint's own two windows and marks them, and
/// it reports past-trained rather than hiding it -- RoPE extrapolates rather
/// than failing, and some checkpoints ship YaRN scaling meant to exceed the
/// trained window (Gotcha 55).
#[test]
fn the_ladder_marks_the_trained_window_and_reports_past_it() {
    let shape = Shape {
        install_bytes: 4 * GIB,
        expert_stride: None,
        arch: Some(model_io::known_architecture(model_io::ModelFamily::Llama)),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    let rungs = context_ladder(
        &shape,
        96 * GIB,
        model_io::ExpertCacheSlots::Fixed(16),
        model_io::LoadGuard::Off,
        Some(40_960),
    );

    let trained: Vec<&LadderRung> = rungs.iter().filter(|r| r.is_trained_max).collect();
    assert_eq!(trained.len(), 1, "exactly one rung is the trained maximum");
    assert_eq!(trained[0].context, 40_960);
    assert!(
        !trained[0].past_trained,
        "the trained window is not past itself"
    );

    assert!(
        rungs.iter().any(|r| r.past_trained && r.context > 40_960),
        "a window past the trained one is reported, not dropped"
    );
    assert!(
        rungs.iter().all(|r| r.context <= 40_960 || r.past_trained),
        "every window above the trained one is marked"
    );
    // Sorted and unique, or a picker renders the same window twice.
    let contexts: Vec<u32> = rungs.iter().map(|r| r.context).collect();
    let mut sorted = contexts.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(contexts, sorted);
}

/// **NO SHAPE MEANS NO LADDER.** Filling it from the family baseline is what
/// Gotcha 10 refuses: `llama` alone covers Mixtral 8x7B, Mistral 7B and
/// TinyLlama 1.1B, whose layer counts and head dimensions differ.
#[test]
fn an_unprobed_shape_has_no_ladder_rather_than_a_guessed_one() {
    let shape = Shape {
        install_bytes: 13 * GIB,
        expert_stride: None,
        arch: None,
        measured_counted: None,
        mtp_draft: None,
        resident_experts: ResidentExperts::No,
    };
    assert!(context_ladder(
        &shape,
        36 * GIB,
        model_io::ExpertCacheSlots::Auto,
        model_io::LoadGuard::default(),
        Some(40_960),
    )
    .is_empty());
}

/// The Qwen4-35B-A3B shape `docs/QWEN4_EXP.md` prices the MTP head at (the
/// same fixture `model-io`'s `qwen4_mtp_budget_tests.rs` hand-counts): 40
/// layers (10 full), hidden 2048, 4 hyper-connection streams, 2 full KV heads
/// of 256, GDN 16 K / 32 V heads of 128, QSA ratio 4, vocab 248,320.
fn qwen4_35b_shape(mtp_draft: Option<MtpDraft>) -> Shape {
    let mut a = model_io::qwen4_exp_125b_a6b();
    a.hidden_size = 2048;
    a.num_layers = 40;
    a.full_attention_layer_mask = (0..40).map(|i| if i % 4 == 3 { 1 } else { 2 }).collect();
    a.num_full_kv_heads = 2;
    a.full_head_dim = 256;
    a.linear_attention.num_k_heads = 16;
    a.linear_attention.num_v_heads = 32;
    a.linear_attention.key_head_dim = 128;
    a.linear_attention.value_head_dim = 128;
    a.linear_attention.conv_kernel_size = 4;
    a.hyper_connections.mult = 4;
    a.compressed_attention.csa_compress_rate = 4;
    a.compressed_attention.index_head_dim = 128;
    a.compressed_attention.index_kv_heads = 1;
    a.compressed_attention.index_top_k = 512;
    a.vocab_size = 248_320;
    Shape {
        install_bytes: 36_300_000_000,
        expert_stride: Some(1_769_472),
        arch: Some(a),
        measured_counted: None,
        mtp_draft,
        resident_experts: ResidentExperts::No,
    }
}

/// The 35B head's `mtpLayers` stride (Q8_0), per `docs/QWEN4_EXP.md`.
const HEAD_STRIDE_35B: u64 = 3_342_336;

/// **THE FIT COUNTS THE HEAD BY THE DOC'S OWN TABLE.** At 64 slots, the
/// 4,096 window and depth 3, `docs/QWEN4_EXP.md` ("MTP memory counted at
/// open") totals 428,905,496 bytes (409.0 MiB): head KV 8,388,608, head QSA
/// 1,323,032, head scratch 1,179,648, head expert slots 64 x 3,342,336 =
/// 213,909,504, verify scratch 10,494,976, per-row verify state
/// 3 x 64,536,576 = 193,609,728. The fit adds exactly that to `counted`, at
/// the slot count it resolved, and moves nothing else.
#[test]
fn the_mtp_head_adds_the_documented_bytes_at_the_resolved_slots() {
    let slots = model_io::ExpertCacheSlots::Fixed(64);
    let without = fit(&qwen4_35b_shape(None), M4_MAX, 4096, slots, DEFAULT_GUARD);
    let draft = MtpDraft {
        depth: 3,
        head_expert_stride: HEAD_STRIDE_35B,
        optional: false,
    };
    let with = fit(
        &qwen4_35b_shape(Some(draft)),
        M4_MAX,
        4096,
        slots,
        DEFAULT_GUARD,
    );
    let doc_total: u64 =
        8_388_608 + 1_323_032 + 1_179_648 + 64 * HEAD_STRIDE_35B + 10_494_976 + 3 * 64_536_576;
    assert_eq!(doc_total, 428_905_496);
    assert_eq!(without.mtp_bytes, 0);
    assert_eq!(with.slots, 64);
    assert_eq!(with.mtp_bytes, doc_total);
    assert_eq!(with.counted, without.counted + doc_total);
    assert_eq!(with.counted_source, CountedSource::Estimated);
    // The trunk terms are the trunk's.
    assert_eq!(with.slot_cache_bytes, without.slot_cache_bytes);
    assert_eq!(with.kv_bytes, without.kv_bytes);
    // The head's fixed terms and per-token rows take room from the window:
    // the largest window is model-io's head-counted answer for the room the
    // trunk leaves (never larger than the trunk-only one).
    let shape = qwen4_35b_shape(Some(draft));
    let room = with
        .budget
        .saturating_sub(with.resident_bytes + with.slot_cache_bytes);
    let expected = model_io::largest_context_within_with_qwen4_mtp(
        shape.arch.as_ref().unwrap(),
        room,
        model_io::KvQuant::Off,
        model_io::Qwen4MtpRequest {
            depth: 3,
            expert_slots: 64,
            head_expert_stride: HEAD_STRIDE_35B,
        },
    );
    assert_eq!(with.largest_context, expected);
    assert!(with.largest_context <= without.largest_context);
    // Depth 4 and up count four saved verify rows, never more: past 4 a
    // depth adds only its host logits row, while 3 -> 4 also adds one
    // 64,536,576-byte row state (the doc's per-row figure).
    let deep = |depth| {
        let d = MtpDraft { depth, ..draft };
        fit(
            &qwen4_35b_shape(Some(d)),
            M4_MAX,
            4096,
            slots,
            DEFAULT_GUARD,
        )
        .mtp_bytes
    };
    let logits_row = deep(5) - deep(4);
    assert_eq!(deep(8) - deep(4), 4 * logits_row);
    assert_eq!(deep(4) - deep(3), logits_row + 64_536_576);
    assert_eq!(deep(3), with.mtp_bytes);
}

/// No draft, a depth of 0, or a family the open counts no head for: the fit
/// is the trunk-only fit, field for field.
#[test]
fn no_draft_depth_or_another_family_leaves_the_fit_unchanged() {
    let slots = model_io::ExpertCacheSlots::Fixed(64);
    let same = |a: &Fit, b: &Fit| {
        assert_eq!(a.counted, b.counted);
        assert_eq!(a.mtp_bytes, b.mtp_bytes);
        assert_eq!(a.largest_context, b.largest_context);
        assert_eq!(a.verdict, b.verdict);
        assert_eq!(a.slots, b.slots);
    };
    let base = fit(&qwen4_35b_shape(None), M4_MAX, 4096, slots, DEFAULT_GUARD);
    let zero = MtpDraft {
        depth: 0,
        head_expert_stride: HEAD_STRIDE_35B,
        optional: false,
    };
    same(
        &base,
        &fit(
            &qwen4_35b_shape(Some(zero)),
            M4_MAX,
            4096,
            slots,
            DEFAULT_GUARD,
        ),
    );
    let mut gemma = gemma4_shape();
    let gemma_base = fit(&gemma, M4_MAX, 4096, slots, DEFAULT_GUARD);
    gemma.mtp_draft = Some(MtpDraft { depth: 3, ..zero });
    same(
        &gemma_base,
        &fit(&gemma, M4_MAX, 4096, slots, DEFAULT_GUARD),
    );
}

/// Every ladder rung carries the head at its own window, inside `counted`.
#[test]
fn the_ladder_counts_the_head_on_every_rung() {
    let slots = model_io::ExpertCacheSlots::Fixed(64);
    let draft = MtpDraft {
        depth: 3,
        head_expert_stride: HEAD_STRIDE_35B,
        optional: false,
    };
    let plain = context_ladder(&qwen4_35b_shape(None), M4_MAX, slots, DEFAULT_GUARD, None);
    let with = context_ladder(
        &qwen4_35b_shape(Some(draft)),
        M4_MAX,
        slots,
        DEFAULT_GUARD,
        None,
    );
    let at = |rungs: &[LadderRung], context| {
        rungs
            .iter()
            .find(|r| r.context == context)
            .cloned()
            .unwrap()
    };
    let (p, w) = (at(&plain, 4096), at(&with, 4096));
    assert_eq!(p.mtp_bytes, 0);
    assert_eq!(w.mtp_bytes, 428_905_496);
    assert_eq!(w.counted, p.counted + w.mtp_bytes);
    // The head's rows grow with the window like the trunk's KV does.
    assert!(at(&with, 8192).mtp_bytes > w.mtp_bytes);
}

/// `auto`'s head (`MtpDraft::optional`) is counted exactly like a named one
/// where it fits, and where counting it would refuse a window the trunk
/// alone fits it is dropped (as `runtime::resolve_open_context` drops it):
/// the trunk-only fit, never a refusal. It never shrinks the largest window.
#[test]
fn an_optional_head_is_counted_where_it_fits_and_dropped_where_it_would_refuse() {
    let slots = model_io::ExpertCacheSlots::Fixed(64);
    let named = MtpDraft {
        depth: 2,
        head_expert_stride: HEAD_STRIDE_35B,
        optional: false,
    };
    let auto = MtpDraft {
        optional: true,
        ..named
    };
    let at = |draft, physical| {
        fit(
            &qwen4_35b_shape(draft),
            physical,
            4096,
            slots,
            DEFAULT_GUARD,
        )
    };

    // Room for both: auto is the named depth 2, byte for byte.
    let (n, a) = (at(Some(named), M4_MAX), at(Some(auto), M4_MAX));
    assert!(n.mtp_bytes > 0);
    assert_eq!(a.mtp_bytes, n.mtp_bytes);
    assert_eq!(a.counted, n.counted);
    assert_eq!(a.verdict, n.verdict);
    // The window is the trunk's, not the head-counted one.
    let trunk = at(None, M4_MAX);
    assert_eq!(a.largest_context, trunk.largest_context);

    // Room for the trunk and half the head: named refuses, auto drops it.
    let physical = M4_MAX - trunk.budget + trunk.counted + n.mtp_bytes / 2;
    let trunk = at(None, physical);
    assert!(trunk.verdict.runs(), "{:?}", trunk.verdict);
    let n = at(Some(named), physical);
    assert_eq!(n.verdict, FitVerdict::Refused);
    let a = at(Some(auto), physical);
    assert_eq!(a.mtp_bytes, 0);
    assert_eq!(a.counted, trunk.counted);
    assert_eq!(a.verdict, trunk.verdict);
    // A named head takes its room from the window; the optional one never.
    assert!(n.largest_context < trunk.largest_context);
    assert_eq!(a.largest_context, trunk.largest_context);
}

/// Inkling 2 allocates its own loop rings beside the shared cache, so the fit
/// prices what the open's window check does: 48 KiB per token, not 16.
#[test]
fn inkling2_is_fitted_with_its_loop_rings() {
    let a = arch(ModelFamily::Inkling2Loop);
    let shape = Shape {
        install_bytes: 18 * GIB,
        arch: Some(a.clone()),
        ..Shape::default()
    };
    let at = |context| {
        let slots = model_io::ExpertCacheSlots::Auto;
        fit(
            &shape,
            64 * GIB,
            context,
            slots,
            model_io::LoadGuard::Relaxed,
        )
    };
    let (small, large) = (at(1 << 16), at(1 << 17));
    assert_eq!(large.kv_bytes - small.kv_bytes, (48 * 1024) << 16);
    let plan = model_io::resolve_max_context(
        model_io::MaxContext::Fixed(1 << 16),
        &a,
        None,
        4096,
        0,
        model_io::CommittedBytes::default(),
        &model_io::LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(small.kv_bytes, plan.kv_bytes);
}

/// The largest window is one the same guard would open: a `Custom` ceiling
/// bounds the slot cache plus KV, not only the machine's memory.
#[test]
fn a_custom_ceiling_bounds_the_largest_context() {
    let asks = [
        gemma4_shape(),
        qwen4_35b_shape(None),
        qwen4_35b_shape(Some(MtpDraft {
            depth: 2,
            head_expert_stride: HEAD_STRIDE_35B,
            optional: false,
        })),
    ];
    for shape in asks {
        let free = fit(&shape, M4_MAX, 16_384, PROTOCOL_SLOTS, DEFAULT_GUARD);
        assert!(free.largest_context > 16_384, "{}", free.largest_context);
        let guard = model_io::LoadGuard::Custom {
            max_counted_bytes: free.counted,
        };
        let capped = fit(&shape, M4_MAX, 16_384, PROTOCOL_SLOTS, guard);
        assert!(capped.largest_context >= 16_384);
        assert!(capped.largest_context < free.largest_context);
        let at_largest = fit(
            &shape,
            M4_MAX,
            capped.largest_context,
            PROTOCOL_SLOTS,
            guard,
        );
        assert_ne!(at_largest.verdict, FitVerdict::Refused);

        let ladder = context_ladder(&shape, M4_MAX, PROTOCOL_SLOTS, guard, None);
        let largest: Vec<_> = ladder.iter().filter(|r| r.is_largest_fitting).collect();
        assert_eq!(largest.len(), 1);
        assert_ne!(largest[0].verdict, FitVerdict::Refused);
        // It is the largest: every wider rung is past the ceiling.
        assert!(ladder
            .iter()
            .filter(|r| r.context > largest[0].context)
            .all(|r| r.verdict == FitVerdict::Refused));
    }
}

/// Only the routed layers hold expert slots. DeepSeek-V2-Lite has a dense
/// lead layer, which was priced as though it streamed too.
#[test]
fn a_dense_lead_layer_holds_no_expert_slots() {
    let a = arch(ModelFamily::Deepseek2);
    assert_eq!(a.num_dense_leading_layers, 1);
    let stride = 3_000_000;
    let routed = a.num_layers as u64 - 1;
    let shape = Shape {
        install_bytes: 16_700_000_000,
        expert_stride: Some(stride),
        arch: Some(a.clone()),
        ..Shape::default()
    };
    let f = fit(&shape, 16 * GIB, 4096, PROTOCOL_SLOTS, DEFAULT_GUARD);
    assert_eq!(f.slot_cache_bytes, 16 * routed * stride);
    assert_eq!(
        f.resident_bytes,
        shape.install_bytes - a.num_experts as u64 * routed * stride
    );
}

/// Qwen 3.6 35B-A3B: 40 layers of 256 experts, 16.88 GiB of table and
/// 1.74 GiB of resident weights (`docs/EXPERT_RESIDENCY.md`).
fn qwen36_shape(resident_experts: ResidentExperts) -> Shape {
    moe_shape(
        ModelFamily::QwenGdnMoe,
        1_770_000,
        1_868_000_000,
        resident_experts,
    )
}

/// Inkling 2 Mini: 24 layers of 128 experts, 14.6 GiB of table and 3.0 GiB
/// of resident weights.
fn inkling2_shape(resident_experts: ResidentExperts) -> Shape {
    moe_shape(
        ModelFamily::Inkling2Loop,
        5_103_000,
        3_221_000_000,
        resident_experts,
    )
}

fn moe_shape(
    family: ModelFamily,
    stride: u64,
    weights: u64,
    resident_experts: ResidentExperts,
) -> Shape {
    let a = arch(family);
    Shape {
        install_bytes: weights + table_bytes(&a, stride),
        expert_stride: Some(stride),
        arch: Some(a),
        resident_experts,
        ..Shape::default()
    }
}

fn table_bytes(a: &ArchConfig, stride: u64) -> u64 {
    a.routed_layers().len() as u64 * a.num_experts as u64 * stride
}

/// A 36 GB M4 Max with 8 GiB held by other processes, which `auto` takes
/// resident experts on for both families.
const ROOMY: ResidentExperts = ResidentExperts::IfFits(ResidencyRoom {
    working_set_bytes: 30_150_672_384,
    committed_bytes: Some(8 * GIB),
});

const AUTO: model_io::ExpertCacheSlots = model_io::ExpertCacheSlots::Auto;

/// What the open commits for a resident `shape`, as
/// `model_io::committed_breakdown_with_wiring` splits it.
fn resident_commitment(shape: &Shape) -> model_io::CommittedBytes {
    let a = shape.arch.as_ref().unwrap();
    let stride = shape.expert_stride.unwrap();
    let table = table_bytes(a, stride);
    let unread_cache = a.top_k_experts as u64 * a.routed_layers().len() as u64 * stride;
    let maps = model_io::resident_maps_experts(a.family);
    model_io::CommittedBytes {
        resident: shape.install_bytes - table,
        slot_cache: if maps { 0 } else { table + unread_cache },
        mapped_experts: if maps { table } else { 0 },
    }
}

fn open_at(
    shape: &Shape,
    physical: u64,
    context: u32,
    guard: model_io::LoadGuard,
) -> Result<model_io::ContextPlan, model_io::ContextRefused> {
    model_io::resolve_max_context(
        model_io::MaxContext::Fixed(context),
        shape.arch.as_ref().unwrap(),
        None,
        4096,
        physical,
        resident_commitment(shape),
        &model_io::LoadPolicy {
            guard,
            ..model_io::LoadPolicy::default()
        },
    )
}

/// `auto` maps Qwen 3.6's whole table and wires it. The fit priced a slot
/// cache of a few GiB instead.
#[test]
fn qwen36_is_priced_with_its_experts_resident_where_auto_keeps_them() {
    let shape = qwen36_shape(ROOMY);
    let a = shape.arch.clone().unwrap();
    let table = table_bytes(&a, 1_770_000);
    let f = fit(&shape, M4_MAX, 4096, AUTO, DEFAULT_GUARD);
    assert!(f.resident_experts);
    assert_eq!((f.mapped_experts, f.slot_cache_bytes), (table, 0));
    assert_eq!(f.counted, table + f.kv_bytes);
    assert_eq!(f.counted_source, CountedSource::Estimated);
    assert_eq!(f.verdict, FitVerdict::Resident);
    let streamed = fit(
        &qwen36_shape(ResidentExperts::No),
        M4_MAX,
        4096,
        AUTO,
        DEFAULT_GUARD,
    );
    assert!(streamed.counted < f.counted / 2);
    assert!(f.largest_context < streamed.largest_context);
}

/// Inkling 2 copies its table, and the open keeps a `top_k`-slot cache beside
/// the copy that nothing reads.
#[test]
fn inkling2_is_priced_with_the_table_it_copies() {
    let shape = inkling2_shape(ROOMY);
    let a = shape.arch.clone().unwrap();
    let table = table_bytes(&a, 5_103_000);
    let f = fit(&shape, M4_MAX, 4096, AUTO, DEFAULT_GUARD);
    assert!(f.resident_experts);
    assert_eq!(f.slots, a.top_k_experts as usize);
    assert_eq!(f.mapped_experts, 0);
    assert_eq!(f.slot_cache_bytes, table + 8 * 24 * 5_103_000);
    assert_eq!(f.counted, f.slot_cache_bytes + f.kv_bytes);
    assert_eq!(f.verdict, FitVerdict::Resident);
    // It reads no headroom, so a full machine changes nothing.
    let full = ResidentExperts::IfFits(ResidencyRoom {
        working_set_bytes: 30_150_672_384,
        committed_bytes: None,
    });
    let g = fit(&inkling2_shape(full), M4_MAX, 4096, AUTO, DEFAULT_GUARD);
    assert_eq!(g.counted, f.counted);
}

/// Resident is an option, not a requirement: where `auto` streams, the fit is
/// the streamed one in every term and the model still runs.
#[test]
fn a_machine_where_only_streaming_fits_is_priced_streamed() {
    let room = |working_set_bytes, committed_bytes| {
        ResidentExperts::IfFits(ResidencyRoom {
            working_set_bytes,
            committed_bytes,
        })
    };
    let small = room(12 * GIB, Some(4 * GIB));
    let cases = [
        // 16 GB Mac: the table is larger than the working set.
        (qwen36_shape(small), 16 * GIB, "qwen36 on 16 GB"),
        (inkling2_shape(small), 16 * GIB, "inkling2 on 16 GB"),
        // It fits the working set, but other processes hold too much, or an
        // unread amount.
        (
            qwen36_shape(room(30_150_672_384, Some(13 * GIB))),
            M4_MAX,
            "qwen36 on a loaded Mac",
        ),
        (
            qwen36_shape(room(30_150_672_384, None)),
            M4_MAX,
            "qwen36 with memory in use unread",
        ),
    ];
    for (shape, physical, name) in cases {
        let streamed = Shape {
            resident_experts: ResidentExperts::No,
            ..shape.clone()
        };
        let f = fit(&shape, physical, 4096, AUTO, DEFAULT_GUARD);
        let s = fit(&streamed, physical, 4096, AUTO, DEFAULT_GUARD);
        assert_eq!(format!("{f:?}"), format!("{s:?}"), "{name}");
        assert!(f.verdict.runs(), "{name}: {:?}", f.verdict);
        assert!(f.slot_cache_bytes > 0 && !f.resident_experts, "{name}");
    }
}

/// Every other family's fit does not move, however much room there is.
#[test]
fn no_other_family_is_priced_resident() {
    let room = ResidentExperts::IfFits(ResidencyRoom {
        working_set_bytes: 512 * GIB,
        committed_bytes: Some(0),
    });
    let mut checked = 0;
    for &family in ModelFamily::ALL.iter() {
        if model_io::resident_residency_supported(family) {
            continue;
        }
        let with = moe_shape(family, 2_000_000, 2 * GIB, room);
        let without = moe_shape(family, 2_000_000, 2 * GIB, ResidentExperts::No);
        let of = |s: &Shape| format!("{:?}", fit(s, 512 * GIB, 8192, AUTO, DEFAULT_GUARD));
        assert_eq!(of(&with), of(&without), "{family:?}");
        checked += 1;
    }
    assert_eq!(checked, ModelFamily::ALL.len() - 2);
}

/// The fit never refuses a window the open accepts, and its largest window is
/// one the open accepts, under each kind of guard. A `Custom` ceiling counts
/// Inkling 2's copied table and not Qwen 3.6's mapped one, as the open does.
#[test]
fn a_resident_fit_agrees_with_the_open_about_what_is_refused() {
    let cap = |bytes| model_io::LoadGuard::Custom {
        max_counted_bytes: bytes,
    };
    let guards = [
        DEFAULT_GUARD,
        model_io::LoadGuard::Strict,
        cap(GIB),
        cap(4 * GIB),
        cap(17 * GIB),
    ];
    for shape in [qwen36_shape(ROOMY), inkling2_shape(ROOMY)] {
        for guard in guards {
            for context in [4096u32, 65_536, 262_144, 1_048_576] {
                let f = fit(&shape, M4_MAX, context, AUTO, guard);
                assert!(f.resident_experts);
                let open = open_at(&shape, M4_MAX, context, guard);
                assert!(
                    f.verdict != FitVerdict::Refused || open.is_err(),
                    "{guard:?} at {context}: the open takes it"
                );
                if f.largest_context > 0 {
                    assert!(open_at(&shape, M4_MAX, f.largest_context, guard).is_ok());
                }
            }
        }
    }
    let at = |shape: &Shape| fit(shape, M4_MAX, 4096, AUTO, cap(4 * GIB)).verdict;
    assert_eq!(at(&qwen36_shape(ROOMY)), FitVerdict::Resident);
    assert_eq!(at(&inkling2_shape(ROOMY)), FitVerdict::Refused);
}

/// A probe that read no expert stride (every Inkling 2 repository) leaves the
/// split between weights and table unknown. A resident open holds both, so
/// the whole install is charged, and no ceiling is checked against a table
/// nobody sized.
#[test]
fn resident_experts_of_unknown_size_are_charged_as_the_whole_install() {
    let shape = Shape {
        expert_stride: None,
        ..inkling2_shape(ROOMY)
    };
    let guard = model_io::LoadGuard::Custom {
        max_counted_bytes: 4 * GIB,
    };
    let f = fit(&shape, M4_MAX, 4096, AUTO, guard);
    assert!(f.resident_experts);
    assert_eq!(f.counted, shape.install_bytes + f.kv_bytes);
    assert_eq!(f.resident_bytes, 0);
    assert_eq!(f.verdict, FitVerdict::Resident);
    // A dense shape has no experts to keep, whatever a caller claims.
    let dense = Shape {
        install_bytes: 4 * GIB,
        arch: Some(arch(ModelFamily::Qwen2Dense)),
        resident_experts: ResidentExperts::Yes,
        ..Shape::default()
    };
    assert!(!fit(&dense, M4_MAX, 4096, AUTO, DEFAULT_GUARD).resident_experts);
}

/// Every rung of a ladder is priced in the one mode the runtime resolved.
#[test]
fn a_ladder_is_priced_in_the_mode_the_runtime_resolved() {
    let shape = qwen36_shape(ResidentExperts::Yes);
    let table = table_bytes(shape.arch.as_ref().unwrap(), 1_770_000);
    let ladder = context_ladder(&shape, M4_MAX, AUTO, DEFAULT_GUARD, None);
    assert!(ladder.len() > 3);
    for rung in &ladder {
        assert_eq!(rung.counted, table + rung.kv_bytes, "{}", rung.context);
    }
}
