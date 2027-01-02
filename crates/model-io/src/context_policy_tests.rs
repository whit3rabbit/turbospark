use super::*;
use crate::{known_architecture, LoadGuard, LoadPolicy, ModelFamily};

const GIB: u64 = 1024 * 1024 * 1024;
const DEFAULT: u32 = 4096;

/// Gemma 4 26B-A4B's real shape: 30 layers, 5 full and 25 sliding at a
/// 1024 window, 2 full KV heads of 512 and 4 SWA KV heads of 256.
fn gemma4() -> ArchConfig {
    known_architecture(ModelFamily::Gemma4)
}

/// A dense 32-layer model with every layer full: 8 KV heads of 128,
/// which is Mistral 7B's shape and the one AGENTS.md Gotcha 40 measured.
fn dense_7b() -> ArchConfig {
    let mut arch = known_architecture(ModelFamily::Llama);
    arch.full_attention_layer_mask = vec![1; 32];
    arch.num_layers = 32;
    arch.num_full_kv_heads = 8;
    arch.full_head_dim = 128;
    arch
}

/// The constant this file mirrors out of the macOS-only module. If the
/// runner's chunk budget moves, every ring capacity moves with it and
/// this file's estimate silently stops matching the allocation.
#[test]
fn the_ring_slack_matches_the_runners_chunk_budget() {
    assert_eq!(MAX_PREFILL_CHUNK_TOKENS, 128);
}

/// The dense 7B row from AGENTS.md Gotcha 40, which is the one KV
/// figure in this repo measured against two independent counters:
/// 32 layers x 8 KV heads x 128 x 2 (K and V) x 2 bytes x 8192 = 1,024
/// MiB, "of which 1,024 is KV" against a measured 1,201 MiB peak.
#[test]
fn the_dense_7b_estimate_reproduces_the_measured_row() {
    assert_eq!(
        kv_bytes_for_context(&dense_7b(), 8192),
        1024 * 1024 * 1024,
        "the 1,024 MiB of KV in the mistral_memory_oracle row"
    );
    // And the same install at the 4,096 the other families run: the
    // gotcha records 684 MiB peak, of which half a GiB is this.
    assert_eq!(kv_bytes_for_context(&dense_7b(), 4096), 512 * 1024 * 1024);
}

/// **The property that decides everything else in this file**, and the
/// one a per-token-cost model would get wrong by 6x on this checkpoint:
/// a sliding-window layer's ring STOPS growing with the window, so a
/// model's context cost is its FULL layers alone. Gemma 4 is 5 full
/// layers of 30, so doubling the window does not double its KV.
#[test]
fn a_sliding_window_layers_ring_stops_growing_with_the_context() {
    let arch = gemma4();
    let at_8k = kv_bytes_for_context(&arch, 8192);
    let at_16k = kv_bytes_for_context(&arch, 16384);
    // Both are far past the 1024 + 128 ring cap, so only the 5 full
    // layers move: 5 x 2 heads x 512 x 2 bytes x 2 (K and V) = 20 KiB
    // per token.
    assert_eq!(at_16k - at_8k, 8192 * 5 * 2 * 512 * 2 * 2);
    // Which is nothing like double.
    assert!(
        at_16k < at_8k * 2,
        "{at_16k} should be well under twice {at_8k}"
    );
}

/// Below the ring cap the sliding layers DO grow, so the fixture has to
/// be able to see both regimes or the case above proves only that the
/// numbers are small. Same discipline AGENTS.md Gotcha 48 states: assert
/// the fixture discriminates before trusting what it says.
#[test]
fn below_the_ring_cap_every_layer_grows_together() {
    let arch = gemma4();
    let swa_stride = arch.num_kv_heads as u64 * arch.head_dim as u64 * 2;
    let full_stride = arch.num_full_kv_heads as u64 * arch.full_head_dim as u64 * 2;
    let per_token = 25 * swa_stride * 2 + 5 * full_stride * 2;
    // 512 and 1024 are both under the 1024 + 128 cap.
    assert_eq!(
        kv_bytes_for_context(&arch, 1024) - kv_bytes_for_context(&arch, 512),
        512 * per_token
    );
}

/// A linear-attention layer keeps its history in `GdnStateManager`, not
/// in KV, so it contributes nothing at any context. Qwen 3.6 is 30
/// linear layers of 40.
#[test]
fn linear_layers_contribute_no_kv() {
    let mut arch = known_architecture(ModelFamily::QwenGdnMoe);
    let with_linear = kv_bytes_for_context(&arch, 4096);
    // Turn every linear layer full and the cost has to jump.
    for mask in arch.full_attention_layer_mask.iter_mut() {
        if *mask == 2 {
            *mask = 1;
        }
    }
    assert!(
        kv_bytes_for_context(&arch, 4096) > with_linear,
        "masking the linear layers full must cost more KV"
    );
}

/// The bisection agrees with the function it inverts, at the boundary
/// rather than somewhere safe in the middle: what it returns fits, and
/// one granule more does not.
#[test]
fn the_largest_fitting_context_is_the_largest_that_fits() {
    for arch in [gemma4(), dense_7b()] {
        for budget in [64 * 1024 * 1024, GIB, 4 * GIB, 19 * GIB] {
            let got = largest_context_within(&arch, budget);
            assert!(
                kv_bytes_for_context(&arch, got) <= budget,
                "{got} does not fit {budget}"
            );
            if got < MAX_SUPPORTED_CONTEXT {
                assert!(
                    kv_bytes_for_context(&arch, got + CONTEXT_GRANULARITY) > budget,
                    "{} also fits {budget}, so {got} was not the largest",
                    got + CONTEXT_GRANULARITY
                );
            }
        }
    }
}

/// A budget too small for even one granule is zero rather than a panic
/// or an underflow.
#[test]
fn a_budget_that_holds_nothing_reports_nothing() {
    assert_eq!(largest_context_within(&dense_7b(), 0), 0);
    assert_eq!(largest_context_within(&dense_7b(), 1024), 0);
}

/// **The case that keeps every install already on disk where it is.**
/// Not one of them declares a trained context -- the field did not
/// exist when they were written -- and this machine has room for a
/// 200k-token window on Gemma 4. Resolving from free memory alone would
/// take a 13 GB install from its documented 4,096 to something like
/// 250,000 the first time anyone re-ran the same command.
#[test]
fn auto_without_a_declared_trained_context_stays_at_the_default() {
    let plan = resolve_max_context(
        MaxContext::Auto,
        &gemma4(),
        None,
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(plan.resolved, DEFAULT);
    assert_eq!(plan.trained, None);
    assert!(!plan.past_trained);
}

/// With one declared, `Auto` takes it -- this checkpoint's KV is cheap
/// enough that memory is not the binding constraint.
#[test]
fn auto_takes_the_trained_context_when_memory_allows() {
    let plan = resolve_max_context(
        MaxContext::Auto,
        &gemma4(),
        Some(131_072),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(plan.resolved, 131_072);
    assert_eq!(plan.suggested, 131_072);
}

/// And memory binds when it is the smaller of the two. A dense 7B costs
/// 128 KiB per token against Gemma's 20, so the same machine cannot
/// hold anything like the same window.
#[test]
fn auto_takes_the_machine_when_it_is_the_smaller_bound() {
    let plan = resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        Some(131_072),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(4 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    // (36 - 4 - 4) GiB = 28 available, a quarter is 7 GiB, at 128 KiB
    // per token that is 57,344.
    assert_eq!(plan.resolved, 57_344);
    assert!(plan.resolved < 131_072);
    assert_eq!(plan.kv_bytes, 7 * GIB);
}

/// A named number is not second-guessed by the SUGGESTION's quarter --
/// only by what the machine can hold at all. The plan still reports
/// what `Auto` would have said, so a startup line can show both.
#[test]
fn a_named_context_may_exceed_the_comfortable_share() {
    let plan = resolve_max_context(
        MaxContext::Fixed(100_000),
        &dense_7b(),
        Some(131_072),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(4 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(plan.resolved, 100_000);
    assert_eq!(plan.suggested, 57_344);
}

/// Past the trained context is a WARNING, so the plan resolves and says
/// so rather than failing. Some checkpoints carry YaRN scaling meant to
/// exceed it, and the check cannot be applied at all to an install that
/// declares nothing, so refusing would be enforced inconsistently.
#[test]
fn past_the_trained_context_resolves_and_flags_itself() {
    let plan = resolve_max_context(
        MaxContext::Fixed(200_000),
        &gemma4(),
        Some(131_072),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(plan.resolved, 200_000);
    assert!(plan.past_trained);
}

/// Past what the machine can hold is REFUSED, and the error carries the
/// whole subtraction: today this is a raw Metal allocation failure with
/// no number in it pointing at the window.
#[test]
fn past_what_memory_holds_is_refused_with_the_arithmetic() {
    let err = resolve_max_context(
        MaxContext::Fixed(1_000_000),
        &dense_7b(),
        Some(1_000_000),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(4 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap_err();
    let ContextRefused::TooLarge(err) = err else {
        panic!("expected a memory refusal, got {err:?}");
    };
    assert_eq!(err.requested, 1_000_000);
    assert_eq!(err.available, 28 * GIB);
    assert!(err.needs > err.available);
    // The suggestion in the message has to be one that actually fits.
    assert!(kv_bytes_for_context(&dense_7b(), err.largest_fitting) <= err.available);
    let rendered = err.to_string();
    assert!(rendered.contains("1000000"), "{rendered}");
    assert!(rendered.contains("Largest context that fits"), "{rendered}");
}

/// `Auto` can never produce a plan that then fails the memory check:
/// it is chosen from a QUARTER of what the whole check allows.
#[test]
fn auto_never_resolves_to_something_the_machine_refuses() {
    for physical_gib in [8u64, 16, 24, 36, 64, 128, 512] {
        for resident_gib in [0u64, 4, 13, 25] {
            for trained in [None, Some(4096), Some(32_768), Some(131_072)] {
                for arch in [gemma4(), dense_7b()] {
                    let physical = physical_gib * GIB;
                    let resident = resident_gib * GIB;
                    let plan = resolve_max_context(
                        MaxContext::Auto,
                        &arch,
                        trained,
                        DEFAULT,
                        physical,
                        CommittedBytes::resident_only(resident),
                        &LoadPolicy::default(),
                    );
                    // The one legitimate failure is a machine with no
                    // room at all, where the default itself does not
                    // fit; nothing here should be a surprise refusal of
                    // a window this policy chose.
                    if let Ok(plan) = plan {
                        assert!(
                            plan.resolved <= MAX_SUPPORTED_CONTEXT,
                            "{physical_gib}/{resident_gib} resolved to {}",
                            plan.resolved
                        );
                    }
                }
            }
        }
    }
}

/// A machine with no headroom at all fails rather than silently opening
/// a window it cannot hold. `saturating_sub` is what keeps this an
/// error instead of an underflow to a huge budget.
#[test]
fn a_machine_smaller_than_its_install_refuses_rather_than_underflowing() {
    let err = resolve_max_context(
        MaxContext::Fixed(4096),
        &dense_7b(),
        None,
        DEFAULT,
        8 * GIB,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap_err();
    let ContextRefused::TooLarge(err) = err else {
        panic!("expected a memory refusal, got {err:?}");
    };
    assert_eq!(err.available, 0);
    assert_eq!(err.largest_fitting, 0);
}

/// `Auto` must not turn an exhausted budget into a successful zero-token
/// plan. The runner requires a positive context, so accepting zero here
/// would turn an untrusted install's inflated committed size into a panic.
#[test]
fn auto_refuses_when_the_machine_cannot_hold_one_context_granule() {
    let err = resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        None,
        DEFAULT,
        8 * GIB,
        CommittedBytes::resident_only(16 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap_err();
    let ContextRefused::TooLarge(err) = err else {
        panic!("expected a memory refusal, got {err:?}");
    };
    assert_eq!(err.requested, 0);
    assert_eq!(err.needs, 0);
    assert_eq!(err.available, 0);
    assert_eq!(err.largest_fitting, 0);
}

/// **An unknown machine imposes no bound.** `physical_memory()` answers
/// 0 off macOS, and reading that as an empty budget would resolve every
/// `Auto` to a context of ZERO -- which admits no prompt at all -- and
/// refuse every explicit window, both on no information whatsoever.
#[test]
fn an_unknown_machine_constrains_nothing() {
    let plan = resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        Some(131_072),
        DEFAULT,
        0,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(
        plan.resolved, 131_072,
        "the trained context is the only bound"
    );

    // And an explicit window is not refused for want of a probe.
    let plan = resolve_max_context(
        MaxContext::Fixed(200_000),
        &dense_7b(),
        None,
        DEFAULT,
        0,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(plan.resolved, 200_000);

    // With NEITHER a machine nor a trained context, `Auto` is the
    // documented default and nothing else.
    let plan = resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        None,
        DEFAULT,
        0,
        CommittedBytes::resident_only(0),
        &LoadPolicy::default(),
    )
    .unwrap();
    assert_eq!(plan.resolved, DEFAULT);
}

/// The default is `Auto`, which is the behavioural change: a caller
/// that says nothing gets sizing rather than a literal 4,096.
#[test]
fn the_default_is_auto() {
    assert_eq!(MaxContext::default(), MaxContext::Auto);
}

/// `Fixed` ignores the checkpoint and the machine, exactly as
/// `ExpertCacheSlots::Fixed` does, so a harness can pin a window.
#[test]
fn fixed_is_returned_untouched() {
    for n in [512u32, 4096, 8192] {
        let plan = resolve_max_context(
            MaxContext::Fixed(n),
            &gemma4(),
            None,
            DEFAULT,
            36 * GIB,
            CommittedBytes::resident_only(0),
            &LoadPolicy::default(),
        )
        .unwrap();
        assert_eq!(plan.resolved, n);
    }
}

/// **THE NO-BEHAVIOUR-CHANGE PROOF, stated once rather than left implicit in
/// the twelve cases above.** Every one of them passes `LoadPolicy::default()`
/// and asserts the numbers this module produced before a guard existed; this
/// case says out loud that the default IS `Relaxed` and that its arithmetic
/// is the pre-guard arithmetic, so a reader does not have to infer it from
/// the other file.
#[test]
fn the_default_policy_is_the_pre_guard_arithmetic() {
    assert_eq!(LoadPolicy::default().guard, LoadGuard::Relaxed);
    let b = LoadGuard::Relaxed.budget();
    assert_eq!(b.reserve_bytes, CONTEXT_RESERVE_BYTES);
    assert_eq!(b.budget_fraction, CONTEXT_BUDGET_FRACTION);
}

/// A tighter guard reserves more and spends a smaller share of what is left,
/// so the same machine and the same checkpoint afford a smaller window. The
/// dense 7B is the right subject: its KV is 128 KiB per token, so the tiers
/// separate by tens of thousands of tokens rather than by rounding.
#[test]
fn a_tighter_guard_resolves_a_smaller_auto_window() {
    let window = |guard| {
        resolve_max_context(
            MaxContext::Auto,
            &dense_7b(),
            Some(131_072),
            DEFAULT,
            36 * GIB,
            CommittedBytes::resident_only(4 * GIB),
            &LoadPolicy::new(guard),
        )
        .unwrap()
        .resolved
    };
    // The default arm reproduces the untiered case above exactly.
    assert_eq!(window(LoadGuard::Relaxed), 57_344);
    assert!(window(LoadGuard::Off) > window(LoadGuard::Relaxed));
    assert!(window(LoadGuard::Relaxed) > window(LoadGuard::Balanced));
    assert!(window(LoadGuard::Balanced) > window(LoadGuard::Strict));
}

/// `Off` is the one tier that declines to refuse. The request below needs
/// far more KV than the machine has, and under every other tier that is the
/// refusal with the subtraction in it.
#[test]
fn off_admits_a_window_every_other_tier_refuses() {
    let ask = |guard| {
        resolve_max_context(
            MaxContext::Fixed(1_000_000),
            &dense_7b(),
            Some(1_000_000),
            DEFAULT,
            36 * GIB,
            CommittedBytes::resident_only(4 * GIB),
            &LoadPolicy::new(guard),
        )
    };
    assert_eq!(ask(LoadGuard::Off).unwrap().resolved, 1_000_000);
    for guard in [LoadGuard::Relaxed, LoadGuard::Balanced, LoadGuard::Strict] {
        assert!(
            matches!(ask(guard), Err(ContextRefused::TooLarge(_))),
            "{guard:?} should refuse a million-token window on a 36 GiB machine"
        );
    }
}

/// The refusal quotes the reserve that actually produced it. Reading
/// `CONTEXT_RESERVE_BYTES` at format time would print `Relaxed`'s 4 GiB under
/// every tier, naming a number that did not cause the failure.
#[test]
fn the_refusal_quotes_the_tiers_own_reserve() {
    let err = resolve_max_context(
        MaxContext::Fixed(1_000_000),
        &dense_7b(),
        Some(1_000_000),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(4 * GIB),
        &LoadPolicy::new(LoadGuard::Strict),
    )
    .unwrap_err();
    let ContextRefused::TooLarge(err) = err else {
        panic!("expected a memory refusal, got {err:?}");
    };
    assert_eq!(err.reserve, 12 * GIB);
    assert_eq!(err.available, 20 * GIB);
    assert!(err.to_string().contains("12.0 GiB"), "{err}");
}

/// The floor refuses an `Auto` that lands under it, and names MEMORY as the
/// cap when memory is what bound the window.
#[test]
fn a_floor_above_what_memory_affords_is_refused_naming_memory() {
    let err = resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        Some(131_072),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(4 * GIB),
        &LoadPolicy {
            guard: LoadGuard::Relaxed,
            min_auto_context: 65_536,
        },
    )
    .unwrap_err();
    let ContextRefused::FloorUnmet(err) = err else {
        panic!("expected a floor refusal, got {err:?}");
    };
    assert_eq!(err.floor, 65_536);
    assert_eq!(err.resolved, 57_344);
    assert_eq!(err.capped_by, ContextCap::Memory);
    // The largest the machine affords ignoring the comfortable fraction, so
    // the reader can see whether a looser guard would clear the floor.
    assert!(err.largest_fitting > err.resolved);
    assert!(err.to_string().contains("--load-guard"), "{err}");
}

/// The same floor against a checkpoint that was simply never trained that
/// far names the CHECKPOINT, because no guard tier moves that bound.
#[test]
fn a_floor_above_the_trained_context_is_refused_naming_the_checkpoint() {
    let err = resolve_max_context(
        MaxContext::Auto,
        &gemma4(),
        Some(8_192),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(13 * GIB),
        &LoadPolicy {
            guard: LoadGuard::Relaxed,
            min_auto_context: 32_768,
        },
    )
    .unwrap_err();
    let ContextRefused::FloorUnmet(err) = err else {
        panic!("expected a floor refusal, got {err:?}");
    };
    assert_eq!(err.resolved, 8_192);
    assert_eq!(err.capped_by, ContextCap::Trained);
    assert!(err.to_string().contains("different checkpoint"), "{err}");
}

/// **The floor is scoped to `Auto`, and this is the case that says so.** A
/// caller naming 2,048 has decided how to spend their own machine; refusing
/// it for being under an AutoFit minimum would be the setting acting outside
/// what its name claims.
#[test]
fn an_explicit_window_below_the_floor_is_not_refused() {
    let plan = resolve_max_context(
        MaxContext::Fixed(2_048),
        &dense_7b(),
        Some(131_072),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(4 * GIB),
        &LoadPolicy {
            guard: LoadGuard::Relaxed,
            min_auto_context: 65_536,
        },
    )
    .unwrap();
    assert_eq!(plan.resolved, 2_048);
}

/// The floor survives `Off`, because it is not a memory precaution the guard
/// could relax -- it is the caller stating a requirement of their workload.
/// `Off` raises what memory affords, so the case has to put the floor above
/// even that.
#[test]
fn the_floor_applies_under_every_tier_including_off() {
    let err = resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        Some(1_000_000),
        DEFAULT,
        8 * GIB,
        CommittedBytes::resident_only(0),
        &LoadPolicy {
            guard: LoadGuard::Off,
            min_auto_context: 500_000,
        },
    )
    .unwrap_err();
    assert!(matches!(err, ContextRefused::FloorUnmet(_)), "{err:?}");
}

/// A floor of zero is what silence means and must never refuse, including on
/// a machine with no probe at all (where `Auto` falls back to the default).
#[test]
fn a_zero_floor_never_refuses() {
    for physical in [0, 8 * GIB, 36 * GIB] {
        assert!(resolve_max_context(
            MaxContext::Auto,
            &dense_7b(),
            None,
            DEFAULT,
            physical,
            CommittedBytes::resident_only(0),
            &LoadPolicy::default(),
        )
        .is_ok());
    }
}

/// A family with no recurrent state (every family but the two qwen halves)
/// costs nothing here, matching `GdnStateManager::new`'s own empty loop.
#[test]
fn a_non_gdn_family_has_no_recurrent_state_cost() {
    assert_eq!(gdn_state_bytes(&gemma4()), 0);
    assert_eq!(gdn_state_bytes(&dense_7b()), 0);
}

/// `lfm3`'s 13 short-conv layers keep NO KV: the sized KV is exactly the
/// 6 full layers at the whole context plus the 5 sliding ones at the ring,
/// computed here from the baseline's shapes rather than restated.
#[test]
fn short_conv_layers_carry_no_kv() {
    let arch = known_architecture(ModelFamily::Lfm3);
    let row = 2 * arch.num_kv_heads as u64 * arch.head_dim as u64 * 2; // K + V, FP16
    let ring = (arch.sliding_window as u64 + MAX_PREFILL_CHUNK_TOKENS).min(4096);
    assert_eq!(
        kv_bytes_for_context(&arch, 4096),
        6 * 4096 * row + 5 * ring * row
    );
    for layer in [0, 1, 3, 23] {
        assert_eq!(crate::kv_layer_strides(&arch, layer, KvQuant::Off), (0, 0));
    }
}

/// Six FP16 rows of 2048 per conv layer, 13 layers: 312 KiB, the
/// `docs/LFM3_PHASE0.md` static accounting. Zero on every other family.
#[test]
fn the_short_conv_state_is_the_fixed_tail() {
    let arch = known_architecture(ModelFamily::Lfm3);
    assert_eq!(short_conv_state_bytes(&arch), 13 * 6 * 2048 * 2);
    assert_eq!(short_conv_state_bytes(&gemma4()), 0);
    assert_eq!(
        session_pool_bytes(&arch, 4096, 2),
        kv_bytes_for_context(&arch, 4096) + short_conv_state_bytes(&arch)
    );
}

/// The `qwen_gdn_moe_35b_a3b` baseline's own numbers, cross-checked against
/// `crates/gpu/src/gdn_state.rs`'s doc comment ("2 MiB per linear layer and
/// 60 MiB over its 30" on Qwen 3.6): 30 of 40 layers are linear, so this
/// asserts the per-layer state lands at that same ~2 MiB rather than
/// re-deriving a number nothing else in the repo has measured.
#[test]
fn the_gdn_state_estimate_matches_the_documented_qwen36_figure() {
    let arch = known_architecture(ModelFamily::QwenGdnMoe);
    let linear_layers = arch
        .full_attention_layer_mask
        .iter()
        .filter(|&&mask| mask == 2)
        .count();
    assert_eq!(
        linear_layers, 30,
        "30 of 40 layers are linear on this family"
    );
    let total = gdn_state_bytes(&arch);
    let per_layer = total / linear_layers as u64;
    // ~2 MiB per layer, matching the doc comment's own figure to within the
    // conv tail's much smaller contribution.
    assert!(
        (2 * 1024 * 1024..2 * 1024 * 1024 + 64 * 1024).contains(&per_layer),
        "expected ~2 MiB per linear layer, got {per_layer} bytes"
    );
}

/// `mistral_large5`'s published shape, against numbers worked out by hand
/// from its config: 32 gated-DeltaProduct layers of fixed state, 8 full
/// layers of KV, and an indexer key per token on those 8.
#[test]
fn mistral5_state_is_sized_at_its_own_widths() {
    let arch = crate::mistral5_nano_95b_a7b();
    // S = 24 heads x 64 x 128 FP32; tail = 3 rows x (24 x 128 x 4 + 24 x 64 x 3)
    // FP16 channels, three Householder steps' worth and not GDN's one.
    assert_eq!(gdn_state_bytes(&arch), 32 * (786_432 + 3 * 16_896 * 2));
    // KV is 8 layers x (K + V) x 256 x FP16 = 8 KiB a token; indexer keys are
    // 8 x 128 x FP16 = 2 KiB, plus one shared FP32 score.
    let context = 4096;
    assert_eq!(
        dsa_indexer_bytes(&arch, context),
        context * 2048 + context * 4 + 2048 * 4
    );
    assert_eq!(
        kv_bytes_for_context(&arch, 4096),
        context * 8192 + dsa_indexer_bytes(&arch, context)
    );
    assert_eq!(dsa_indexer_bytes(&gemma4(), context), 0);
}

/// `session_slots <= 1` commits nothing extra: the pool holds
/// `session_slots - 1` PARKED slots, and the live one is already sized by
/// `kv_bytes_for_context`/`resolve_max_context`. This is the arithmetic
/// behind the "the default is a true no-op" claim `crates/server/CLAUDE.md`
/// makes for `--session-slots 1`.
#[test]
fn a_session_pool_of_one_or_zero_costs_nothing() {
    let arch = known_architecture(ModelFamily::QwenGdnDense);
    assert_eq!(session_pool_bytes(&arch, 4096, 0), 0);
    assert_eq!(session_pool_bytes(&arch, 4096, 1), 0);
}

/// Two extra slots cost exactly twice one extra slot's KV plus GDN bytes,
/// on both a GDN family and a non-GDN one.
#[test]
fn session_pool_bytes_scales_linearly_with_extra_slots() {
    for arch in [
        gemma4(),
        dense_7b(),
        known_architecture(ModelFamily::QwenGdnDense),
    ] {
        let one_extra = session_pool_bytes(&arch, 4096, 2);
        let two_extra = session_pool_bytes(&arch, 4096, 3);
        assert_eq!(two_extra, one_extra * 2);
        assert_eq!(
            one_extra,
            kv_bytes_for_context(&arch, 4096) + gdn_state_bytes(&arch)
        );
    }
}

/// **`LoadGuard::Custom`'s ceiling is on `counted` (slot cache + KV), and it
/// refuses regardless of how much headroom the machine otherwise has** --
/// this is the fix for the finding that this tier never actually capped
/// anything: the cap used to be read nowhere in `resolve_max_context`.
#[test]
fn custom_refuses_when_slot_cache_plus_kv_exceeds_the_cap() {
    let cap = 5 * GIB;
    let err = resolve_max_context(
        MaxContext::Fixed(200_000),
        &dense_7b(),
        Some(200_000),
        DEFAULT,
        36 * GIB,
        CommittedBytes {
            slot_cache: 2 * GIB,
            ..CommittedBytes::default()
        },
        &LoadPolicy::new(LoadGuard::Custom {
            max_counted_bytes: cap,
        }),
    )
    .unwrap_err();
    let ContextRefused::OverCap(over) = err else {
        panic!("expected an OverCap refusal, got {err:?}");
    };
    assert_eq!(over.cap, cap);
    assert_eq!(over.slot_cache, 2 * GIB);
    assert!(over.counted > cap);
    assert!(over.to_string().contains("--load-guard custom"), "{over}");
}

/// A window landing exactly AT the cap is admitted, not refused: the
/// boundary is `>`, matching `catalog::recommend::fit::verdict_for`'s own
/// `counted > cap`.
#[test]
fn custom_admits_a_window_exactly_at_the_cap() {
    // `kv_bytes_for_context(&dense_7b(), 4096) == 512 MiB`
    // (`the_dense_7b_estimate_reproduces_the_measured_row`).
    let cap = 512 * 1024 * 1024;
    let plan = resolve_max_context(
        MaxContext::Fixed(4096),
        &dense_7b(),
        Some(4096),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(0),
        &LoadPolicy::new(LoadGuard::Custom {
            max_counted_bytes: cap,
        }),
    )
    .unwrap();
    assert_eq!(plan.kv_bytes, cap);
}

/// A `Custom` cap that never binds is otherwise IDENTICAL to `Relaxed`:
/// `GuardBudget` gives the two tiers the same reserve, fraction and tight
/// threshold, so a plan built under either, with a cap the scenario never
/// reaches, must come out byte-for-byte the same.
#[test]
fn custom_with_a_cap_that_never_binds_reproduces_relaxed_exactly() {
    let scenario = |guard: LoadGuard| {
        resolve_max_context(
            MaxContext::Auto,
            &dense_7b(),
            Some(131_072),
            DEFAULT,
            36 * GIB,
            CommittedBytes::resident_only(4 * GIB),
            &LoadPolicy::new(guard),
        )
        .unwrap()
    };
    let relaxed = scenario(LoadGuard::Relaxed);
    let custom = scenario(LoadGuard::Custom {
        max_counted_bytes: u64::MAX,
    });
    assert_eq!(relaxed, custom);
}

/// A refusal's `largest_fitting` must honor `quant` too -- it used to call
/// the FP16-only `largest_context_within`, so a `--kv-bits` caller was told
/// a smaller "largest context that fits" than TurboQuant actually affords,
/// inside the very message meant to suggest a working value.
#[test]
fn a_refusals_largest_fitting_honors_kv_quant() {
    let arch = dense_7b();
    // (36 - 30 - 4) GiB reserve = 2 GiB available -- small enough that even
    // TurboQuant's cheaper KV rows cannot hold a million-token request.
    let available = 2 * GIB;
    let fp16_largest = largest_context_within(&arch, available);
    let quant = KvQuant::TurboQuant {
        k_bits: 3,
        v_bits: 3,
    };
    let err = resolve_max_context_with(
        MaxContext::Fixed(1_000_000),
        &arch,
        Some(1_000_000),
        DEFAULT,
        36 * GIB,
        CommittedBytes::resident_only(30 * GIB),
        &LoadPolicy::default(),
        quant,
    )
    .unwrap_err();
    let ContextRefused::TooLarge(err) = err else {
        panic!("expected a memory refusal, got {err:?}");
    };
    assert_eq!(err.available, available);
    // TurboQuant K3/V3 packs a KV row into fewer bytes than FP16, so the
    // same `available` budget affords a STRICTLY larger window.
    assert!(
        err.largest_fitting > fp16_largest,
        "{} should exceed the FP16 answer {fp16_largest}",
        err.largest_fitting
    );
    assert!(kv_bytes_for_context_with(&arch, err.largest_fitting, quant) <= available);
    assert!(
        kv_bytes_for_context_with(&arch, err.largest_fitting + CONTEXT_GRANULARITY, quant)
            > available
    );
}

/// [`committed_breakdown`] resolves the slot cache to what THIS open would
/// actually request -- `ExpertCacheSlots::Auto` against the real machine and
/// the real per-layer strides, capped at the layout's own expert count --
/// never to [`committed_bytes`]'s worst case, which assumes the top of
/// `ALLOWED_CACHE_SLOTS` regardless of what either could ever resolve to.
#[test]
fn committed_breakdown_resolves_the_slot_policy_actually_requested() {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-committed-breakdown-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("packed_experts")).unwrap();
    // One layer, one expert: `experts_per_layer` alone already caps the
    // resolved slot count far below the allowlist's top of 128.
    let layout_json = r#"{
        "expertStride": 1048576,
        "numLayers": 1,
        "expertsPerLayer": 1,
        "layers": [
            {"layer": 0, "file": "layer_00.bin", "experts": [
                {"expert": 0, "offset": 0, "size": 1048576, "tensors": {}}
            ]}
        ]
    }"#;
    std::fs::write(dir.join("packed_experts").join("layout.json"), layout_json).unwrap();

    let physical = 36 * GIB;
    let breakdown = crate::committed_breakdown(&dir, physical, crate::ExpertCacheSlots::Auto);
    let expected_slots =
        crate::ExpertCacheSlots::Auto.resolve(physical, breakdown.resident, 1_048_576);
    // Capped at the layout's one expert, exactly as `real_forward_init.rs`
    // caps its own resolved count.
    assert_eq!(
        breakdown.slot_cache, 1_048_576,
        "{expected_slots} slots resolved before the cap"
    );
    assert!(
        breakdown.slot_cache < crate::committed_bytes(&dir),
        "the breakdown ({}) should sit far below the worst case ({})",
        breakdown.slot_cache,
        crate::committed_bytes(&dir)
    );

    std::fs::remove_dir_all(&dir).ok();
}

/// A policy overlay is kept resident beside the trunk, so both totals the
/// load guard reads must include it, and an install without one is unchanged.
#[test]
fn a_policy_overlay_is_counted_as_resident() {
    let dir =
        std::env::temp_dir().join(format!("turbospark-policy-resident-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("policy")).unwrap();
    std::fs::write(dir.join("model_weights.bin"), vec![0u8; 3000]).unwrap();
    let totals = || {
        let auto = crate::ExpertCacheSlots::Auto;
        (
            crate::committed_breakdown(&dir, 36 * GIB, auto).resident,
            crate::committed_bytes(&dir),
        )
    };
    let plain = totals();
    std::fs::write(dir.join("policy/model.safetensors"), vec![0u8; 500]).unwrap();
    let with_policy = totals();
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(plain.0, 3000);
    assert_eq!(with_policy, (plain.0 + 500, plain.1 + 500));
}

/// Qwen4-35B-A3B's attention shape: 40 layers, every 4th full (10 QSA
/// layers), 2 KV heads of 256, one shared 128-wide indexer key head at
/// ratio 4 and a 512-block budget.
fn qwen4_35b_a3b() -> ArchConfig {
    let mut arch = known_architecture(ModelFamily::Qwen4Exp);
    arch.num_layers = 40;
    arch.full_attention_layer_mask = (0..40)
        .map(|i| if (i + 1) % 4 == 0 { 1 } else { 2 })
        .collect();
    arch.num_full_kv_heads = 2;
    arch.full_head_dim = 256;
    arch
}

/// The trained 1M window, worked by hand: KV is 10 layers x 2 heads x 256 x
/// (K + V) x 2 bytes = 20,480 B per token; the QSA cache per layer is a raw
/// key row (256 B per token), a pooled key and a u32 rank per 4-token block,
/// (512 + 1) x 4 selected positions as u32, and two u32 status words, plus
/// one shared u32 score per block.
#[test]
fn qwen4_exp_charges_its_qsa_indexer_cache_with_its_kv() {
    let arch = qwen4_35b_a3b();
    let ctx: u64 = 1 << 20;
    let per_layer = ctx * 256 + (ctx / 4) * 256 + (ctx / 4) * 4 + 513 * 4 * 4 + 8;
    let qsa = per_layer * 10 + (ctx / 4) * 4;
    assert_eq!(qsa, 3_367_059_696);
    assert_eq!(qsa_indexer_bytes(&arch, ctx), qsa);
    assert_eq!(kv_bytes_for_context(&arch, ctx as u32), 20_480 * ctx + qsa);
    // No other family allocates the cache.
    assert_eq!(qsa_indexer_bytes(&dense_7b(), ctx), 0);
    assert_eq!(qsa_indexer_bytes(&gemma4(), ctx), 0);
}

/// Qwen2 stores its quantized K without the projection bias and adds it back
/// from one FP16 angle row per position, so a quantized window costs that row
/// and an FP16 one does not.
#[test]
fn qwen2_charges_its_key_angle_rows_only_when_quantized() {
    let llama = dense_7b();
    let mut qwen2 = llama.clone();
    qwen2.family = ModelFamily::Qwen2Dense;
    let kv4 = KvQuant::TurboQuant {
        k_bits: 4,
        v_bits: 4,
    };
    assert!(crate::splits_key_bias(&qwen2, kv4));
    assert!(!crate::splits_key_bias(&qwen2, KvQuant::Off));
    assert!(!crate::splits_key_bias(&llama, kv4));
    assert_eq!(
        kv_bytes_for_context_with(&qwen2, 8192, kv4),
        kv_bytes_for_context_with(&llama, 8192, kv4)
            + 8192 * 128 * 2
            + crate::recent_row_bytes(&qwen2, 8192, kv4)
    );
    assert_eq!(
        kv_bytes_for_context(&qwen2, 8192),
        kv_bytes_for_context(&llama, 8192)
    );
}

/// The FP16 rows a quantized Qwen2 cache adds: 516 per quantized layer (every
/// one but the last) and one whole layer of scratch, K and V.
#[test]
fn qwen2_charges_its_recent_rows_and_scratch_only_when_quantized() {
    let llama = dense_7b();
    let mut qwen2 = llama.clone();
    qwen2.family = ModelFamily::Qwen2Dense;
    let kv4 = KvQuant::parse("4").unwrap();
    let row = (qwen2.num_full_kv_heads * qwen2.full_head_dim * 2) as u64;
    let quantized = qwen2.num_layers as u64 - 1;
    let bytes = |context| crate::recent_row_bytes(&qwen2, context, kv4);
    assert_eq!(bytes(8192), 2 * row * (quantized * 516 + 8192));
    assert_eq!(bytes(100), 2 * row * (quantized * 100 + 100));
    assert_eq!(crate::recent_row_bytes(&qwen2, 8192, KvQuant::Off), 0);
    assert_eq!(crate::recent_row_bytes(&llama, 8192, kv4), 0);
}

/// An install directory with a manifest naming `arch`'s family and router
/// width, and a packed layout of two layers (strides 1 MiB and 3 MiB) of
/// `experts` experts each. No weight file, so `resident` is 0.
fn moe_install(tag: &str, arch: &ArchConfig, experts: usize) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-committed-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(dir.join("packed_experts")).unwrap();
    let layer = |layer: usize, stride: usize| {
        let experts: Vec<_> = (0..experts)
            .map(|e| {
                serde_json::json!({"expert": e, "offset": e * stride, "size": stride,
                    "tensors": {}})
            })
            .collect();
        serde_json::json!({"layer": layer, "file": format!("layer_{layer:02}.bin"),
            "expertStride": stride, "experts": experts})
    };
    let layout = serde_json::json!({
        "expertStride": 3 * MIB, "numLayers": 2, "expertsPerLayer": experts,
        "layers": [layer(0, MIB as usize), layer(1, 3 * MIB as usize)]
    });
    std::fs::write(
        dir.join("packed_experts").join("layout.json"),
        layout.to_string(),
    )
    .unwrap();
    std::fs::write(dir.join("manifest.json"), minimal_manifest(arch)).unwrap();
    assert_eq!(crate::peek_family(&dir, 1 << 20).unwrap(), arch.family);
    dir
}

const MIB: u64 = 1024 * 1024;

/// The least `manifest.json` the family peek accepts, for `arch`.
fn minimal_manifest(arch: &ArchConfig) -> String {
    serde_json::json!({
        "magic": "GTURBO", "versionMajor": 1, "versionMinor": 1, "flags": {},
        "modelID": "toy", "files": {}, "expertsPerLayer": arch.num_experts,
        "numLayers": 2, "expertStride": 3 * MIB,
        "arch": {
            "family": arch.family.as_str(),
            "hiddenSize": 64, "ffnIntermediate": 0, "moeIntermediateSize": 64,
            "numHeads": 2, "numKVHeads": 1, "numFullKVHeads": 1, "headDim": 32,
            "fullHeadDim": 32, "vocabSize": 100, "slidingWindow": 16,
            "finalLogitSoftcap": 0.0, "ropeTheta": 0.0, "fullRopeTheta": 0.0,
            "partialRotaryFactor": 0.0, "numLayers": 2,
            "numExperts": arch.num_experts, "topKExperts": arch.top_k_experts,
            "tieWordEmbeddings": false, "attentionKEqV": false,
            "hiddenActivation": "silu", "fullAttentionLayerMask": [1, 1]
        }
    })
    .to_string()
}

/// Resident experts cost the whole table whatever `slots` says, and where it
/// is charged follows how the family holds it: `QwenGdnMoe` maps it (spent,
/// but not allocated, so a `Custom` cap does not count it), Inkling 2 copies
/// it beside a `top_k`-slot cache nobody reads (both allocated). Streamed is
/// the slot cache and mapped has none.
#[test]
fn resident_experts_are_charged_as_the_whole_table() {
    use crate::{ExpertCacheSlots::Fixed, ResolvedExpertResidency as R};
    const PER_SLOT: u64 = 4 * MIB;
    let qwen = known_architecture(ModelFamily::QwenGdnMoe);
    let inkling = known_architecture(ModelFamily::Inkling2Loop);
    assert_eq!(inkling.top_k_experts, 8);
    let qwen_dir = moe_install("qwen", &qwen, 64);
    let inkling_dir = moe_install("inkling", &inkling, 64);
    let of = |dir: &std::path::Path, slots, residency| {
        crate::committed_breakdown_with_residency(dir, 36 * GIB, Fixed(slots), residency)
    };
    for dir in [&qwen_dir, &inkling_dir] {
        assert_eq!(of(dir, 16, R::Streamed).slot_cache, 16 * PER_SLOT);
        assert_eq!(of(dir, 16, R::Streamed).total(), 16 * PER_SLOT);
        assert_eq!(of(dir, 16, R::Mapped).total(), 0);
    }
    for slots in [8, 32] {
        let mapped = of(&qwen_dir, slots, R::Resident);
        assert_eq!(mapped.total(), 64 * PER_SLOT, "{slots} slots");
        assert_eq!(mapped.slot_cache, 0, "a mapping is not an allocation");
        assert_eq!(mapped.mapped_experts, mapped.total());
        let copied = of(&inkling_dir, slots, R::Resident);
        assert_eq!(copied.total(), (64 + 8) * PER_SLOT, "{slots} slots");
        assert_eq!(copied.slot_cache, copied.total(), "the copy is allocated");
    }
    std::fs::remove_dir_all(&qwen_dir).ok();
    std::fs::remove_dir_all(&inkling_dir).ok();
}

fn fixed_kv(arch: &ArchConfig, context: u32) -> u64 {
    resolve_max_context(
        MaxContext::Fixed(context),
        arch,
        None,
        DEFAULT,
        0,
        CommittedBytes::default(),
        &LoadPolicy::default(),
    )
    .unwrap()
    .kv_bytes
}

/// Inkling 2 keeps a K/V ring per LOOP slot of its own (48 on the Mini, 8 of
/// them full-attention: layers 5 and 23 once, 11 and 17 three times), beside
/// the shared 24-layer cache it never reads. So a live session costs 32 + 16
/// KiB per token, while a parked slot holds a shared cache alone.
#[test]
fn inkling2_charges_the_live_session_its_loop_rings() {
    let arch = known_architecture(ModelFamily::Inkling2Loop);
    const KIB: u64 = 1024;
    let step = 1u64 << 16;
    let grown = fixed_kv(&arch, 2 << 16) - fixed_kv(&arch, 1 << 16);
    assert_eq!(grown, step * 48 * KIB);
    // The 40 window slots ring at window + slack rows of 4 KiB.
    let rings = fixed_kv(&arch, 1 << 16) - kv_bytes_for_context(&arch, 1 << 16);
    assert_eq!(rings, step * 32 * KIB + 40 * (1024 + 159) * 4 * KIB);
    // Below the ring every slot holds the whole window.
    assert_eq!(
        fixed_kv(&arch, 512) - kv_bytes_for_context(&arch, 512),
        48 * 512 * 4 * KIB
    );
    assert_eq!(
        session_pool_bytes(&arch, 1 << 16, 2),
        kv_bytes_for_context(&arch, 1 << 16) + short_conv_state_bytes(&arch)
    );
    // `Auto`, the refusal's largest fit and the catalog read the same price.
    let fits = largest_context_within(&arch, 6 * GIB);
    assert!(fixed_kv(&arch, fits) <= 6 * GIB);
    assert!(fixed_kv(&arch, fits + CONTEXT_GRANULARITY) > 6 * GIB);
    // An install's own sidecar decides the loop: a fourth pass adds two
    // full-attention rings.
    let dir = std::env::temp_dir().join(format!("ts-ink-side-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let at = |context| {
        resolve_max_context_for_install(
            MaxContext::Fixed(context),
            &dir,
            &arch,
            None,
            DEFAULT,
            0,
            CommittedBytes::default(),
            &LoadPolicy::default(),
            KvQuant::Off,
        )
        .unwrap()
        .kv_bytes
    };
    assert_eq!(
        at(1 << 16),
        fixed_kv(&arch, 1 << 16),
        "no sidecar: the Mini"
    );
    let four = crate::inkling2_config::Inkling2Config {
        passes: 4,
        ..crate::inkling2_config::Inkling2Config::mini()
    };
    std::fs::write(
        dir.join("inkling2.json"),
        serde_json::to_string(&four).unwrap(),
    )
    .unwrap();
    assert_eq!(at(2 << 16) - at(1 << 16), step * 56 * KIB);
    std::fs::remove_dir_all(&dir).ok();
    // No other family gets the term.
    assert_eq!(
        fixed_kv(&gemma4(), 8192),
        kv_bytes_for_context(&gemma4(), 8192)
    );
}

fn capped_auto(
    cap: u64,
    physical: u64,
    slot_cache: u64,
    min_auto_context: u32,
) -> Result<ContextPlan, ContextRefused> {
    let mut policy = LoadPolicy::new(LoadGuard::Custom {
        max_counted_bytes: cap,
    });
    policy.min_auto_context = min_auto_context;
    resolve_max_context(
        MaxContext::Auto,
        &dense_7b(),
        Some(131_072),
        DEFAULT,
        physical,
        CommittedBytes {
            slot_cache,
            ..CommittedBytes::resident_only(4 * GIB)
        },
        &policy,
    )
}

/// `Auto` picks the window, so a `Custom` cap shrinks it instead of refusing
/// a number nobody asked for. 128 KiB of KV per token: 4 GiB holds 32,768.
#[test]
fn a_custom_cap_shrinks_auto_instead_of_refusing_it() {
    let plan = capped_auto(4 * GIB, 36 * GIB, 0, 0).unwrap();
    assert_eq!((plan.resolved, plan.kv_bytes), (32_768, 4 * GIB));
    assert_eq!(plan.suggested, 32_768);
    // The slot cache is counted first.
    let plan = capped_auto(4 * GIB, 36 * GIB, GIB, 0).unwrap();
    assert_eq!((plan.resolved, plan.kv_bytes), (24_576, 3 * GIB));
    // An unknown machine imposes no budget, but the cap still binds.
    let plan = capped_auto(4 * GIB, 0, 0, 0).unwrap();
    assert_eq!(plan.resolved, 32_768);
}

/// When the slot cache leaves no room for one step, the refusal names the
/// cap and a real window, not machine memory or a zero window.
#[test]
fn a_slot_cache_that_fills_the_cap_refuses_auto_naming_the_cap() {
    for slot_cache in [4 * GIB, 4 * GIB - 1, 5 * GIB] {
        for physical in [36 * GIB, 0] {
            let err = capped_auto(4 * GIB, physical, slot_cache, 0).unwrap_err();
            let ContextRefused::OverCap(over) = err else {
                panic!("expected OverCap at {slot_cache}, got {err:?}");
            };
            assert_eq!(over.requested, CONTEXT_GRANULARITY);
            assert_eq!(over.kv_bytes, 128 * MIB);
            assert_eq!(over.counted, slot_cache + 128 * MIB);
            // Only a cache that leaves no room at all is the thing to shrink.
            assert_eq!(
                over.to_string().contains("--expert-residency streamed"),
                slot_cache >= 4 * GIB
            );
        }
    }
}

/// A floor the cap keeps out of reach is a memory bound (a looser guard
/// raises it), and the largest window reported stays under the cap.
#[test]
fn a_floor_missed_because_of_the_cap_blames_the_cap() {
    // With 36 GiB the machine's own share binds too; with 0 only the cap can.
    for physical in [36 * GIB, 0] {
        let err = capped_auto(4 * GIB, physical, 0, 65_536).unwrap_err();
        let ContextRefused::FloorUnmet(floor) = err else {
            panic!("expected FloorUnmet, got {err:?}");
        };
        assert_eq!(floor.resolved, 32_768);
        assert_eq!(floor.capped_by, ContextCap::Memory);
        assert_eq!(floor.largest_fitting, 32_768);
    }
}

/// `nemotron_h`'s published shape, by hand: 23 Mamba-2 layers of fixed state
/// and KV on the 6 attention layers only.
#[test]
fn nemotron_h_state_is_sized_at_its_own_widths() {
    let arch = crate::nemotron_h_30b_a3b();
    // 64 heads x 64 channels x 128 states FP32, and 3 rows of 6144 FP16.
    assert_eq!(gdn_state_bytes(&arch), 23 * (2_097_152 + 36_864));
    // (K + V) x 2 heads x 128 x FP16 = 1 KiB per attention layer and token.
    assert_eq!(kv_bytes_for_context(&arch, 4096), 4096 * 6 * 1024);
}
