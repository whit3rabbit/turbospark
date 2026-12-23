//! The hard-fail / warn split, which is the whole contract of
//! `--speculative`. Pure, so it needs no install: the two inputs are "does
//! this install carry a head" and "is this run deterministic", and every
//! interesting combination is reachable as a pair of booleans.
//!
//! Moved here with the policy itself, from `crates/cli`. They were the CLI's
//! only coverage of these decisions and the server was about to need the same
//! decisions; leaving the tests behind would have left the second caller
//! untested by construction.

use super::{
    pace_speculation, resolve_drafter, resolve_speculation, DrafterChoice, Speculation,
    SpeculationPlan, SpeculativeDrafter,
};
use crate::families::qwen::{
    install_has_dflash, install_has_mtp_head, DFLASH_SERVING_BLOCK, MOE_SPECULATION_BLOCKER_MARKER,
    VISION_SPECULATION_BLOCKER_MARKER,
};
use crate::power::{rate_control_for, PowerProfile, RateControl};
use crate::speculative::DEFAULT_SPECULATION_BLOCK;

/// `auto` takes its block from the drafter's OWN default.
///
/// What this pins is the MAPPING. It does NOT cover the CALL SITE, which
/// needs a runner -- and the call site is exactly where this went wrong for
/// one build: `open_session` passed the unresolved `Auto` and the CLI printed
/// "dflash2 (block drafter), block 2", a shape neither drafter was measured
/// at. Only a real-model run catches that one.
#[test]
fn auto_takes_each_drafters_own_block() {
    let block_of = |d| match resolve_speculation(Speculation::Auto, d, None, true, 5) {
        Ok(SpeculationPlan::Enabled { block }) => block,
        other => panic!("expected an enabled plan, got {other:?}"),
    };
    assert_eq!(block_of(SpeculativeDrafter::Mtp), DEFAULT_SPECULATION_BLOCK);
    // DFlash2's block is the opened runner's, so the caller passes it; the
    // next test pins what the open picks.
    assert_eq!(block_of(SpeculativeDrafter::Dflash), 5);
    // THE SERVING DEFAULTS DIVERGED on 2026-10-26 (DFlash2 re-measured at 3
    // with the tile off, 7 with it on; the MTP head stays at 2), so the
    // discriminating check this test once had to give up is back: an
    // unresolved drafter reading the wrong default is visible by its block.
    assert_ne!(
        block_of(SpeculativeDrafter::Mtp),
        block_of(SpeculativeDrafter::Dflash),
        "the DFlash2 and MTP serving defaults agree again; this check can no longer \
         tell them apart"
    );
}

/// The two blocks DFlash2's `auto` opens at, measured on 2026-10-26
/// (`DFLASH_SERVING_BLOCK`'s table): 7 where its runs take the 8-row tile, 3
/// where they do not. The MoE drafter was never measured with the tile.
#[test]
fn dflash_auto_opens_at_the_measured_block() {
    use crate::families::qwen::{dflash_auto_block, DFLASH_SERVING_BLOCK_TILE};
    use crate::real_forward_dispatch::Int4Mma8Setting::{Always, Dflash};
    use gpu::Int4Mma8Mode::{Off, Shared, Verify};
    assert_eq!((DFLASH_SERVING_BLOCK, DFLASH_SERVING_BLOCK_TILE), (3, 7));
    for (setting, dense, want) in [
        (Dflash, true, 7),
        (Dflash, false, 3),
        (Always(Off), true, 3),
        (Always(Shared), false, 7),
        (Always(Verify), true, 7),
    ] {
        assert_eq!(
            dflash_auto_block(setting, dense),
            want,
            "{setting:?}, dense {dense}"
        );
    }
}

/// Below block 3 the tile's slower one-row steps are not paid back, and a
/// setting that names one mode beats every rule.
#[test]
fn the_tile_follows_the_block_and_the_setting() {
    use crate::real_forward_dispatch::{
        dflash_tile_mode,
        Int4Mma8Setting::{Always, Dflash},
    };
    use gpu::Int4Mma8Mode::{Off, Shared, Verify};
    for (setting, dense, block, want) in [
        (Dflash, true, 3, Shared),
        (Dflash, true, 2, Off),
        (Dflash, false, 7, Off),
        (Always(Off), true, 7, Off),
        (Always(Verify), true, 7, Verify),
        (Always(Shared), false, 1, Shared),
    ] {
        assert_eq!(
            dflash_tile_mode(setting, dense, block),
            want,
            "{setting:?}, dense {dense}, block {block}"
        );
    }
    assert_eq!(Dflash.plain(), Off, "plain decode keeps the GEMV");
}

/// An EXPLICIT drafter is passed through untouched, because it is a promise
/// the caller made to themselves: `--speculative-drafter mtp` on a DFlash2
/// install must reach the MTP blocker and hard-fail there, never be silently
/// rerouted to the drafter that happens to be present. It also carries no
/// note -- a note is `auto` explaining a choice it made, and here it made
/// none.
#[test]
fn an_explicit_drafter_is_never_re_resolved() {
    let missing = std::path::Path::new("/nonexistent/turbospark/install");
    for named in [SpeculativeDrafter::Mtp, SpeculativeDrafter::Dflash] {
        let choice = resolve_drafter(named, missing);
        assert_eq!(choice.drafter, named);
        assert_eq!(choice.note, None, "an explicit ask needs no explanation");
    }
}

/// **NOT RE-RESOLVING THE DRAFTER IS NOT THE SAME AS NOT LOOKING AT THE
/// INSTALL, and conflating the two is what left `--speculative-drafter mtp
/// --speculative 2` reporting the wrong obstacle.** The drafter is passed
/// through untouched -- that is the test above -- while
/// `install_has_mtp_head` is recorded either way, because `draft_policies`
/// needs it to avoid asking the open for a head that is not there.
///
/// The fixture is dflash-only, so it is headless, so `Some(false)` is the
/// answer and `None` (the old behaviour on this path, which read the index
/// for nobody) is distinguishable from it.
#[test]
fn an_explicit_drafter_still_records_whether_the_install_has_a_head() {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-explicit-head-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    turbospark_repack::build_synthetic_qwen_gdn_dense_install_with_dflash(
        &dir,
        512,
        4,
        "drafter-toy-explicit",
        4,
    )
    .expect("synthetic dflash install");

    for named in [SpeculativeDrafter::Mtp, SpeculativeDrafter::Dflash] {
        let choice = resolve_drafter(named, &dir);
        assert_eq!(choice.drafter, named, "the ask is still honoured");
        assert_eq!(
            choice.install_has_mtp_head,
            Some(false),
            "an explicit ask must still read the index"
        );
        // BOTH flags, and the fixture answers them differently, which is what
        // makes the pair worth asserting: a single `index.is_some()` masquerading
        // as either would pass one of these and fail the other.
        assert_eq!(
            choice.install_has_dflash,
            Some(true),
            "the dflash-only fixture carries one"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

/// An install whose index cannot be read resolves to `Mtp` rather than
/// failing: this function picks a drafter, and `open` is entitled to be the
/// one that refuses a broken install. No note either, so the message such a
/// caller sees is the engine's own.
#[test]
fn an_unreadable_index_resolves_to_the_pre_existing_default() {
    let choice = resolve_drafter(
        SpeculativeDrafter::Auto,
        std::path::Path::new("/nonexistent/turbospark/install"),
    );
    assert_eq!(choice.drafter, SpeculativeDrafter::Mtp);
    assert_eq!(choice.note, None);
    // UNKNOWN, not "no head". `draft_policies` keys BOTH headless arms on
    // `Some(false)` precisely so this case keeps asking the open for the
    // drafter and failing there, with the engine's message about the broken
    // install rather than a guess about its contents.
    assert_eq!(choice.install_has_mtp_head, None);
    assert_eq!(choice.install_has_dflash, None);
}

/// **DFLASH2 IS DETECTED AND DELIBERATELY NOT ENABLED**, which is the
/// asymmetry this whole function exists for. Through the shipped loop it
/// reads 0.90x throughput on prose against 1.33-1.47x on code and math, and
/// +17.4% J/token in its own power arm, so `auto` must not
/// switch it on; but silence would be the bug the feature was built to end,
/// so the note names the flag that would.
///
/// The fixture is a real synthetic install carrying `dflash.*` and no `mtp.*`,
/// because the whole decision is a read of the resident index and a hand-made
/// directory would not exercise it.
#[test]
fn auto_detects_dflash_but_leaves_it_off() {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-drafter-choice-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    // Small and shallow on purpose: this reads the resident INDEX and never
    // runs a forward pass, so the fixture only has to carry the tensor NAMES.
    turbospark_repack::build_synthetic_qwen_gdn_dense_install_with_dflash(
        &dir,
        512,
        4,
        "drafter-toy",
        4,
    )
    .expect("synthetic dflash install");

    let index = model_io::load_resident_index(&dir.join("model_weights.bin"))
        .expect("the fixture's resident index");
    // ASSERT THE FIXTURE DISCRIMINATES before believing the case: an install
    // carrying BOTH drafters, or neither, resolves to `Mtp` with no note by
    // other branches, so a fixture that was not dflash-only-shaped would pass
    // this test against any of them.
    assert!(
        install_has_dflash(&index) && !install_has_mtp_head(&index),
        "the fixture must be dflash-only or it cannot see this branch"
    );

    let choice = resolve_drafter(SpeculativeDrafter::Auto, &dir);
    assert_eq!(
        choice.drafter,
        SpeculativeDrafter::Mtp,
        "auto must not enable dflash: it is 0.96x on prose"
    );
    assert_eq!(choice.install_has_mtp_head, Some(false));
    let note = choice.note.expect("a detected drafter must be reported");
    // BOTH spellings, one per kind of front end. `crates/ffi` has no
    // command line, so a note naming only the flag is an instruction a GUI
    // caller cannot act on.
    assert!(
        note.contains("--speculative-drafter dflash"),
        "the note must name the flag that runs it, got: {note}"
    );
    assert!(
        note.contains("speculativeDrafter"),
        "the note must name the C ABI option too, got: {note}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// An install carrying BOTH drafters takes the MTP head SILENTLY, and that
/// silence is the assertion.
///
/// This is the only input on which "no MTP head AND a DFlash2 one" and the
/// weaker "a DFlash2 one" differ, so it is the only fixture that can see the
/// first clause -- dropping it leaves every dflash-only case green (verified:
/// that mutation survived until this test existed). The consequence of
/// dropping it is not cosmetic either: the note OUTRANKS the engine's
/// blocker, so a spurious note would report speculation off on an install
/// whose MTP head works, silently giving up 1.44-1.66x.
#[test]
fn an_install_with_both_drafters_keeps_the_mtp_head_and_says_nothing() {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-drafter-both-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    turbospark_repack::build_synthetic_qwen_gdn_dense_install_with_both_drafters(
        &dir,
        512,
        4,
        "drafter-toy-both",
        4,
    )
    .expect("synthetic install with both drafters");

    let index = model_io::load_resident_index(&dir.join("model_weights.bin"))
        .expect("the fixture's resident index");
    assert!(
        install_has_dflash(&index) && install_has_mtp_head(&index),
        "the fixture must carry BOTH or it cannot see this branch"
    );

    let choice = resolve_drafter(SpeculativeDrafter::Auto, &dir);
    assert_eq!(choice.drafter, SpeculativeDrafter::Mtp);
    assert_eq!(
        choice.note, None,
        "the MTP head is being used, so there is nothing to explain"
    );
    // The one fixture here that reads `Some(true)`, which is what keeps the
    // headless arm from being satisfiable by every install at once.
    assert_eq!(choice.install_has_mtp_head, Some(true));

    let _ = std::fs::remove_dir_all(&dir);
}

// Verbatim shapes of what `RealForwardRunner::speculation_blocker` returns.
// This module does not construct these -- it forwards whatever the engine
// says -- so what these fixtures pin is the ROUTING, not the text.
const NO_HEAD: &str = "this install carries no multi-token-prediction head \
                       (mtp.fc.weight is not in the resident index); the mlx conversion \
                       drops mtp.*, so stream an install that adds the official \
                       checkpoint's last shard (docs/MTP.md)";
const NOT_BATCHED_DTYPE: &str = "the batched verify covers INT4-affine (4) and the \
    1-bit (15) / 2-bit (16) affine pair, and this install's ...q_proj.weight is dtype 5";
// The MoE one is a `fn` rather than a `const` so it can INTERPOLATE
// `MOE_SPECULATION_BLOCKER_MARKER` instead of repeating its text. That is the
// whole reason the marker exists: the previous shared substring was
// `"dense-only"`, spelled out here and in two other files, and it went stale
// in all three at once when `5640c3f` gave the routed pair a batched kernel.
fn moe() -> String {
    format!(
        "{MOE_SPECULATION_BLOCKER_MARKER}: this install routes to 128 experts, and this \
         port has no MoE drafter: the mtp.* heads some conversions ship (the Qwen4 oQ \
         -mtp repos) are full MoE layers it does not run. The batched routed verify \
         itself runs, so the gap is the head, not a missing kernel"
    )
}

// The vision one, interpolating its marker for `moe()`'s reason: the marker
// is the shared prefix the guards match on, and a hand-copied sentence here
// is how a message and its guards drift apart.
fn vision() -> String {
    format!(
        "{VISION_SPECULATION_BLOCKER_MARKER}: this runner has a vision tower, and the \
         batched verify embeds every row from the token table and rotates at the raw \
         position, so a speculative round past an image would attend and rotate by \
         the wrong values; run text-only or disable speculation (docs/VISION.md)"
    )
}

/// A vision-active engine blocker routes exactly like every other blocker:
/// hard fail under a named block, warn-and-disable under `auto`. The string
/// is what the real blockers now produce, so this pins the ROUTING of the
/// vision reason without an install that combines a tower and a drafter --
/// which is exactly why the blocker arm exists rather than a vision-aware
/// verify pass no artifact could test.
#[test]
fn a_vision_blocker_fails_hard_under_a_named_block_and_warns_under_auto() {
    let err = resolve_speculation(
        Speculation::Block(2),
        SpeculativeDrafter::Mtp,
        Some(vision()),
        true,
        3,
    )
    .expect_err("a named block on a vision-active runner must fail");
    assert!(
        err.contains(VISION_SPECULATION_BLOCKER_MARKER),
        "got: {err}"
    );

    let plan = resolve_speculation(
        Speculation::Auto,
        SpeculativeDrafter::Mtp,
        Some(vision()),
        true,
        3,
    )
    .expect("auto degrades to disabled rather than failing");
    match plan {
        SpeculationPlan::Disabled {
            reason: Some(reason),
        } => assert!(
            reason.contains(VISION_SPECULATION_BLOCKER_MARKER),
            "got: {reason}"
        ),
        other => panic!("expected disabled-with-reason, got {other:?}"),
    }
}

#[test]
fn a_named_block_fails_hard_when_it_cannot_be_served() {
    // No head. The caller named a block, so this is an ERROR: they are
    // measuring or have chosen deliberately, and a run that quietly did not
    // speculate would be recorded as the speculative number.
    let err = resolve_speculation(
        Speculation::Block(2),
        SpeculativeDrafter::Mtp,
        Some(NO_HEAD.to_string()),
        true,
        3,
    )
    .expect_err("a named block on a headless install must fail");
    assert!(err.contains("no multi-token-prediction head"), "got: {err}");

    // Sampled under the BLOCK drafter. Still refused rather than downgraded:
    // DFlash2's selection has no distribution to ratio against, so exact
    // rejection sampling is undefined for it (the step drafter serves any
    // temperature now, so the refusal is keyed on the drafter kind).
    let err = resolve_speculation(
        Speculation::Block(2),
        SpeculativeDrafter::Dflash,
        None,
        false,
        3,
    )
    .expect_err("a named block on a sampled block-drafter run must fail");
    assert!(err.contains("not a distribution"), "got: {err}");

    // Sampled under the STEP drafter is SERVED now (rejection sampling), so
    // this arm must not refuse -- asserting the flip explicitly, because a
    // refusal that forgot which drafter it was about would silently send
    // every sampled request back to the sequential loop.
    let plan = resolve_speculation(
        Speculation::Block(2),
        SpeculativeDrafter::Mtp,
        None,
        false,
        3,
    )
    .expect("the step drafter serves sampled runs");
    assert_eq!(plan, SpeculationPlan::Enabled { block: 2 });
}

#[test]
fn auto_warns_and_continues_where_a_named_block_fails() {
    let cases = [
        (Some(NO_HEAD.to_string()), true, SpeculativeDrafter::Mtp),
        (
            Some(NOT_BATCHED_DTYPE.to_string()),
            true,
            SpeculativeDrafter::Mtp,
        ),
        (Some(moe()), false, SpeculativeDrafter::Mtp),
        // Sampled + BLOCK drafter: auto declines with the same reason a
        // named block fails on. The sampled + MTP case moved OUT of this
        // table when rejection sampling landed -- it is Enabled now.
        (None, false, SpeculativeDrafter::Dflash),
    ];
    for (blocker, deterministic, drafter) in cases {
        let plan = resolve_speculation(Speculation::Auto, drafter, blocker, deterministic, 3)
            .expect("auto never fails; it declines");
        match plan {
            SpeculationPlan::Disabled { reason: Some(_) } => {}
            other => panic!("auto must warn and continue, got {other:?}"),
        }
    }
}

#[test]
fn auto_speculates_when_the_install_and_the_settings_allow_it() {
    let plan = resolve_speculation(Speculation::Auto, SpeculativeDrafter::Mtp, None, true, 3)
        .expect("serviceable");
    assert_eq!(
        plan,
        SpeculationPlan::Enabled {
            block: DEFAULT_SPECULATION_BLOCK
        }
    );
}

#[test]
fn off_is_silent_even_where_speculation_would_have_worked() {
    // No warning: the caller asked for off and got off. A warning here would
    // train people to ignore the one that matters.
    //
    // THE UNSERVICEABLE CASES ARE THE DISCRIMINATING ONES. With a head present
    // and a deterministic run there is no reason to leak in the first place,
    // so a fixture built only from that combination passes against an `Off`
    // arm that forwards whatever reason it was handed.
    for (blocker, deterministic) in [
        (None, true),
        (Some(NO_HEAD.to_string()), true),
        (None, false),
        (Some(NOT_BATCHED_DTYPE.to_string()), false),
    ] {
        let plan = resolve_speculation(
            Speculation::Off,
            SpeculativeDrafter::Mtp,
            blocker.clone(),
            deterministic,
            3,
        )
        .expect("off never fails");
        assert_eq!(
            plan,
            SpeculationPlan::Disabled { reason: None },
            "off must stay silent at blocker={blocker:?} deterministic={deterministic}"
        );
    }
}

#[test]
fn a_named_block_is_honoured_rather_than_replaced_by_the_default() {
    let plan = resolve_speculation(
        Speculation::Block(7),
        SpeculativeDrafter::Mtp,
        None,
        true,
        3,
    )
    .expect("serviceable");
    assert_eq!(plan, SpeculationPlan::Enabled { block: 7 });
}

/// **THE `note` ARM PINS `MtpDraftPolicy::Off`, AND THAT IS NOT COSMETIC.**
/// A DFlash2-only install under `auto` must OPEN successfully so
/// `resolve_speculation` can refuse with the note that names the flag;
/// without this arm the open itself fails, telling someone holding a working
/// drafter to go and download a different one.
///
/// This is the one decision in this module that had no test at all while it
/// lived in the CLI -- `draft_policies` was an inline `match` inside
/// `open_session`, reachable only with a 14 GB install in hand.
#[test]
fn a_noted_dflash_install_opens_with_both_drafters_off() {
    use crate::families::qwen::{DflashDraftPolicy, MtpDraftPolicy};

    let noted = DrafterChoice {
        drafter: SpeculativeDrafter::Mtp,
        // A dflash-only install: no head, which is ALSO what the headless arm
        // keys on. The two conditions agree here and part company below,
        // which is why the plain contrast case sets `Some(true)`.
        install_has_mtp_head: Some(false),
        install_has_dflash: Some(true),
        note: Some("carries a DFlash2 drafter".to_string()),
    };
    for asked in [Speculation::Auto, Speculation::Block(2)] {
        let policies = super::draft_policies(&noted, asked);
        assert_eq!(
            policies.mtp,
            MtpDraftPolicy::Off,
            "a noted install must not ask the open for a head it has not got"
        );
    }

    // The contrast that makes the arm above discriminating: the SAME drafter
    // with no note does ask for the head, so a mutation deleting the note
    // clause changes this pair rather than nothing.
    //
    // It has to carry a HEAD (`Some(true)`) to be that contrast now. With
    // `Some(false)` the headless arm would produce `Off` too and the pair
    // would pass with the note clause deleted -- the fixture-must-discriminate
    // rule (AGENTS.md Gotchas 48, 50, 51) applying to a second condition on
    // the same match.
    let plain = DrafterChoice {
        drafter: SpeculativeDrafter::Mtp,
        install_has_mtp_head: Some(true),
        install_has_dflash: Some(false),
        note: None,
    };
    assert_eq!(
        super::draft_policies(&plain, Speculation::Block(2)).mtp,
        MtpDraftPolicy::Fixed(2)
    );
    assert_eq!(
        super::draft_policies(&plain, Speculation::Auto).mtp,
        MtpDraftPolicy::Auto
    );

    // And the DFlash2 arm pins the MTP head off in every case, so an install
    // carrying both never opens both drafters' state.
    let dflash = DrafterChoice {
        drafter: SpeculativeDrafter::Dflash,
        install_has_mtp_head: Some(false),
        // `Some(true)`, or the DFlash2 headless arm turns this into `Off` and
        // the case stops testing what it is named for. A drafter asked for by
        // name on an install that HAS it is the enabled path.
        install_has_dflash: Some(true),
        note: None,
    };
    let policies = super::draft_policies(&dflash, Speculation::Block(4));
    assert_eq!(policies.mtp, MtpDraftPolicy::Off);
    assert_eq!(policies.dflash, DflashDraftPolicy::Fixed(4));
}

/// **A NAMED BLOCK ON A HEADLESS INSTALL MUST NOT ASK THE OPEN FOR A HEAD,
/// or the open fails first and names the wrong obstacle.**
///
/// Measured 2026-08-21 on the real `ornith35b` install: `--speculative 2`
/// reached `MtpDraftPolicy::Fixed`, failed at open, and reported "carries no
/// multi-token-prediction head ... stream an install that adds the official
/// checkpoint's last shard" -- sending a caller after a 4.4 GB shard that
/// cannot help: that install routes to 256 experts, and no published MoE
/// conversion of this architecture carries an ingestible drafter, so no shard
/// of any checkpoint helps. `auto` got the same install right on the same run,
/// which is what localised it: `auto` reaches `resolve_speculation` and a
/// named block did not.
///
/// This is the `note` arm's argument on a wider input, so the two conditions
/// are checked apart. The note covers a DFlash2-only install; this covers
/// every OTHER headless one, which is where nothing covered it.
#[test]
fn a_named_block_on_a_headless_install_lets_the_open_succeed() {
    use crate::families::qwen::MtpDraftPolicy;

    let headless = DrafterChoice {
        drafter: SpeculativeDrafter::Mtp,
        install_has_mtp_head: Some(false),
        install_has_dflash: Some(false),
        note: None,
    };
    assert_eq!(
        super::draft_policies(&headless, Speculation::Block(2)).mtp,
        MtpDraftPolicy::Off,
        "a block on a known-headless install must not be asked of the open"
    );
    // `Auto` is UNCHANGED and must stay so: `MtpDraftPolicy::Auto` already
    // builds a head iff one is present, so it never had this failure and
    // routing it through `Off` would lose nothing but say less.
    assert_eq!(
        super::draft_policies(&headless, Speculation::Auto).mtp,
        MtpDraftPolicy::Auto
    );

    // **AN UNREADABLE INDEX IS `None` AND STILL ASKS.** "There is no head"
    // and "nobody could look" license different things: a broken install has
    // to keep failing at open with the engine's own message rather than being
    // explained by a guess this module is not entitled to make. Folding
    // `None` into `Some(false)` would pass every assertion above and quietly
    // change that.
    let unknown = DrafterChoice {
        drafter: SpeculativeDrafter::Mtp,
        install_has_mtp_head: None,
        install_has_dflash: None,
        note: None,
    };
    assert_eq!(
        super::draft_policies(&unknown, Speculation::Block(2)).mtp,
        MtpDraftPolicy::Fixed(2)
    );
}

/// **THE SAME ARM ON THE OTHER DRAFTER, missing until 2026-08-22.**
///
/// The MTP path got its headless arm on 2026-08-21 and the DFlash2 path did
/// not, so `--speculative-drafter dflash --speculative 2` kept the exact
/// failure that fix was written to end. Measured on the real `ornith35b`
/// install: it failed at OPEN with `DflashState::build`'s "this install
/// carries none (dflash.fc.weight is not in the resident index); stream it
/// beside the trunk", which on a MoE checkpoint is advice no artifact can
/// satisfy -- the published DFlash2 drafter targets the DENSE half of this
/// architecture. `auto` reported the right thing on the same install in the
/// same run, which is what localised it, exactly as it had for MTP.
///
/// Pinned as a TRIPLE rather than a single assertion, because two of the three
/// are what stop the arm from being over-broad: `Auto` must not route through
/// `Off` (it already builds a drafter iff one is present), and an install that
/// HAS the drafter must still reach `Fixed`.
#[test]
fn a_named_block_on_a_drafterless_install_lets_the_open_succeed_for_dflash_too() {
    use crate::families::qwen::DflashDraftPolicy;

    let choice = |install_has_dflash| DrafterChoice {
        drafter: SpeculativeDrafter::Dflash,
        install_has_mtp_head: Some(false),
        install_has_dflash,
        note: None,
    };

    assert_eq!(
        super::draft_policies(&choice(Some(false)), Speculation::Block(2)).dflash,
        DflashDraftPolicy::Off,
        "a block on a known-drafterless install must not be asked of the open"
    );
    assert_eq!(
        super::draft_policies(&choice(Some(false)), Speculation::Auto).dflash,
        DflashDraftPolicy::Auto,
        "`Auto` never had this failure and must be left alone"
    );
    assert_eq!(
        super::draft_policies(&choice(Some(true)), Speculation::Block(2)).dflash,
        DflashDraftPolicy::Fixed(2),
        "an install that carries the drafter must still enable it"
    );
    // `None` is an unreadable index and keeps asking, for the MTP arm's
    // reason: a broken install has to fail at open with the engine's own
    // message rather than be explained by a guess.
    assert_eq!(
        super::draft_policies(&choice(None), Speculation::Block(2)).dflash,
        DflashDraftPolicy::Fixed(2)
    );
}

/// The other half of the same fix: the routing above is only worth anything
/// if what it reaches names the ARCHITECTURAL obstacle ahead of the missing
/// head, which `speculation_blocker` has always done and nothing reached.
///
/// Pinned as a pair, because the MoE case is the one that was wrong and the
/// dense case is the one that must not change: on a dense headless install
/// the head really is the obstacle and the shard really would fix it, so that
/// message is correct and stays word for word.
#[test]
fn a_headless_moe_install_is_refused_for_its_architecture_not_its_head() {
    let moe = resolve_speculation(
        Speculation::Block(2),
        SpeculativeDrafter::Mtp,
        Some(moe()),
        true,
        3,
    )
    .expect_err("a named block on a MoE install must fail");
    assert!(
        moe.contains(MOE_SPECULATION_BLOCKER_MARKER) && moe.contains("128 experts"),
        "a MoE install must be refused for its architecture, got: {moe}"
    );
    // NOT because the head is irrelevant -- an absent drafter IS the whole
    // obstacle now -- but because naming THIS install's missing head reads as
    // an instruction to go and fetch one, and on a MoE checkpoint of this
    // architecture there is none to fetch.
    assert!(
        !moe.contains("multi-token-prediction head"),
        "no checkpoint helps here, so the head must not be named: {moe}"
    );

    // The contrast: dense and headless, where naming the head is right.
    let dense = resolve_speculation(
        Speculation::Block(2),
        SpeculativeDrafter::Mtp,
        Some(NO_HEAD.to_string()),
        true,
        3,
    )
    .expect_err("a named block on a headless install must fail");
    assert!(
        dense.contains("multi-token-prediction head"),
        "got: {dense}"
    );
    // The fixture keeps the POINTER, and this line pins the fixture rather
    // than the engine -- read the header above `NO_HEAD`: this module forwards
    // whatever string it is handed and never calls `speculation_blocker`, so
    // nothing here can see that function's text change. Measured, not assumed:
    // deleting the pointer from the real arm leaves this whole module green.
    // The guard that CAN see it is
    // `a_dense_int4_install_without_a_head_is_told_which_artifact_would_fix_it`
    // in `tests/real_forward_qwen35_mtp.rs`, which opens a dense INT4 headless
    // install and asks the engine. What this line is worth is keeping the
    // fixture an honest copy, so a reader of the routing cases is not shown a
    // sentence the engine stopped producing.
    assert!(
        dense.contains("last shard"),
        "the NO_HEAD fixture must stay a verbatim copy of the engine's arm: {dense}"
    );
}

#[test]
fn a_block_outside_allowed_range_is_refused() {
    for invalid in [0, 16, 100] {
        let err = resolve_speculation(
            Speculation::Block(invalid),
            SpeculativeDrafter::Mtp,
            None,
            true,
            3,
        )
        .expect_err("block outside allowed range must be refused");
        assert!(
            err.contains("outside allowed range"),
            "expected 'outside allowed range' in refusal, got: {err}"
        );
    }
}

/// Adaptive depth is a NAMED request, so it keeps the hard-fail half of the
/// contract, and the open must size the head at the cap.
#[test]
fn adaptive_is_enabled_at_its_cap_and_opens_the_head_at_the_cap() {
    let plan = resolve_speculation(
        Speculation::Adaptive(8),
        SpeculativeDrafter::Mtp,
        None,
        true,
        3,
    )
    .expect("a servable adaptive request");
    assert_eq!(plan, SpeculationPlan::Enabled { block: 8 });
    // Sampled runs are served by the step drafter, so adaptive is too.
    assert!(resolve_speculation(
        Speculation::Adaptive(8),
        SpeculativeDrafter::Mtp,
        None,
        false,
        3
    )
    .is_ok());

    let plain = DrafterChoice {
        drafter: SpeculativeDrafter::Mtp,
        install_has_mtp_head: Some(true),
        install_has_dflash: Some(false),
        note: None,
    };
    assert_eq!(
        super::draft_policies(&plain, Speculation::Adaptive(8)).mtp,
        crate::families::qwen::MtpDraftPolicy::Fixed(8)
    );
}

#[test]
fn an_unservable_adaptive_request_fails_with_the_reason() {
    let err = resolve_speculation(
        Speculation::Adaptive(8),
        SpeculativeDrafter::Mtp,
        Some("no head here".to_string()),
        true,
        3,
    )
    .expect_err("a named request the install cannot serve must fail");
    assert!(err.contains("no head here"), "{err}");
}

#[test]
fn adaptive_refuses_the_block_drafter_and_a_cap_with_no_room() {
    let err = resolve_speculation(
        Speculation::Adaptive(8),
        SpeculativeDrafter::Dflash,
        None,
        true,
        3,
    )
    .expect_err("the block drafter has no per-round depth to adapt");
    assert!(err.contains("DFlash2"), "{err}");

    for cap in [1, 2] {
        let err = resolve_speculation(
            Speculation::Adaptive(cap),
            SpeculativeDrafter::Mtp,
            None,
            true,
            3,
        )
        .expect_err("a cap at the floor is a fixed block");
        assert!(err.contains("fixed block"), "cap {cap}: {err}");
    }
    let err = resolve_speculation(
        Speculation::Adaptive(16),
        SpeculativeDrafter::Mtp,
        None,
        true,
        3,
    )
    .expect_err("above the verify row cap");
    assert!(err.contains("outside allowed range"), "{err}");
}

#[test]
fn adaptive_on_a_headless_install_does_not_ask_the_open_for_a_head() {
    let headless = DrafterChoice {
        drafter: SpeculativeDrafter::Mtp,
        install_has_mtp_head: Some(false),
        install_has_dflash: Some(false),
        note: None,
    };
    assert_eq!(
        super::draft_policies(&headless, Speculation::Adaptive(8)).mtp,
        crate::families::qwen::MtpDraftPolicy::Off
    );
}

/// Every way rate control can be on turns speculation off with a reason that
/// names it: the speculative loop has no pacer to honor any of them.
#[test]
fn active_rate_control_turns_speculation_off_and_says_why() {
    let paced =
        |rate: RateControl| match pace_speculation(SpeculationPlan::Enabled { block: 2 }, &rate) {
            SpeculationPlan::Disabled { reason: Some(why) } => why,
            other => panic!("expected a disabled plan with a reason, got {other:?}"),
        };
    let capped = paced(rate_control_for(PowerProfile::Performance, Some(30.0)));
    assert!(capped.contains("30 tok/s"), "{capped}");
    // Low Power Mode selects this one without any flag.
    let efficiency = paced(rate_control_for(PowerProfile::Efficiency, None));
    assert!(efficiency.contains("rate cap"), "{efficiency}");
    // `balanced` has no cap, only the probes.
    let balanced = paced(rate_control_for(PowerProfile::Balanced, None));
    assert!(balanced.contains("thermal and memory"), "{balanced}");
}

#[test]
fn an_uncapped_run_keeps_its_plan() {
    let rate = rate_control_for(PowerProfile::Performance, None);
    for plan in [
        SpeculationPlan::Enabled { block: 7 },
        SpeculationPlan::Disabled { reason: None },
    ] {
        assert_eq!(pace_speculation(plan.clone(), &rate), plan);
    }
}

/// `off` stays silent and an install's own blocker stays the reported reason:
/// lifting the cap would not make either of them speculate.
#[test]
fn a_cap_does_not_replace_the_reason_speculation_was_already_off() {
    let rate = rate_control_for(PowerProfile::Performance, Some(30.0));
    for reason in [None, Some("no head".to_string())] {
        let plan = SpeculationPlan::Disabled { reason };
        assert_eq!(pace_speculation(plan.clone(), &rate), plan);
    }
}

/// The open's window check has the install at hand, so it prices Inkling 2's
/// loop from the install's own sidecar rather than the Mini's constants.
#[test]
fn an_inkling2_open_prices_the_loop_its_sidecar_declares() {
    use model_io::inkling2_config::{Inkling2Config, INKLING2_CONFIG_FILE};
    let dir = std::env::temp_dir().join(format!("ts-ink-open-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let arch = model_io::known_architecture(model_io::ModelFamily::Inkling2Loop);
    let kv = || {
        super::resolve_open_context(
            model_io::MaxContext::Fixed(1 << 16),
            &dir,
            &arch,
            None,
            4096,
            0,
            model_io::CommittedBytes::default(),
            &model_io::LoadPolicy::default(),
            model_io::KvQuant::Off,
            model_io::ResolvedExpertResidency::Streamed,
            &super::DraftPolicies::off(),
        )
        .unwrap()
        .plan
        .kv_bytes
    };
    let mini = kv();
    let four = Inkling2Config {
        passes: 4,
        ..Inkling2Config::mini()
    };
    let text = serde_json::to_string(&four).unwrap();
    std::fs::write(dir.join(INKLING2_CONFIG_FILE), text).unwrap();
    // One more pass over 12 core layers: 2 full rings and 10 window rings.
    let window = 1024 + model_io::INKLING2_RING_SLACK_ROWS;
    assert_eq!(kv() - mini, 4096 * (2 * (1 << 16) + 10 * window));
    std::fs::remove_dir_all(&dir).ok();
}
