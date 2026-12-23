//! Which drafter an install carries, whether this run may use it, and the
//! [`DraftPolicies`] to open with.
//!
//! **THE POLICY LIVES HERE RATHER THAN IN A BINARY, because two front ends
//! need it and a second copy names the wrong cause the first time they
//! disagree.** It was `crates/cli/src/generate/speculation.rs`, a private
//! module of a crate with two binaries and no lib target
//! (`crates/cli/CLAUDE.md` Gotcha 9), so `turbospark-server` could not reach
//! a line of it -- and the server needs exactly these three decisions, in
//! exactly this order, for exactly the reason the CLI does: the drafter is
//! allocated at OPEN and there is one runner per process.
//!
//! The enums here are runtime-native and the parser crate keeps its own,
//! meeting in one mapping function per front end. That is the shape
//! `map_power_profile` and the `ExpertCacheSlots` mapping already use
//! (`crates/cli/CLAUDE.md` Gotchas 2 and 6): `crates/invocation` is pure and
//! may not read an install or a machine, and every decision below needs one
//! or the other.
//!
//! macOS-only, like `families` and for the same reason: `resolve_drafter`
//! reads a resident index and [`DraftPolicies`] names GPU state. The CLI's
//! whole `generate` module is already gated this way, so nothing portable
//! loses a capability.

use std::path::Path;

use crate::families::qwen::{
    install_has_dflash, install_has_mtp_head, DflashDraftPolicy, DraftPolicies, MtpDraftPolicy,
    MtpState,
};
use crate::power::RateControl;
use crate::speculative::DEFAULT_SPECULATION_BLOCK;

/// Whether and how far this run drafts ahead. The runtime-native mirror of
/// `invocation::Speculation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Speculation {
    /// Draft if the install can, warn and continue if it cannot.
    #[default]
    Auto,
    /// Never draft.
    Off,
    /// Draft this many tokens per round, or fail naming the reason.
    Block(u32),
    /// Draft between [`crate::AdaptiveDepth::DEFAULT_FLOOR`] and this cap,
    /// moving with the acceptance each round saw. Step drafter (MTP) only,
    /// and a named request like [`Speculation::Block`]: it fails rather than
    /// quietly running something else. `Auto` never picks it.
    Adaptive(u32),
}

/// Which drafter [`Speculation`] drives. The two are ALTERNATIVES
/// (`docs/MTP_SPECULATIVE.md`, `docs/DFLASH2.md`): the checkpoint's own MTP
/// head drafts a token at a time, the DFlash2 block-diffusion drafter
/// proposes a whole block in one pass. A third value is not a spectrum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpeculativeDrafter {
    /// Whichever drafter the INSTALL carries, read off its resident index.
    #[default]
    Auto,
    Mtp,
    Dflash,
    /// DFlash2 by name. [`Self::Dflash`] is the family's default block
    /// drafter, which on Inkling 2 is DSpark when the install has it.
    Dflash2,
}

impl SpeculativeDrafter {
    /// Whether this names a block drafter.
    pub fn is_block_drafter(self) -> bool {
        matches!(self, Self::Dflash | Self::Dflash2)
    }
}

/// What [`resolve_drafter`] decided: the drafter to open, and a NOTE for the
/// case where `auto` FOUND a drafter and deliberately did not enable it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DrafterChoice {
    pub drafter: SpeculativeDrafter,
    /// Whether the install carries an MTP head, as far as [`resolve_drafter`]
    /// could tell. `None` means it could not tell -- an unreadable index --
    /// and is deliberately NOT folded into `Some(false)`: "there is no head"
    /// and "nobody looked" license different things, and only the first one
    /// licenses [`draft_policies`] declining to ask the open for one.
    pub install_has_mtp_head: Option<bool>,
    /// The same question for the DFlash2 drafter, read in the same pass and
    /// carrying the same three-state meaning.
    ///
    /// **A SEPARATE FIELD RATHER THAN A DRAFTER-KEYED LOOKUP**, because
    /// [`resolve_drafter`] answers both regardless of which drafter it
    /// resolved: the note arm needs `mtp == Some(false) && dflash ==
    /// Some(true)` in one expression, and [`draft_policies`] then needs
    /// whichever one matches the drafter the caller actually named.
    pub install_has_dflash: Option<bool>,
    /// `Some` only for a DFlash2-carrying install under `auto`. Preferred
    /// over the engine's own blocker as the disabled reason, because that
    /// one would say "carries no multi-token-prediction head" -- true, and
    /// the wrong thing to tell someone holding a drafter this port can run.
    pub note: Option<String>,
}

/// What a front end decided about speculative decoding, resolved once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeculationPlan {
    Enabled {
        block: usize,
    },
    /// `reason` is `Some` when the caller might have expected otherwise, and
    /// `None` when they asked for `off` and got it.
    Disabled {
        reason: Option<String>,
    },
}

/// Which drafter an install actually carries, for
/// [`SpeculativeDrafter::Auto`].
///
/// Reads the resident INDEX -- the leading index region of
/// `model_weights.bin`, kilobytes, not the weights -- and asks the same two
/// presence predicates `RealForwardRunner::open` asks. It is deliberately a
/// presence check and NOT a can-it-run check: whether the verify pass can
/// serve this install is `speculation_blocker`'s question, asked after the
/// open with the full architecture in hand, and answering it twice in two
/// places is how the two answers drift apart.
///
/// **DETECTION IS NOT ENABLEMENT, AND THAT SPLIT IS THE WHOLE POINT OF THIS
/// FUNCTION.** `auto` resolves to `Mtp` even on an install whose only
/// drafter is DFlash2, and returns a note naming the flag that would run it.
/// The measurement is why: through the shipped loop on the real install over
/// 600-token generations on an idle machine, DFlash2 at block 2 reads
/// **1.33x on code and 1.47x on math against 0.90x on PROSE**, and its own
/// power A/B reads 0.88x throughput at **+17.4% J/token** on the protocol's
/// prose case (`docs/DFLASH2.md`). So a default that switched it on would
/// make one common workload slower AND hungrier without being asked. (Two
/// numbers, two captures: the 0.90x is the block sweep and the 0.88x the
/// `COOLING=max` energy arm. Do not merge them -- an earlier version of this
/// comment quoted 0.96x, which is neither; that is the PREFILL ratio from
/// the priming measurement.) The MTP head is the opposite case (1.44-1.66x)
/// and keeps its `auto`. Resolving to `Mtp` also means `open` allocates no DFlash2 state,
/// which is 213 MiB of peak footprint on the real 27B install -- measured,
/// as the gap between the two arms of the same protocol case.
///
/// An install with BOTH resolves to `Mtp`, which is what the default was
/// before `Auto` existed, so no run that worked changes. An install with
/// NEITHER also resolves to `Mtp` with no note, so the "no drafter" message
/// such a caller sees is the one they have always seen.
///
/// An unreadable index resolves to `Mtp` rather than failing: this function
/// picks a drafter, and `open` is entitled to be the one that refuses a
/// broken install.
///
/// **THE INDEX IS READ WHATEVER THE REQUEST, and that is not the same
/// question as which drafter to pick.** An explicit ask is still passed
/// through untouched -- naming a drafter is a promise the caller made to
/// themselves -- but `install_has_mtp_head` is recorded either way, because
/// [`draft_policies`] needs it to avoid asking the open for a head that is
/// not there, and a caller who named BOTH a drafter and a block is exactly
/// the one that used to get the wrong reason. It costs one read of the
/// resident index, which is kilobytes and which `open` is about to do again
/// regardless.
pub fn resolve_drafter(requested: SpeculativeDrafter, model_dir: &Path) -> DrafterChoice {
    let index = model_io::load_resident_index(&model_dir.join("model_weights.bin")).ok();
    let install_has_mtp_head = index.as_ref().map(install_has_mtp_head);
    // An Inkling 2 install's block drafter (DSpark or DFlash2) sits beside
    // it rather than in its index (`families/inkling2/dspark.rs`).
    let install_has_dflash = index.as_ref().map(|ix| {
        install_has_dflash(ix) || crate::families::inkling2::inkling2_drafter_offered(model_dir)
    });
    let plain = |drafter| DrafterChoice {
        drafter,
        install_has_mtp_head,
        install_has_dflash,
        note: None,
    };
    if requested != SpeculativeDrafter::Auto {
        return plain(requested);
    }
    if index.is_none() {
        return plain(SpeculativeDrafter::Mtp);
    }
    if install_has_mtp_head == Some(false) && install_has_dflash == Some(true) {
        return DrafterChoice {
            drafter: SpeculativeDrafter::Mtp,
            install_has_mtp_head,
            install_has_dflash,
            note: Some(
                // NAMES BOTH SPELLINGS, because there are three front ends
                // and one of them has no command line: a GUI driving
                // `crates/ffi` reads this note verbatim, and telling it to
                // pass a flag it cannot pass is an instruction it cannot
                // follow. The CLI and the server share the flag; the C ABI
                // takes the same choice as an option key.
                "this install carries a block drafter, which auto leaves OFF: measured on \
                 Qwen DFlash2, 0.90x throughput on prose against 1.33-1.47x on code and math, and \
                 +17.4% J/token, so it is opt-in. Select the dflash drafter to use it \
                 (--speculative-drafter dflash, or speculativeDrafter \"dflash\" on the \
                 C ABI)"
                    .to_string(),
            ),
        };
    }
    plain(SpeculativeDrafter::Mtp)
}

/// The [`DraftPolicies`] to open a runner with, given the resolved drafter
/// and what the caller asked for.
///
/// **THE DRAFTER THE FLAG NAMED OWNS THE REQUEST, and the other is pinned
/// OFF**, so a dflash-carrying install never silently opens BOTH drafters'
/// state.
///
/// The `note` arm is the subtle one and it is load-bearing. A NOTE MEANS THE
/// DECISION IS ALREADY MADE, so do not ask the open for a head we know is not
/// there. Without it, `--speculative 2` on a DFlash2-only install fails at
/// OPEN with `MtpDraftPolicy::Fixed`'s message -- "this install carries no
/// multi-token-prediction head ... stream an install that adds the official
/// checkpoint's last shard" -- which sends someone who is holding a working
/// drafter off to download a different one. `Off` lets the open succeed so
/// [`resolve_speculation`] can refuse with the note, which names the flag.
///
/// **THE HEADLESS ARM EXISTS ON BOTH DRAFTERS, and each asks about its own.**
/// The MTP branch declines to ask the open for a head when
/// `install_has_mtp_head == Some(false)`; the DFlash2 branch does the same on
/// `install_has_dflash`. The second was missing until 2026-08-22, so
/// `--speculative-drafter dflash --speculative 2` on the real `ornith35b`
/// failed at OPEN with `DflashState::build`'s "this install carries none ...
/// stream it beside the trunk", which on a MoE checkpoint is a wild goose
/// chase: the published DFlash2 drafter targets the DENSE half of this
/// architecture, so no artifact satisfies that instruction. `auto` reported
/// the right thing on the same install in the same run, exactly as it had for
/// the MTP path, and for exactly the same reason: `auto` reaches
/// [`resolve_speculation`] and a named block did not.
///
/// **THE HEADLESS ARM IS THE `note` ARM'S ARGUMENT ON A WIDER INPUT, and the
/// two are deliberately not collapsed into one condition.** The `note` arm
/// asks "has the decision already been made"; the headless arm asks "is there
/// a drafter to ask the open for at all". They agree on a DFlash2-only install
/// and part company on every other headless one -- which is exactly where this
/// was wrong. Measured 2026-08-21 on the real `ornith35b` install: `--speculative
/// 2` reached `MtpDraftPolicy::Fixed`, failed at OPEN with "carries no
/// multi-token-prediction head ... stream an install that adds the official
/// checkpoint's last shard", and so sent a caller after a 4.4 GB shard that
/// CANNOT help -- that install routes to 256 experts, and no published MoE
/// conversion of this architecture carries an ingestible drafter, so no shard
/// of any checkpoint changes the answer. `auto` got the same install
/// right, because `auto` reaches [`resolve_speculation`] and a named block
/// did not. `speculation_blocker` has always reported the ARCHITECTURAL
/// obstacle ahead of the missing head (`crates/runtime/CLAUDE.md` Gotcha 16);
/// it was simply never reached, because the open failed first. `Off` lets the
/// open succeed so it is.
///
/// **The hard fail is UNCHANGED.** `resolve_speculation` still returns `Err`
/// for a named block it cannot serve -- a caller who named a block is
/// measuring, and a run that quietly did not speculate is the number that
/// ends up in a table. Only the reason improves, and on a DENSE headless
/// install it is the SAME sentence as before, because that is what
/// `speculation_blocker` returns once its architectural checks pass.
pub fn draft_policies(choice: &DrafterChoice, speculation: Speculation) -> DraftPolicies {
    match choice.drafter {
        SpeculativeDrafter::Mtp => DraftPolicies::mtp(match speculation {
            Speculation::Off => MtpDraftPolicy::Off,
            _ if choice.note.is_some() => MtpDraftPolicy::Off,
            Speculation::Auto => MtpDraftPolicy::Auto,
            // `Some(false)` and never a bare falsy test: an index nobody
            // could read is `None`, and that has to keep asking for the head
            // so a broken install still fails at open with the engine's own
            // message rather than being explained by a guess.
            Speculation::Block(_) | Speculation::Adaptive(_)
                if choice.install_has_mtp_head == Some(false) =>
            {
                MtpDraftPolicy::Off
            }
            // The head is opened at the CAP: the state is sized by the
            // deepest round it may be asked to serve.
            Speculation::Block(n) | Speculation::Adaptive(n) => MtpDraftPolicy::Fixed(n as usize),
        }),
        // `Auto` is resolved by `resolve_drafter` before this is called and
        // cannot reach here; it shares the DFlash2 arm if it ever does.
        SpeculativeDrafter::Auto | SpeculativeDrafter::Dflash | SpeculativeDrafter::Dflash2 => {
            DraftPolicies {
                mtp: MtpDraftPolicy::Off,
                dflash: match speculation {
                    Speculation::Off => DflashDraftPolicy::Off,
                    Speculation::Auto => DflashDraftPolicy::Auto,
                    // Adaptive depth is the step drafter's. Opening nothing lets
                    // the open succeed so `resolve_speculation` can refuse by
                    // name, as it does for a named block the install cannot serve.
                    Speculation::Adaptive(_) => DflashDraftPolicy::Off,
                    // The MTP arm's headless guard, on the drafter it is missing
                    // from. `Some(false)` and never a bare falsy test, for that
                    // arm's reason: `None` is an unreadable index and has to keep
                    // failing at open with the engine's own message.
                    Speculation::Block(_) if choice.install_has_dflash == Some(false) => {
                        DflashDraftPolicy::Off
                    }
                    Speculation::Block(n) if choice.drafter == SpeculativeDrafter::Dflash2 => {
                        DflashDraftPolicy::Dflash2(n as usize)
                    }
                    Speculation::Block(n) => DflashDraftPolicy::Fixed(n as usize),
                },
            }
        }
    }
}

/// Decides speculation from the request and what the install turned out to
/// be. Pure, so the hard-fail/warn split is testable without a 14 GB model.
///
/// **THE TWO OUTCOMES DIFFER BY WHO ASKED.** A named block is a promise the
/// caller made to themselves -- they are measuring, or they have read
/// `docs/MTP.md` and chosen 2 -- so failing to keep it is an ERROR carrying
/// the reason. `auto` asked for "speculate if you can", so the same condition
/// is a warning and the run continues. Silently doing neither is what the
/// engine did before the head was detected at all.
///
/// The sampled case is refused only for the BLOCK drafter: the step drafter
/// serves any temperature through exact rejection sampling
/// (`crates/runtime/src/speculative.rs`, ROADMAP P1 item 4), while DFlash2's
/// selection is a greedy structured search with no q(x) to ratio against.
/// A named block on a sampled run under the block drafter is still a
/// hard fail rather than a quiet downgrade, for the reason it always was.
///
/// `dflash_block` is what `auto` serves with the DFlash2 drafter:
/// `RealForwardRunner::dflash_serving_block` of the opened runner.
pub fn resolve_speculation(
    requested: Speculation,
    drafter: SpeculativeDrafter,
    engine_blocker: Option<String>,
    deterministic: bool,
    dflash_block: usize,
) -> Result<SpeculationPlan, String> {
    let unavailable = if let Some(blocker) = engine_blocker {
        Some(blocker)
    } else if !deterministic && drafter.is_block_drafter() {
        Some(
            "sampled speculation cannot be served by the block drafter: DFlash2's \
             selection is a greedy structured search, not a distribution, so exact \
             rejection sampling has no q(x) to ratio against; use the mtp drafter or \
             temperature 0"
                .to_string(),
        )
    } else {
        None
    };

    // `auto` resolves to the drafter's own default block: the MTP head's
    // measured optimum is 2 (`docs/MTP.md`), and DFlash2's depends on the
    // trunk and the tile, so the caller passes what the runner opened
    // (`RealForwardRunner::dflash_serving_block`).
    let auto_block = match drafter {
        SpeculativeDrafter::Dflash | SpeculativeDrafter::Dflash2 => dflash_block,
        _ => DEFAULT_SPECULATION_BLOCK,
    };

    match (requested, unavailable) {
        (Speculation::Off, _) => Ok(SpeculationPlan::Disabled { reason: None }),
        (Speculation::Auto, Some(reason)) => Ok(SpeculationPlan::Disabled {
            reason: Some(reason),
        }),
        (Speculation::Auto, None) => Ok(SpeculationPlan::Enabled { block: auto_block }),
        (Speculation::Block(_) | Speculation::Adaptive(_), Some(reason)) => Err(format!(
            "--speculative was asked for but cannot be served: {reason}"
        )),
        (Speculation::Adaptive(_), None) if drafter.is_block_drafter() => Err(
            "--speculative was asked for but cannot be served: adaptive depth moves the round \
             size of the step drafter; the DFlash2 block drafter proposes a fixed block"
                .to_string(),
        ),
        (Speculation::Adaptive(n), None) if n < foundation::runtime_config::MIN_ADAPTIVE_CAP => {
            Err(format!(
                "--speculative was asked for but cannot be served: adaptive cap {n} is below \
                 {}, which would be a fixed block with extra steps",
                foundation::runtime_config::MIN_ADAPTIVE_CAP
            ))
        }
        (Speculation::Block(n) | Speculation::Adaptive(n), None) => {
            if !foundation::runtime_config::ALLOWED_SPECULATION_BLOCKS.contains(&n) {
                return Err(format!(
                    "--speculative was asked for but cannot be served: block {n} is outside allowed range {:?}",
                    foundation::runtime_config::ALLOWED_SPECULATION_BLOCKS
                ));
            }
            Ok(SpeculationPlan::Enabled { block: n as usize })
        }
    }
}

/// Turns an enabled plan off when the process has rate control.
///
/// The speculative loop has no pacer: it commits whole rounds and never polls
/// thermal or memory pressure, so running it would ignore the cap. The C ABI
/// makes the same choice per turn (`turn_block` in
/// `crates/ffi/src/generate/mod.rs`).
///
/// A named block is turned off too, not refused. Low Power Mode alone selects
/// a capped profile, so refusing would make the same command line fail to open
/// on battery. Callers print the reason at startup.
pub fn pace_speculation(plan: SpeculationPlan, rate: &RateControl) -> SpeculationPlan {
    if !rate.is_active() || !matches!(plan, SpeculationPlan::Enabled { .. }) {
        return plan;
    }
    let active = match rate.max_tokens_per_sec {
        Some(cap) => format!("the {cap} tok/s rate cap"),
        None => "the power profile's thermal and memory stepping".to_string(),
    };
    SpeculationPlan::Disabled {
        reason: Some(format!(
            "{active} is active and the speculative loop cannot pace itself; use \
             --power-profile performance without --max-tokens-per-sec to speculate"
        )),
    }
}

/// Why a session opened on this install with default options (`auto`
/// speculation, `auto` drafter) would NOT speculate, or `None` if it would.
///
/// The same three decisions a front end's open makes (`resolve_drafter`, the
/// engine blocker, `resolve_speculation`), read from the resident index
/// alone: kilobytes, no weights, no GPU. It exists so a host can label an
/// install by what the engine will do rather than by its name. `arch` is the
/// manifest's (`repack::peek_manifest_arch`); open checks the arch again
/// after attaching a vision sidecar, which this does not model.
pub fn install_speculation_blocker(
    model_dir: &Path,
    arch: &model_io::ArchConfig,
) -> Option<String> {
    let index = match model_io::load_resident_index(&model_dir.join("model_weights.bin")) {
        Ok(index) => index,
        Err(e) => return Some(format!("the resident index could not be read: {e}")),
    };
    // qwen4_exp has its own head and its own rule: `auto` builds the head at
    // depth 2 when the install carries one and the open can serve it
    // (`families/qwen4/mtp.rs`, user decision 2026-12-09). The qwen35 arms
    // below would blame the MoE trunk, which is the wrong reason here.
    if arch.family == model_io::ModelFamily::Qwen4Exp {
        return qwen4_install_blocker(&index, arch, model_dir);
    }
    // Its head is opt-in, whatever the install carries.
    if arch.family == model_io::ModelFamily::MistralLarge5 {
        return crate::families::mistral5::closed_head_blocker(&index);
    }
    let choice = resolve_drafter(SpeculativeDrafter::Auto, model_dir);
    // `auto` only ever resolves to the MTP drafter (a DFlash2-only install
    // gets MTP plus a note saying DFlash2 is opt-in), so the MTP blocker is
    // the one open would consult.
    debug_assert_eq!(choice.drafter, SpeculativeDrafter::Mtp);
    let blocker = choice
        .note
        .clone()
        .or_else(|| MtpState::speculation_blocker(&index, arch, install_has_mtp_head(&index)));
    // The MTP drafter, so the DFlash2 block is not read.
    let unread = crate::families::qwen::DFLASH_SERVING_BLOCK;
    match resolve_speculation(Speculation::Auto, choice.drafter, blocker, true, unread) {
        Ok(SpeculationPlan::Enabled { .. }) => None,
        Ok(SpeculationPlan::Disabled { reason }) => {
            Some(reason.unwrap_or_else(|| "speculation resolved to off".to_string()))
        }
        Err(e) => Some(e),
    }
}

/// Why a default-options session on a qwen4_exp install would not
/// speculate, or `None` when `auto` opens the head (depth 2, by user
/// decision, docs/QWEN4_EXP.md 2026-12-09). The same checks the open's
/// `Auto` makes before building it, from the install alone: a vision tower,
/// the expert residency a default open resolves, and the head's expert
/// layout. Not modeled: a window the head does not fit beside (the window is
/// the host's choice; `resolve_open_context` drops the head there).
fn qwen4_install_blocker(
    index: &model_io::ResidentIndex,
    arch: &model_io::ArchConfig,
    model_dir: &Path,
) -> Option<String> {
    // The vision arm first, for the reason it is first in
    // `MtpState::speculation_blocker`: a named depth would still be refused.
    if arch.vision.is_active() {
        if let Some(vision) = MtpState::speculation_blocker(index, arch, true) {
            return Some(vision);
        }
    }
    if !install_has_mtp_head(index) {
        return Some(crate::families::qwen4::QWEN4_HEADLESS_BLOCKER.to_string());
    }
    if let Some(why) = qwen4_auto_residency_blocker(model_dir, arch, None) {
        return Some(why);
    }
    if model_io::qwen4_mtp_head_expert_stride(model_dir).is_none() {
        return Some(QWEN4_HEAD_LAYOUT_BLOCKER.to_string());
    }
    None
}

/// A head in the resident index whose expert layout (`packed_experts/
/// layout.json`'s one `mtpLayers` entry) cannot be read: the open could not
/// attach it, so `auto` leaves it closed.
const QWEN4_HEAD_LAYOUT_BLOCKER: &str =
    "auto left the qwen4_exp multi-token-prediction head closed: the install's \
     packed_experts/layout.json carries no single readable mtpLayers entry for it \
     (re-run `turbospark-model graft-mtp`, docs/QWEN4_EXP.md)";

/// Why `auto` leaves a present qwen4_exp head closed for residency: the head
/// streams its experts. `resolved` is the open's resolved residency when the
/// caller has it; `None` resolves what a default (`auto`) open would.
fn qwen4_auto_residency_blocker(
    model_dir: &Path,
    arch: &model_io::ArchConfig,
    resolved: Option<model_io::ResolvedExpertResidency>,
) -> Option<String> {
    let resolved = match resolved {
        Some(r) => r,
        None => match crate::resolve_expert_residency_for_install(
            model_dir,
            arch.family,
            model_io::ExpertResidency::Auto,
            crate::physical_memory(),
        ) {
            Ok(r) => r,
            Err(e) => return Some(e),
        },
    };
    crate::families::qwen4::qwen4_auto_residency_blocker(resolved)
}

/// A context window resolved for an open, with the drafter that open builds
/// counted when it allocates past the trunk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenContextPlan {
    /// `kv_bytes` includes the qwen4_exp MTP head's KV and QSA rows when
    /// [`Self::mtp`] is `Some`.
    pub plan: model_io::ContextPlan,
    /// The commitment every later budget of this open must read: the trunk's,
    /// plus the drafter's fixed terms when [`Self::mtp`] is `Some`.
    pub committed: model_io::CommittedBytes,
    /// The qwen4_exp MTP drafter's bytes at `plan.resolved`; `None` when this
    /// open builds no such head.
    pub mtp: Option<model_io::Qwen4MtpBytes>,
    /// The policies the open must be called with: the caller's, except that
    /// an `auto` qwen4_exp head this check declined is `MtpDraftPolicy::Off`,
    /// so the open does not build what was not counted.
    pub policies: DraftPolicies,
    /// Why `auto` left a present qwen4_exp head closed, when it did. A front
    /// end reports it as the speculation reason, ahead of the runner's own
    /// blocker (which cannot know the head was dropped for the window).
    pub mtp_declined: Option<String>,
}

/// [`model_io::resolve_max_context_with`] for an open with `policies`.
///
/// A qwen4_exp open that names an MTP depth (`MtpDraftPolicy::Fixed`) is
/// resolved by [`model_io::resolve_max_context_with_qwen4_mtp`]: the head's
/// KV, QSA, scratch, expert slots, verify scratch and per-row verify state
/// are counted, so `Auto` shrinks to hold them and a named window that no
/// longer fits is refused naming the drafter.
///
/// A qwen4_exp open under `MtpDraftPolicy::Auto` (no depth named, the
/// default) builds the head at [`MtpDraftPolicy::AUTO_DEPTH`] when the
/// install carries one, by user decision (docs/QWEN4_EXP.md, 2026-12-09),
/// and is counted at that depth here. **Auto never refuses and never moves
/// the window for the head; it drops the head instead.** The window is
/// resolved trunk-only first, exactly as before (the caller's number, or the
/// trunk's own `auto` window), and the head is then counted at that same
/// window under the same refusal rules a named window gets (the guard's
/// `available` line and a custom cap). If it fits, the head is kept and the
/// plan carries its bytes; if not, or if the head cannot be served at all
/// (a vision tower, `residency` other than streamed, no readable `mtpLayers`
/// entry), the open is plain at the trunk-only plan, `policies.mtp` comes
/// back `Off` and [`OpenContextPlan::mtp_declined`] says why. Why the head
/// yields rather than the window: the window is what the user sees and
/// sizes prompts against, and the drafter is an optional speed-up, so
/// trading context for it unasked (or refusing an open the trunk alone can
/// serve) would make the default worse than plain decode for the one thing
/// the user did choose. Under `--max-context auto` the head is therefore
/// paid from the headroom between the guard's auto share and its refusal
/// line, never from the window.
///
/// Every other open (other families, `Off`, a headless install) takes the
/// trunk-only resolver with the same arguments it always had.
#[allow(clippy::too_many_arguments)]
pub fn resolve_open_context(
    request: model_io::MaxContext,
    model_dir: &Path,
    arch: &model_io::ArchConfig,
    trained: Option<u32>,
    default_context: u32,
    physical: u64,
    committed: model_io::CommittedBytes,
    policy: &model_io::LoadPolicy,
    quant: model_io::KvQuant,
    residency: model_io::ResolvedExpertResidency,
    policies: &DraftPolicies,
) -> Result<OpenContextPlan, model_io::ContextRefused> {
    let trunk = |request| {
        model_io::resolve_max_context_for_install(
            request,
            model_dir,
            arch,
            trained,
            default_context,
            physical,
            committed,
            policy,
            quant,
        )
    };
    let plain = |plan| OpenContextPlan {
        plan,
        committed,
        mtp: None,
        policies: *policies,
        mtp_declined: None,
    };
    let with_head = |request, mtp| {
        model_io::resolve_max_context_with_qwen4_mtp(
            request,
            arch,
            trained,
            default_context,
            physical,
            committed,
            policy,
            quant,
            mtp,
        )
    };
    match policies.mtp {
        MtpDraftPolicy::Fixed(depth) => {
            match model_io::qwen4_mtp_request_for_install(model_dir, arch, depth, &committed) {
                Some(mtp) => {
                    let resolved = with_head(request, mtp)?;
                    Ok(OpenContextPlan {
                        plan: resolved.plan,
                        committed: resolved.committed,
                        mtp: Some(resolved.mtp),
                        policies: *policies,
                        mtp_declined: None,
                    })
                }
                None => trunk(request).map(plain),
            }
        }
        MtpDraftPolicy::Auto if arch.family == model_io::ModelFamily::Qwen4Exp => {
            let base = trunk(request)?;
            let declined = |why: String| OpenContextPlan {
                policies: DraftPolicies {
                    mtp: MtpDraftPolicy::Off,
                    ..*policies
                },
                mtp_declined: Some(why),
                ..plain(base.clone())
            };
            // Headless, or an index nobody could read: nothing to count and
            // nothing to decline. The open's own `Auto` builds nothing on
            // such an install and its blocker names the missing head.
            let index = model_io::load_resident_index(&model_dir.join("model_weights.bin")).ok();
            let Some(index) = index.filter(install_has_mtp_head) else {
                return Ok(plain(base));
            };
            if arch.vision.is_active() {
                if let Some(why) = MtpState::speculation_blocker(&index, arch, true) {
                    return Ok(declined(why));
                }
            }
            if let Some(why) = qwen4_auto_residency_blocker(model_dir, arch, Some(residency)) {
                return Ok(declined(why));
            }
            let Some(mtp) = model_io::qwen4_mtp_request_for_install(
                model_dir,
                arch,
                MtpDraftPolicy::AUTO_DEPTH,
                &committed,
            ) else {
                return Ok(declined(QWEN4_HEAD_LAYOUT_BLOCKER.to_string()));
            };
            match with_head(model_io::MaxContext::Fixed(base.resolved), mtp) {
                Ok(resolved) => Ok(OpenContextPlan {
                    // The window and its suggestion are the trunk's: auto
                    // did not move them for the head.
                    plan: model_io::ContextPlan {
                        suggested: base.suggested,
                        ..resolved.plan
                    },
                    committed: resolved.committed,
                    mtp: Some(resolved.mtp),
                    policies: *policies,
                    mtp_declined: None,
                }),
                Err(refused) => {
                    let bytes = match &refused {
                        model_io::ContextRefused::Qwen4Mtp(e) => e.mtp.to_string(),
                        other => other.to_string(),
                    };
                    Ok(declined(format!(
                        "auto left the qwen4_exp multi-token-prediction head closed: the \
                         {}-token window has no room for it beside the trunk ({bytes}); a \
                         smaller --max-context or fewer expert-cache slots makes room",
                        base.resolved
                    )))
                }
            }
        }
        MtpDraftPolicy::Off | MtpDraftPolicy::Auto => trunk(request).map(plain),
    }
}

#[cfg(test)]
#[path = "speculation_policy_tests.rs"]
mod tests;
