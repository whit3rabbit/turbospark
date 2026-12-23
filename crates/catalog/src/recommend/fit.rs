//! Does this artifact fit this machine, and what would it cost?
//!
//! **THE CURRENCY IS A WORKING SET, NOT `phys_footprint` AND NOT
//! BITS-PER-WEIGHT.** Both of those are the obvious answers and both are
//! wrong here for opposite reasons.
//!
//! Bits-per-weight is what shoehorn ranks by, because it RE-QUANTIZES: given
//! a budget it solves for a per-tensor mixed-precision assignment that lands
//! inside it. This port chooses among the quantizations a repository already
//! publishes, so its question is which artifact rather than which bit width,
//! and a weight budget expressed in bits answers nothing it can act on.
//!
//! `phys_footprint` is what the memory oracles freeze, and it is the wrong
//! bound to plan with because it does not count everything that has to be in
//! memory. A dense install's mapped weights are absent from it entirely
//! (AGENTS.md Gotcha 40: Mistral 7B reads 684 MiB against 4.07 GiB of
//! weights), and a streamed MoE's expert table is absent by design. Neither
//! absence means the bytes are free -- they still have to be read, and a
//! machine that cannot hold them reads them off the SSD on every miss.
//!
//! So this splits the answer in two and reports both, because they fail
//! differently:
//!
//! - **counted** = slot cache + KV. What the engine ALLOCATES, and what
//!   `phys_footprint` charges for. Exceeding the budget is a failed
//!   allocation, which is a refusal. The one term `phys_footprint` misses is
//!   a resident expert table read in place ([`Fit::mapped_experts`]): the GPU
//!   wires it, so no other process can have that memory back.
//! - **mapped** = the install on disk, resident core and expert table alike.
//!   What the engine READS. Exceeding memory is not an error at all; it is
//!   the streaming this engine is built around, and it costs throughput
//!   rather than correctness.
//!
//! A verdict that collapsed those into one boolean would either refuse a
//! 13 GB install on a 16 GB machine (which runs, and is the configuration the
//! slot policy's floor exists for) or promise that a 27 GB one runs well.
//!
//! **THE RESIDENT CORE IS IN `mapped` AND NOT IN `counted`, WHICH IS NOT WHAT
//! GOTCHA 19 SAYS AND IS WHAT THE MEASUREMENTS SAY.** That gotcha records
//! that `newBufferWithBytesNoCopy` pins the mapped range and so charges it to
//! `phys_footprint`; every frozen peak since contradicts it. Gemma 4 reads
//! 2,175 MiB against a 1.26 GiB resident core plus 1.5 GiB of slot cache plus
//! 320 MiB of KV -- the core is absent. `gptoss_memory_oracle.rs` records the
//! same thing in its own words ("the resident mapping is largely uncounted
//! here, as it is on the dense install"), and Gotcha 40 records it for the
//! dense case outright. Putting the core in `counted` would make this
//! estimate incomparable with the very rows it is checked against, and would
//! read museGlimmer's 15 GB of dense weights as 15 GB of allocation against a
//! measured 536 MiB.

use model_io::ArchConfig;

/// What a candidate looks like to the arithmetic below.
///
/// Deliberately not a `CatalogEntry` or a `ProbeReport`: both of those can
/// produce one, a machine-fit question needs neither's other fields, and
/// keeping this a plain struct is what lets every case in this file be a unit
/// test with no network and no install (the discipline
/// [`model_io::ExpertCacheSlots::resolve`] and
/// [`model_io::largest_context_within`] already follow).
#[derive(Debug, Clone, Default)]
pub struct Shape {
    /// Bytes the `.gturbo` install occupies on disk.
    pub install_bytes: u64,
    /// Bytes of ONE routed expert in ONE routed layer, or `None` for a dense
    /// model.
    /// This is the number AGENTS.md Gotcha 36 is about: what decides whether
    /// a model can stream is expert GRANULARITY, never model size.
    pub expert_stride: Option<u64>,
    /// The checkpoint's own shape, when something has read a header. `None`
    /// leaves the KV and slot-cache terms unknown rather than guessed --
    /// see [`Fit::counted`].
    pub arch: Option<ArchConfig>,
    /// A measured peak from `models.json`, in bytes, when one exists for this
    /// machine's chip AND was taken at the context being asked about. Beats
    /// every estimate below and replaces them outright.
    pub measured_counted: Option<u64>,
    /// The qwen4_exp MTP drafter an open will build, when the host asks for a
    /// draft depth and the install carries a head. `None` (the default) is
    /// trunk-only, byte for byte the fit before this field existed.
    pub mtp_draft: Option<MtpDraft>,
    /// Whether an open keeps every routed expert in memory instead of
    /// streaming them. `No` (the default) prices the slot cache.
    pub resident_experts: ResidentExperts,
}

/// What a fit knows about resident experts, the mode the runtime's `auto`
/// takes on `QwenGdnMoe` and Inkling 2 when they fit
/// (`docs/EXPERT_RESIDENCY.md`).
///
/// It is an option the open takes, never a requirement: where it does not
/// fit, the experts stream and the fit prices the slot cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResidentExperts {
    /// Streamed: another family, expert blobs with no resident kernels, or a
    /// caller with no machine reading.
    #[default]
    No,
    /// The expert blobs have resident kernels, so
    /// `model_io::auto_keeps_experts_resident` decides from this reading.
    IfFits(ResidencyRoom),
    /// The runtime's own resolver already answered resident for this install.
    Yes,
}

/// The two machine readings `auto` decides resident experts from. Both are
/// the caller's, because this crate is portable and cannot ask Metal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyRoom {
    /// `MTLDevice.recommendedMaxWorkingSetSize`.
    pub working_set_bytes: u64,
    /// Memory everything else holds (`gpu::committed_memory_bytes`). `None`
    /// when it could not be read, which streams Qwen 3.6. It moves with the
    /// rest of the machine, so the same model can be priced differently on
    /// two calls, as it can open differently.
    pub committed_bytes: Option<u64>,
}

/// What a speculative open adds to [`Shape`]: the draft depth (an adaptive
/// open's CAP, which is what the head's state is sized by) and the head's
/// per-expert stride (`layout.json`'s `mtpLayers` entry, or what the graft
/// will record). The bytes are `model_io::qwen4_mtp_draft_bytes`, the same
/// call the open-time check makes; zero off qwen4_exp.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpDraft {
    pub depth: usize,
    pub head_expert_stride: u64,
    /// `auto`'s head (no depth named; on by default for a headed qwen4_exp
    /// install, docs/QWEN4_EXP.md 2026-12-09). The open drops it rather than
    /// refuse a window the trunk alone fits
    /// (`runtime::resolve_open_context`), so the fit does the same: counted
    /// where it fits, dropped where it would refuse, and never the reason a
    /// window is smaller. A named depth (`false`) is counted everywhere.
    pub optional: bool,
}

/// The draft a host's open asks for, before a head says what it costs: the
/// depth (an adaptive open's cap, 0 for none) and whether the head is
/// `auto`'s optional one ([`MtpDraft::optional`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DraftAsk {
    pub depth: usize,
    pub optional: bool,
}

/// Where [`Fit::counted`] came from, so a caller never prints an estimate as
/// though it were a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountedSource {
    /// A frozen row in `models.json`, taken on this chip at this context.
    Measured,
    /// Computed from the checkpoint's shape.
    Estimated,
    /// Nothing has read this checkpoint's header, so the slot cache and KV
    /// are unknown. Not zero -- `turbospark-model probe` is what fills it in.
    Unknown,
}

/// How a candidate lands on one machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitVerdict {
    /// Everything fits, install included: no expert read ever leaves memory.
    Resident,
    /// What the engine allocates fits; the install does not. This is the
    /// normal case for a streamed MoE and is what the engine is FOR, so it is
    /// a fit and not a warning.
    Streams,
    /// Allocations fit with under 10% to spare. Runs, and anything else on
    /// the machine is competing with it.
    Tight,
    /// What the engine allocates does not fit. `KvCacheManager::new` and the
    /// expert streamer both allocate up front, so this is a failed open
    /// rather than a slow run.
    Refused,
    /// Not enough is known to say. Never rendered as a fit.
    Unknown,
}

impl FitVerdict {
    /// True if the candidate fits memory sufficiently to run (resident, streamed, or tight).
    pub fn runs(self) -> bool {
        matches!(self, Self::Resident | Self::Streams | Self::Tight)
    }

    /// Human-readable summary of the fit verdict.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Resident => "fits, fully resident",
            Self::Streams => "fits, streams experts from disk",
            Self::Tight => "fits, tight",
            Self::Refused => "does not fit",
            Self::Unknown => "unknown (probe it)",
        }
    }
}

/// The arithmetic, and where each term came from.
#[derive(Debug, Clone)]
pub struct Fit {
    /// The install's own mapped weight region: everything but the routed
    /// expert table, which streams.
    pub resident_bytes: u64,
    /// What [`model_io::ExpertCacheSlots::Auto`] would resolve to here -- the
    /// same call `open()` makes, so a recommendation cannot promise a slot
    /// count the engine then declines to use. The router's `top_k` with
    /// resident experts, which is what that open reports.
    pub slots: usize,
    /// The streamed slot cache, or, when Inkling 2 keeps its experts resident,
    /// the table it copies plus the `top_k`-slot cache it leaves unread
    /// (`model_io::CommittedBytes::slot_cache`).
    pub slot_cache_bytes: u64,
    /// The expert table a resident open wires in place
    /// (`model_io::CommittedBytes::mapped_experts`). It is inside
    /// [`Self::counted`], because the GPU holds it for as long as the model is
    /// open, but a `Custom` guard's ceiling does not count it. Zero when the
    /// experts stream.
    pub mapped_experts: u64,
    /// Whether this fit prices resident experts ([`ResidentExperts`]).
    pub resident_experts: bool,
    pub kv_bytes: u64,
    /// The MTP drafter's bytes at this window and slot count (head KV and
    /// QSA, scratch, the head's expert slots, verify scratch and the
    /// `min(depth, 4)` per-row verify states). Zero with no [`MtpDraft`],
    /// and zero where an optional ([`MtpDraft::optional`]) head is dropped.
    pub mtp_bytes: u64,
    /// `slot cache + mapped experts + KV + MTP drafter`, or the measured peak when one
    /// applies. The resident core is deliberately NOT here; see the module
    /// header.
    pub counted: u64,
    pub counted_source: CountedSource,
    /// The whole install on disk, resident core and expert table alike.
    pub mapped: u64,
    /// `physical - CONTEXT_RESERVE_BYTES`. The reserve is shared with the two
    /// sizing policies rather than subtracted a second time here, which is
    /// the same relationship `CONTEXT_RESERVE_BYTES` already has to
    /// `HEADROOM_RESERVE_BYTES`.
    pub budget: u64,
    /// The largest window this candidate affords on this machine, from
    /// [`model_io::largest_context_within`]. Zero when the shape is unknown.
    pub largest_context: u32,
    pub verdict: FitVerdict,
    /// The tier this fit was reached under. Carried so a caller re-deriving
    /// the verdict after substituting a measurement cannot silently apply a
    /// different one, which is the failure `verdict_for_counted` exists to
    /// prevent one field over.
    pub guard: model_io::LoadGuard,
}

/// Fraction of the budget above which a fit is reported as tight.
///
/// **Now [`model_io::LoadGuard::Relaxed`]'s answer rather than the only
/// answer**, kept as a named constant because it is what every verdict in
/// `docs/BENCHMARKS.md` and every `measured` row was reached under.
/// `the_default_guard_reproduces_the_frozen_thresholds` pins the two
/// together, since `model_io` cannot import this crate to state it there.
/// Test-only because nothing in the arithmetic reads it any more -- the value
/// arrives on `GuardBudget` -- and a live constant nothing reads is the shape
/// that silently stops matching the thing it claims to mirror.
#[cfg(test)]
const TIGHT_FRACTION: f64 = 0.9;

/// Where a candidate lands on a machine with `physical_bytes` of memory, at
/// `context` tokens and `slot_policy` expert-cache slots.
///
/// **`slot_policy` IS A PARAMETER AND NOT ALWAYS `Auto`, WHICH THE ACCURACY
/// GATE BELOW FOUND THE HARD WAY.** A frozen peak in `models.json` was taken
/// at `PROTOCOL_EXPERT_CACHE_SLOTS`, which is 16, while `Auto` resolves
/// Gemma 4 to 32 on a 36 GB machine -- so comparing an `Auto` estimate
/// against a measured row compares two different configurations and reads as
/// a 55% overestimate. Every caller that recommends passes `Auto`, because
/// that is what `open()` will do; a caller comparing against a measurement
/// has to pin what the measurement pinned.
///
/// **`guard` MUST BE THE SAME TIER THE LOADER WILL OPEN WITH.** This function
/// and `model_io::resolve_max_context` share a budget by construction, and
/// that is the whole reason a recommendation can be trusted: a hub that
/// recommended under `relaxed` while the session opened under `strict` would
/// promise a fit the loader then refuses, in the one place a user has no way
/// to see the disagreement. `model_io::LoadGuard::default()` is the pre-guard
/// arithmetic and is what every caller that has not been told otherwise
/// passes.
///
/// **The expert table is priced as a streamed slot cache unless
/// [`Shape::resident_experts`] says the open keeps it resident**, by the
/// runtime's own rule (`model_io::auto_keeps_experts_resident`). The whole
/// table is then charged where the open charges it
/// (`model_io::CommittedBytes`), so the window and the verdict stay the
/// open's: that includes a refusal the open makes without falling back to
/// streaming, such as a `Custom` ceiling below Inkling 2's copied table.
pub fn fit(
    shape: &Shape,
    physical_bytes: u64,
    context: u32,
    slot_policy: model_io::ExpertCacheSlots,
    guard: model_io::LoadGuard,
) -> Fit {
    let guard_budget = guard.budget();
    let budget = physical_bytes.saturating_sub(guard_budget.reserve_bytes);

    let (layers, experts) = match &shape.arch {
        // The routed layers only: a dense lead layer has no experts to hold.
        Some(arch) => (
            arch.routed_layers().len() as u64,
            arch.num_experts.max(0) as u64,
        ),
        None => (0, 0),
    };
    let stride = shape.expert_stride.unwrap_or(0);
    let bytes_per_slot = stride.saturating_mul(layers);
    // The whole routed table is the part of the install that does NOT stay
    // resident. Saturating rather than checked: an approximate `install_bytes`
    // (the catalog allows it to be generous) can sit below the table it
    // contains, and a resident core of zero is closer to true than a wrap.
    let expert_table = bytes_per_slot.saturating_mul(experts);
    let resident_bytes = shape.install_bytes.saturating_sub(expert_table);
    // A measured peak replaces the estimate outright, whatever mode it is in.
    let resident_experts = experts > 0
        && shape.measured_counted.is_none()
        && match (shape.resident_experts, &shape.arch) {
            (ResidentExperts::Yes, _) => true,
            (ResidentExperts::IfFits(room), Some(arch)) => model_io::auto_keeps_experts_resident(
                arch.family,
                // The open's own admission does not know about a DFlash2
                // drafter either (`resolve_expert_residency_for_install`).
                false,
                room.working_set_bytes,
                physical_bytes,
                || room.committed_bytes,
                resident_bytes,
                expert_table,
            ),
            _ => false,
        };

    // The open's default wiring request, so a family that wires by default
    // (qwen4_exp) is fitted at the wired budget it will actually allocate.
    let wired = shape
        .arch
        .as_ref()
        .is_some_and(|a| model_io::ExpertSlotWiring::Auto.wants_wired(a.family));
    let slots = slot_policy
        .resolve_wired(physical_bytes, resident_bytes, bytes_per_slot, wired)
        .min(slot_policy.cap_for(shape.arch.as_ref().map(|a| a.family)));
    let slot_cache_bytes = (slots as u64).saturating_mul(bytes_per_slot);
    // Resident experts replace the policy's slot cache with the whole table,
    // split as `model_io::committed_breakdown_with_wiring` splits it.
    let (resident_bytes, slots, slot_cache_bytes, mapped_experts) = match &shape.arch {
        Some(arch) if resident_experts => {
            let top_k = arch.top_k_experts.clamp(1, arch.num_experts) as usize;
            if stride == 0 {
                // Nothing read the split between weights and table, and the
                // open holds both. Charged as wired rather than allocated, so
                // no ceiling is checked against a table nobody sized.
                (0, top_k, 0, shape.install_bytes)
            } else if model_io::resident_maps_experts(arch.family) {
                (resident_bytes, top_k, 0, expert_table)
            } else {
                let unread_cache = bytes_per_slot.saturating_mul(top_k as u64);
                let copied = expert_table.saturating_add(unread_cache);
                (resident_bytes, top_k, copied, 0)
            }
        }
        _ => (resident_bytes, slots, slot_cache_bytes, 0),
    };
    let kv_bytes = shape
        .arch
        .as_ref()
        .map(|a| model_io::live_kv_bytes_with(a, context, model_io::KvQuant::Off))
        .unwrap_or(0);

    // The head takes the trunk's resolved slot count, as the open's request
    // does (`model_io::qwen4_mtp_request_for_install`).
    let mtp_request = match (&shape.arch, shape.mtp_draft) {
        (Some(_), Some(d)) => Some(model_io::Qwen4MtpRequest {
            depth: d.depth,
            expert_slots: slots,
            head_expert_stride: d.head_expert_stride,
        }),
        _ => None,
    };
    let mtp_bytes = match (&shape.arch, mtp_request) {
        (Some(arch), Some(r)) => model_io::qwen4_mtp_draft_bytes(
            arch,
            r.depth,
            r.expert_slots,
            r.head_expert_stride,
            context,
        )
        .total(),
        _ => 0,
    };

    let counted_with = |mtp_bytes: u64| {
        let estimated = slot_cache_bytes
            .saturating_add(mapped_experts)
            .saturating_add(kv_bytes)
            .saturating_add(mtp_bytes);
        match (shape.measured_counted, shape.arch.is_some()) {
            (Some(m), _) => (m, CountedSource::Measured),
            (None, true) => (estimated, CountedSource::Estimated),
            (None, false) => (0, CountedSource::Unknown),
        }
    };
    let (mut counted, mut counted_source) = counted_with(mtp_bytes);
    let mut verdict = verdict_for(
        counted,
        counted_source,
        shape.install_bytes,
        budget,
        &guard_budget,
        resident_experts.then_some(mapped_experts),
    );
    // `auto`'s head yields where it would refuse: the open drops it and
    // opens plain at this window (`runtime::resolve_open_context`).
    let optional = shape.mtp_draft.is_some_and(|d| d.optional);
    let mut mtp_bytes = mtp_bytes;
    if optional && mtp_bytes > 0 && verdict == FitVerdict::Refused {
        mtp_bytes = 0;
        (counted, counted_source) = counted_with(0);
        verdict = verdict_for(
            counted,
            counted_source,
            shape.install_bytes,
            budget,
            &guard_budget,
            resident_experts.then_some(mapped_experts),
        );
    }

    let largest_context = shape
        .arch
        .as_ref()
        .map(|a| {
            let committed = model_io::CommittedBytes {
                resident: resident_bytes,
                slot_cache: slot_cache_bytes,
                mapped_experts,
            };
            let room = budget.saturating_sub(committed.total());
            // A `Custom` ceiling bounds what `counted` sums, as the open's
            // `auto` window does (`model_io::resolve_max_context`).
            let room = guard_budget
                .hard_cap
                .map_or(room, |cap| room.min(cap.saturating_sub(slot_cache_bytes)));
            // An optional head never shrinks the window: it is dropped
            // instead, so the largest window is the trunk's.
            match mtp_request.filter(|_| !optional) {
                Some(r) => model_io::largest_context_within_with_qwen4_mtp(
                    a,
                    room,
                    model_io::KvQuant::Off,
                    r,
                ),
                None => model_io::largest_context_within(a, room),
            }
        })
        .unwrap_or(0);

    Fit {
        resident_bytes,
        slots,
        slot_cache_bytes,
        mapped_experts,
        resident_experts,
        kv_bytes,
        mtp_bytes,
        counted,
        counted_source,
        mapped: shape.install_bytes,
        budget,
        largest_context,
        verdict,
        guard,
    }
}

/// Re-derive the verdict after a caller has replaced [`Fit::counted`] with a
/// measurement.
///
/// Exists so the ladder is applied in ONE place. A caller that substituted a
/// measured peak and left the verdict alone would report a number and a
/// judgement that disagree, which is the worst of the three possible states.
pub(super) fn verdict_for_counted(f: &Fit) -> FitVerdict {
    verdict_for(
        f.counted,
        f.counted_source,
        f.mapped,
        f.budget,
        &f.guard.budget(),
        f.resident_experts.then_some(f.mapped_experts),
    )
}

/// The tier ladder. Adapted from shoehorn's `verdict_for` (see `NOTICE`),
/// which tiers on achievable bits-per-weight; the shape of the function is
/// the same and every threshold is different, because the quantity being
/// tiered is not the same quantity.
///
/// `resident` is `Some` when the open keeps every expert resident, with the
/// part of `counted` it wires in place ([`Fit::mapped_experts`]).
fn verdict_for(
    counted: u64,
    source: CountedSource,
    mapped: u64,
    budget: u64,
    guard: &model_io::GuardBudget,
    resident: Option<u64>,
) -> FitVerdict {
    if source == CountedSource::Unknown {
        return FitVerdict::Unknown;
    }
    // The Custom tier's ceiling is checked BEFORE the budget and refuses
    // regardless of headroom: it is the user naming an allocation they do not
    // want exceeded, not a second estimate of what the machine holds. A table
    // wired in place is not an allocation, and the open does not count it.
    let allocated = counted.saturating_sub(resident.unwrap_or(0));
    if guard.hard_cap.is_some_and(|cap| allocated > cap) {
        return FitVerdict::Refused;
    }
    // `Off` is the one tier that declines to refuse. It still TIERS -- a
    // caller wants to know a fit is tight even when nothing will stop them --
    // so only the refusal arm is skipped.
    if guard.refuses && (budget == 0 || counted > budget) {
        return FitVerdict::Refused;
    }
    if budget > 0 && counted as f64 > budget as f64 * guard.tight_fraction {
        return FitVerdict::Tight;
    }
    // Resident experts are already inside `counted`; adding the install would
    // charge them twice.
    if resident.is_some() || counted.saturating_add(mapped) <= budget {
        FitVerdict::Resident
    } else {
        FitVerdict::Streams
    }
}

#[cfg(test)]
#[path = "fit_tests.rs"]
mod tests;

/// The context windows a ladder always reports, before the checkpoint's own
/// two are folded in.
///
/// Powers of two from the engine's default up. They are STANDARD rather than
/// derived so two models can be compared row against row, which is the whole
/// point of showing a ladder instead of one number.
const LADDER_WINDOWS: [u32; 6] = [4_096, 8_192, 16_384, 32_768, 65_536, 131_072];

/// One context window and what it costs.
#[derive(Debug, Clone, PartialEq)]
pub struct LadderRung {
    pub context: u32,
    pub kv_bytes: u64,
    /// The MTP drafter's bytes at this window, already inside `counted`.
    pub mtp_bytes: u64,
    /// Slot cache plus this window's KV (plus the drafter, when one is
    /// counted). The slot cache term does NOT move
    /// with the window, which is why a long-context question is really a
    /// question about the KV alone on a streamed MoE.
    pub counted: u64,
    pub verdict: FitVerdict,
    /// Past the checkpoint's trained window. Reported and never hidden:
    /// RoPE extrapolates rather than failing and some checkpoints carry YaRN
    /// scaling meant to exceed it, so this is a warning and not a refusal
    /// (AGENTS.md Gotcha 55).
    pub past_trained: bool,
    pub is_trained_max: bool,
    pub is_largest_fitting: bool,
}

/// What each window in `LADDER_WINDOWS` costs, plus the checkpoint's trained
/// maximum and the largest window this machine affords.
///
/// **THE CURVE IS NOT LINEAR AND A CALLER MUST NOT MULTIPLY.** A
/// sliding-window layer is a ring capped at `sliding_window + 128`, so past
/// that cap it stops growing and only the FULL layers still cost anything.
/// Measured on the shipped baselines from 4,096 to 131,072: Mistral 7B grows
/// 32x (512 MiB to 16,384, every layer full) while Gemma 4 grows 9x (305 MiB
/// to 2,785, 25 of its 30 layers being rings). A UI doing its own arithmetic
/// is 3.5x wrong on Gemma, in the direction that refuses a model that runs.
/// Linear-attention layers contribute zero KV and a fixed
/// [`model_io::gdn_state_bytes`] instead, which moves with nothing.
///
/// Empty when `shape.arch` is `None`. There is no ladder without a shape and
/// the family baseline is not a substitute for one (Gotcha 10).
pub fn context_ladder(
    shape: &Shape,
    physical_bytes: u64,
    slot_policy: model_io::ExpertCacheSlots,
    guard: model_io::LoadGuard,
    trained: Option<u32>,
) -> Vec<LadderRung> {
    if shape.arch.is_none() {
        return Vec::new();
    }
    // One fit establishes the slot count and the largest fitting window; both
    // are independent of the window being priced, so they are computed once.
    let anchor = fit(shape, physical_bytes, 4_096, slot_policy, guard);
    let largest = anchor.largest_context;

    let mut windows: Vec<u32> = LADDER_WINDOWS.to_vec();
    windows.extend(trained);
    windows.push(largest);
    windows.retain(|w| *w > 0 && *w <= model_io::MAX_SUPPORTED_CONTEXT);
    windows.sort_unstable();
    windows.dedup();

    windows
        .into_iter()
        .map(|context| {
            let rung = fit(shape, physical_bytes, context, slot_policy, guard);
            LadderRung {
                context,
                kv_bytes: rung.kv_bytes,
                mtp_bytes: rung.mtp_bytes,
                counted: rung.counted,
                verdict: rung.verdict,
                past_trained: trained.is_some_and(|t| context > t),
                is_trained_max: trained == Some(context),
                is_largest_fitting: context == largest,
            }
        })
        .collect()
}
