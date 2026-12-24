//! How many routed-expert slots to cache per layer, and how `Auto` resolves.
//!
//! **This is a pure RAM-for-throughput trade and there is no third option on
//! this axis.** `docs/DECODE_BUDGET.md` measures a decoded token on the real
//! Gemma 4 install across an 8/16/32 slot sweep: GPU busy time is FLAT at
//! 10.26 / 10.24 / 9.99 ms while wall clock moves 25.07 -> 19.54, because the
//! whole variable is the exposed expert `pread` (7.62 -> 3.13) and the GPU
//! idles 52% -> 40% of the token waiting on it. Buying cache is the only
//! thing that fills that gap. The two alternatives are both measured dead
//! ends: expert prefetch (Swift benched it, 7% cross-layer predictor hits)
//! and shrinking the experts so a miss costs less (ROADMAP Phase S, where
//! 20% smaller experts decoded SLOWER at 2.0-2.4x the energy).
//!
//! Deliberately portable -- no `gpu`, no `#[cfg(target_os = "macos")]`, and
//! no clock or OS probe of its own. [`ExpertCacheSlots::resolve`] takes the
//! machine's memory as a parameter, so every case below is a unit test that
//! runs on any platform rather than something only observable on a Mac with
//! an install on disk.
//!
//! Here rather than in `crates/runtime`, where it was written, for the reason
//! [`crate::context_policy`] gives: `crates/catalog` needs the same
//! arithmetic BEFORE an install exists, and it builds on platforms `runtime`
//! does not. `runtime` re-exports both.

use foundation::runtime_config::{ALLOWED_CACHE_SLOTS, DEFAULT_CACHE_SLOTS};

/// Held back from the budget for everything that is not the slot cache: the
/// KV cache (537 MiB for a dense 7B at 4,096 and over a GiB at 8,192), the
/// Metal command-buffer churn, the host-side sampler scratch, and whatever
/// else the user is running. A fixed figure rather than a fraction because
/// the terms it covers do not scale with installed memory.
pub const HEADROOM_RESERVE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// The share of what is left after the reserve and the install's own resident
/// bytes that the slot cache may take. A quarter, so that three other things
/// the size of this engine can run beside it without the machine swapping.
pub const HEADROOM_FRACTION: f64 = 0.25;

/// The budget share a WIRED slot cache may take, in place of
/// [`HEADROOM_FRACTION`]. Wiring is what makes a larger cache pay: on the
/// REAP-288 qwen4_exp install an unwired 96-slot cache lost to memory
/// compression while a wired one won 6.7% (128 wired: 16.9%), and wiring at
/// the quarter budget's 48 slots was noise (docs/QWEN4_EXP.md, "Wired expert
/// slots"). Half, not more: the pages stay wired for the life of the process.
pub const WIRED_HEADROOM_FRACTION: f64 = 0.5;

/// Whether the streamed slot cache is wired (`mlock`), as REQUESTED. The
/// runtime decides whether a request engages (residency, the OS wire limit,
/// the lock itself), and an environment override wins over this request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertSlotWiring {
    /// Wired for the families measured to gain ([`wiring_default_for`]),
    /// falling back to an unwired cache at the quarter budget when the lock
    /// cannot be had.
    #[default]
    Auto,
    /// Wired on every streamed family. A failed lock refuses the open, so a
    /// measurement that asked for wired slots never runs unwired ones.
    On,
    /// Never wired; the quarter budget.
    Off,
}

impl ExpertSlotWiring {
    /// `auto|on|off`, case-insensitive. None so a parser can refuse a typo.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::On => "on",
            Self::Off => "off",
        }
    }

    /// Whether this request asks for a wired cache on `family`.
    pub fn wants_wired(self, family: crate::ModelFamily) -> bool {
        match self {
            Self::Auto => wiring_default_for(family),
            Self::On => true,
            Self::Off => false,
        }
    }
}

/// The families whose `Auto` wires the slot cache. Only those with a paired
/// wired-against-unwired measurement belong here.
pub fn wiring_default_for(family: crate::ModelFamily) -> bool {
    family == crate::ModelFamily::Qwen4Exp
}

/// Whether the minimum streamed cache would exceed the memory budget that
/// `Auto` is allowed to consume. Mapped residency is the conservative escape
/// hatch for that case: it removes the pinned slot cache while preserving the
/// install's resident weights and the reserved headroom.
///
/// This stays pure so every front end can make the same decision before it
/// asks the runtime to allocate Metal buffers. A zero physical-memory report
/// is treated as unknown, not as permission to map.
pub fn auto_residency_prefers_mapped(
    physical_bytes: u64,
    resident_bytes: u64,
    bytes_per_slot: u64,
) -> bool {
    if physical_bytes == 0 || bytes_per_slot == 0 {
        return false;
    }
    let free = physical_bytes.saturating_sub(resident_bytes.saturating_add(HEADROOM_RESERVE_BYTES));
    let budget = (free as f64 * HEADROOM_FRACTION) as u64;
    (DEFAULT_CACHE_SLOTS as u64).saturating_mul(bytes_per_slot) > budget
}

/// Kept back from Metal's recommended working set when deciding whether
/// mapped residency fits: the rest of this process's GPU memory (KV cache,
/// scratch, any model sharing the process) and what other processes have
/// wired. Measured on one machine, a 36 GiB M4 Max: 5.4 GiB wired at idle, and
/// the driver unwiring layers once a Fish Audio Drama 3 process (19.3 GiB
/// mapped, about 2.6 GiB more of its own) neared the 28.1 GiB working set
/// (`docs/EXPERT_RESIDENCY.md`).
///
/// 9 GiB since 2026-12-12 (was 10), by user decision, so Qwen 3.6 35B-A3B
/// (18.6 GiB resident plus table) fits a 36 GB Mac: mapped and resident held
/// its table at 21.4 to 22.3 GiB wired system-wide on a freed host and
/// decoded 1.2x and 1.8x streamed. Under heavy desktop memory load the same
/// mapped run collapsed (about 0.13 tok/s), which this reserve cannot see.
/// Both installs that thrashed are still refused at 9 GiB.
pub const MAPPED_WIRED_RESERVE_BYTES: u64 = 9 * 1024 * 1024 * 1024;

/// Whether mapped residency's mappings fit what the GPU will keep wired.
///
/// The GPU wires every no-copy mapping a command buffer binds, in full and
/// for as long as the process holds it: the whole expert table and the
/// resident weights, not just the pages a pass reads. Past what the driver
/// will keep wired it unwires a layer, and the next pass that binds it
/// re-wires the whole layer from the page cache or the disk. A decode walks
/// every layer in order, so every pass misses (70 to 180 times slower,
/// measured). `working_set_bytes` is `MTLDevice.recommendedMaxWorkingSetSize`.
/// Zero means unknown and never fits, since the reserve alone exceeds it.
pub fn mapped_residency_fits(
    working_set_bytes: u64,
    resident_bytes: u64,
    table_bytes: u64,
) -> bool {
    resident_bytes
        .saturating_add(table_bytes)
        .saturating_add(MAPPED_WIRED_RESERVE_BYTES)
        <= working_set_bytes
}

/// Free memory `auto` leaves beyond what other processes hold and what
/// resident experts wire, before it picks resident on a family that asks for
/// the check ([`resident_auto_needs_headroom`]).
///
/// From the 2026-12-12 memory-pressure test on a 36 GB M4 Max
/// (`docs/EXPERT_RESIDENCY.md`): with about 11.4 GiB held by other processes
/// (anonymous, wired and compressed) Qwen 3.6's resident decode beat streamed
/// 1.15x, and with about 15.4 GiB it lost 0.72x and pushed the system into
/// the warn pressure level. 5 GiB on top of the 18.6 GiB it wires admits the
/// first and refuses the second. Provisional: one machine, two points.
pub const RESIDENT_AUTO_HEADROOM_BYTES: u64 = 5 * 1024 * 1024 * 1024;

/// Whether memory measured at open leaves room for resident experts: what
/// other processes hold (`committed_bytes`: anonymous, wired and compressed),
/// plus what resident wires (`resident_bytes`, weights and expert table),
/// plus [`RESIDENT_AUTO_HEADROOM_BYTES`], within installed memory.
///
/// Unlike [`mapped_residency_fits`] this reads a number that moves with the
/// rest of the machine, on purpose: the measured loss under pressure is what
/// the check exists for. So the same install can resolve differently on two
/// opens, and every measuring caller pins its residency rather than taking
/// `auto`. An unknown reading (`None`) or unknown installed memory never
/// fits.
pub fn resident_auto_headroom_fits(
    physical_bytes: u64,
    committed_bytes: Option<u64>,
    resident_bytes: u64,
) -> bool {
    let Some(committed) = committed_bytes else {
        return false;
    };
    physical_bytes != 0
        && committed
            .saturating_add(resident_bytes)
            .saturating_add(RESIDENT_AUTO_HEADROOM_BYTES)
            <= physical_bytes
}

/// Routed-expert cache sizing, as it reaches `runtime::RealForwardRunner`.
///
/// The mirror of `turbospark_invocation::ExpertCacheSlots`, spelled again
/// here for the reason `PowerProfile` is: this crate does not depend on the
/// pure argument parser, and `crates/cli` maps between the two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertCacheSlots {
    /// Exactly this many slots per layer, whatever the machine looks like.
    /// What every measuring harness passes -- see the note on `resolve`.
    Fixed(usize),
    /// Size against the machine at open. Never resolves below
    /// [`DEFAULT_CACHE_SLOTS`].
    #[default]
    Auto,
}

impl ExpertCacheSlots {
    /// Resolve to a concrete per-layer slot count.
    ///
    /// `bytes_per_slot` is the whole-model cost of ONE additional slot,
    /// i.e. the per-layer expert stride summed over layers -- so the slot
    /// cache is `n * bytes_per_slot` and not `n * layers * stride` again.
    /// `resident_bytes` is the install's own mapped weight region, which
    /// `newBufferWithBytesNoCopy` pins for a streamed MoE install (AGENTS.md
    /// Gotcha 19), so it is genuinely unavailable rather than merely mapped.
    ///
    /// **`Auto` may only ever climb.** The floor is [`DEFAULT_CACHE_SLOTS`],
    /// which is what shipped before this existed, so no machine can be made
    /// slower by the feature being on: a 13 GB install on a 16 GB machine has
    /// no headroom by this arithmetic and gets exactly the 16 slots it always
    /// got, including the same allocation failure if 16 will not fit. An
    /// earlier draft floored at the bottom of `ALLOWED_CACHE_SLOTS` instead
    /// and would have resolved that machine DOWN to 8.
    ///
    /// Nothing that measures should ever pass `Auto`, and nothing in
    /// `crates/bench` does: the protocol pins `PROTOCOL_EXPERT_CACHE_SLOTS`
    /// and both memory oracles and all the quality gates go through it. That
    /// is the same discipline AGENTS.md Gotcha 35 states for the power
    /// profile -- when a knob has an environment-sensing default, the harness
    /// that measures the knob is exactly the caller that must not sense.
    /// A frozen footprint row taken at whatever the machine felt like that
    /// morning is not a row.
    pub fn resolve(self, physical_bytes: u64, resident_bytes: u64, bytes_per_slot: u64) -> usize {
        self.resolve_wired(physical_bytes, resident_bytes, bytes_per_slot, false)
    }

    /// [`ExpertCacheSlots::resolve`] for a cache that will be wired: `Auto`
    /// budgets [`WIRED_HEADROOM_FRACTION`] instead of [`HEADROOM_FRACTION`].
    /// `Fixed` is unchanged.
    pub fn resolve_wired(
        self,
        physical_bytes: u64,
        resident_bytes: u64,
        bytes_per_slot: u64,
        wired: bool,
    ) -> usize {
        let fraction = if wired {
            WIRED_HEADROOM_FRACTION
        } else {
            HEADROOM_FRACTION
        };
        match self {
            Self::Fixed(n) => n,
            Self::Auto => auto_slots_at(physical_bytes, resident_bytes, bytes_per_slot, fraction),
        }
    }

    /// The most slots `Auto` may take on `family`, for a family measured to
    /// gain nothing past it. `Fixed` is never capped, and a family without a
    /// paired slot sweep has no cap.
    ///
    /// `mistral_large5`: 32 slots beat 64 on two prompts of three at about
    /// half the memory (M4 Max 36 GB, `mistral_large5.slots-*` in
    /// `crates/lab/families/mistral_large5.json`). Set by the user on
    /// 2026-12-19; no other Mac has been measured.
    pub fn cap_for(self, family: Option<crate::ModelFamily>) -> usize {
        match (self, family) {
            (Self::Auto, Some(crate::ModelFamily::MistralLarge5)) => 32,
            _ => usize::MAX,
        }
    }
}

/// The `Auto` arm of [`ExpertCacheSlots::resolve`], split out so the policy
/// can be tested without naming the enum in every case.
#[cfg(test)]
fn auto_slots(physical_bytes: u64, resident_bytes: u64, bytes_per_slot: u64) -> usize {
    auto_slots_at(
        physical_bytes,
        resident_bytes,
        bytes_per_slot,
        HEADROOM_FRACTION,
    )
}

/// `auto_slots` at an explicit budget share.
fn auto_slots_at(
    physical_bytes: u64,
    resident_bytes: u64,
    bytes_per_slot: u64,
    fraction: f64,
) -> usize {
    let floor = DEFAULT_CACHE_SLOTS as usize;
    // A dense install has no routed experts, so every slot count describes
    // the same empty cache and the arithmetic below would divide by zero.
    if bytes_per_slot == 0 {
        return floor;
    }
    let free = physical_bytes.saturating_sub(resident_bytes.saturating_add(HEADROOM_RESERVE_BYTES));
    let budget = (free as f64 * fraction) as u64;

    ALLOWED_CACHE_SLOTS
        .iter()
        .map(|&n| n as usize)
        .filter(|&n| n >= floor)
        .filter(|&n| (n as u64).saturating_mul(bytes_per_slot) <= budget)
        .max()
        .unwrap_or(floor)
}

/// Which side of the streamed/mapped residency split an open takes
/// (ROADMAP P1 item 3, `docs/EXPERT_RESIDENCY.md`).
///
/// The MODE is chosen FIRST and the slot count only if `Streamed` won --
/// mapped residency has no slot cache to size, which is most of its
/// measured 3 GiB footprint win. This enum is the REQUEST, mirror of
/// `turbospark_invocation::ExpertResidency` exactly as
/// [`ExpertCacheSlots`] mirrors that crate's slots enum; the RESOLUTION
/// (including the `TURBOSPARK_EXPERT_RESIDENCY` seam `Auto` defers to)
/// lives in `runtime::resolve_expert_residency`, because reading the
/// environment is not something this pure crate does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertResidency {
    /// Defer to the `TURBOSPARK_EXPERT_RESIDENCY=mapped` seam when set, and
    /// otherwise let the runtime choose mapped when the minimum streamed cache
    /// cannot fit inside the measured headroom budget. A machine with enough
    /// room keeps the historical streamed default, so ordinary quality and
    /// throughput rows do not move merely because this default senses memory.
    #[default]
    Auto,
    /// The `pread` streamer with its pinned slot cache. What every frozen
    /// row was measured on.
    Streamed,
    /// Read each routed expert in place out of the layer's `mmap`; no slot
    /// cache, no streamer (families wired for it are admitted by
    /// `mapped_residency_refusal`, the rest are refused by name).
    Mapped,
    /// Every routed expert addressable by the GPU and routing on the GPU, so
    /// a token needs no host round trip per layer. Inkling 2 copies the
    /// experts at open; `QwenGdnMoe` reads the mapped layer buffers in place.
    /// Only families with a resident flow take it
    /// ([`resident_residency_supported`]); the rest are refused by
    /// name. Costs the whole expert table in wired memory.
    Resident,
}

impl ExpertResidency {
    /// The flag's value set, `auto|streamed|mapped|resident`, case-insensitive.
    /// None rather than a fallback so the parsers can refuse a typo by name
    /// (AGENTS.md Gotcha 2's const-set discipline, one allowed-value set per
    /// knob).
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "streamed" => Some(Self::Streamed),
            "mapped" => Some(Self::Mapped),
            "resident" => Some(Self::Resident),
            _ => None,
        }
    }
}

/// Whether `family` has a resident-expert flow: every routed expert in GPU
/// memory, routing and the MoE on the GPU, one command buffer per token.
/// `families/inkling2` copies the experts into its own buffers;
/// `QwenGdnMoe` reads them in place from the mapped layer buffers
/// ([`resident_maps_experts`]). Widening it is that family's own arm in
/// `crates/runtime` plus this list.
pub fn resident_residency_supported(family: crate::ModelFamily) -> bool {
    matches!(
        family,
        crate::ModelFamily::Inkling2Loop | crate::ModelFamily::QwenGdnMoe
    )
}

/// Whether `Auto` may pick resident experts for `family`. A measured default
/// needs the family's own verdict (root `AGENTS.md`). Inkling 2 has one.
/// `QwenGdnMoe` takes it by user decision (2026-12-12) on its KL gate, memory
/// oracle, paired runs and pressure test, and only where
/// [`resident_auto_needs_headroom`] passes (`docs/EXPERT_RESIDENCY.md`).
pub fn resident_auto_eligible(family: crate::ModelFamily) -> bool {
    matches!(
        family,
        crate::ModelFamily::Inkling2Loop | crate::ModelFamily::QwenGdnMoe
    )
}

/// Whether `Auto` also checks memory measured at open before picking
/// resident for `family` ([`resident_auto_headroom_fits`]). Qwen 3.6
/// resident lost to streamed once other processes held about 4 GiB more than
/// an ordinary desktop load, so `auto` takes it only with headroom. An
/// explicit request is not checked.
pub fn resident_auto_needs_headroom(family: crate::ModelFamily) -> bool {
    matches!(family, crate::ModelFamily::QwenGdnMoe)
}

/// The `Auto` gates beyond fit: the family's verdict, no DFlash2 verify, and
/// headroom where the family asks for it. `headroom_fits` reads live memory,
/// so it runs only when its answer matters.
pub fn resident_auto_allowed(
    family: crate::ModelFamily,
    will_verify: bool,
    headroom_fits: impl FnOnce() -> bool,
) -> bool {
    resident_auto_eligible(family)
        && !will_verify
        && (!resident_auto_needs_headroom(family) || headroom_fits())
}

/// Whether an `Auto` open keeps every expert of an install resident: the
/// whole rule, for an install whose expert blobs have resident kernels.
///
/// The open and `catalog::fit` both call this, so an estimate cannot price a
/// mode the open would not take. It leaves out what only the runtime knows:
/// the blob format (`runtime::install_resident_experts_supported`) and the
/// `TURBOSPARK_EXPERT_RESIDENCY` seam. `committed_bytes` is what other
/// processes hold, read only when every other gate has passed.
pub fn auto_keeps_experts_resident(
    family: crate::ModelFamily,
    will_verify: bool,
    working_set_bytes: u64,
    physical_bytes: u64,
    committed_bytes: impl FnOnce() -> Option<u64>,
    resident_bytes: u64,
    table_bytes: u64,
) -> bool {
    resident_residency_supported(family)
        && mapped_residency_fits(working_set_bytes, resident_bytes, table_bytes)
        && resident_auto_allowed(family, will_verify, || {
            resident_auto_headroom_fits(
                physical_bytes,
                committed_bytes(),
                resident_bytes.saturating_add(table_bytes),
            )
        })
}

/// Whether `family`'s resident flow reads the experts in place from the
/// mapped layer buffers (the mapped open, then GPU routing) instead of
/// copying them. No copy means no 16.9 GiB of anonymous footprint on Qwen
/// 3.6 35B-A3B; the wiring cost is the same either way.
pub fn resident_maps_experts(family: crate::ModelFamily) -> bool {
    matches!(family, crate::ModelFamily::QwenGdnMoe)
}

/// What [`ExpertResidency`] resolved to for one open. Carried separately
/// because the ANSWER (not the request) is what the startup line prints and
/// what `committed_breakdown` sizes against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedExpertResidency {
    Streamed,
    Mapped,
    /// The whole table wired: copied into family-owned GPU buffers (the
    /// streamer is kept at the smallest cache the open allows and is not
    /// read), or read in place where [`resident_maps_experts`] says so.
    Resident,
}

impl ResolvedExpertResidency {
    /// The startup line's word for this mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Streamed => "streamed",
            Self::Mapped => "mapped",
            Self::Resident => "resident",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One slot of the qwen4_exp REAP-288 install: 48 layers of expert
    /// stride, about 133 MB, and its 2.79 GB resident region.
    const QWEN4_BYTES_PER_SLOT: u64 = 133_000_000;
    const QWEN4_RESIDENT: u64 = 2_789_176_576;

    #[test]
    fn wired_budget_doubles_auto_on_the_qwen4_install() {
        let physical = 36 * 1024 * 1024 * 1024;
        let unwired =
            ExpertCacheSlots::Auto.resolve(physical, QWEN4_RESIDENT, QWEN4_BYTES_PER_SLOT);
        let wired = ExpertCacheSlots::Auto.resolve_wired(
            physical,
            QWEN4_RESIDENT,
            QWEN4_BYTES_PER_SLOT,
            true,
        );
        // The two counts the sweep measured: 48 unwired, 96 wired.
        assert_eq!((unwired, wired), (48, 96));
        // Fixed ignores the budget either way.
        assert_eq!(
            ExpertCacheSlots::Fixed(32).resolve_wired(physical, 0, QWEN4_BYTES_PER_SLOT, true),
            32
        );
    }

    #[test]
    fn wiring_auto_engages_only_on_measured_families() {
        use crate::ModelFamily;
        assert!(ExpertSlotWiring::Auto.wants_wired(ModelFamily::Qwen4Exp));
        assert!(!ExpertSlotWiring::Auto.wants_wired(ModelFamily::Gemma4));
        assert!(ExpertSlotWiring::On.wants_wired(ModelFamily::Gemma4));
        assert!(!ExpertSlotWiring::Off.wants_wired(ModelFamily::Qwen4Exp));
        for mode in [
            ExpertSlotWiring::Auto,
            ExpertSlotWiring::On,
            ExpertSlotWiring::Off,
        ] {
            assert_eq!(ExpertSlotWiring::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(ExpertSlotWiring::parse("ON"), Some(ExpertSlotWiring::On));
        assert_eq!(ExpertSlotWiring::parse("yes"), None);
    }

    /// One slot of Gemma 4 26B-A4B: 30 layers at ~3.2 MiB of expert stride.
    /// The install whose sweep in `docs/DECODE_BUDGET.md` this policy exists
    /// to act on.
    const GEMMA4_BYTES_PER_SLOT: u64 = 30 * 3_355_443;
    const GEMMA4_RESIDENT: u64 = 13 * 1024 * 1024 * 1024;
    const GIB: u64 = 1024 * 1024 * 1024;

    /// Metal's recommended working set on the 36 GiB M4 Max the mapped
    /// measurements came from (28.08 GiB).
    const M4_MAX_36_WORKING_SET: u64 = 30_150_000_000;

    #[test]
    fn mapped_residency_fits_the_installs_it_was_measured_on() {
        // Fish Audio Drama 3 and MiniCPM-V 4.7: both thrashed mapped.
        let drama = (2_558_993_664, 18_124_701_696);
        let minicpm = (4_874_000_000, 17_115_000_000);
        for (name, (resident, table)) in [("drama3", drama), ("minicpm", minicpm)] {
            assert!(
                !mapped_residency_fits(M4_MAX_36_WORKING_SET, resident, table),
                "{name} decoded 70 to 180 times slower mapped and must not fit"
            );
        }
        // Qwen 3.6 35B-A3B (model_weights.bin, 40 x 256 x 1,769,472-byte
        // experts): held wired and decoded faster mapped and resident on a
        // freed host. The 9 GiB reserve exists to admit it.
        assert!(mapped_residency_fits(
            M4_MAX_36_WORKING_SET,
            1_868_457_216,
            18_119_393_280
        ));
        // Gemma 4 26B-A4B's 12.3 GB table decoded faster mapped than streamed.
        // Its resident size is assumed (2 GiB): that install is no longer here.
        assert!(mapped_residency_fits(
            M4_MAX_36_WORKING_SET,
            2 * GIB,
            12_300_000_000
        ));
    }

    /// The two bracketing points of the 2026-12-12 pressure test, on a 36 GB
    /// M4 Max with Qwen 3.6's 18.6 GiB of weights and table.
    #[test]
    fn resident_auto_headroom_admits_the_win_and_refuses_the_loss() {
        let physical = 36 * GIB;
        let need = 1_868_457_216 + 18_119_393_280;
        let gib = |g: f64| (g * GIB as f64) as u64;
        assert!(resident_auto_headroom_fits(physical, Some(gib(11.4)), need));
        assert!(!resident_auto_headroom_fits(
            physical,
            Some(gib(15.4)),
            need
        ));
        // Inclusive at the edge, and unknowns never fit.
        let edge = physical - need - RESIDENT_AUTO_HEADROOM_BYTES;
        assert!(resident_auto_headroom_fits(physical, Some(edge), need));
        assert!(!resident_auto_headroom_fits(physical, Some(edge + 1), need));
        assert!(!resident_auto_headroom_fits(physical, None, need));
        assert!(!resident_auto_headroom_fits(0, Some(0), need));
        assert!(!resident_auto_headroom_fits(
            physical,
            Some(u64::MAX),
            u64::MAX
        ));
    }

    #[test]
    fn mapped_residency_fits_is_inclusive_and_refuses_an_unknown_working_set() {
        let ws = 28 * GIB;
        let room = ws - MAPPED_WIRED_RESERVE_BYTES;
        assert!(mapped_residency_fits(ws, GIB, room - GIB));
        assert!(!mapped_residency_fits(ws, GIB, room - GIB + 1));
        assert!(!mapped_residency_fits(0, 0, 1));
        assert!(!mapped_residency_fits(ws, u64::MAX, u64::MAX));
    }

    #[test]
    fn a_machine_with_headroom_climbs_to_the_top_of_the_allowed_set() {
        // This machine: 36 GB, a 13 GB install. (36 - 13 - 4) * 0.25 =
        // 4.75 GiB against 4.5 GiB of slot cache at 48 (widened past 32 by
        // ALLOWED_CACHE_SLOTS's qwen4_exp entries; 64 slots would cost
        // 6.0 GiB and does not fit).
        assert_eq!(
            auto_slots(36 * GIB, GEMMA4_RESIDENT, GEMMA4_BYTES_PER_SLOT),
            48
        );
    }

    /// **The case that makes this file DISCRIMINATE `HEADROOM_FRACTION` and
    /// `HEADROOM_RESERVE_BYTES` at all**, and it had to be worked out rather
    /// than guessed at. Every other case here sits far from a boundary: at
    /// 36 GiB the budget clears 48 slots (the case above) and at 16 GiB it
    /// clears nothing, so doubling the fraction or zeroing the reserve moves
    /// neither answer and both constants could be silently wrong. A 27 GiB machine
    /// lands BETWEEN the two rungs -- budget 2.5 GiB against 2.25 for 24 slots
    /// and 3.0 for 32 -- so it is the one input where either constant changes
    /// the result. Same discipline AGENTS.md Gotcha 48 states for sub-4-bit
    /// packing: assert that the fixture can see the property before trusting
    /// what it says about it.
    #[test]
    fn the_budget_constants_decide_the_rung_at_the_boundary() {
        // (27 - 13 - 4) * 0.25 = 2.5 GiB. 24 slots want 2.25, 32 want 3.0.
        assert_eq!(
            auto_slots(27 * GIB, GEMMA4_RESIDENT, GEMMA4_BYTES_PER_SLOT),
            24
        );
        // Just under the 32-slot rung, and just over it: `P - 17 GiB` has to
        // reach 12 GiB for 3.0 GiB of budget at a quarter.
        assert_eq!(
            auto_slots(28 * GIB, GEMMA4_RESIDENT, GEMMA4_BYTES_PER_SLOT),
            24
        );
        assert_eq!(
            auto_slots(30 * GIB, GEMMA4_RESIDENT, GEMMA4_BYTES_PER_SLOT),
            32
        );
    }

    /// The case that made the floor necessary. Budgeting from headroom alone
    /// resolves this machine to 8 slots -- SLOWER than the 16 it gets today,
    /// which would make the feature a regression for exactly the users least
    /// able to absorb one.
    #[test]
    fn auto_stops_at_the_family_cap_and_fixed_does_not() {
        use crate::ModelFamily::{MistralLarge5, Qwen4Exp};
        // NemoChonk Nano: 28 routed layers, the headed install's weights file.
        let (slot, resident) = (28 * 3_342_336, 5_427_110_780);
        let auto = ExpertCacheSlots::Auto;
        assert_eq!(auto.resolve(36 * GIB, resident, slot), 64, "cap is idle");
        assert_eq!(auto.cap_for(Some(MistralLarge5)), 32);
        assert!(auto.cap_for(Some(MistralLarge5)) >= DEFAULT_CACHE_SLOTS as usize);
        for (slots, family) in [
            (ExpertCacheSlots::Fixed(64), Some(MistralLarge5)),
            (auto, Some(Qwen4Exp)),
            (auto, None),
        ] {
            assert_eq!(slots.cap_for(family), usize::MAX);
        }
    }

    #[test]
    fn a_machine_with_no_headroom_stays_at_the_default_rather_than_dropping() {
        for physical in [8 * GIB, 16 * GIB, 18 * GIB] {
            assert_eq!(
                auto_slots(physical, GEMMA4_RESIDENT, GEMMA4_BYTES_PER_SLOT),
                DEFAULT_CACHE_SLOTS as usize,
                "physical {physical}"
            );
        }
    }

    /// The rule the floor encodes, asserted directly rather than left to the
    /// two cases above to imply: over any machine, any install and any expert
    /// granularity, `Auto` is incapable of returning less than what shipped.
    #[test]
    fn auto_can_never_resolve_below_the_shipped_default() {
        for physical_gib in [1u64, 2, 4, 8, 16, 24, 32, 36, 64, 96, 128, 512] {
            for resident_gib in [0u64, 1, 4, 13, 25, 60, 400] {
                for bytes_per_slot in [0, 1, 1024, GEMMA4_BYTES_PER_SLOT, 109 * 1024 * 1024] {
                    let got = auto_slots(physical_gib * GIB, resident_gib * GIB, bytes_per_slot);
                    assert!(
                        got >= DEFAULT_CACHE_SLOTS as usize,
                        "{physical_gib} GiB / {resident_gib} GiB / {bytes_per_slot} B \
                         resolved to {got}, below the {DEFAULT_CACHE_SLOTS} floor"
                    );
                }
            }
        }
    }

    /// Whatever it returns is a value the rest of the engine accepts: every
    /// caller downstream of this resolver assumes membership in
    /// `ALLOWED_CACHE_SLOTS` (AGENTS.md Gotcha 2) and none of them clamps,
    /// so a resolver that invented 20 would surface as a mismatch somewhere
    /// else entirely rather than here.
    #[test]
    fn every_resolved_value_is_in_the_allowed_set() {
        for physical_gib in [1u64, 8, 16, 36, 64, 128, 512] {
            for bytes_per_slot in [0, 1, GEMMA4_BYTES_PER_SLOT, 109 * 1024 * 1024] {
                let got = auto_slots(physical_gib * GIB, GEMMA4_RESIDENT, bytes_per_slot);
                assert!(
                    ALLOWED_CACHE_SLOTS.contains(&(got as u32)),
                    "{physical_gib} GiB / {bytes_per_slot} B resolved to {got}, \
                     outside {ALLOWED_CACHE_SLOTS:?}"
                );
            }
        }
    }

    /// A coarse-grained MoE cannot buy its way up: Mixtral 8x7B is 8 experts
    /// of ~109 MiB over 32 layers, so ONE extra slot is 3.4 GiB and even a
    /// 128 GB machine stays at the floor. This is AGENTS.md Gotcha 36's
    /// arithmetic reaching the policy -- what decides the slot cache is
    /// expert GRANULARITY, never model size.
    #[test]
    fn a_coarse_grained_moe_stays_at_the_floor_on_any_machine() {
        let mixtral_bytes_per_slot = 32 * 109 * 1024 * 1024;
        for physical_gib in [16u64, 36, 64, 128] {
            assert_eq!(
                auto_slots(physical_gib * GIB, 27 * GIB, mixtral_bytes_per_slot),
                DEFAULT_CACHE_SLOTS as usize,
                "physical {physical_gib} GiB"
            );
        }
    }

    /// A dense install has no routed experts at all, so there is no cache to
    /// size and no stride to divide by.
    #[test]
    fn a_dense_install_resolves_to_the_default_without_dividing_by_zero() {
        assert_eq!(
            auto_slots(36 * GIB, 4 * GIB, 0),
            DEFAULT_CACHE_SLOTS as usize
        );
    }

    #[test]
    fn auto_residency_maps_only_when_the_minimum_streamed_cache_does_not_fit() {
        assert!(!auto_residency_prefers_mapped(
            36 * GIB,
            GEMMA4_RESIDENT,
            GEMMA4_BYTES_PER_SLOT
        ));
        assert!(auto_residency_prefers_mapped(
            16 * GIB,
            GEMMA4_RESIDENT,
            GEMMA4_BYTES_PER_SLOT
        ));
        assert!(!auto_residency_prefers_mapped(
            0,
            GEMMA4_RESIDENT,
            GEMMA4_BYTES_PER_SLOT
        ));
        assert!(!auto_residency_prefers_mapped(36 * GIB, GEMMA4_RESIDENT, 0));
    }

    /// `Fixed` is the identity, including for values `Auto` would never
    /// choose. That is what lets a harness pin 8 for a constrained-cache arm.
    #[test]
    fn fixed_is_returned_untouched_and_ignores_the_machine() {
        for n in [8usize, 16, 24, 32, 48, 64, 96, 128] {
            assert_eq!(
                ExpertCacheSlots::Fixed(n).resolve(GIB, 400 * GIB, GEMMA4_BYTES_PER_SLOT),
                n
            );
        }
    }

    /// The default is `Auto`, which is the whole behavioural change: a
    /// caller that says nothing now gets sizing rather than a literal 16.
    #[test]
    fn the_default_is_auto() {
        assert_eq!(ExpertCacheSlots::default(), ExpertCacheSlots::Auto);
    }

    /// The residency flag's value set: exact matches accepted
    /// case-insensitively, everything else refused (None) so the parsers
    /// can reject a typo by name rather than silently streaming.
    #[test]
    fn residency_parses_its_four_spellings_and_refuses_everything_else() {
        assert_eq!(ExpertResidency::parse("auto"), Some(ExpertResidency::Auto));
        assert_eq!(
            ExpertResidency::parse("Resident"),
            Some(ExpertResidency::Resident)
        );
        assert_eq!(
            ExpertResidency::parse("Mapped"),
            Some(ExpertResidency::Mapped)
        );
        assert_eq!(
            ExpertResidency::parse(" STREAMED "),
            Some(ExpertResidency::Streamed)
        );
        // No whitespace-only variants here: `parse` trims, so "auto" and
        // " auto " are the same spelling by design and the positive case
        // above asserts that.
        for bad in ["", "map", "mmap", "0", "residency", "Automatic"] {
            assert_eq!(ExpertResidency::parse(bad), None, "{bad:?}");
        }
    }

    /// The DEFAULT is `Auto`, pinned the same way the slots default is: a
    /// caller that says nothing must land on the mode every frozen row was
    /// measured on once the seam is unset, and `Auto` (not `Streamed`) is
    /// what keeps the env seam reachable for the harnesses that set it.
    #[test]
    fn the_residency_default_is_auto() {
        assert_eq!(ExpertResidency::default(), ExpertResidency::Auto);
    }

    /// `qwen4_exp`'s own arithmetic (`docs/QWEN4_PHASE0.md` Phase 4): 48
    /// layers at 2.7648 MB is 126.6 MiB per slot, so a machine with real
    /// headroom can now reach the residency the old 32-slot ceiling could
    /// not -- the whole reason `ALLOWED_CACHE_SLOTS` was widened rather than
    /// left at `[8, 16, 24, 32]`.
    #[test]
    fn qwen4_exps_fine_grained_experts_can_now_reach_high_residency() {
        const QWEN4_BYTES_PER_SLOT: u64 = 48 * 2_764_800;
        const QWEN4_RESIDENT: u64 = 47 * GIB; // ~68.4 GiB install, INT4.
                                              // A machine with plenty of headroom over the install: 128 GiB
                                              // physical against 47 GiB resident. (128 - 47 - 4) * 0.25 = 19.25
                                              // GiB budget; 96 slots costs 11.9 GiB and 128 costs 15.9 GiB, both
                                              // under budget, and 192 (23.7 GiB) is not, so `Auto` stops at 128.
        assert_eq!(
            auto_slots(128 * GIB, QWEN4_RESIDENT, QWEN4_BYTES_PER_SLOT),
            128
        );
        // Below the old ceiling's own reach: a 40 GiB machine has (40 - 47
        // - 4) saturating to 0 free bytes once the install itself is
        // subtracted, so `Auto` cannot even afford the floor and falls back
        // to `DEFAULT_CACHE_SLOTS` -- widening the allowed set cannot make a
        // machine that cannot hold the install any more able to.
        assert_eq!(
            auto_slots(40 * GIB, QWEN4_RESIDENT, QWEN4_BYTES_PER_SLOT),
            DEFAULT_CACHE_SLOTS as usize
        );
    }

    /// The 512-expert IQ2_XS `qwen4exp` install the 192 and 256 rungs were
    /// added for: 48 layers x 1,523,712 B is 69.75 MiB per slot, and its
    /// resident trunk is `model_weights.bin` (4,546,742,016 B; the n-gram
    /// table is demand-paged and not resident). Three machines, one per
    /// rung, so dropping either new rung from the set changes an answer.
    #[test]
    fn a_512_expert_install_reaches_the_new_rungs_only_where_memory_allows() {
        const SWIFT_BYTES_PER_SLOT: u64 = 48 * 1_523_712;
        const SWIFT_RESIDENT: u64 = 4_546_742_016;
        // (36 - 4.23 - 4) * 0.25 = 6.94 GiB: 96 slots (6.54) fit, 128 (8.72)
        // do not. This machine's own answer, unchanged by the new rungs.
        assert_eq!(
            auto_slots(36 * GIB, SWIFT_RESIDENT, SWIFT_BYTES_PER_SLOT),
            96
        );
        // 13.94 GiB budget: 192 (13.08) fits, 256 (17.44) does not.
        assert_eq!(
            auto_slots(64 * GIB, SWIFT_RESIDENT, SWIFT_BYTES_PER_SLOT),
            192
        );
        // 29.94 GiB budget: 256 fits.
        assert_eq!(
            auto_slots(128 * GIB, SWIFT_RESIDENT, SWIFT_BYTES_PER_SLOT),
            256
        );
    }
}
