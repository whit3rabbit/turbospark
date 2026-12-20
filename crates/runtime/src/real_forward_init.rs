//! Helper initialization routines for opening `.gturbo` model installs,
//! validating architectural constraints, and instantiating expert streamers.

use std::path::Path;

use model_io::ArchConfig;

use crate::real_forward_types::RealForwardError;
use model_io::ExpertCacheSlots;

/// Upper bounds on the manifest dimensions that size buffers at open.
///
/// `DecodeScratch`, `AttentionScratch` and the KV cache are allocated from
/// these BEFORE any tensor is bound and checked against its bytes on disk, so
/// a manifest's numbers alone decide those allocations. Each bound sits far
/// past every family this port runs (largest shipped baselines: hidden 6656,
/// FFN 19968, 64 heads, head dim 512, vocab 262144, 64 layers, 512 experts)
/// and past the largest public checkpoints (hidden 18432, FFN 73728, 128
/// heads), so only a hand-made manifest reaches them. With every factor
/// bounded, the scratch products stay far inside u64 and a few GiB at most.
const ARCH_DIM_CEILINGS: [(&str, i64); 13] = [
    ("hidden_size", 1 << 16),
    ("intermediate_size", 1 << 18),
    ("moe_intermediate_size", 1 << 18),
    ("dense_lead_intermediate_size", 1 << 18),
    ("num_heads", 1 << 10),
    ("num_kv_heads", 1 << 10),
    ("num_full_kv_heads", 1 << 10),
    ("head_dim", 1 << 10),
    ("full_head_dim", 1 << 10),
    ("vocab_size", 1 << 22),
    ("num_layers", 1 << 10),
    ("num_experts", 1 << 14),
    ("top_k_experts", 1 << 14),
];

fn arch_dims(a: &ArchConfig) -> [i64; 13] {
    [
        a.hidden_size,
        a.intermediate_size,
        a.moe_intermediate_size,
        a.dense_lead_intermediate_size,
        a.num_heads,
        a.num_kv_heads,
        a.num_full_kv_heads,
        a.head_dim,
        a.full_head_dim,
        a.vocab_size,
        a.num_layers,
        a.num_experts,
        a.top_k_experts,
    ]
}

pub(crate) fn validate_arch_config(expecting: &ArchConfig) -> Result<(), RealForwardError> {
    for (name, value) in [
        ("num_kv_heads", expecting.num_kv_heads),
        ("num_full_kv_heads", expecting.num_full_kv_heads),
        ("head_dim", expecting.head_dim),
        ("full_head_dim", expecting.full_head_dim),
    ] {
        if value <= 0 {
            return Err(RealForwardError::Unsupported(format!(
                "{name} must be positive, got {value}"
            )));
        }
    }
    for ((name, ceiling), value) in ARCH_DIM_CEILINGS.iter().zip(arch_dims(expecting)) {
        if value < 0 {
            return Err(RealForwardError::Unsupported(format!(
                "manifest {name} is negative ({value})"
            )));
        }
        if value > *ceiling {
            return Err(RealForwardError::Unsupported(format!(
                "manifest {name} {value} is past {ceiling}; no supported checkpoint has a \
                 dimension that large, so the install is refused before buffers are sized \
                 from it"
            )));
        }
    }
    // The gpt-oss attention flow uses the full-attention dimensions for every
    // layer. Its sliding and full pairs are equal in canonical installs, and
    // the KV cache relies on that invariant when sizing a sliding layer.
    // Refuse a hand-built manifest before any cache buffers are allocated.
    if expecting.family == model_io::ModelFamily::GptOss
        && (expecting.num_kv_heads != expecting.num_full_kv_heads
            || expecting.head_dim != expecting.full_head_dim)
    {
        return Err(RealForwardError::Unsupported(format!(
            "gpt-oss requires identical sliding and full KV dimensions; got sliding {}x{} and \
             full {}x{}",
            expecting.num_kv_heads,
            expecting.head_dim,
            expecting.num_full_kv_heads,
            expecting.full_head_dim
        )));
    }
    let mask = &expecting.full_attention_layer_mask;
    let max_kind = mask.iter().copied().max().unwrap_or(0);
    // Each kind is checked by membership rather than by the maximum, because
    // mask 6 (`lfm3`'s short convolution) sits above the MLA code and a
    // max-based test would read it as one of the compressed kinds.
    //
    // Mask 5 is multi-head latent attention (`deepseek2`), whose compressed
    // cache and absorbed kernels live in `families/deepseek2/`; masks 3 and
    // 4 remain the DeepSeek V4 compressed-attention kinds nothing runs yet.
    // Gated BY FAMILY rather than by kind alone so a future family declaring
    // mask 5 without an MLA flow is refused here instead of reaching for a
    // neighbour's kernel. Mask 6 is gated the same way.
    if mask.contains(&5) && expecting.family != model_io::ModelFamily::Deepseek2 {
        return Err(RealForwardError::Unsupported(format!(
            "MLA (mask 5) layers need the deepseek2 family, not {}",
            expecting.family.as_str()
        )));
    }
    if mask.contains(&6) && expecting.family != model_io::ModelFamily::Lfm3 {
        return Err(RealForwardError::Unsupported(format!(
            "short-conv (mask 6) layers need the lfm3 family, not {}",
            expecting.family.as_str()
        )));
    }
    if mask.iter().any(|&k| k == 3 || k == 4) {
        return Err(RealForwardError::Unsupported(
            "compressed (DeepSeek CSA/HCA) attention layers are not supported yet".to_string(),
        ));
    }
    // Mask 7 is gated DeltaProduct (`mistral_large5`). Gated by family for
    // mask 5's reason: its conv width depends on the Householder count, so a
    // GDN helper reading it would mis-size the state.
    if mask.contains(&7) && expecting.family != model_io::ModelFamily::MistralLarge5 {
        return Err(RealForwardError::Unsupported(format!(
            "gated DeltaProduct (mask 7) layers need the mistral_large5 family, not {}",
            expecting.family.as_str()
        )));
    }
    if max_kind > 7 {
        return Err(RealForwardError::Unsupported(format!(
            "layer mask kind {max_kind} is not a kind this port knows"
        )));
    }
    validate_mistral5_block(expecting)?;
    // A mask-2 layer is gated DeltaNet, and the three families whose flow can
    // encode one are the two `families/qwen/` serves (`qwen36` and, ROADMAP's
    // 1-bit entry, the dense `qwen3_5`) plus `families/qwen4/`'s own GDN
    // branch (`qwen4_exp`, whose layer mask is GDN on every non-attention
    // layer by construction). Listed rather than defaulted for the reason
    // `encode_gemv_any`'s catch-all is: a family added later that declares
    // linear layers and has no GDN flow would otherwise reach `RealQwenState`
    // and bind a neighbour's tensors.
    if max_kind == 2
        && !matches!(
            expecting.family,
            model_io::ModelFamily::QwenGdnMoe
                | model_io::ModelFamily::QwenGdnDense
                | model_io::ModelFamily::AceFlashLoop
                | model_io::ModelFamily::Qwen4Exp
        )
    {
        return Err(RealForwardError::Unsupported(format!(
            "linear-attention layers need a qwen36, qwen35, qwen4exp or ace_flash_loop family, \
             not {}",
            expecting.family.as_str()
        )));
    }
    if expecting.full_attention_layer_mask.contains(&0) && expecting.sliding_window <= 0 {
        return Err(RealForwardError::Unsupported(
            "sliding-window layers require a positive sliding_window".to_string(),
        ));
    }
    Ok(())
}

/// `Mistral5Config` is the `mistral_large5` block and nothing else's. On any
/// other family it must be `NONE`: `ArchConfig::routed_layers` switches on
/// it, so a stray kind list would move another family's expert blobs. On
/// `mistral_large5` it must describe one FFN kind per layer, a mixer kind of
/// GDP (7) or full attention (1) per layer, and shapes in a sane range,
/// before anything is sized from it.
fn validate_mistral5_block(a: &ArchConfig) -> Result<(), RealForwardError> {
    let refuse = |why: String| Err(RealForwardError::Unsupported(why));
    let m = &a.mistral5;
    if a.family != model_io::ModelFamily::MistralLarge5 {
        if *m != model_io::Mistral5Config::NONE {
            return refuse(format!(
                "family {} declares a mistral_large5 block (ml5* manifest fields)",
                a.family.as_str()
            ));
        }
        return Ok(());
    }
    let layers = usize::try_from(a.num_layers).unwrap_or(0);
    if m.ffn_layer_kinds.len() != layers {
        return refuse(format!(
            "mistral_large5 declares {} FFN kinds for {} layers",
            m.ffn_layer_kinds.len(),
            layers
        ));
    }
    if let Some(k) = m
        .ffn_layer_kinds
        .iter()
        .find(|&&k| k > model_io::ML5_FFN_MOE)
    {
        return refuse(format!(
            "mistral_large5 FFN kind {k} is not a kind this port knows"
        ));
    }
    if let Some(k) = a
        .full_attention_layer_mask
        .iter()
        .find(|&&k| k != 1 && k != 7)
    {
        return refuse(format!(
            "mistral_large5 layers are gated DeltaProduct (7) or full attention (1), not {k}"
        ));
    }
    for (name, value, lo, hi) in [
        ("ml5NumResidualStreams", m.num_residual_streams, 1, 8),
        ("ml5NumHouseholder", m.num_householder, 1, 8),
        (
            "ml5DenseIntermediateSize",
            m.dense_intermediate_size,
            1,
            1 << 18,
        ),
        ("ml5MoeLatentSize", m.moe_latent_size, 1, 1 << 16),
        ("ml5IndexNHeads", m.index_n_heads, 1, 1 << 10),
        ("ml5IndexHeadDim", m.index_head_dim, 1, 1 << 10),
        ("ml5IndexTopK", m.index_top_k, 1, 1 << 22),
    ] {
        if !(lo..=hi).contains(&value) {
            return refuse(format!(
                "mistral_large5 {name} {value} is outside {lo}..={hi}"
            ));
        }
    }
    Ok(())
}

/// Parses an optional `TURBOSPARK_KV_BITS` value. Absent or empty/whitespace
/// means `KvQuant::Off`; any other value goes through [`model_io::KvQuant::parse`]
/// so a misspelling fails loudly instead of silently running FP16.
fn parse_kv_quant_env(raw: Option<&str>) -> Result<model_io::KvQuant, String> {
    let Some(raw) = raw else {
        return Ok(model_io::KvQuant::Off);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(model_io::KvQuant::Off);
    }
    model_io::KvQuant::parse(trimmed).map_err(|e| format!("TURBOSPARK_KV_BITS={raw:?}: {e}"))
}

/// Reads `TURBOSPARK_KV_BITS` at open (`off|2|3|3.5|4`, unset means `Off`).
pub fn kv_quant_from_env() -> Result<model_io::KvQuant, String> {
    match std::env::var("TURBOSPARK_KV_BITS") {
        Ok(raw) => parse_kv_quant_env(Some(&raw)),
        Err(std::env::VarError::NotPresent) => Ok(model_io::KvQuant::Off),
        Err(e) => Err(format!("TURBOSPARK_KV_BITS: {e}")),
    }
}

/// Why `--kv-bits` cannot open this install, or `None` when it can.
///
/// [`gpu::KvQuantTables::new`] and [`gpu::KvCacheManager::new_with_kv_quant`]
/// both PANIC on an unsupported head_dim rather than returning a `Result`
/// (see their own docs): they are lower-level contracts that assume the
/// caller already checked, and this is that check, translated into the
/// `RealForwardError::Unsupported` every other open-time refusal in this
/// file uses.
pub(crate) fn kv_quant_unsupported_reason(
    expecting: &ArchConfig,
    kv_quant: model_io::KvQuant,
) -> Option<String> {
    if !kv_quant.is_on() {
        return None;
    }
    // Inkling 2 keeps its K/V in its own per-slot rings and full-attention
    // rows (`families/inkling2`), reading the shared cache's cursor only, so
    // a quantized cache would quantize nothing it reads.
    if expecting.family == model_io::ModelFamily::Inkling2Loop {
        return Some(
            "--kv-bits does not reach inkling2_loop: its K/V live in the family's own SWA \
             rings and full-attention rows, not in the shared KV cache"
                .to_string(),
        );
    }
    // It has not run the two gates `--kv-bits` owes per family.
    if expecting.family == model_io::ModelFamily::AceFlashLoop {
        return Some("--kv-bits is not gated on ace_flash_loop".to_string());
    }
    // The sparse path past `index_top_k` reads FP16 rows by position, and the
    // family has not run the gates `--kv-bits` owes.
    if expecting.family == model_io::ModelFamily::MistralLarge5 {
        return Some(
            "--kv-bits does not reach mistral_large5: its indexed attention reads FP16 rows"
                .to_string(),
        );
    }
    if !model_io::rht_supported(expecting.full_head_dim) {
        return Some(format!(
            "--kv-bits needs a full head_dim that is a power of two in 32..=512; this install's \
             is {} (see docs/TRUBOQUANT.md)",
            expecting.full_head_dim
        ));
    }
    let num_layers = expecting.num_layers as usize;
    let has_eligible_layer = expecting
        .full_attention_layer_mask
        .iter()
        .enumerate()
        .any(|(layer, &mask)| model_io::layer_is_quantized(kv_quant, mask, layer, num_layers));
    if !has_eligible_layer {
        return Some(
            "--kv-bits has nothing to quantize on this install: every full-attention layer is \
             excluded by the last-layer rule, or there are no full-attention layers at all"
                .to_string(),
        );
    }
    None
}

pub(crate) type ExpertStreamersResult = (
    Vec<Option<streaming::PreadExpertStreamer>>,
    Vec<Vec<gpu::MetalBuffer>>,
    Option<model_io::PackedExpertsLayout>,
    // The RESOLVED slot count. Handed back rather than recomputed by the
    // caller because `Auto` reads the machine, so a second evaluation is not
    // guaranteed to agree with the one the buffers were allocated against.
    usize,
    // The RESOLVED residency mode, carried with the buffers for the same
    // reason as the slot count. The runner must report what actually opened.
    model_io::ResolvedExpertResidency,
    // MAPPED residency, `None` per layer unless the seam is on. Carries the
    // Metal buffers FIRST so they drop before the mappings they alias, the
    // same declaration-order contract `slot_buffers` has against `streamers`.
    MappedResidency,
    // What became of the wiring request.
    ExpertSlotWiringOutcome,
);

/// The routed experts read in place out of an `mmap` rather than `pread`-copied
/// into pinned slots (`streaming::MappedExpertLayer`).
///
/// Empty unless `TURBOSPARK_EXPERT_RESIDENCY=mapped`. When it is on, NO streamer
/// is opened and no slot is allocated -- which is the entire point, since the
/// slot cache is 70-90% of the measured peak of every MoE install. Both halves
/// stay `Vec`s indexed by layer so the decode path branches on
/// `buffers[layer].is_some()` and never on a mode flag it could disagree with.
#[derive(Default)]
pub(crate) struct MappedResidency {
    /// Declared BEFORE `layers` so the buffers drop first: each aliases its
    /// mapping with no deallocator, so the mapping must outlive it
    /// (`gpu::resident_metal`'s module docs).
    pub(crate) buffers: Vec<Option<gpu::MetalBuffer>>,
    pub(crate) layers: Vec<Option<streaming::MappedExpertLayer>>,
}

/// Reads the residency seam. UNSET is the `pread` streamer, so an install that
/// opened before this existed opens the same way and no frozen footprint row
/// moves without someone asking for it (AGENTS.md Gotcha 35's discipline: the
/// harnesses that measure this must not sense it).
///
/// Deliberately an env seam rather than a CLI flag for now, matching how
/// `TURBOSPARK_ROUTED_BATCH` and `TURBOSPARK_BATCHED_GEMV` landed: both arms must
/// produce identical tokens, so it is an A/B seam first and a feature second.
pub(crate) fn mapped_residency_requested() -> bool {
    std::env::var("TURBOSPARK_EXPERT_RESIDENCY")
        .map(|v| v.eq_ignore_ascii_case("mapped"))
        .unwrap_or(false)
}

/// The process-wide wiring request (`model_io::ExpertSlotWiring`), set by a
/// front end before it opens. Process-wide rather than an open argument
/// because the one front end that exposes it (the app, through `crates/ffi`)
/// applies one setting to every session it loads, and threading it through
/// every `RealForwardRunner::open_*` would touch each caller for no
/// difference in behavior. 0 = auto, 1 = on, 2 = off.
static EXPERT_SLOT_WIRING: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Sets the wiring request for later opens in this process.
pub fn set_expert_slot_wiring(mode: model_io::ExpertSlotWiring) {
    let v = match mode {
        model_io::ExpertSlotWiring::Auto => 0,
        model_io::ExpertSlotWiring::On => 1,
        model_io::ExpertSlotWiring::Off => 2,
    };
    EXPERT_SLOT_WIRING.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The wiring request an open uses: `TURBOSPARK_EXPERT_SLOTS_WIRED` (`1` on,
/// `0` off, read once) wins over [`set_expert_slot_wiring`], so a measuring
/// arm is never overridden by a front end's setting.
pub fn effective_expert_slot_wiring() -> model_io::ExpertSlotWiring {
    static ENV: std::sync::OnceLock<Option<model_io::ExpertSlotWiring>> =
        std::sync::OnceLock::new();
    let env =
        *ENV.get_or_init(
            || match std::env::var("TURBOSPARK_EXPERT_SLOTS_WIRED").as_deref() {
                Ok("1") => Some(model_io::ExpertSlotWiring::On),
                Ok("0") => Some(model_io::ExpertSlotWiring::Off),
                _ => None,
            },
        );
    env.unwrap_or(
        match EXPERT_SLOT_WIRING.load(std::sync::atomic::Ordering::Relaxed) {
            1 => model_io::ExpertSlotWiring::On,
            2 => model_io::ExpertSlotWiring::Off,
            _ => model_io::ExpertSlotWiring::Auto,
        },
    )
}

/// What became of one open's wiring request, for the runner to report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSlotWiringOutcome {
    /// The request as [`effective_expert_slot_wiring`] read it.
    pub requested: model_io::ExpertSlotWiring,
    /// Whether the slot cache is wired.
    pub active: bool,
    /// Bytes wired; 0 when inactive.
    pub wired_bytes: u64,
    /// Why it is not active, `None` when it is.
    pub reason: Option<String>,
}

impl ExpertSlotWiringOutcome {
    fn inactive(requested: model_io::ExpertSlotWiring, reason: impl Into<String>) -> Self {
        Self {
            requested,
            active: false,
            wired_bytes: 0,
            reason: Some(reason.into()),
        }
    }
}

/// Resolves the residency REQUEST (flag or default) to the mode this open
/// takes. THE ONE RESOLVER FOR EVERY CALLER: the open itself, the CLI's and
/// server's pre-open `committed_breakdown` sizing and the startup lines all
/// go through here, so the budget arithmetic and the allocation cannot
/// disagree about which mode was chosen -- which is ROADMAP P1 item 3's
/// "pick residency mode FIRST, then slot count only if streamed" as one
/// function rather than as an ordering convention.
///
/// `Auto` defers to the `TURBOSPARK_EXPERT_RESIDENCY=mapped` seam when it is
/// set -- that seam predates the flag and every mapped test and probe drives
/// it -- and otherwise to the memory-headroom rule. The caller supplies the
/// already-read layout cost so this decision is identical before and during
/// open.
pub fn resolve_expert_residency(
    requested: model_io::ExpertResidency,
    physical_bytes: u64,
    resident_bytes: u64,
    bytes_per_slot: u64,
    mapped_supported: bool,
) -> model_io::ResolvedExpertResidency {
    use model_io::{ExpertResidency, ResolvedExpertResidency};
    match requested {
        ExpertResidency::Mapped => ResolvedExpertResidency::Mapped,
        ExpertResidency::Streamed => ResolvedExpertResidency::Streamed,
        // Decided before this resolver by `resident_experts_decision`; a
        // caller that skipped it still gets the mode it asked for.
        ExpertResidency::Resident => ResolvedExpertResidency::Resident,
        ExpertResidency::Auto => {
            let should_map = mapped_residency_requested()
                || (mapped_supported
                    && model_io::auto_residency_prefers_mapped(
                        physical_bytes,
                        resident_bytes,
                        bytes_per_slot,
                    ));
            if should_map {
                ResolvedExpertResidency::Mapped
            } else {
                ResolvedExpertResidency::Streamed
            }
        }
    }
}

/// Resolve the same policy before Metal allocation, when only an install path
/// and its architecture are available. The runtime open repeats the layout
/// read and carries its resolved answer out of `open_expert_streamers`; this
/// helper makes the CLI, server, FFI and app admission checks use the same
/// inputs rather than assuming every `Auto` open is streamed.
#[cfg(target_os = "macos")]
pub fn resolve_expert_residency_for_install(
    dir: &Path,
    family: model_io::ModelFamily,
    requested: model_io::ExpertResidency,
    physical_bytes: u64,
) -> Result<model_io::ResolvedExpertResidency, String> {
    let resident_bytes = std::fs::metadata(dir.join("model_weights.bin"))
        .map(|m| m.len())
        .unwrap_or(0);
    let layout = model_io::load_packed_experts_layout(
        dir,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )
    .ok();
    let (bytes_per_slot, table_bytes) = layout.as_ref().map(expert_table_bytes).unwrap_or((0, 0));
    // Admission does not know whether the open will attach a DFlash2
    // drafter, so it answers as if not; the open below decides with it and
    // falls to streamed when a verify will run. Headroom is read live here
    // and again at the open, so the two can also differ if memory moves.
    if resident_experts_for(
        requested,
        family,
        layout.as_ref(),
        resident_bytes,
        table_bytes,
        false,
    )? {
        return Ok(model_io::ResolvedExpertResidency::Resident);
    }
    let resolved = resolve_expert_residency(
        requested,
        physical_bytes,
        resident_bytes,
        bytes_per_slot,
        mapped_residency_supported(family),
    );
    guard_mapped_residency(
        mapped_explicitly(requested),
        resolved,
        mapped_working_set(resolved),
        resident_bytes,
        table_bytes,
    )
}

/// One slot's bytes across every layer, and the whole expert table's.
fn expert_table_bytes(layout: &model_io::PackedExpertsLayout) -> (u64, u64) {
    let per_slot = layout.layers.iter().map(|l| l.expert_stride).sum::<u64>();
    (
        per_slot,
        per_slot.saturating_mul(layout.experts_per_layer as u64),
    )
}

/// One token's routing must fit the slot cache outright, or
/// `streaming::ExpertCache::plan` aborts the process on the first routed
/// layer instead of failing the open. The router selects at most
/// `experts_per_layer` distinct experts and the open caps slots there, so
/// the demand is `min(top_k, experts_per_layer)`. `Auto` never resolves
/// below 16 and every streamed family caps top_k at 16 or less, so only an
/// explicit smaller slot count reaches this (qwen4 has its own copy).
fn check_routing_fits_slots(
    slots: usize,
    top_k: i64,
    experts_per_layer: usize,
) -> Result<(), RealForwardError> {
    let needed = usize::try_from(top_k.max(0))
        .unwrap_or(usize::MAX)
        .min(experts_per_layer);
    if slots < needed {
        return Err(RealForwardError::Unsupported(format!(
            "this install routes {needed} experts per token, which does not fit a {slots}-slot \
             cache; raise --expert-cache-slots to at least {needed}"
        )));
    }
    Ok(())
}

/// Whether mapped residency was asked for by name (the flag or the
/// `TURBOSPARK_EXPERT_RESIDENCY=mapped` seam) rather than picked by `Auto`.
pub(crate) fn mapped_explicitly(requested: model_io::ExpertResidency) -> bool {
    match requested {
        model_io::ExpertResidency::Mapped => true,
        model_io::ExpertResidency::Auto => mapped_residency_requested(),
        model_io::ExpertResidency::Streamed | model_io::ExpertResidency::Resident => false,
    }
}

/// Metal's recommended working set, asked only when mapped residency is on
/// the table. Zero when there is no device, which the guard reads as unknown.
#[cfg(target_os = "macos")]
fn mapped_working_set(resolved: model_io::ResolvedExpertResidency) -> u64 {
    if resolved != model_io::ResolvedExpertResidency::Mapped {
        return 0;
    }
    gpu::recommended_max_working_set().map_or(0, |(bytes, _)| bytes)
}

/// Mapped residency only where its mappings fit what the GPU keeps wired
/// (`model_io::mapped_residency_fits`; `docs/EXPERT_RESIDENCY.md` has the
/// measurement). Past that, mapped asked for by name is refused with the
/// reason, and `Auto` resolves down to the streamer, as it does everywhere.
pub(crate) fn guard_mapped_residency(
    explicit: bool,
    resolved: model_io::ResolvedExpertResidency,
    working_set_bytes: u64,
    resident_bytes: u64,
    table_bytes: u64,
) -> Result<model_io::ResolvedExpertResidency, String> {
    use model_io::ResolvedExpertResidency;
    if resolved != ResolvedExpertResidency::Mapped
        || model_io::mapped_residency_fits(working_set_bytes, resident_bytes, table_bytes)
    {
        return Ok(resolved);
    }
    if !explicit {
        return Ok(ResolvedExpertResidency::Streamed);
    }
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    Err(format!(
        "mapped expert residency refused: the GPU wires the whole {:.2} GiB expert table and \
         the {:.2} GiB resident weights, and with {:.0} GiB kept for the rest of the process \
         and the machine that exceeds Metal's {:.2} GiB recommended working set. Past it the \
         driver unwires layers and every routed pass re-reads a whole layer (measured 70 to \
         180 times slower, docs/EXPERT_RESIDENCY.md). Use streamed residency",
        gib(table_bytes),
        gib(resident_bytes),
        gib(model_io::MAPPED_WIRED_RESERVE_BYTES),
        gib(working_set_bytes)
    ))
}

/// Whether `family` has a mapped expert dispatch arm. Public so a host can
/// offer mapped residency only where an open would take it; the refusal
/// below names the same families.
pub fn mapped_residency_supported(family: model_io::ModelFamily) -> bool {
    matches!(
        family,
        model_io::ModelFamily::Gemma4
            | model_io::ModelFamily::QwenGdnMoe
            | model_io::ModelFamily::Llama
            | model_io::ModelFamily::Qwen3Moe
            | model_io::ModelFamily::GptOss
    )
}

/// REFUSED BY NAME, NEVER IGNORED, AND NEVER LEFT TO FAIL DOWNSTREAM.
///
/// The mapped arm exists at exactly one dispatch site
/// (`families/gemma4/moe.rs`), and `open_expert_streamers` nulls EVERY
/// streamer when this mode engages -- so an unwired family would reach its own
/// `.ok_or_else` and report "layer N has no packed-expert streamer", blaming
/// the INSTALL for a mode the caller chose. It is also one code change away
/// from the silent-ignore failure `TURBOSPARK_ROUTED_BATCH` actually shipped
/// with on the MoE `llama` family, where a caller measured the per-token
/// engine and would have reported it under the batched label (Gotcha 22).
/// Refuse where the request is MEANINGFUL and unserved.
///
/// A pure function of the family rather than an inline check, so the rule is
/// testable without an env var, a GPU or an install -- and so WIDENING it is
/// one edit here plus the family's own dispatch arm, with the test that names
/// every unwired family reddening until both are done.
pub fn mapped_residency_refusal(family: model_io::ModelFamily) -> Result<(), RealForwardError> {
    if matches!(
        family,
        model_io::ModelFamily::Gemma4
            | model_io::ModelFamily::QwenGdnMoe
            | model_io::ModelFamily::Llama
            | model_io::ModelFamily::Qwen3Moe
            | model_io::ModelFamily::GptOss
    ) {
        return Ok(());
    }
    Err(RealForwardError::Unsupported(format!(
        "mapped expert residency is not wired for {}; ask for streamed or auto \
         (--expert-residency, the expertResidency open option, or \
         TURBOSPARK_EXPERT_RESIDENCY) to use the pread expert streamer. Widening it is ROADMAP item 9, and \
         each family REPLACES this refusal rather than adding a branch to a silent path",
        family.as_str()
    )))
}

/// Whether `family` has a resident-expert flow: every routed expert in GPU
/// memory, routing and the MoE on the GPU, one command buffer per token.
/// `families/inkling2` copies the experts into its own buffers;
/// `QwenGdnMoe` reads them in place from the mapped layer buffers
/// ([`resident_maps_experts`]). Widening it is that family's own arm plus
/// this list.
pub fn resident_residency_supported(family: model_io::ModelFamily) -> bool {
    matches!(
        family,
        model_io::ModelFamily::Inkling2Loop | model_io::ModelFamily::QwenGdnMoe
    )
}

/// Whether `Auto` may pick resident experts for `family`. A measured default
/// needs the family's own verdict (root `AGENTS.md`). Inkling 2 has one.
/// `QwenGdnMoe` takes it by user decision (2026-12-12) on its KL gate, memory
/// oracle, paired runs and pressure test, and only where
/// [`resident_auto_needs_headroom`] passes (`docs/EXPERT_RESIDENCY.md`).
pub fn resident_auto_eligible(family: model_io::ModelFamily) -> bool {
    matches!(
        family,
        model_io::ModelFamily::Inkling2Loop | model_io::ModelFamily::QwenGdnMoe
    )
}

/// Whether `Auto` also checks memory measured at open before picking
/// resident for `family` (`model_io::resident_auto_headroom_fits`). Qwen 3.6
/// resident lost to streamed once other processes held about 4 GiB more than
/// an ordinary desktop load, so `auto` takes it only with headroom. An
/// explicit request is not checked.
pub fn resident_auto_needs_headroom(family: model_io::ModelFamily) -> bool {
    matches!(family, model_io::ModelFamily::QwenGdnMoe)
}

/// Whether `family`'s resident flow reads the experts in place from the
/// mapped layer buffers (the mapped open, then GPU routing) instead of
/// copying them. No copy means no 16.9 GiB of anonymous footprint on Qwen
/// 3.6 35B-A3B; the wiring cost is the same either way.
pub(crate) fn resident_maps_experts(family: model_io::ModelFamily) -> bool {
    matches!(family, model_io::ModelFamily::QwenGdnMoe)
}

/// Whether a measuring arm or a script asked for resident experts through
/// the environment: `TURBOSPARK_EXPERT_RESIDENCY=resident`, or the
/// `TURBOSPARK_INKLING2_RESIDENT_EXPERTS=1` seam the first tslab findings
/// were recorded under. Either one counts as an explicit request.
fn resident_residency_env_requested() -> bool {
    std::env::var("TURBOSPARK_EXPERT_RESIDENCY").is_ok_and(|v| v.eq_ignore_ascii_case("resident"))
        || std::env::var("TURBOSPARK_INKLING2_RESIDENT_EXPERTS").as_deref() == Ok("1")
}

/// The resident-expert decision, pure so it is testable without a device.
///
/// The fit rule is mapped residency's (`model_io::mapped_residency_fits`):
/// the resident weights plus the whole expert table plus the measured 10 GiB
/// reserve within Metal's recommended working set. Resident copies wire the
/// same bytes a mapping would, so the same bound applies; on the Inkling 2
/// Mini that is 3.0 + 14.6 + 10 = 27.6 GiB against a 36 GB M4 Max's
/// 28.1 GiB.
///
/// - `Resident` (or the env request): refused by name on a family without a
///   resident flow, and refused with the numbers when it does not fit.
/// - `Auto`: resident when the family has the flow, is `auto_eligible` and it
///   fits, unless the mapped seam is set; otherwise the caller's
///   mapped/streamed rule runs.
/// - `Streamed` and `Mapped`: never resident.
#[allow(clippy::too_many_arguments)]
pub fn resident_experts_decision(
    requested: model_io::ExpertResidency,
    env_requested: bool,
    supported: bool,
    auto_eligible: bool,
    family_name: &str,
    working_set_bytes: u64,
    resident_bytes: u64,
    table_bytes: u64,
) -> Result<bool, String> {
    use model_io::ExpertResidency;
    let explicit = match requested {
        ExpertResidency::Resident => true,
        ExpertResidency::Auto if env_requested => true,
        ExpertResidency::Auto => false,
        ExpertResidency::Streamed | ExpertResidency::Mapped => return Ok(false),
    };
    let fits = model_io::mapped_residency_fits(working_set_bytes, resident_bytes, table_bytes);
    if !explicit {
        return Ok(supported && auto_eligible && fits && !mapped_residency_requested());
    }
    if !supported {
        return Err(format!(
            "resident expert residency is not wired for {family_name}; ask for streamed or auto"
        ));
    }
    if !fits {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        return Err(format!(
            "resident expert residency refused: the {:.2} GiB expert table and the {:.2} GiB \
             resident weights, with {:.0} GiB kept for the rest of the process and the machine, \
             exceed Metal's {:.2} GiB recommended working set. Use streamed or auto",
            gib(table_bytes),
            gib(resident_bytes),
            gib(model_io::MAPPED_WIRED_RESERVE_BYTES),
            gib(working_set_bytes)
        ));
    }
    Ok(true)
}

/// [`resident_experts_decision`] with this process's env and device. The
/// device is only asked when the family has a resident flow.
#[cfg(target_os = "macos")]
/// Whether an install's expert blobs have resident kernels: Inkling 2's
/// native NVFP4/MXFP8 pairs, LookAtMyQuant's coded pair, and any GGUF block
/// type with an Inkling pair (the streamed pair over GPU-written blob
/// tables, `gpu::encode_inkling2_gguf_bind_rows`). Anything else streams.
fn resident_blobs_supported(
    family: model_io::ModelFamily,
    layout: Option<&model_io::PackedExpertsLayout>,
) -> bool {
    // Qwen 3.6's GPU routing feeds the INT4-affine pair only
    // (`families::qwen::QwenGpuRouting::build` refuses the rest), so an
    // install with GGUF or MXFP4 experts streams. Judged by the open's own
    // layout derivation so the two cannot disagree.
    if family == model_io::ModelFamily::QwenGdnMoe {
        use crate::real_forward_layout::{routed_layouts_from_layout, RoutedBlobLayout};
        return layout.is_some_and(|l| {
            routed_layouts_from_layout(l, family).is_ok_and(|layers| {
                !layers.is_empty()
                    && layers.iter().all(|r| {
                        r.phase1 == RoutedBlobLayout::Affine && r.phase2 == RoutedBlobLayout::Affine
                    })
            })
        });
    }
    if family != model_io::ModelFamily::Inkling2Loop {
        return true;
    }
    let Some(first) = layout
        .and_then(|l| l.layers.first())
        .and_then(|l| l.experts.first())
    else {
        return true;
    };
    first.sub_tensors.contains_key("lamq_fmt")
        || first.sub_tensors.get("gate").is_some_and(|g| {
            matches!(g.dtype.as_str(), "inkling2_nvfp4" | "inkling2_mxfp8")
                || gpu::Inkling2GgufExpertType::from_dtype(&g.dtype)
                    .is_some_and(|t| t != gpu::Inkling2GgufExpertType::Mxfp4)
        })
}

/// Whether the install at `dir` can open with resident experts at all: its
/// family has a resident flow and its expert blobs have resident kernels (an
/// Inkling 2 GGUF install's do not). Fit against the working set is a
/// separate question (`resident_experts_decision`).
pub fn install_resident_experts_supported(dir: &Path, family: model_io::ModelFamily) -> bool {
    let layout = model_io::load_packed_experts_layout(
        dir,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )
    .ok();
    resident_residency_supported(family) && resident_blobs_supported(family, layout.as_ref())
}

/// The `Auto` gates beyond fit: the family's verdict, no DFlash2 verify, and
/// headroom where the family asks for it. `headroom_fits` reads live memory,
/// so it runs only when its answer matters.
fn resident_auto_allowed(
    family: model_io::ModelFamily,
    will_verify: bool,
    headroom_fits: impl FnOnce() -> bool,
) -> bool {
    resident_auto_eligible(family)
        && !will_verify
        && (!resident_auto_needs_headroom(family) || headroom_fits())
}

/// `will_verify`: the open attaches a DFlash2 drafter whose batched verify
/// needs a slot cache, so `Auto` must not pick resident (the open refuses
/// that combination by name).
fn resident_experts_for(
    requested: model_io::ExpertResidency,
    family: model_io::ModelFamily,
    layout: Option<&model_io::PackedExpertsLayout>,
    resident_bytes: u64,
    table_bytes: u64,
    will_verify: bool,
) -> Result<bool, String> {
    let supported =
        resident_residency_supported(family) && resident_blobs_supported(family, layout);
    let working_set = if supported {
        gpu::recommended_max_working_set().map_or(0, |(bytes, _)| bytes)
    } else {
        0
    };
    let env_requested = resident_residency_env_requested();
    // Only an Auto open consults the auto gates; an explicit request (the
    // mode or the env seam) ignores them.
    let auto_ok = requested == model_io::ExpertResidency::Auto
        && !env_requested
        && supported
        && resident_auto_allowed(family, will_verify, || {
            model_io::resident_auto_headroom_fits(
                gpu::physical_memory(),
                gpu::committed_memory_bytes(),
                resident_bytes.saturating_add(table_bytes),
            )
        });
    resident_experts_decision(
        requested,
        env_requested,
        supported,
        auto_ok,
        family.as_str(),
        working_set,
        resident_bytes,
        table_bytes,
    )
}

/// `max_slots` caps what `Auto` resolves to: the batched routed verify a
/// DFlash2 drafter drives binds at most `gpu::MAX_PREFILL_EXPERT_BINDINGS`
/// slots, so an open that will verify must not size the cache above it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn open_expert_streamers(
    dir: &Path,
    expecting: &ArchConfig,
    expert_cache_slots: ExpertCacheSlots,
    residency: model_io::ExpertResidency,
    resident_bytes: u64,
    max_bytes: u64,
    max_slots: Option<usize>,
    context: &mut gpu::MetalContext,
) -> Result<ExpertStreamersResult, RealForwardError> {
    open_expert_streamers_with(
        dir,
        expecting,
        expert_cache_slots,
        residency,
        resident_bytes,
        max_bytes,
        max_slots,
        context,
        None,
    )
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// [`open_expert_streamers`]; `force_unwired` carries the outcome of a failed
/// `Auto` lock into the second, unwired open.
#[allow(clippy::too_many_arguments)]
fn open_expert_streamers_with(
    dir: &Path,
    expecting: &ArchConfig,
    expert_cache_slots: ExpertCacheSlots,
    residency: model_io::ExpertResidency,
    resident_bytes: u64,
    max_bytes: u64,
    max_slots: Option<usize>,
    context: &mut gpu::MetalContext,
    force_unwired: Option<ExpertSlotWiringOutcome>,
) -> Result<ExpertStreamersResult, RealForwardError> {
    let requested_slots = expert_cache_slots;
    let layout =
        model_io::load_packed_experts_layout(dir, max_bytes).map_err(RealForwardError::Model)?;
    let num_layers = expecting.num_layers as usize;
    if layout.num_layers > 0 && layout.experts_per_layer != expecting.num_experts as usize {
        return Err(RealForwardError::Unsupported(format!(
            "packed_experts layout declares {} experts per layer, but the architecture declares {}",
            layout.experts_per_layer, expecting.num_experts
        )));
    }
    let (bytes_per_slot, table_bytes) = expert_table_bytes(&layout);
    let resolved_residency = resolve_expert_residency(
        residency,
        gpu::physical_memory(),
        resident_bytes,
        bytes_per_slot,
        mapped_residency_supported(expecting.family),
    );
    // The admission resolver above runs this same guard on the same inputs,
    // so admission and the open cannot disagree about the mode.
    let resolved_residency = guard_mapped_residency(
        mapped_explicitly(residency),
        resolved_residency,
        mapped_working_set(resolved_residency),
        resident_bytes,
        table_bytes,
    )
    .map_err(RealForwardError::Unsupported)?;
    // Resident experts: the family copies every expert into its own GPU
    // buffers and routes on the GPU, so the streamer below only has to exist.
    // It is sized at the routing minimum (top_k slots) and never read.
    let resident = resident_experts_for(
        residency,
        expecting.family,
        Some(&layout),
        resident_bytes,
        table_bytes,
        max_slots.is_some(),
    )
    .map_err(RealForwardError::Unsupported)?;
    let (expert_cache_slots, resolved_residency) = if resident {
        (
            ExpertCacheSlots::Fixed(expecting.top_k_experts.max(1) as usize),
            model_io::ResolvedExpertResidency::Resident,
        )
    } else {
        (expert_cache_slots, resolved_residency)
    };

    // THE SLOT CACHE IS SIZED `slots x layers x expert_stride`, AND THAT
    // PRODUCT IS A PROPERTY OF THE MODEL'S EXPERT GRANULARITY, NOT OF ITS
    // SIZE (ROADMAP Phase M2). A fine-grained MoE has many small experts --
    // Gemma 4 26B-A4B is 128 of ~3.2 MiB, so 16 slots over 30 layers pin
    // 1.5 GiB and the engine's ~2 GiB result follows. A COARSE one has few
    // large ones: Mixtral 8x7B is 8 experts of 108.9 MiB, so the same 16
    // slots over 32 layers want 54.5 GiB, and even `slots == num_experts`
    // pins the entire 27.2 GiB expert table, which is the opposite of
    // streaming.
    //
    // Two things follow, and both are cheap. A slot count ABOVE the expert
    // count can never help, so it is capped rather than allocated. And the
    // working set is reported in the error when the streamer cannot get its
    // memory, because "cannot allocate" without the number sends the reader
    // looking for a leak instead of at the arithmetic.
    // MAPPED RESIDENCY SHORT-CIRCUITS ALL OF THE ARITHMETIC BELOW, because
    // there is no slot cache to size: the kernels read each expert in place
    // out of its layer's mapping. Measured on the real Gemma 4 install, that
    // mapping costs 2.9 MiB of `phys_footprint` for the 30 buffer objects and
    // 0.1 MiB for the pages the GPU actually reads, against the 1.5-3.0 GiB
    // the slot cache pins for the same model (AGENTS.md Gotcha 19).
    //
    // The resolved slot count is still reported as the policy's answer rather
    // than 0, because it is what a caller printing a startup line has always
    // shown and a 0 there would read as "the cache is broken" rather than
    // "there is no cache".
    // A resident flow that reads in place (`resident_maps_experts`) opens
    // exactly these mappings; the family's decode then routes on the GPU.
    let maps_experts = resolved_residency == model_io::ResolvedExpertResidency::Mapped
        || (resolved_residency == model_io::ResolvedExpertResidency::Resident
            && resident_maps_experts(expecting.family));
    if maps_experts && layout.num_layers > 0 {
        mapped_residency_refusal(expecting.family)?;
        // Router indices span the architecture's expert count. Every mapped
        // index must therefore name a complete blob in this layout before it
        // can be forwarded as a Metal buffer offset.
        if !crate::expert_layout_validation::mapped_expert_count_matches(
            expecting.num_experts,
            layout.experts_per_layer,
        ) {
            return Err(RealForwardError::Unsupported(format!(
                "mapped expert residency needs packed_experts/layout.json expertsPerLayer \
                 ({}) to match the architecture's num_experts ({})",
                layout.experts_per_layer, expecting.num_experts
            )));
        }
        // The OTHER refusal this mode owes -- mapped residency against the
        // batched routed pair -- lives at that driver's own entry
        // (`families/gemma4/moe_batch.rs`) rather than here, because
        // `set_routed_batch_prefill` can flip that seam after open and an
        // env read here would miss the setter.
        let mut mapped = MappedResidency::default();
        // Blob positions are sequential over the ROUTED layers
        // (`ArchConfig::routed_layers`), so checkpoint layer L reads layout
        // position `routed_position(L)`: `L - lead` for `deepseek2`'s dense
        // lead, `L` on every family that routes all its layers, and the MoE
        // rank on `mistral_large5`'s interleave. Unrouted layers get None
        // holes, which is safe because their FFN never consults the routed
        // path.
        mapped.buffers.resize_with(num_layers, || None);
        mapped.layers.resize_with(num_layers, || None);
        for (position, layer) in expecting.routed_layers().into_iter().enumerate() {
            if layer >= num_layers {
                break;
            }
            let entry = layout
                .layers
                .iter()
                .find(|l| l.layer == position)
                .ok_or_else(|| {
                    RealForwardError::Unsupported(format!(
                        "packed_experts layout missing blob position {position} (checkpoint \
                         layer {layer})"
                    ))
                })?;
            let stream_layout = streaming::StreamLayout::from_packed_experts_layer(entry, dir);
            let mapped_layer = streaming::MappedExpertLayer::open(stream_layout).map_err(|e| {
                RealForwardError::Unsupported(format!("mapped expert layer {layer}: {e}"))
            })?;
            let bytes = mapped_layer.page_aligned_bytes();
            let buffer =
                gpu::wrap_page_aligned_no_copy(context.device(), bytes.as_ptr(), bytes.len())
                    .map_err(RealForwardError::Gpu)?;
            mapped.buffers[layer] = Some(buffer);
            mapped.layers[layer] = Some(mapped_layer);
        }
        let resolved = expert_cache_slots
            .resolve(
                gpu::physical_memory(),
                resident_bytes,
                layout.layers.iter().map(|l| l.expert_stride).sum::<u64>(),
            )
            .min(layout.experts_per_layer.max(1));
        let mut streamers: Vec<Option<streaming::PreadExpertStreamer>> = Vec::new();
        streamers.resize_with(num_layers, || None);
        let slot_buffers = vec![Vec::new(); num_layers];
        return Ok((
            streamers,
            slot_buffers,
            Some(layout),
            resolved,
            resolved_residency,
            mapped,
            ExpertSlotWiringOutcome::inactive(
                effective_expert_slot_wiring(),
                "mapped residency has no slot cache",
            ),
        ));
    }

    let experts_per_layer = layout.experts_per_layer.max(1);
    // ONE additional slot costs this much across the whole model, which is
    // the quantity the `Auto` policy divides its budget by. Summed over the
    // real per-layer strides rather than `layers * max(stride)`, because
    // ROADMAP Phase S's candidate has a layer 29 at 1.6x its siblings and
    // the model-wide maximum over-states the cost by 35% there.
    let bytes_per_slot = layout.layers.iter().map(|l| l.expert_stride).sum::<u64>();
    let requested_wiring = force_unwired
        .as_ref()
        .map(|o| o.requested)
        .unwrap_or_else(effective_expert_slot_wiring);
    let resolve = |wired: bool| {
        expert_cache_slots
            .resolve_wired(
                gpu::physical_memory(),
                resident_bytes,
                bytes_per_slot,
                wired,
            )
            .min(expert_cache_slots.cap_for(Some(expecting.family)))
            .min(experts_per_layer)
            .min(max_slots.unwrap_or(usize::MAX))
    };
    // Detection before allocation: a wired cache the OS limit cannot hold is
    // never allocated at the wired budget. Only `Auto` degrades; `On` goes on
    // to `mlock` and is refused there, so a measuring arm cannot run unwired.
    let mut wiring = match &force_unwired {
        Some(outcome) => outcome.clone(),
        None if layout.num_layers == 0 => {
            ExpertSlotWiringOutcome::inactive(requested_wiring, "no streamed experts")
        }
        None if !requested_wiring.wants_wired(expecting.family) => {
            ExpertSlotWiringOutcome::inactive(
                requested_wiring,
                match requested_wiring {
                    model_io::ExpertSlotWiring::Off => "off",
                    _ => "not measured to pay on this family",
                },
            )
        }
        None => {
            let wanted = bytes_per_slot.saturating_mul(resolve(true) as u64);
            match streaming::wire_limit_bytes() {
                Some(limit)
                    if wanted > limit && requested_wiring == model_io::ExpertSlotWiring::Auto =>
                {
                    ExpertSlotWiringOutcome::inactive(
                        requested_wiring,
                        format!(
                            "wired cache {:.1} GiB exceeds the wire limit {:.1} GiB",
                            wanted as f64 / GIB,
                            limit as f64 / GIB
                        ),
                    )
                }
                _ => ExpertSlotWiringOutcome {
                    requested: requested_wiring,
                    active: true,
                    wired_bytes: 0,
                    reason: None,
                },
            }
        }
    };
    let expert_cache_slots = resolve(wiring.active);
    if layout.num_layers > 0 {
        check_routing_fits_slots(
            expert_cache_slots,
            expecting.top_k_experts,
            experts_per_layer,
        )?;
    }
    let working_set = bytes_per_slot * expert_cache_slots as u64;
    let mut streamers: Vec<Option<streaming::PreadExpertStreamer>> = Vec::new();
    // Read once per open, like the other streamer seams: every layer's
    // cache must run the same policy or a run measures a mixture.
    let cache_policy =
        streaming::ExpertCachePolicy::from_env().map_err(RealForwardError::Unsupported)?;
    let experts_layout = if layout.num_layers > 0 {
        // Unrouted layers (a dense lead, `mistral_large5`'s dense and
        // FFN-less layers) carry no expert blob: they get None holes, and the
        // flow (which indexes by CHECKPOINT layer) never consults them.
        let routed = expecting.routed_layers();
        for layer in 0..num_layers {
            let Some(position) = routed.iter().position(|&l| l == layer) else {
                streamers.push(None);
                continue;
            };
            let entry = layout
                .layers
                .iter()
                .find(|l| l.layer == position)
                .ok_or_else(|| {
                    RealForwardError::Unsupported(format!(
                        "packed_experts layout missing blob position {position} (checkpoint \
                         layer {layer})"
                    ))
                })?;
            let stream_layout = streaming::StreamLayout::from_packed_experts_layer(entry, dir);
            let streamer = streaming::PreadExpertStreamer::open(
                stream_layout,
                expert_cache_slots,
                cache_policy,
            )
            .map_err(|e| {
                RealForwardError::Unsupported(format!(
                    "expert streamer: {e} (this install's slot cache wants {:.1} GiB of pinned \
                     host memory: {expert_cache_slots} slots x {num_layers} layers x \
                     {:.1} MiB per expert. That product is set by expert GRANULARITY -- a \
                     coarse MoE like Mixtral 8x7B has 8 experts of ~109 MiB where Gemma 4 has \
                     128 of ~3.2 MiB -- so lower `--expert-cache-slots`, or use a \
                     fine-grained checkpoint)",
                    working_set as f64 / (1024.0 * 1024.0 * 1024.0),
                    entry.expert_stride as f64 / (1024.0 * 1024.0),
                ))
            })?;
            streamers.push(Some(streamer));
        }
        if matches!(cache_policy, streaming::ExpertCachePolicy::LfuDecay { .. }) {
            foundation::engaged!("expert_cache_decay");
        }
        Some(layout)
    } else {
        streamers.resize_with(num_layers, || None);
        None
    };

    if wiring.active {
        // Before the no-copy wrap, so every pass reads pages the kernel cannot
        // compress (docs/QWEN4_EXP.md, "Why larger expert caches lose").
        let mut wired = 0u64;
        for streamer in streamers.iter_mut().flatten() {
            match streamer.wire_slots() {
                Ok(bytes) => wired += bytes,
                Err(e) if wiring.requested == model_io::ExpertSlotWiring::Auto => {
                    // Drop the larger cache (unwiring it) and open again at
                    // the unwired budget: an unwired cache above that budget
                    // is the configuration that measured slower.
                    let reason = format!("mlock failed after {:.1} GiB: {e}", wired as f64 / GIB);
                    drop(streamers);
                    return open_expert_streamers_with(
                        dir,
                        expecting,
                        requested_slots,
                        residency,
                        resident_bytes,
                        max_bytes,
                        max_slots,
                        context,
                        Some(ExpertSlotWiringOutcome::inactive(wiring.requested, reason)),
                    );
                }
                Err(e) => {
                    return Err(RealForwardError::Unsupported(format!(
                        "expert slot wiring is on: {e} after {:.1} GiB (check `ulimit -l` and \
                         `sysctl vm.user_wire_limit`, lower the slot count, or set wiring to auto)",
                        wired as f64 / GIB
                    )));
                }
            }
        }
        wiring.wired_bytes = wired;
        foundation::engaged!("expert_slots_wired");
    }

    let mut slot_buffers: Vec<Vec<gpu::MetalBuffer>> = Vec::with_capacity(streamers.len());
    for streamer in &streamers {
        match streamer {
            Some(s) => {
                let mut wrapped = Vec::with_capacity(expert_cache_slots);
                for slot in 0..expert_cache_slots {
                    let (ptr, len) = s.slot_allocation(slot);
                    wrapped.push(
                        gpu::wrap_page_aligned_no_copy(context.device(), ptr, len)
                            .map_err(RealForwardError::Gpu)?,
                    );
                }
                slot_buffers.push(wrapped);
            }
            None => slot_buffers.push(Vec::new()),
        }
    }

    Ok((
        streamers,
        slot_buffers,
        experts_layout,
        expert_cache_slots,
        resolved_residency,
        MappedResidency::default(),
        wiring,
    ))
}

#[cfg(test)]
mod tests {
    use super::{
        arch_dims, check_routing_fits_slots, guard_mapped_residency, kv_quant_unsupported_reason,
        mapped_residency_refusal, mapped_residency_supported, parse_kv_quant_env,
        resolve_expert_residency, validate_arch_config, ARCH_DIM_CEILINGS,
    };
    use model_io::ModelFamily;

    #[test]
    fn kv_bits_env_parses_documented_widths_and_refuses_typos() {
        assert_eq!(parse_kv_quant_env(None).unwrap(), model_io::KvQuant::Off);
        assert_eq!(
            parse_kv_quant_env(Some("")).unwrap(),
            model_io::KvQuant::Off
        );
        assert_eq!(
            parse_kv_quant_env(Some("  ")).unwrap(),
            model_io::KvQuant::Off
        );
        assert_eq!(
            parse_kv_quant_env(Some("off")).unwrap(),
            model_io::KvQuant::Off
        );
        assert_eq!(
            parse_kv_quant_env(Some("2")).unwrap(),
            model_io::KvQuant::TurboQuant {
                k_bits: 2,
                v_bits: 2,
            }
        );
        assert_eq!(
            parse_kv_quant_env(Some("3")).unwrap(),
            model_io::KvQuant::TurboQuant {
                k_bits: 3,
                v_bits: 3,
            }
        );
        assert_eq!(
            parse_kv_quant_env(Some("3.5")).unwrap(),
            model_io::KvQuant::TurboQuant {
                k_bits: 3,
                v_bits: 4,
            }
        );
        assert_eq!(
            parse_kv_quant_env(Some("4")).unwrap(),
            model_io::KvQuant::TurboQuant {
                k_bits: 4,
                v_bits: 4,
            }
        );
        assert!(parse_kv_quant_env(Some("5")).is_err());
    }

    #[test]
    fn kv_bits_is_refused_by_name_on_inkling2() {
        let on = model_io::KvQuant::parse("3").unwrap();
        let why = kv_quant_unsupported_reason(&model_io::inkling2_mini(), on)
            .expect("Inkling 2 must refuse --kv-bits");
        assert!(why.contains("inkling2_loop"), "{why}");
        assert_eq!(
            kv_quant_unsupported_reason(&model_io::inkling2_mini(), model_io::KvQuant::Off),
            None
        );
    }

    /// EVERY family is listed, not a sample, so adding a `ModelFamily`
    /// variant without deciding this question leaves it out of the sweep and
    /// the count assertion below reddens. The alternative -- a wildcard or a
    /// three-family sample -- is what lets a new family inherit an answer
    /// nobody gave it (AGENTS.md Gotchas 24, 37 and 39, and `crates/bench`
    /// Gotcha 16's no-wildcard-arm rule).
    const EVERY_FAMILY: &[ModelFamily] = &[
        ModelFamily::Gemma4,
        ModelFamily::QwenGdnMoe,
        ModelFamily::DeepseekV4Flash,
        ModelFamily::Llama,
        ModelFamily::Qwen3Moe,
        ModelFamily::GptOss,
        ModelFamily::QwenGdnDense,
        ModelFamily::MuseGlimmer,
        ModelFamily::Qwen4Exp,
        ModelFamily::Spark25,
        ModelFamily::Qwen3Dense,
        ModelFamily::MiniMaxM2,
        ModelFamily::Qwen2Dense,
        ModelFamily::Qwen3Vl,
        // Refused deliberately: no mapped arm in the flint dispatch's
        // mapped residency yet (it is wired, untested, in `moe.rs`).
        ModelFamily::Flint,
        // Refused deliberately: mapped residency over the compressed MLA
        // cache has no mapped arm in the deepseek2 dispatch, and the family
        // opens fine on the streamed path.
        ModelFamily::Deepseek2,
        // Refused deliberately: DENSE, no routed experts to map.
        ModelFamily::Lfm3,
        // Admitted by the flow's mapped arm, but no gate has run it yet.
        ModelFamily::UnlimitedOcr2,
        // Refused deliberately: no decode flow yet. Its ~15 GiB expert table
        // would not pass `mapped_residency_fits` on a 36 GB Mac anyway.
        ModelFamily::Inkling2Loop,
        // Refused deliberately: DENSE, no routed experts to map.
        ModelFamily::Gemma3,
        // Refused deliberately: DENSE, no routed experts to map.
        ModelFamily::Gemma2,
        // Refused deliberately: no decode flow yet, and its 44.6 GiB expert
        // table would not fit a 36 GB Mac mapped.
        ModelFamily::MistralLarge5,
        // Refused deliberately: DENSE, no routed experts to map.
        ModelFamily::AceFlashLoop,
    ];

    /// A manifest dimension past its ceiling is refused at open,
    /// before `DecodeScratch` or the KV cache is sized from it, and every
    /// shipped baseline stays inside the ceilings.
    #[test]
    fn manifest_dims_past_the_ceiling_are_refused_and_baselines_pass() {
        let baselines = [
            model_io::deepseek_v2_lite_16b(),
            model_io::deepseek_vl2_tiny(),
            model_io::minimax_m2(),
            model_io::gemma4_26b_a4b(),
            model_io::gemma4_12b_dense(),
            model_io::unlimited_ocr2_12l(),
            model_io::muse_glimmer_30b(),
            model_io::deepseek_v4_flash_284b_a13b(),
            model_io::flint_40b_a2_5b(),
            model_io::gpt_oss_20b(),
            model_io::mixtral_8x7b(),
            model_io::spark_x25_4b(),
            model_io::qwen_gdn_dense_27b(),
            model_io::qwen_gdn_moe_35b_a3b(),
            model_io::qwen3_30b_a3b(),
            model_io::qwen3_4b(),
            model_io::qwen2_5_7b(),
            model_io::qwen4_exp_125b_a6b(),
            model_io::qwen3_vl_4b(),
            model_io::lfm3_1_7b(),
            model_io::mistral5_nano_95b_a7b(),
            model_io::ace_flash_lm(),
        ];
        for arch in &baselines {
            for ((name, ceiling), value) in ARCH_DIM_CEILINGS.iter().zip(arch_dims(arch)) {
                assert!(
                    (0..=*ceiling).contains(&value),
                    "{} {name} {value} is past its ceiling {ceiling}",
                    arch.family.as_str()
                );
            }
        }

        let mut arch = model_io::gemma4_26b_a4b();
        arch.vocab_size = 1 << 40;
        let error = validate_arch_config(&arch).expect_err("a 2^40 vocabulary");
        assert!(error.to_string().contains("vocab_size"), "{error}");
        let mut arch = model_io::gemma4_26b_a4b();
        arch.num_heads = 1 << 20;
        let error = validate_arch_config(&arch).expect_err("a million heads");
        assert!(error.to_string().contains("num_heads"), "{error}");
        let mut arch = model_io::gemma4_26b_a4b();
        arch.hidden_size = -1;
        assert!(validate_arch_config(&arch).is_err(), "a negative width");
    }

    /// The published baseline passes, and each `mistral_large5` invariant
    /// refuses with its own message, so a dropped check reddens its own case
    /// rather than passing on another check's refusal.
    #[test]
    fn mistral5_block_is_validated_and_confined_to_its_family() {
        let ok = model_io::mistral5_nano_95b_a7b();
        validate_arch_config(&ok).expect("the published baseline validates");

        let refused = |mutate: &dyn Fn(&mut model_io::ArchConfig), needle: &str| {
            let mut arch = model_io::mistral5_nano_95b_a7b();
            mutate(&mut arch);
            let error = validate_arch_config(&arch).expect_err(needle).to_string();
            assert!(error.contains(needle), "{needle}: {error}");
        };
        refused(
            &|a| a.family = ModelFamily::QwenGdnMoe,
            "need the mistral_large5 family",
        );
        refused(
            &|a| a.mistral5.ffn_layer_kinds.pop().map(drop).unwrap_or(()),
            "FFN kinds for",
        );
        refused(&|a| a.mistral5.ffn_layer_kinds[0] = 3, "FFN kind 3");
        refused(&|a| a.full_attention_layer_mask[0] = 2, "not 2");
        refused(&|a| a.full_attention_layer_mask[0] = 8, "kind 8 is not");
        refused(&|a| a.mistral5.num_householder = 0, "ml5NumHouseholder");
        refused(
            &|a| a.mistral5.num_residual_streams = 9,
            "ml5NumResidualStreams",
        );
        refused(&|a| a.mistral5.moe_latent_size = -1, "ml5MoeLatentSize");

        // Another family carrying the block would move its expert blobs
        // (`routed_layers` switches on it).
        let mut other = model_io::qwen_gdn_moe_35b_a3b();
        other.mistral5 = model_io::mistral5_nano_95b_a7b().mistral5;
        let error = validate_arch_config(&other)
            .expect_err("stray block")
            .to_string();
        assert!(error.contains("declares a mistral_large5 block"), "{error}");
    }

    fn assert_invalid_kv_dimension(name: &str, value: i64, mutate: fn(&mut model_io::ArchConfig)) {
        let mut arch = model_io::gemma4_26b_a4b();
        mutate(&mut arch);
        let error = validate_arch_config(&arch).expect_err(name);
        assert_eq!(
            error.to_string(),
            format!("unsupported: {name} must be positive, got {value}")
        );
    }

    #[test]
    fn negative_swa_kv_heads_are_refused_before_gpu_allocation() {
        assert_invalid_kv_dimension("num_kv_heads", -4_294_967_294, |arch| {
            arch.num_kv_heads = -4_294_967_294
        });
    }

    #[test]
    fn zero_full_kv_heads_are_refused_before_gpu_allocation() {
        assert_invalid_kv_dimension("num_full_kv_heads", 0, |arch| arch.num_full_kv_heads = 0);
    }

    #[test]
    fn zero_swa_head_dim_is_refused_before_gpu_allocation() {
        assert_invalid_kv_dimension("head_dim", 0, |arch| arch.head_dim = 0);
    }

    #[test]
    fn negative_full_head_dim_is_refused_before_gpu_allocation() {
        assert_invalid_kv_dimension("full_head_dim", -1, |arch| arch.full_head_dim = -1);
    }

    /// The resident decision on the Inkling 2 Mini's numbers: 3.01 GiB
    /// resident weights and a 14.62 GiB table against a 36 GB M4 Max's
    /// 28.08 GiB working set (fits with the 9 GiB reserve) and a 24 GB
    /// machine's 16 GiB (does not).
    #[test]
    fn resident_experts_auto_takes_it_only_where_it_fits_and_explicit_refuses_by_name() {
        use model_io::ExpertResidency as R;
        let gib = |g: f64| (g * (1u64 << 30) as f64) as u64;
        let (weights, table) = (gib(3.01), gib(14.62));
        let (big, small) = (gib(28.08), gib(16.0));
        let d = |req, env, supported, ws| {
            super::resident_experts_decision(
                req, env, supported, supported, "f", ws, weights, table,
            )
        };
        // Auto: resident where the family has the flow and it fits.
        assert_eq!(d(R::Auto, false, true, big), Ok(true));
        assert_eq!(d(R::Auto, false, true, small), Ok(false));
        assert_eq!(d(R::Auto, false, false, big), Ok(false));
        // An unknown working set (0) never fits.
        assert_eq!(d(R::Auto, false, true, 0), Ok(false));
        // Explicit: refused by name, never silently streamed.
        assert_eq!(d(R::Resident, false, true, big), Ok(true));
        assert!(d(R::Resident, false, true, small)
            .unwrap_err()
            .contains("working set"));
        assert!(d(R::Resident, false, false, big)
            .unwrap_err()
            .contains("not wired for f"));
        // The env request is explicit too.
        assert!(d(R::Auto, true, false, big).is_err());
        // Streamed and mapped are never resident, whatever fits.
        assert_eq!(d(R::Streamed, true, true, big), Ok(false));
        assert_eq!(d(R::Mapped, true, true, big), Ok(false));
        assert!(super::resident_residency_supported(
            model_io::ModelFamily::Inkling2Loop
        ));
        assert!(!super::resident_residency_supported(
            model_io::ModelFamily::Gemma4
        ));
    }

    /// Qwen 3.6's resident flow: `Auto` takes it only with headroom measured
    /// at open and no DFlash2 verify; Inkling 2's skips the headroom check.
    #[test]
    fn qwen_resident_experts_auto_needs_headroom_and_no_verify() {
        use model_io::{ExpertResidency as R, ModelFamily as F};
        let gib = |g: f64| (g * (1u64 << 30) as f64) as u64;
        let (weights, table, big) = (gib(1.74), gib(16.88), gib(64.0));
        assert!(super::resident_residency_supported(F::QwenGdnMoe));
        assert!(super::resident_auto_eligible(F::QwenGdnMoe));
        assert!(super::resident_auto_eligible(F::Inkling2Loop));
        assert!(super::resident_auto_needs_headroom(F::QwenGdnMoe));
        assert!(!super::resident_auto_needs_headroom(F::Inkling2Loop));
        assert!(super::resident_auto_allowed(F::QwenGdnMoe, false, || true));
        assert!(!super::resident_auto_allowed(F::QwenGdnMoe, false, || {
            false
        }));
        assert!(
            !super::resident_auto_allowed(F::QwenGdnMoe, true, || true),
            "a DFlash2 verify needs slots"
        );
        assert!(super::resident_auto_allowed(
            F::Inkling2Loop,
            false,
            || panic!("Inkling 2 reads no headroom")
        ));
        assert!(!super::resident_auto_allowed(F::Inkling2Loop, true, || {
            true
        }));
        assert!(!super::resident_auto_allowed(F::Qwen3Moe, false, || true));
        assert!(super::resident_maps_experts(F::QwenGdnMoe));
        assert!(!super::resident_maps_experts(F::Inkling2Loop));
        let d = |req| {
            super::resident_experts_decision(req, false, true, false, "q", big, weights, table)
        };
        assert_eq!(d(R::Auto), Ok(false));
        assert_eq!(d(R::Resident), Ok(true));
        // The same fit guard as mapped: 1.74 + 16.88 + 9 <= 28.08 on a 36 GB
        // M4 Max, but not on a machine with 24 GiB of working set.
        let at = |ws| {
            super::resident_experts_decision(
                R::Resident,
                false,
                true,
                false,
                "q",
                ws,
                weights,
                table,
            )
        };
        assert_eq!(at(gib(28.08)), Ok(true));
        assert!(at(gib(24.0)).unwrap_err().contains("working set"));
    }

    #[test]
    fn mapped_residency_is_served_on_gemma4_and_refused_by_name_everywhere_else() {
        assert_eq!(
            EVERY_FAMILY.len(),
            ModelFamily::ALL.len(),
            "a ModelFamily variant was added without deciding whether it serves \
             mapped expert residency; add it to EVERY_FAMILY and to the dispatch \
             site, or leave it refused deliberately"
        );
        for &family in EVERY_FAMILY {
            // The public predicate hosts gate on must name the same families
            // the open refuses, or a host offers mapped where it then fails.
            assert_eq!(
                mapped_residency_supported(family),
                mapped_residency_refusal(family).is_ok(),
                "{}",
                family.as_str()
            );
            match mapped_residency_refusal(family) {
                Ok(()) => assert!(
                    matches!(
                        family,
                        ModelFamily::Gemma4
                            | ModelFamily::QwenGdnMoe
                            | ModelFamily::Llama
                            | ModelFamily::Qwen3Moe
                            | ModelFamily::GptOss
                    ),
                    "{} accepts mapped residency but has no mapped arm at its \
                     dispatch site; a family that accepts it and does not serve it \
                     runs the streamed engine under the mapped label",
                    family.as_str()
                ),
                Err(err) => {
                    assert_ne!(family, ModelFamily::Gemma4);
                    let text = err.to_string();
                    // The seam the caller actually SET has to appear, or the
                    // message cannot be connected to the thing that caused it
                    // -- which is the whole difference between this and the
                    // downstream "layer N has no packed-expert streamer".
                    assert!(
                        text.contains("TURBOSPARK_EXPERT_RESIDENCY"),
                        "the refusal must name the seam; got {text}"
                    );
                    assert!(
                        text.contains(family.as_str()),
                        "the refusal must name the family it declined; got {text}"
                    );
                }
            }
        }
    }

    #[test]
    fn auto_residency_uses_memory_headroom_only_for_wired_families() {
        let bytes_per_slot = 30 * 3_355_443;
        assert_eq!(
            resolve_expert_residency(
                model_io::ExpertResidency::Auto,
                16 * 1024 * 1024 * 1024,
                13 * 1024 * 1024 * 1024,
                bytes_per_slot,
                true,
            ),
            model_io::ResolvedExpertResidency::Mapped
        );
        assert_eq!(
            resolve_expert_residency(
                model_io::ExpertResidency::Auto,
                16 * 1024 * 1024 * 1024,
                13 * 1024 * 1024 * 1024,
                bytes_per_slot,
                false,
            ),
            model_io::ResolvedExpertResidency::Streamed
        );
        assert_eq!(
            resolve_expert_residency(
                model_io::ExpertResidency::Streamed,
                16 * 1024 * 1024 * 1024,
                13 * 1024 * 1024 * 1024,
                bytes_per_slot,
                true,
            ),
            model_io::ResolvedExpertResidency::Streamed
        );
    }

    /// Fish Audio Drama 3's trunk (resident, expert table) against the
    /// 36 GiB M4 Max's 28.08 GiB working set: decoded 180 times slower mapped.
    const DRAMA3: (u64, u64) = (2_558_993_664, 18_124_701_696);
    const WORKING_SET: u64 = 30_150_000_000;

    #[test]
    fn mapped_residency_past_the_wired_budget_is_refused_by_name_or_resolved_down() {
        use model_io::ResolvedExpertResidency::{Mapped, Streamed};
        let (resident, table) = DRAMA3;
        let err = guard_mapped_residency(true, Mapped, WORKING_SET, resident, table)
            .expect_err("asked for by name, a table past the budget is refused");
        assert!(
            err.contains("16.88 GiB expert table")
                && err.contains("EXPERT_RESIDENCY.md")
                && err.contains("streamed"),
            "{err}"
        );
        assert_eq!(
            guard_mapped_residency(false, Mapped, WORKING_SET, resident, table),
            Ok(Streamed),
            "Auto resolves down to the streamer"
        );
        assert_eq!(
            guard_mapped_residency(true, Streamed, WORKING_SET, resident, table),
            Ok(Streamed),
            "a streamed open is never touched"
        );
        // A table that fits, and the same table with no working set known.
        assert_eq!(
            guard_mapped_residency(true, Mapped, WORKING_SET, resident, table / 2),
            Ok(Mapped)
        );
        assert!(guard_mapped_residency(true, Mapped, 0, resident, table / 2).is_err());
    }

    /// A slot count below one token's routing makes `ExpertCache::plan`
    /// abort on the first routed layer, so the open must refuse it instead.
    #[test]
    fn slot_cache_smaller_than_one_tokens_routing_is_refused_at_open() {
        // `--expert-cache-slots 8` (the smallest allowed value) against a
        // checkpoint routing 16 of 128 experts.
        let err = check_routing_fits_slots(8, 16, 128).expect_err("8 slots cannot hold top-16");
        assert!(err.to_string().contains("--expert-cache-slots"), "{err}");
        // Exactly top_k fits, and the real Gemma 4 install (top-8 of 128)
        // at the smallest allowed slot count still opens.
        assert!(check_routing_fits_slots(16, 16, 128).is_ok());
        assert!(check_routing_fits_slots(8, 8, 128).is_ok());
        // The router never selects more than `experts_per_layer` distinct
        // experts, and the open caps slots there too, so a top_k past the
        // expert count is not refused by this check.
        assert!(check_routing_fits_slots(4, 8, 4).is_ok());
    }
}
