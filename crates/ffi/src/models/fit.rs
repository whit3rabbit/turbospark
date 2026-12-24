//! Hardware fit recommendations and context ladders.

use catalog::Catalog;
use serde_json::json;

/// `Fit` for a probed repository, or `None` when the header yielded no shape.
///
/// **THE `mapped` TERM HERE IS THE PUBLISHED CHECKPOINT, NOT THE `.gturbo`
/// THIS PORT WOULD WRITE**, and the two genuinely differ -- `CatalogEntry`
/// carries `download_bytes` and `install_bytes` as separate fields for that
/// reason. It is close for a GGUF (`recommend::discover` relies on the same
/// approximation and says why: the expert blobs are written verbatim and only
/// the small resident core is transcoded) and looser for an MLX repository.
/// The JSON says `mappedSource: "download"` so a caller can label it rather
/// than present it as an install size.
///
/// `counted` is unaffected: it is built from the arch and the expert stride,
/// which are properties of the checkpoint rather than of the container.
pub(super) fn probe_fit(
    report: &catalog::ProbeReport,
    context: u32,
    slots: model_io::ExpertCacheSlots,
    guard: model_io::LoadGuard,
    trained: Option<u32>,
) -> Option<serde_json::Value> {
    let physical = runtime::physical_memory();
    if physical == 0 || report.arch.is_none() {
        return None;
    }
    let shape = catalog::Shape {
        install_bytes: report.download_bytes.unwrap_or(0),
        expert_stride: report.expert_stride,
        arch: report.arch.clone(),
        // Nothing is frozen for an arbitrary repository, so this is
        // arithmetic or it is nothing. A curated row's measurement is
        // substituted by `recommend::from_entry`, which is a different
        // question and a different call.
        measured_counted: None,
        mtp_draft: None,
        resident_experts: report.resident_experts(residency_room()),
    };
    let fit = catalog::fit(&shape, physical, context, slots, guard);
    let ladder = catalog::context_ladder(&shape, physical, slots, guard, trained);
    Some(json!({
        "contextLadder": ladder_json(&ladder),
        "trainedContext": trained,
        "verdict": verdict_name(fit.verdict),
        "verdictSummary": fit.verdict.as_str(),
        "runs": fit.verdict.runs(),
        "countedBytes": fit.counted,
        "countedSource": counted_source(fit.counted_source),
        "mappedBytes": fit.mapped,
        "mappedSource": "download",
        "slotCacheSlots": fit.slots,
        "slotCacheBytes": fit.slot_cache_bytes,
        "kvBytes": fit.kv_bytes,
        "residentBytes": fit.resident_bytes,
        "largestContext": fit.largest_context,
        "context": context,
    }))
}

/// A context ladder as JSON.
///
/// **THE CALLER MUST NOT EXTRAPOLATE FROM ONE RUNG.** KV is not linear in the
/// window: a sliding-window layer is a ring capped at `sliding_window + 128`
/// and stops growing past it. Measured 4,096 -> 131,072 on the shipped
/// baselines, Mistral 7B grows 32x while Gemma 4 grows 9x. That is the whole
/// reason this is computed here rather than left to a multiplication.
pub(super) fn ladder_json(rungs: &[catalog::LadderRung]) -> Vec<serde_json::Value> {
    rungs
        .iter()
        .map(|r| {
            json!({
                "context": r.context,
                "kvBytes": r.kv_bytes,
                // The MTP drafter's bytes at this window, already inside
                // `counted`. 0 when no draft depth is counted.
                "mtpBytes": r.mtp_bytes,
                "counted": r.counted,
                "verdict": verdict_name(r.verdict),
                "runs": r.verdict.runs(),
                "pastTrained": r.past_trained,
                "isTrainedMax": r.is_trained_max,
                "isLargestFitting": r.is_largest_fitting,
            })
        })
        .collect()
}

/// The decode band and the chip it was taken on.
///
/// `measuredOnThisChip` is false when the only frozen row belongs to other
/// silicon. A host must NAME the chip in that case: tok/s does not transfer,
/// and reporting a band as this machine's answer would be a claim nothing
/// measured.
pub(super) fn throughput_json(band: Option<&catalog::ThroughputBand>) -> Option<serde_json::Value> {
    band.map(|b| {
        json!({
            "minTokensPerSecond": b.min,
            "maxTokensPerSecond": b.max,
            "chip": b.chip,
            "measuredOnThisChip": b.this_machine,
        })
    })
}

/// One spelling of the verdict enum, so `ts_recommend_json` and
/// `ts_probe_json` cannot disagree about what `"tight"` is called.
pub(super) fn verdict_name(verdict: catalog::FitVerdict) -> &'static str {
    match verdict {
        catalog::FitVerdict::Resident => "resident",
        catalog::FitVerdict::Streams => "streams",
        catalog::FitVerdict::Tight => "tight",
        catalog::FitVerdict::Refused => "refused",
        catalog::FitVerdict::Unknown => "unknown",
    }
}

/// Where a counted figure came from. `unknown` is not `0`; see
/// `catalog::CountedSource`.
pub(super) fn counted_source(source: catalog::CountedSource) -> &'static str {
    match source {
        catalog::CountedSource::Measured => "measured",
        catalog::CountedSource::Estimated => "estimated",
        catalog::CountedSource::Unknown => "unknown",
    }
}

/// The context ladder for an INSTALLED model, read off its own manifest.
///
/// Answers "what would a longer window cost me", which is a different
/// question from the one `ts_recommend_json` answers and cannot be derived
/// from it: KV is not linear in the window, so a caller multiplying a
/// 4,096 figure is 3.5x high on a sliding-window family.
///
/// Reads the same three things `ts_session_open` reads -- the manifest's
/// `ArchConfig`, its trained window, and what the install commits -- so the
/// ladder and the open cannot disagree about what fits.
pub(crate) fn context_ladder_json(
    path: &str,
    slots: model_io::ExpertCacheSlots,
    guard: model_io::LoadGuard,
    draft: &DraftRequest,
) -> Result<String, String> {
    let dir = std::path::Path::new(path);
    let arch = repack::peek_manifest_arch(dir)?;
    let trained = repack::trained_context_meta::peek(dir);
    let physical = runtime::physical_memory();
    if physical == 0 {
        return Err("no physical memory probe available on this platform".to_string());
    }
    let mtp_draft = install_mtp_draft(dir, &arch, draft);
    let resident_experts = install_resident_experts(dir, &arch, physical);
    let shape = catalog::Shape {
        install_bytes: catalog::directory_bytes(dir),
        expert_stride: expert_stride_of(dir, &arch),
        arch: Some(arch),
        measured_counted: None,
        mtp_draft,
        resident_experts,
    };
    let rungs = catalog::context_ladder(&shape, physical, slots, guard, trained);
    Ok(json!({
        "path": path,
        "trainedContext": trained,
        // The MTP draft depth the rungs count (an adaptive open's cap, or
        // `auto`'s 2), 0 when none: `off`, a block drafter, another family,
        // or an install without a head. Under `auto` a rung the head does not
        // fit beside counts none (`mtpBytes` 0): the open drops it there.
        "mtpDraftDepth": mtp_draft.map_or(0, |d| d.depth),
        "rungs": ladder_json(&rungs),
    })
    .to_string())
}

/// The speculation a host will open with, as the fit reads it: the open's
/// own `speculation` and `speculativeDrafter`, parsed by the open's own
/// parsers so the two cannot accept different spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct DraftRequest {
    pub speculation: runtime::Speculation,
    pub drafter: runtime::SpeculativeDrafter,
}

impl DraftRequest {
    pub(crate) fn parse(
        speculation: &Option<serde_json::Value>,
        drafter: Option<&str>,
    ) -> Result<Self, String> {
        Ok(Self {
            speculation: crate::open::speculation(speculation)?,
            drafter: crate::open::drafter(drafter)?,
        })
    }

    /// The MTP draft an open would build a head at when the install carries
    /// one, without an install to ask: a block, or an adaptive open's CAP
    /// (the head's state is sized by the deepest round); `auto` at
    /// `MtpDraftPolicy::AUTO_DEPTH`, optional (on by default for a headed
    /// qwen4_exp install, docs/QWEN4_EXP.md 2026-12-09, and dropped where it
    /// does not fit); depth 0 for `off` and a block drafter. For an install,
    /// [`install_mtp_draft`] asks the open's own policy instead.
    pub(crate) fn catalog_draft(&self) -> catalog::DraftAsk {
        if matches!(
            self.drafter,
            runtime::SpeculativeDrafter::Dflash | runtime::SpeculativeDrafter::Dflash2
        ) {
            return catalog::DraftAsk::default();
        }
        match self.speculation {
            runtime::Speculation::Block(n) | runtime::Speculation::Adaptive(n) => {
                catalog::DraftAsk {
                    depth: n as usize,
                    optional: false,
                }
            }
            runtime::Speculation::Auto => catalog::DraftAsk {
                depth: runtime::MtpDraftPolicy::AUTO_DEPTH,
                optional: true,
            },
            runtime::Speculation::Off => catalog::DraftAsk::default(),
        }
    }
}

/// The MTP head an open of the install at `dir` would build, decided by the
/// open's own `resolve_drafter` and `draft_policies` (the resident index,
/// kilobytes) and sized by its `mtpLayers` stride: what
/// `runtime::resolve_open_context` counts, so the ladder and the open agree.
fn install_mtp_draft(
    dir: &std::path::Path,
    arch: &model_io::ArchConfig,
    draft: &DraftRequest,
) -> Option<catalog::MtpDraft> {
    use model_io::ModelFamily::{MistralLarge5, Qwen4Exp};
    if !matches!(arch.family, Qwen4Exp | MistralLarge5) || draft.catalog_draft().depth == 0 {
        return None;
    }
    let choice = runtime::resolve_drafter(draft.drafter, dir);
    let (depth, optional) = match runtime::draft_policies(&choice, draft.speculation).mtp {
        runtime::MtpDraftPolicy::Fixed(depth) => (depth, false),
        // `auto` opens a present head at depth 2 unless the open declines it
        // (`runtime::resolve_open_context`): a vision tower always does, and
        // a window it does not fit beside does, which the fit models with
        // `optional`. Headless installs fall out below (no stride).
        // mistral_large5's `auto` never opens its head.
        runtime::MtpDraftPolicy::Auto if arch.family == Qwen4Exp && !arch.vision.is_active() => {
            (runtime::MtpDraftPolicy::AUTO_DEPTH, true)
        }
        _ => return None,
    };
    Some(catalog::MtpDraft {
        depth,
        head_expert_stride: model_io::qwen4_mtp_head_expert_stride(dir)?,
        optional,
    })
}

/// Whether an `auto` open of the install at `dir` keeps its experts resident:
/// the open's own resolver, so the ladder is priced in the mode that opens.
///
/// A request the resolver refuses (only the `TURBOSPARK_EXPERT_RESIDENCY` seam
/// can make one here) is priced streamed; the open reports the refusal.
#[cfg(target_os = "macos")]
fn install_resident_experts(
    dir: &std::path::Path,
    arch: &model_io::ArchConfig,
    physical: u64,
) -> catalog::ResidentExperts {
    match runtime::resolve_expert_residency_for_install(
        dir,
        arch.family,
        model_io::ExpertResidency::Auto,
        physical,
    ) {
        Ok(model_io::ResolvedExpertResidency::Resident) => catalog::ResidentExperts::Yes,
        _ => catalog::ResidentExperts::No,
    }
}

/// The engine, and so its resolver, exists only on macOS.
#[cfg(not(target_os = "macos"))]
fn install_resident_experts(
    _dir: &std::path::Path,
    _arch: &model_io::ArchConfig,
    _physical: u64,
) -> catalog::ResidentExperts {
    catalog::ResidentExperts::No
}

/// One routed expert's bytes for an install on disk, or `None` when it is
/// dense.
///
/// The layout file is the authority, and a missing one means DENSE rather
/// than an error, because that is exactly what a dense install looks like.
///
/// **THE MEAN STRIDE OF THE ROUTED LAYERS, NOT THE MAXIMUM.** The layout lists
/// only the layers that have experts, and the mean is over those, not over the
/// model's `num_layers`: a family with dense layers has fewer. `Fit` multiplies
/// it by the same routed count, which gives back `sum(per-layer strides)`. A mixed
/// sub-4-bit install has one layer 1.6x its siblings and the model-wide
/// maximum over-states a slot by 35% (`model-io` Gotcha 2), which would walk
/// a fitting model down the verdict ladder for a reason nothing measured.
fn expert_stride_of(dir: &std::path::Path, arch: &model_io::ArchConfig) -> Option<u64> {
    if arch.num_experts <= 0 {
        return None;
    }
    let layout = model_io::load_packed_experts_layout(
        dir,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )
    .ok()?;
    let layers = layout.layers.len() as u64;
    if layers == 0 {
        return None;
    }
    let total: u64 = layout.layers.iter().map(|l| l.expert_stride).sum();
    Some(total / layers)
}

/// Ranks curated models by hardware fit for this machine at `context`.
///
/// **`guard` MUST match what the host will OPEN with.** This ranking and
/// `ts_session_open`'s refusal share one budget by construction, which is
/// what makes a recommendation trustworthy; a hub ranking under `relaxed`
/// while its sessions open under `strict` promises a fit the loader then
/// refuses, in the one place the user cannot see the two disagree.
fn evidence_name(evidence: catalog::Evidence) -> &'static str {
    match evidence {
        catalog::Evidence::Discovered => "discovered",
        catalog::Evidence::Caveat => "caveat",
        catalog::Evidence::Runs => "runs",
        catalog::Evidence::Verified => "verified",
    }
}

/// What decides whether `auto` keeps experts resident here, read now, as the
/// open reads it. `None` without a Metal device.
fn residency_room() -> Option<catalog::ResidencyRoom> {
    runtime::recommended_max_working_set().map(|(working_set_bytes, _)| catalog::ResidencyRoom {
        working_set_bytes,
        committed_bytes: runtime::committed_memory_bytes(),
    })
}

/// This machine as the fit arithmetic sees it. Shared by every caller that
/// builds a `catalog::Machine`, so a ranking and a hub search compare against
/// the same memory figure.
pub(super) fn local_machine(guard: model_io::LoadGuard) -> Result<catalog::Machine, String> {
    let physical = runtime::physical_memory();
    if physical == 0 {
        return Err("no physical memory probe available on this platform".to_string());
    }
    let (working_set, chip) = match runtime::recommended_max_working_set() {
        Some((bytes, name)) => (Some(bytes), name),
        None => (None, String::new()),
    };
    Ok(catalog::Machine {
        physical_bytes: physical,
        working_set_bytes: working_set,
        load_guard: guard,
        residency_room: residency_room(),
        chip,
    })
}

pub(crate) fn recommend_json_with_progress<F>(
    context: Option<u32>,
    slots: model_io::ExpertCacheSlots,
    guard: model_io::LoadGuard,
    probe: bool,
    draft: &DraftRequest,
    mut on_progress: F,
) -> Result<String, String>
where
    F: FnMut(u32, u32),
{
    let machine = local_machine(guard)?;
    let catalog = Catalog::embedded()?;
    let entries: Vec<&catalog::CatalogEntry> = catalog.entries().collect();
    let context_val = context.unwrap_or(4096);
    let recommendations = if probe {
        // The offline arm below has no shape for any row, so it has no head
        // to count either; only the probed arm sizes one.
        catalog::recommend_catalog_probed_with_draft(
            &entries,
            &catalog::Client::with_timeout(std::time::Duration::from_secs(15)),
            &machine,
            context_val,
            slots,
            draft.catalog_draft(),
            |done, total| on_progress(done as u32, total as u32),
        )?
    } else {
        catalog::recommend_catalog(&entries, &machine, context_val, slots)
    };
    let rows: Vec<_> = recommendations
        .into_iter()
        .map(|r| {
            let alias = match &r.origin {
                catalog::Origin::Catalog(a) => a.clone(),
                catalog::Origin::Discovered { repo, .. } => repo.clone(),
            };
            json!({
                "alias": alias,
                "name": r.name,
                "family": r.family,
                "verdict": verdict_name(r.fit.verdict),
                "verdictSummary": r.fit.verdict.as_str(),
                "runs": r.fit.verdict.runs(),
                "countedBytes": r.fit.counted,
                // **NEVER RENDER AN ESTIMATE AS A MEASUREMENT.** A row nothing
                // has read reports `unknown` here rather than a zero, which is
                // the distinction `CountedSource` exists for and the one the
                // detail pane presented as "Zero KB" before it had this.
                "countedSource": counted_source(r.fit.counted_source),
                // The qwen4_exp MTP drafter's bytes, already inside
                // `countedBytes`: nonzero only on the probed arm, for a row
                // that pins a head file, when the options name a depth.
                "mtpBytes": r.fit.mtp_bytes,
                "installBytes": r.fit.mapped,
                "slotCacheSlots": r.fit.slots,
                "largestContext": r.fit.largest_context,
                "notes": r.notes,
                // How much is known about this row: `discovered` was only
                // probed, `caveat`/`runs` were run here, `verified` has a
                // frozen gate or oracle row. Ranking already sorts by it; a
                // host showing the list should say which it is.
                "evidence": evidence_name(r.evidence),
                // The artifact is far smaller than its own name claims (a
                // mislabelled or truncated upload). Ranked last among equals;
                // worth a warning badge.
                "suspicious": r.suspicious,
                // Chip-matched, unchanged: a caller reading these two got
                // this machine's own measurement and still does.
                "toksPerSecondMin": r.measured.as_ref().map(|m| m.decode_tok_s_min),
                "toksPerSecondMax": r.measured.as_ref().map(|m| m.decode_tok_s_max),
                // May belong to other silicon; carries its chip so it can be
                // labelled rather than passed off as this machine's.
                "throughput": throughput_json(r.throughput.as_ref()),
            })
        })
        .collect();
    serde_json::to_string(&rows).map_err(|e| e.to_string())
}

#[cfg(all(test, target_os = "macos"))]
#[path = "fit_tests.rs"]
mod tests;
