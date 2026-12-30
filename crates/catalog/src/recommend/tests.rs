use super::*;
use crate::Catalog;

const GIB: u64 = 1024 * 1024 * 1024;

fn m4_max() -> Machine {
    Machine {
        physical_bytes: 36 * GIB,
        working_set_bytes: Some(27 * GIB),
        load_guard: model_io::LoadGuard::default(),
        residency_room: None,
        chip: "Apple M4 Max".to_string(),
    }
}

fn ranked(machine: &Machine, context: u32) -> Vec<Recommendation> {
    ranked_at(machine, context, model_io::ExpertCacheSlots::Auto)
}

fn ranked_at(
    machine: &Machine,
    context: u32,
    slots: model_io::ExpertCacheSlots,
) -> Vec<Recommendation> {
    let catalog = Catalog::embedded().expect("the embedded catalog parses");
    let entries: Vec<&CatalogEntry> = catalog.entries().collect();
    recommend_catalog(&entries, machine, context, slots)
}

/// Qwen3.8's recommended install carries the MTP head. Both rows are
/// verified on this chip and the head's speculative decode floor sits above
/// the trunk's, so wherever both fit the head must rank first.
#[test]
fn the_mtp_install_outranks_the_headless_qwen38_where_both_fit() {
    let out = ranked(&m4_max(), 4096);
    let position = |alias: &str| {
        out.iter()
            .position(|r| matches!(&r.origin, Origin::Catalog(a) if a == alias))
            .unwrap_or_else(|| panic!("{alias} is not ranked"))
    };
    let (mtp, headless) = (position("qwen38-27b-mtp"), position("qwen38-27b"));
    assert_eq!(out[mtp].evidence, Evidence::Verified);
    assert!(
        mtp < headless,
        "qwen38-27b-mtp ranks {mtp}, behind qwen38-27b at {headless}"
    );
}

/// The development machine at the protocol window: the rows with frozen
/// evidence come first, and `gemma4` -- the install every frozen Gemma
/// row is measured against -- is one of them.
#[test]
fn the_measured_rows_lead_on_the_machine_they_were_measured_on() {
    let out = ranked(&m4_max(), 4096);
    let gemma = out
        .iter()
        .position(|r| matches!(&r.origin, Origin::Catalog(a) if a == "gemma4"))
        .expect("gemma4 is ranked");
    // Not a fixed place in the list: rows with frozen evidence order by
    // speed, so a smaller verified model may rank above it.
    for r in &out[..=gemma] {
        assert_eq!(
            (r.evidence, r.fit.counted_source),
            (Evidence::Verified, CountedSource::Measured),
            "{:?} ranks above gemma4 without frozen evidence",
            r.origin
        );
    }
    for r in out.iter().take(4) {
        assert_eq!(r.evidence, Evidence::Verified);
        assert_eq!(r.fit.counted_source, CountedSource::Measured);
        // And every one of them says what configuration its number holds
        // at, because nothing offline knows what `Auto` would resolve to.
        assert!(
            r.notes.iter().any(|n| n.contains("expert-cache slots")),
            "{:?} quotes a measured peak with no configuration: {:?}",
            r.origin,
            r.notes
        );
    }
}

/// **The unprobed arm must not pass off the slot floor as a resolved
/// count.** With no header there is no expert stride, so `Auto` divides by
/// nothing and returns `DEFAULT_CACHE_SLOTS` -- which is 16, which is what
/// the protocol pins, which would make the two look like agreement. On
/// this machine `Auto` really resolves Gemma 4 to 32 once the stride is
/// known, so the offline number is a measurement at a stated
/// configuration and never a prediction about this one.
#[test]
fn an_unprobed_row_does_not_pass_off_the_slot_floor_as_a_resolved_count() {
    let catalog = Catalog::embedded().unwrap();
    let gemma = catalog.get("gemma4").unwrap();
    let r = from_entry(
        gemma,
        &m4_max(),
        4096,
        model_io::ExpertCacheSlots::Auto,
        None,
    );
    assert_eq!(r.fit.counted_source, CountedSource::Measured);
    assert_eq!(r.fit.slots, 16, "the measured row's own configuration");
    assert!(r
        .notes
        .iter()
        .any(|n| n.contains("nothing here has read this checkpoint's header")));

    // **And the guard has to be able to SEE that**, which the row above
    // cannot show: the slot floor is 16 and the protocol pins 16, so
    // requiring them to match passes for the wrong reason. A row measured
    // at 32 slots is the input where the two rules part company -- it must
    // still apply offline, at its own stated configuration, rather than
    // being discarded for disagreeing with a count nobody resolved.
    let mut at_32 = gemma.clone();
    at_32.measured[0].expert_cache_slots = 32;
    at_32.measured[0].peak_footprint_mib = 3654;
    let r = from_entry(
        &at_32,
        &m4_max(),
        4096,
        model_io::ExpertCacheSlots::Auto,
        None,
    );
    assert_eq!(r.fit.counted_source, CountedSource::Measured);
    assert_eq!(r.fit.slots, 32);
    assert_eq!(r.fit.counted, 3654 * 1024 * 1024);
}

/// **A measured peak at 4,096 is not applied to an 8,192 request**, and
/// the row says why rather than silently reporting the wrong number.
#[test]
fn a_measured_peak_does_not_travel_across_context_windows() {
    let out = ranked(&m4_max(), 8192);
    let gemma = out
        .iter()
        .find(|r| r.origin == Origin::Catalog("gemma4".into()))
        .expect("gemma4 is in the table");
    assert!(gemma.measured.is_some(), "the row is still reported");
    assert_ne!(gemma.fit.counted_source, CountedSource::Measured);
    assert!(
        gemma.notes.iter().any(|n| n.contains("4096 context")),
        "the mismatch has to be stated: {:?}",
        gemma.notes
    );
}

/// An unknown chip matches no measured row, which is correct: a peak
/// taken on an M4 Max says nothing about an M2. Every row falls back to
/// `Unknown` rather than borrowing another machine's number.
#[test]
fn an_unrecognized_chip_borrows_nobody_elses_measurements() {
    let machine = Machine {
        physical_bytes: 16 * GIB,
        working_set_bytes: None,
        load_guard: model_io::LoadGuard::default(),
        residency_room: None,
        chip: "Some Other Silicon".to_string(),
    };
    for r in ranked(&machine, 4096) {
        assert!(
            r.measured.is_none(),
            "{:?} matched a foreign chip",
            r.origin
        );
        assert_eq!(r.fit.counted_source, CountedSource::Unknown);
    }
}

/// The working-set advisory is about the CANDIDATE, not the machine.
///
/// This machine's Metal working set (27 GiB) sits below its budget
/// (36 - 4 = 32 GiB), which is true of every unified-memory Mac over
/// 16 GB and says nothing about any particular model. What is worth
/// reporting is a candidate whose own allocations cross that line.
#[test]
fn the_working_set_advisory_is_about_the_candidate_and_not_the_machine() {
    let machine = m4_max();
    assert!(
        !machine.exceeds_working_set(3 * GIB),
        "an ordinary install is nowhere near the device limit"
    );
    assert!(machine.exceeds_working_set(30 * GIB));
    // No probe means no opinion, never a warning.
    assert!(!Machine {
        working_set_bytes: None,
        ..machine
    }
    .exceeds_working_set(300 * GIB));
}

/// **THE SLOT POLICY IS A PARAMETER AND HAS TO REACH THE ARITHMETIC.** It was
/// hardcoded to `Auto` here until a GUI needed to fit against the slot count
/// its own inspector is set to, and a caller that resolves slots differently
/// to this ranking would be shown a footprint it will not then allocate --
/// the same disagreement `Machine::load_guard` exists to prevent one term
/// over (Gotcha 9's last paragraph).
///
/// Read at 8,192, where `gemma4`'s 4,096 measurement is REPORTED rather than
/// applied, so `Fit::slots` is what the policy resolved rather than what the
/// frozen row states. Passing `Auto` for an unprobed row resolves the floor
/// of 16 by ignorance; an explicit 32 must survive to the answer.
#[test]
fn the_requested_slot_count_reaches_the_fit() {
    let auto = ranked_at(&m4_max(), 8192, model_io::ExpertCacheSlots::Auto);
    let fixed = ranked_at(&m4_max(), 8192, model_io::ExpertCacheSlots::Fixed(32));

    let slots_of = |rows: &[Recommendation]| {
        rows.iter()
            .find(|r| r.origin == Origin::Catalog("gemma4".into()))
            .expect("gemma4 is in the table")
            .fit
            .slots
    };

    assert_eq!(slots_of(&auto), 16, "the floor, resolved by ignorance");
    assert_eq!(slots_of(&fixed), 32, "the count the caller asked for");
}

#[test]
fn discovered_install_targets_quote_untrusted_shell_syntax() {
    let origin = Origin::Discovered {
        repo: "publisher/model name".to_string(),
        file: Some("model-Q4_K-$(touch /tmp/pwn)-it's.gguf".to_string()),
    };

    assert_eq!(
        origin.install_args(),
        [
            "--repo",
            "publisher/model name",
            "--file",
            "model-Q4_K-$(touch /tmp/pwn)-it's.gguf"
        ]
    );
    assert_eq!(
        origin.install_target(),
        "--repo 'publisher/model name' --file 'model-Q4_K-$(touch /tmp/pwn)-it'\"'\"'s.gguf'"
    );
}

/// A measured peak was taken without the MTP head, so once a draft depth
/// counts the head the peak is reported rather than applied, and the note
/// says why. Without a draft the same row still takes its measurement.
#[test]
fn a_measured_peak_is_not_applied_once_the_mtp_head_is_counted() {
    let catalog = Catalog::embedded().unwrap();
    let entry = catalog.get("qwen4-reap288").expect("qwen4-reap288 row");
    let measured = entry
        .measured_for("Apple M4 Max")
        .expect("a frozen M4 Max row")
        .clone();
    let report = ProbeReport {
        repo: crate::RepoRef::new(&entry.source.repo, &entry.source.revision),
        kind: entry.source.kind,
        file: entry.source.file.clone(),
        download_bytes: Some(entry.download_bytes),
        architecture: Some("qwen4exp".to_string()),
        family: Some(model_io::ModelFamily::Qwen4Exp),
        arch: Some(model_io::qwen4_exp_125b_a6b()),
        types: Vec::new(),
        affine: None,
        mxfp4: false,
        expert_stride: Some(1 << 20),
        trained_context: None,
        sidecars_present: Vec::new(),
        sidecars_missing: Vec::new(),
        chat_template: None,
        verdict: crate::probe::Verdict::Runnable,
        adapter: None,
        speculation: None,
        warnings: Vec::new(),
    };
    let slots = model_io::ExpertCacheSlots::Fixed(measured.expert_cache_slots as usize);
    let plain = from_entry(entry, &m4_max(), measured.context, slots, Some(&report));
    assert_eq!(plain.fit.counted_source, CountedSource::Measured);
    let draft = MtpDraft {
        depth: 3,
        head_expert_stride: 3_342_336,
        optional: false,
    };
    let with = from_entry_with_draft(
        entry,
        &m4_max(),
        measured.context,
        slots,
        Some(&report),
        Some(draft),
    );
    assert!(with.fit.mtp_bytes > 0);
    assert_eq!(with.fit.counted_source, CountedSource::Estimated);
    assert!(
        with.notes
            .iter()
            .any(|n| n.contains("without the MTP drafter")),
        "{:?}",
        with.notes
    );
}

/// `--newest` lists only rows that fit AND carry a confirmed date, newest
/// first. Offline, rows whose frozen row does not match the asked context
/// report `unknown`, so which rows appear depends on the context; what this
/// pins is the filter and the order.
#[test]
fn newest_lists_only_dated_rows_that_fit() {
    let rows = ranked(&m4_max(), 4096);
    let newest = newest_that_fits(&rows);

    assert!(!newest.is_empty(), "no dated row fits a 36 GB M4 Max");
    for row in &newest {
        assert!(row.fit.verdict.runs(), "{} does not fit", row.name);
        assert!(row.released.is_some(), "{} is undated", row.name);
    }
    // Dates sort newest first, and every listed row is dated.
    assert!(newest.windows(2).all(|w| w[0].released >= w[1].released));
    // An undated row that fits is left out rather than sorted last.
    let undated_fit = rows
        .iter()
        .filter(|r| r.fit.verdict.runs() && r.released.is_none())
        .count();
    assert_eq!(
        newest.len(),
        rows.iter().filter(|r| r.fit.verdict.runs()).count() - undated_fit
    );
}

/// The chip's frozen peak is carried on the row even when the fit cannot apply
/// it. The Inkling UD-Q4_K_XL row is measured at 8192 context, the table fits
/// at 4096, so `measured` stays unapplied and `chip_measured` must still hold
/// the 2,705 MiB peak for this chip.
#[test]
fn a_chip_peak_is_reported_even_when_the_fit_cannot_apply_it() {
    let rows = ranked(&m4_max(), 4096);
    let row = rows
        .iter()
        .find(|r| matches!(&r.origin, Origin::Catalog(a) if a == "inkling2-mini-ud-q4kxl"))
        .expect("the Inkling UD-Q4_K_XL row is in the catalog");

    // `measured` is kept for the reader; what must not happen is the fit
    // counting the peak as its own.
    assert_ne!(
        row.fit.counted_source,
        CountedSource::Measured,
        "a peak at another context must not be counted"
    );
    let peak = row
        .chip_measured
        .as_ref()
        .expect("the chip's peak is reported");
    assert_eq!(peak.peak_footprint_mib, 2705);
    assert_eq!(peak.context, 8192);
}

/// [`m4_max`] read at a quiet moment: room for either family's experts.
fn roomy_m4_max() -> Machine {
    Machine {
        residency_room: Some(ResidencyRoom {
            working_set_bytes: 30_150_672_384,
            committed_bytes: Some(8 * GIB),
        }),
        ..m4_max()
    }
}

/// What a probe of `entry` reports, for the fields a fit reads.
fn probed(entry: &CatalogEntry, arch: model_io::ArchConfig, stride: Option<u64>) -> ProbeReport {
    ProbeReport {
        repo: crate::RepoRef::new(&entry.source.repo, &entry.source.revision),
        kind: entry.source.kind,
        file: entry.source.file.clone(),
        download_bytes: Some(entry.download_bytes),
        architecture: Some(entry.family.clone()),
        family: Some(arch.family),
        arch: Some(arch),
        types: Vec::new(),
        affine: Some((4, 64)),
        mxfp4: false,
        expert_stride: stride,
        trained_context: None,
        sidecars_present: Vec::new(),
        sidecars_missing: Vec::new(),
        chat_template: None,
        verdict: crate::probe::Verdict::Runnable,
        adapter: None,
        speculation: None,
        warnings: Vec::new(),
    }
}

/// Both families' frozen peaks were taken streamed. Where `auto` keeps the
/// experts resident they describe another open, about 16 GiB smaller, so they
/// are reported and not applied, even at the same slots and context.
#[test]
fn a_streamed_peak_is_not_applied_to_a_resident_open() {
    let catalog = Catalog::embedded().unwrap();
    let cases = [
        (
            "ornith35b",
            model_io::ModelFamily::QwenGdnMoe,
            Some(1_770_000),
        ),
        // The whole-file probe reads no stride.
        ("inkling2-mini", model_io::ModelFamily::Inkling2Loop, None),
    ];
    for (alias, family, stride) in cases {
        let entry = catalog.get(alias).unwrap();
        let peak = entry.measured_for("Apple M4 Max").unwrap().clone();
        let mut report = probed(entry, model_io::known_architecture(family), stride);
        let at = |machine: &Machine, report: &ProbeReport| {
            let slots = model_io::ExpertCacheSlots::Fixed(peak.expert_cache_slots as usize);
            from_entry(entry, machine, peak.context, slots, Some(report))
        };
        let streamed = at(&m4_max(), &report);
        assert_eq!(streamed.fit.counted_source, CountedSource::Measured);

        let resident = at(&roomy_m4_max(), &report);
        assert!(resident.fit.resident_experts, "{alias}");
        assert_eq!(resident.fit.counted_source, CountedSource::Estimated);
        assert!(resident.fit.counted > 15 * GIB, "{alias}");
        assert!(resident.fit.verdict.runs(), "{alias}");
        for text in ["with streamed experts", "keeps every expert in memory"] {
            assert!(
                resident.notes.iter().any(|n| n.contains(text)),
                "{alias}: {:?}",
                resident.notes
            );
        }

        // Qwen 3.6 routes on the GPU over 4-bit affine experts only.
        report.affine = None;
        let other_blobs = at(&roomy_m4_max(), &report);
        assert_eq!(
            other_blobs.fit.resident_experts,
            family == model_io::ModelFamily::Inkling2Loop,
            "{alias}"
        );
    }
}

/// Offline, nothing knows the expert format, so the frozen peak stands. The
/// row says when it may be the smaller of two answers, and only then.
#[test]
fn an_unprobed_row_says_when_its_experts_may_stay_resident() {
    let catalog = Catalog::embedded().unwrap();
    let notes = |alias: &str, machine: &Machine| {
        let entry = catalog.get(alias).unwrap();
        let context = entry.measured_for("Apple M4 Max").unwrap().context;
        let r = from_entry(
            entry,
            machine,
            context,
            model_io::ExpertCacheSlots::Auto,
            None,
        );
        assert_eq!(r.fit.counted_source, CountedSource::Measured, "{alias}");
        r.notes.join("\n")
    };
    let says = "that peak streams its experts";
    assert!(notes("ornith35b", &roomy_m4_max()).contains(says));
    assert!(notes("inkling2-mini", &roomy_m4_max()).contains(says));
    assert!(!notes("ornith35b", &m4_max()).contains(says));
    assert!(!notes("gemma4", &roomy_m4_max()).contains(says));
}
