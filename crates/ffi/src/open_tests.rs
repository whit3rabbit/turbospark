use super::*;

fn json(text: &str) -> Option<serde_json::Value> {
    Some(serde_json::from_str(text).expect("fixture must be valid JSON"))
}

#[test]
fn an_absent_speculation_is_auto() {
    // The DEFAULT, and the one every other front end shares: a GUI that
    // sends `{}` gets what `turbospark-check` and `turbospark-server`
    // give with no flags.
    assert_eq!(speculation(&None).unwrap(), runtime::Speculation::Auto);
    assert_eq!(
        speculation(&json("null")).unwrap(),
        runtime::Speculation::Auto
    );
}

#[test]
fn expert_residency_accepts_the_three_modes_and_rejects_typos() {
    assert_eq!(
        expert_residency(&None).unwrap(),
        model_io::ExpertResidency::Auto
    );
    for (spelling, expected) in [
        ("auto", model_io::ExpertResidency::Auto),
        ("streamed", model_io::ExpertResidency::Streamed),
        ("mapped", model_io::ExpertResidency::Mapped),
    ] {
        assert_eq!(
            expert_residency(&Some(spelling.to_string())).unwrap(),
            expected
        );
    }
    let error = expert_residency(&Some("mmap".to_string())).unwrap_err();
    assert!(error.contains("expertResidency"));
}

#[test]
fn a_block_is_accepted_as_a_number_and_as_a_string() {
    // Both spellings, for `sized`'s reason: a Swift enum encoding a
    // mixed number/string value may choose either, and two meanings for
    // one intent is a trap invisible from the header.
    assert_eq!(
        speculation(&json("4")).unwrap(),
        runtime::Speculation::Block(4)
    );
    assert_eq!(
        speculation(&json("\"4\"")).unwrap(),
        runtime::Speculation::Block(4)
    );
}

/// Byte 9 of this string is inside the two-byte letter. A host's typo has to
/// come back as an error, not as a panic.
#[test]
fn a_letter_across_the_adaptive_prefix_is_refused_not_a_panic() {
    let error = speculation(&json("\"adaptive\u{e9}4\"")).unwrap_err();
    assert!(error.contains("speculation must be"), "{error}");
}

#[test]
fn off_and_auto_are_case_insensitive_and_distinct() {
    assert_eq!(
        speculation(&json("\"OFF\"")).unwrap(),
        runtime::Speculation::Off
    );
    assert_eq!(
        speculation(&json("\"Auto\"")).unwrap(),
        runtime::Speculation::Auto
    );
}

#[test]
fn a_block_outside_the_shared_range_is_refused_and_names_it() {
    // The range is `foundation`'s and is not restated here, so this
    // reads it back rather than pinning a literal: the assertion is
    // that a block past the end is refused AND that the message says
    // what the end is.
    let allowed = foundation::runtime_config::ALLOWED_SPECULATION_BLOCKS;
    let past = allowed.end() + 1;
    let err = speculation(&json(&past.to_string())).unwrap_err();
    assert!(
        err.contains(&format!("{allowed:?}")) && err.contains(&past.to_string()),
        "expected the range and the value, got {err}"
    );
    assert!(speculation(&json("0")).is_err(), "0 proposes nothing");
}

#[test]
fn a_misspelling_is_an_error_rather_than_a_silent_auto() {
    // `"of"` should be heard about. Falling back to the default here
    // would turn a typo into a session that quietly did something else.
    assert!(speculation(&json("\"of\"")).is_err());
    assert!(speculation(&json("true")).is_err());
    assert!(drafter(Some("mpt")).is_err());
}

#[test]
fn the_drafter_spellings_are_the_cli_and_server_ones() {
    assert_eq!(drafter(None).unwrap(), runtime::SpeculativeDrafter::Auto);
    assert_eq!(
        drafter(Some("auto")).unwrap(),
        runtime::SpeculativeDrafter::Auto
    );
    assert_eq!(
        drafter(Some("mtp")).unwrap(),
        runtime::SpeculativeDrafter::Mtp
    );
    assert_eq!(
        drafter(Some("dflash")).unwrap(),
        runtime::SpeculativeDrafter::Dflash
    );
    // Round-trips through the reported name, so a GUI reading
    // `sessionInfo.speculation.drafter` can hand it straight back as
    // `speculativeDrafter` on the next open.
    for name in ["mtp", "dflash", "dflash2"] {
        assert_eq!(drafter_name(drafter(Some(name)).unwrap()), name);
    }
}

#[test]
fn the_steering_mode_spellings_are_the_shared_ones() {
    assert_eq!(
        steering_mode("ablate").unwrap(),
        foundation::SteeringMode::Ablate
    );
    assert_eq!(steering_mode("add").unwrap(), foundation::SteeringMode::Add);
    assert_eq!(
        steering_mode("clamp").unwrap(),
        foundation::SteeringMode::Clamp
    );
    assert_eq!(
        steering_mode("renorm").unwrap(),
        foundation::SteeringMode::Renorm
    );
    assert!(steering_mode("unknown").is_err());
}

#[test]
fn layer_range_requires_start_and_end_in_order() {
    assert_eq!(layer_range("0:31").unwrap(), (0, 31));
    assert_eq!(layer_range(" 5 : 10 ").unwrap(), (5, 10));
    assert!(layer_range("10:5").is_err());
    assert!(layer_range("10").is_err());
    assert!(layer_range("10:abc").is_err());
}

#[test]
fn steering_scalars_validate_bounds() {
    assert_eq!(steering_scale(None).unwrap(), 1.0);
    assert_eq!(steering_scale(Some(2.5)).unwrap(), 2.5);
    assert!(steering_scale(Some(f64::NAN)).is_err());

    assert_eq!(steering_target(None).unwrap(), 0.0);
    assert_eq!(steering_target(Some(-1.0)).unwrap(), -1.0);
    assert!(steering_target(Some(f64::INFINITY)).is_err());

    assert_eq!(steering_gate(None).unwrap(), 0.0);
    assert_eq!(steering_gate(Some(0.5)).unwrap(), 0.5);
    assert!(steering_gate(Some(-0.1)).is_err());
}

#[test]
fn an_absent_kv_bits_is_off() {
    // The DEFAULT, and what every release before this option existed
    // produced byte for byte.
    assert_eq!(kv_bits(&None).unwrap(), model_io::KvQuant::Off);
}

#[test]
fn every_documented_kv_bits_width_round_trips() {
    for (spelling, expected) in [
        ("off", model_io::KvQuant::Off),
        (
            "2",
            model_io::KvQuant::TurboQuant {
                k_bits: 2,
                v_bits: 2,
            },
        ),
        (
            "3",
            model_io::KvQuant::TurboQuant {
                k_bits: 3,
                v_bits: 3,
            },
        ),
        (
            "3.5",
            model_io::KvQuant::TurboQuant {
                k_bits: 3,
                v_bits: 4,
            },
        ),
        (
            "4",
            model_io::KvQuant::TurboQuant {
                k_bits: 4,
                v_bits: 4,
            },
        ),
        (
            "6",
            model_io::KvQuant::TurboQuant {
                k_bits: 6,
                v_bits: 6,
            },
        ),
    ] {
        assert_eq!(
            kv_bits(&Some(spelling.to_string())).unwrap(),
            expected,
            "failed for kvBits {spelling:?}"
        );
    }
}

#[test]
fn a_kv_bits_misspelling_is_an_error_rather_than_a_silent_off() {
    // `"5"` should be heard about, for `speculation`'s reason above: quietly
    // falling back to `off` would turn a typo into a session measuring the
    // wrong footprint and believing it asked for quantization.
    assert!(kv_bits(&Some("5".to_string())).is_err());
    assert!(kv_bits(&Some("2.5".to_string())).is_err());
}

#[test]
fn prefix_reuse_is_off_only_when_asked_and_defaults_to_on() {
    let absent: OpenOptions = serde_json::from_str("{}").unwrap();
    assert_eq!(
        absent.prefix_reuse, None,
        "absent means the historical default"
    );
    let off: OpenOptions = serde_json::from_str(r#"{"prefixReuse":false}"#).unwrap();
    assert_eq!(off.prefix_reuse, Some(false));
    let on: OpenOptions = serde_json::from_str(r#"{"prefixReuse":true}"#).unwrap();
    assert_eq!(on.prefix_reuse, Some(true));
    // The resolution rule open.rs applies.
    assert!(absent.prefix_reuse.unwrap_or(true));
    assert!(!off.prefix_reuse.unwrap_or(true));
}

#[test]
fn adaptive_spellings_match_the_cli_and_are_bounded() {
    let default = foundation::runtime_config::DEFAULT_ADAPTIVE_CAP;
    assert_eq!(
        speculation(&json("\"adaptive\"")).unwrap(),
        runtime::Speculation::Adaptive(default)
    );
    assert_eq!(
        speculation(&json("\"adaptive:12\"")).unwrap(),
        runtime::Speculation::Adaptive(12)
    );
    // Case-insensitive like "auto" and "off".
    assert_eq!(
        speculation(&json("\"Adaptive:3\"")).unwrap(),
        runtime::Speculation::Adaptive(3)
    );
    // Below the floor's headroom, past the verify row cap, and noise: all
    // heard about rather than defaulted.
    for bad in [
        "\"adaptive:2\"",
        "\"adaptive:16\"",
        "\"adaptive:\"",
        "\"adaptive:x\"",
        "\"adaptive3\"",
    ] {
        assert!(speculation(&json(bad)).is_err(), "{bad} must be refused");
    }
    // A bare number is still a FIXED block, not adaptive.
    assert_eq!(
        speculation(&json("4")).unwrap(),
        runtime::Speculation::Block(4)
    );
}

/// Absent is `off` here and `auto` for its neighbors: `auto` costs the
/// weights' size in memory, so a host has to ask.
#[test]
fn int4_strips_defaults_to_off_and_rejects_typos() {
    use runtime::Int4Strips::{Auto, Off, On};
    assert_eq!(int4_strips(&None).unwrap(), Off);
    for (spelling, mode) in [("auto", Auto), ("on", On), ("off", Off)] {
        assert_eq!(int4_strips(&Some(spelling.to_string())).unwrap(), mode);
    }
    let error = int4_strips(&Some("1".to_string())).unwrap_err();
    assert!(error.contains("int4Strips"), "{error}");
}

#[test]
fn ane_prefill_mode_defaults_to_auto_and_rejects_typos() {
    assert_eq!(
        ane_prefill_mode(None).unwrap(),
        runtime::AnePrefillMode::Auto
    );
    assert_eq!(
        ane_prefill_mode(Some("auto")).unwrap(),
        runtime::AnePrefillMode::Auto
    );
    assert_eq!(
        ane_prefill_mode(Some("split")).unwrap(),
        runtime::AnePrefillMode::Split
    );
    assert_eq!(
        ane_prefill_mode(Some("off")).unwrap(),
        runtime::AnePrefillMode::Off
    );
    assert_eq!(
        ane_prefill_mode(Some("break")).unwrap(),
        runtime::AnePrefillMode::Break
    );
    assert!(ane_prefill_mode(Some("invalid")).is_err());
}

/// What the session reports for the ANE split, as a pure function of what
/// was asked, what the runner stored, and the three facts that decide it.
/// `active` must mean "the dense qwen prefill will try the split": the app's
/// global "On" sends `split` to every family, and a MoE session reporting
/// "Active (ANE+Steel)" while nothing consults the mode is the defect.
#[test]
fn ane_prefill_info_reports_active_only_where_the_split_can_run() {
    use runtime::AnePrefillMode::{Auto, Break, Off, Split};
    // (requested, resolved, dense qwen, M4+, built) -> (active, supported, reason)
    #[rustfmt::skip]
    let cases = [
        // Explicit split on a family that never consults it.
        (Split, Split, false, true, true, false, false, Some(ANE_DENSE_QWEN_ONLY)),
        // Off on that family still says why it is unsupported.
        (Off, Off, false, true, true, false, false, Some(ANE_DENSE_QWEN_ONLY)),
        // Explicit split runs on any chip (docs/ENV.md); only Auto gates on M4+.
        (Split, Split, true, false, true, true, false, None),
        (Auto, Off, true, false, true, false, false, Some(ANE_AUTO_NEEDS_M4)),
        (Auto, Split, true, true, true, true, true, None),
        (Break, Break, true, true, true, false, true, Some(ANE_BREAK_DIAGNOSTIC)),
        (Off, Off, true, true, true, false, true, None),
        // A build without the feature stores nothing, whatever was asked.
        (Split, Off, true, true, false, false, false, Some(ANE_NOT_BUILT)),
    ];
    for (requested, resolved, dense, m4, built, active, supported, reason) in cases {
        let info = ane_prefill_info(requested, resolved, dense, m4, built, None);
        let label = format!("{requested:?}->{resolved:?} dense={dense} m4={m4} built={built}");
        assert_eq!(info.active, active, "active: {label}");
        assert_eq!(info.supported, supported, "supported: {label}");
        assert_eq!(info.reason.as_deref(), reason, "reason: {label}");
        assert_eq!(info.mode, resolved.as_str(), "mode: {label}");
        assert!(
            !info.active || info.reason.is_none(),
            "reason is null when active: {label}"
        );
    }
}

/// The wiring and strips requests are process-wide, so two opens at once must
/// not read each other's.
#[cfg(target_os = "macos")]
#[test]
fn concurrent_opens_keep_their_own_settings() {
    let dir = std::env::temp_dir().join(format!("turbospark-ffi-open-race-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let tokenizer = include_str!("../../tokenizer/tests/fixtures/ChatMLTokenizer/tokenizer.json");
    repack::build_synthetic_internvl_install(&dir, tokenizer, 2, "tiny-internvl").unwrap();
    let path = dir.to_str().unwrap();
    let start = std::sync::Barrier::new(2);
    let wrong = |asked: &str| {
        let options = serde_json::from_value(serde_json::json!({
            "maxContext": 64, "int4Strips": asked,
        }))
        .unwrap();
        start.wait();
        (0..40)
            .filter(|_| {
                let session = open(path, &options).unwrap();
                session.info.int4_strips.requested != asked
            })
            .count()
    };
    let wrong = std::thread::scope(|scope| {
        let on = scope.spawn(|| wrong("on"));
        let off = scope.spawn(|| wrong("off"));
        (on.join().unwrap(), off.join().unwrap())
    });
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(wrong, (0, 0), "opens that took the other's setting");
}
