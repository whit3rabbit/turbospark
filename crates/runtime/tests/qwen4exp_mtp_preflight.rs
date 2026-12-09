#![cfg(target_os = "macos")]
//! The install-only speculation check a host labels models with
//! (`install_speculation_blocker`, the FFI's `speculation` capability), on
//! qwen4_exp. Its MTP head is opt-in, so a default session never speculates
//! and the reason must say so, not blame the MoE trunk the way the qwen35
//! rules would. Index reads only: no GPU, no open.

use std::path::{Path, PathBuf};

use turbospark_repack::{
    build_resident_weights_bin_mixed, build_synthetic_qwen4exp_gguf, orchestrate_gguf_checkpoint,
    parse_gguf_header, MemoryRangeSource, StreamingGturboWriter,
};

fn install(tag: &str, with_head: bool) -> (PathBuf, model_io::ArchConfig) {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-qwen4exp-mtp-preflight-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let bytes = build_synthetic_qwen4exp_gguf(true, with_head, 0);
    let header = parse_gguf_header(&bytes, bytes.len() as u64).expect("header");
    let out = orchestrate_gguf_checkpoint(&header, &MemoryRangeSource::new(&bytes)).expect("walk");
    let mut writer =
        StreamingGturboWriter::new(&dir, out.expert_stride, out.arch.num_experts as usize).unwrap();
    for layer in &out.layers {
        writer.write_layer(layer).unwrap();
    }
    if let Some((blobs, stride)) = &out.mtp_layer {
        writer.write_mtp_layer(blobs, *stride).unwrap();
    }
    writer
        .finish_streaming(&out.arch, "synthetic/qwen4exp", |w| {
            w.write_all(&build_resident_weights_bin_mixed(&out.resident))
        })
        .unwrap();
    (dir, out.arch)
}

fn blocker(dir: &Path, arch: &model_io::ArchConfig) -> String {
    turbospark_runtime::install_speculation_blocker(dir, arch)
        .expect("a default session never speculates on qwen4_exp")
}

#[test]
fn a_grafted_head_is_reported_as_opt_in_not_as_a_moe_refusal() {
    let (dir, arch) = install("headed", true);
    assert_eq!(arch.family, model_io::ModelFamily::Qwen4Exp);
    let why = blocker(&dir, &arch);
    assert!(why.contains("only when a depth is named"), "{why}");
    assert!(why.contains("--speculative N"), "{why}");
    assert!(!why.contains("experts"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_headless_install_names_the_missing_head_and_how_to_graft_it() {
    let (dir, arch) = install("headless", false);
    let why = blocker(&dir, &arch);
    assert!(why.contains("no multi-token-prediction head"), "{why}");
    assert!(why.contains("graft-mtp"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_vision_arch_is_refused_for_vision_first() {
    let (dir, mut arch) = install("vision", true);
    arch.vision.depth = 1;
    assert!(arch.vision.is_active());
    let why = blocker(&dir, &arch);
    assert!(why.contains("vision"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

/// The open-time context check (`resolve_open_context`, what the CLI, the
/// server and the C ABI call before opening) counts the MTP drafter exactly
/// when the open names a depth on an install with a head, and is the
/// trunk-only resolver otherwise. Layout and index reads only.
#[test]
fn the_open_context_counts_the_drafter_only_when_a_depth_is_named() {
    use turbospark_runtime::{
        resolve_open_context, CommittedBytes, ContextRefused, DraftPolicies, ExpertCacheSlots,
        KvQuant, LoadPolicy, MaxContext, MtpDraftPolicy, ResolvedExpertResidency,
    };
    let (dir, arch) = install("budget", true);
    let (headless, _) = install("budget-headless", false);
    let physical = 64u64 << 30;
    let policy = LoadPolicy::default();
    let committed = model_io::committed_breakdown_with_wiring(
        &dir,
        physical,
        ExpertCacheSlots::Fixed(16),
        ResolvedExpertResidency::Streamed,
        model_io::ExpertSlotWiring::Off,
    );
    let max = model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES;
    let layout = model_io::load_packed_experts_layout(&dir, max).unwrap();
    let per_slot: u64 = layout.layers.iter().map(|l| l.expert_stride).sum();
    let slots = 16.min(layout.experts_per_layer) as u64;
    assert_eq!(committed.slot_cache, per_slot * slots);
    let head_stride = model_io::load_packed_experts_mtp_layers(&dir, max).unwrap()[0].expert_stride;

    let resolve = |dir: &Path, request, physical, policies: DraftPolicies| {
        resolve_open_context(
            request,
            dir,
            &arch,
            None,
            4096,
            physical,
            committed,
            &policy,
            KvQuant::Off,
            &policies,
        )
    };
    let trunk = model_io::resolve_max_context_with(
        MaxContext::Fixed(4096),
        &arch,
        None,
        4096,
        physical,
        committed,
        &policy,
        KvQuant::Off,
    )
    .unwrap();
    for policies in [
        DraftPolicies::off(),
        DraftPolicies::mtp(MtpDraftPolicy::Auto),
        DraftPolicies::mtp(MtpDraftPolicy::Off),
    ] {
        let open = resolve(&dir, MaxContext::Fixed(4096), physical, policies).unwrap();
        assert_eq!(open.plan, trunk);
        assert_eq!(open.committed, committed);
        assert_eq!(open.mtp, None);
    }
    // A depth on an install without a head: the open refuses by name, so the
    // budget does not invent one.
    let open = resolve(
        &headless,
        MaxContext::Fixed(4096),
        physical,
        DraftPolicies::mtp(MtpDraftPolicy::Fixed(3)),
    )
    .unwrap();
    assert_eq!(open.mtp, None);

    let named = DraftPolicies::mtp(MtpDraftPolicy::Fixed(3));
    let open = resolve(&dir, MaxContext::Fixed(4096), physical, named).unwrap();
    let mtp = open
        .mtp
        .expect("a named depth on a headed install is counted");
    assert_eq!(
        mtp,
        model_io::qwen4_mtp_draft_bytes(&arch, 3, slots as usize, head_stride, 4096)
    );
    assert_eq!(mtp.head_expert_slots, slots * head_stride);
    assert_eq!(
        open.committed,
        CommittedBytes {
            resident: committed.resident,
            slot_cache: committed.slot_cache + mtp.fixed(),
        }
    );
    assert_eq!(
        open.plan.kv_bytes,
        trunk.kv_bytes + mtp.head_kv + mtp.head_qsa
    );

    // Exactly enough memory opens; one byte less is refused naming MTP,
    // where the trunk alone still fits.
    let exact = open.committed.total() + policy.guard.budget().reserve_bytes + open.plan.kv_bytes;
    assert!(resolve(&dir, MaxContext::Fixed(4096), exact, named).is_ok());
    let Err(ContextRefused::Qwen4Mtp(refused)) =
        resolve(&dir, MaxContext::Fixed(4096), exact - 1, named)
    else {
        panic!("one byte short must be refused naming the drafter");
    };
    assert!(refused.fits_without);
    let message = refused.to_string();
    assert!(message.contains("MTP drafter at depth 3"), "{message}");
    assert!(resolve(
        &dir,
        MaxContext::Fixed(4096),
        exact - 1,
        DraftPolicies::off()
    )
    .is_ok());
    std::fs::remove_dir_all(&dir).ok();
    std::fs::remove_dir_all(&headless).ok();
}

/// An adaptive open (`--speculative adaptive:N`, tslab `~mtp:Na`) may run a
/// round as deep as its cap, so the open counts the head at the cap: the
/// same plan as a fixed depth N, never the controller's starting depth or
/// its depth-0 floor. Layout and index reads only.
#[test]
fn an_adaptive_open_is_counted_at_its_cap() {
    use turbospark_runtime::{
        draft_policies, resolve_drafter, resolve_open_context, DraftPolicies, ExpertCacheSlots,
        KvQuant, LoadPolicy, MaxContext, MtpDraftPolicy, ResolvedExpertResidency, Speculation,
        SpeculativeDrafter,
    };
    let (dir, arch) = install("adaptive-cap", true);
    let physical = 64u64 << 30;
    let policy = LoadPolicy::default();
    let committed = model_io::committed_breakdown_with_wiring(
        &dir,
        physical,
        ExpertCacheSlots::Fixed(16),
        ResolvedExpertResidency::Streamed,
        model_io::ExpertSlotWiring::Off,
    );
    let resolve = |policies: DraftPolicies| {
        resolve_open_context(
            MaxContext::Fixed(4096),
            &dir,
            &arch,
            None,
            4096,
            physical,
            committed,
            &policy,
            KvQuant::Off,
            &policies,
        )
        .unwrap()
    };
    let choice = resolve_drafter(SpeculativeDrafter::Mtp, &dir);
    assert_eq!(choice.install_has_mtp_head, Some(true));
    for cap in [3u32, 5] {
        let adaptive = draft_policies(&choice, Speculation::Adaptive(cap));
        assert_eq!(adaptive.mtp, MtpDraftPolicy::Fixed(cap as usize));
        let open = resolve(adaptive);
        let fixed = resolve(DraftPolicies::mtp(MtpDraftPolicy::Fixed(cap as usize)));
        assert_eq!(open, fixed, "adaptive:{cap} is not counted as depth {cap}");
        assert!(open.mtp.is_some(), "adaptive:{cap} counted no head");
    }
    // The cap is what is counted: a deeper cap commits more than a shallower one.
    let three = resolve(draft_policies(&choice, Speculation::Adaptive(3)));
    let five = resolve(draft_policies(&choice, Speculation::Adaptive(5)));
    assert!(
        five.mtp.unwrap().fixed() + five.plan.kv_bytes
            > three.mtp.unwrap().fixed() + three.plan.kv_bytes
    );
    std::fs::remove_dir_all(&dir).ok();
}
