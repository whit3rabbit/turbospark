#![cfg(target_os = "macos")]
//! The install-only speculation check a host labels models with
//! (`install_speculation_blocker`, the FFI's `speculation` capability) and
//! the open-time context check (`resolve_open_context`), on qwen4_exp. By
//! user decision (docs/QWEN4_EXP.md, 2026-12-09) `auto` opens a present MTP
//! head at depth 2; a head the open cannot serve (vision, residency, memory)
//! is dropped with the reason, never refused, and a reason must not blame
//! the MoE trunk the way the qwen35 rules would. Index reads only: no GPU,
//! no open.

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

fn blocker(dir: &Path, arch: &model_io::ArchConfig) -> Option<String> {
    turbospark_runtime::install_speculation_blocker(dir, arch)
}

#[test]
fn a_grafted_head_speculates_by_default() {
    let (dir, arch) = install("headed", true);
    assert_eq!(arch.family, model_io::ModelFamily::Qwen4Exp);
    assert_eq!(blocker(&dir, &arch), None);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_headless_install_names_the_missing_head_and_how_to_graft_it() {
    let (dir, arch) = install("headless", false);
    let why = blocker(&dir, &arch).expect("a headless install never speculates");
    assert!(why.contains("no multi-token-prediction head"), "{why}");
    assert!(why.contains("graft-mtp"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_vision_arch_is_refused_for_vision_first() {
    let (dir, mut arch) = install("vision", true);
    arch.vision.depth = 1;
    assert!(arch.vision.is_active());
    let why = blocker(&dir, &arch).expect("the verify is vision-blind");
    assert!(why.contains("vision"), "{why}");
    std::fs::remove_dir_all(&dir).ok();
}

/// The open-time context check (`resolve_open_context`, what the CLI, the
/// server and the C ABI call before opening) counts the MTP drafter when the
/// open names a depth on an install with a head, is the trunk-only resolver
/// for `off`, and a named depth that does not fit is refused by name.
/// Layout and index reads only.
#[test]
fn the_open_context_counts_a_named_depth_and_refuses_it_by_name() {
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
            ResolvedExpertResidency::Streamed,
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
            ..committed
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
            ResolvedExpertResidency::Streamed,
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

/// What the auto tests share: a resolver over one install with a 16-slot
/// streamed commitment, parameterized by the request, memory, residency and
/// arch an open would pass.
struct AutoCase {
    dir: PathBuf,
    arch: model_io::ArchConfig,
    committed: turbospark_runtime::CommittedBytes,
    policy: turbospark_runtime::LoadPolicy,
}

impl AutoCase {
    fn new(tag: &str, with_head: bool) -> Self {
        let (dir, arch) = install(tag, with_head);
        let committed = model_io::committed_breakdown_with_wiring(
            &dir,
            64u64 << 30,
            turbospark_runtime::ExpertCacheSlots::Fixed(16),
            turbospark_runtime::ResolvedExpertResidency::Streamed,
            model_io::ExpertSlotWiring::Off,
        );
        Self {
            dir,
            arch,
            committed,
            policy: turbospark_runtime::LoadPolicy::default(),
        }
    }

    fn resolve(
        &self,
        arch: &model_io::ArchConfig,
        request: turbospark_runtime::MaxContext,
        physical: u64,
        residency: turbospark_runtime::ResolvedExpertResidency,
        mtp: turbospark_runtime::MtpDraftPolicy,
    ) -> Result<turbospark_runtime::OpenContextPlan, turbospark_runtime::ContextRefused> {
        turbospark_runtime::resolve_open_context(
            request,
            &self.dir,
            arch,
            None,
            4096,
            physical,
            self.committed,
            &self.policy,
            turbospark_runtime::KvQuant::Off,
            residency,
            &turbospark_runtime::DraftPolicies::mtp(mtp),
        )
    }

    fn trunk(
        &self,
        request: turbospark_runtime::MaxContext,
        physical: u64,
    ) -> model_io::ContextPlan {
        model_io::resolve_max_context_with(
            request,
            &self.arch,
            None,
            4096,
            physical,
            self.committed,
            &self.policy,
            turbospark_runtime::KvQuant::Off,
        )
        .unwrap()
    }
}

impl Drop for AutoCase {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// (a) `auto` on a headed qwen4_exp install opens the head at depth 2
/// (`MtpDraftPolicy::AUTO_DEPTH`) and counts it exactly as a named depth 2
/// at the window the trunk alone resolved: the window does not move for it.
#[test]
fn auto_on_a_headed_install_counts_the_head_at_depth_two() {
    use turbospark_runtime::{MaxContext, MtpDraftPolicy, ResolvedExpertResidency};
    assert_eq!(MtpDraftPolicy::AUTO_DEPTH, 2);
    let case = AutoCase::new("auto-headed", true);
    let physical = 64u64 << 30;
    let streamed = ResolvedExpertResidency::Streamed;
    for request in [MaxContext::Fixed(4096), MaxContext::Auto] {
        let trunk = case.trunk(request, physical);
        let auto = case
            .resolve(
                &case.arch,
                request,
                physical,
                streamed,
                MtpDraftPolicy::Auto,
            )
            .unwrap();
        let named = case
            .resolve(
                &case.arch,
                MaxContext::Fixed(trunk.resolved),
                physical,
                streamed,
                MtpDraftPolicy::Fixed(2),
            )
            .unwrap();
        let mtp = auto.mtp.expect("auto on a headed install counts the head");
        assert_eq!(Some(mtp), named.mtp, "{request:?}: auto is not depth 2");
        let three = case
            .resolve(
                &case.arch,
                MaxContext::Fixed(trunk.resolved),
                physical,
                streamed,
                MtpDraftPolicy::Fixed(3),
            )
            .unwrap();
        assert_ne!(Some(mtp), three.mtp, "depth must change the count");
        assert_eq!(
            auto.plan.resolved, trunk.resolved,
            "{request:?}: window moved"
        );
        assert_eq!(auto.plan.suggested, trunk.suggested);
        assert_eq!(auto.plan.kv_bytes, named.plan.kv_bytes);
        assert_eq!(
            auto.plan.kv_bytes,
            trunk.kv_bytes + mtp.head_kv + mtp.head_qsa
        );
        assert_eq!(auto.committed, named.committed);
        assert_eq!(
            auto.committed.slot_cache,
            case.committed.slot_cache + mtp.fixed()
        );
        // The open is called with `auto` and builds the head itself.
        assert_eq!(auto.policies.mtp, MtpDraftPolicy::Auto);
        assert_eq!(auto.mtp_declined, None);
    }
}

/// (b) `auto` on a headless install, and on every other family, is the
/// trunk-only resolver it always was, with no reason recorded.
#[test]
fn auto_on_a_headless_install_or_another_family_is_unchanged() {
    use turbospark_runtime::{MaxContext, MtpDraftPolicy, ResolvedExpertResidency};
    let physical = 64u64 << 30;
    let streamed = ResolvedExpertResidency::Streamed;
    let headless = AutoCase::new("auto-headless", false);
    let headed = AutoCase::new("auto-other-family", true);
    let mut other = headed.arch.clone();
    other.family = model_io::ModelFamily::QwenGdnMoe;
    for (case, arch) in [(&headless, &headless.arch), (&headed, &other)] {
        for request in [MaxContext::Fixed(4096), MaxContext::Auto] {
            let open = case
                .resolve(arch, request, physical, streamed, MtpDraftPolicy::Auto)
                .unwrap();
            let trunk = model_io::resolve_max_context_with(
                request,
                arch,
                None,
                4096,
                physical,
                case.committed,
                &case.policy,
                turbospark_runtime::KvQuant::Off,
            )
            .unwrap();
            assert_eq!(open.plan, trunk, "{:?} {request:?}", arch.family);
            assert_eq!(open.committed, case.committed);
            assert_eq!(open.mtp, None);
            assert_eq!(open.policies.mtp, MtpDraftPolicy::Auto);
            assert_eq!(open.mtp_declined, None);
        }
    }
}

/// (c) `auto` never refuses for the head: a residency it cannot stream
/// under, a vision tower, or a window with no room beside the trunk opens
/// plain at the trunk-only plan, with the policy turned `off` and the reason.
#[test]
fn auto_degrades_to_plain_with_a_reason_when_the_head_cannot_be_served() {
    use turbospark_runtime::{MaxContext, MtpDraftPolicy, ResolvedExpertResidency};
    let case = AutoCase::new("auto-degrade", true);
    let physical = 64u64 << 30;
    let request = MaxContext::Fixed(4096);
    let trunk = case.trunk(request, physical);
    let assert_plain = |open: turbospark_runtime::OpenContextPlan,
                        trunk: &model_io::ContextPlan| {
        assert_eq!(&open.plan, trunk);
        assert_eq!(open.committed, case.committed);
        assert_eq!(open.mtp, None);
        assert_eq!(open.policies.mtp, MtpDraftPolicy::Off);
        open.mtp_declined.expect("a dropped head names why")
    };

    for residency in [
        ResolvedExpertResidency::Mapped,
        ResolvedExpertResidency::Resident,
    ] {
        let open = case
            .resolve(
                &case.arch,
                request,
                physical,
                residency,
                MtpDraftPolicy::Auto,
            )
            .unwrap();
        let why = assert_plain(open, &trunk);
        assert!(why.contains(residency.as_str()), "{why}");
        assert!(why.contains("--expert-residency streamed"), "{why}");
    }

    let mut vision = case.arch.clone();
    vision.vision.depth = 1;
    let open = case
        .resolve(
            &vision,
            request,
            physical,
            ResolvedExpertResidency::Streamed,
            MtpDraftPolicy::Auto,
        )
        .unwrap();
    let vision_trunk = model_io::resolve_max_context_with(
        request,
        &vision,
        None,
        4096,
        physical,
        case.committed,
        &case.policy,
        turbospark_runtime::KvQuant::Off,
    )
    .unwrap();
    let why = assert_plain(open, &vision_trunk);
    assert!(why.contains("vision"), "{why}");

    // Memory for the trunk at this window and not one byte of the head's:
    // a named depth 2 is refused there, auto opens plain.
    let named = case
        .resolve(
            &case.arch,
            request,
            physical,
            ResolvedExpertResidency::Streamed,
            MtpDraftPolicy::Fixed(2),
        )
        .unwrap();
    let exact =
        named.committed.total() + case.policy.guard.budget().reserve_bytes + named.plan.kv_bytes;
    assert!(case
        .resolve(
            &case.arch,
            request,
            exact - 1,
            ResolvedExpertResidency::Streamed,
            MtpDraftPolicy::Fixed(2)
        )
        .is_err());
    let tight_trunk = case.trunk(request, exact - 1);
    assert_eq!(tight_trunk.resolved, 4096);
    let open = case
        .resolve(
            &case.arch,
            request,
            exact - 1,
            ResolvedExpertResidency::Streamed,
            MtpDraftPolicy::Auto,
        )
        .unwrap();
    let why = assert_plain(open, &tight_trunk);
    assert!(why.contains("no room"), "{why}");
    assert!(why.contains("4096-token window"), "{why}");
    // And with exactly enough, auto keeps it.
    let open = case
        .resolve(
            &case.arch,
            request,
            exact,
            ResolvedExpertResidency::Streamed,
            MtpDraftPolicy::Auto,
        )
        .unwrap();
    assert_eq!(open.mtp, named.mtp);
}
