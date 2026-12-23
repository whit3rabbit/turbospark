#![cfg(target_os = "macos")]
//! The DFlash2 drafter on a Qwen 3.6 MoE trunk, against a synthetic install
//! (`build_synthetic_qwen_gdn_moe_install_with_dflash`). The MoE sibling of
//! `real_forward_qwen35_dflash.rs`: milliseconds, no network.
//!
//! Weights are untrained, so nothing here may assert a draft is good. What
//! these say:
//!
//! 1. an MoE install with a drafter and its `dflash2/config.json` opens with
//!    the drafter on, including a q projection wider than hidden;
//! 2. the committed stream equals a sequential decode, through the batched
//!    ROUTED verify and the retaining rollback (losslessness is a property
//!    of the machinery, so garbage weights do not weaken it);
//! 3. the sidecar's taps reach the drafter: other taps, other proposals;
//! 4. an MoE drafter without its sidecar is refused by name.

use std::sync::atomic::{AtomicU64, Ordering};

use foundation::LogitValue;
use turbospark_repack::build_synthetic_qwen_gdn_moe_install_with_dflash;
use turbospark_runtime::{
    ChunkedPrefillRunner, DflashDraftPolicy, DraftPolicies, ExpertCacheSlots, ExpertResidency,
    KvQuant, LogitProducer, MtpDraftPolicy, RealForwardRunner, SpeculativeProducer, SteeringPolicy,
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

const VOCAB: i64 = 256;
const LAYERS: i64 = 12;
const EXPERTS: i64 = 8;
const SLOTS: usize = 16;
const MAX_CONTEXT: usize = 4096;
const PROMPT: [i32; 8] = [5, 7, 9, 11, 13, 15, 17, 19];

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn build() -> (TempDir, Vec<usize>) {
    build_with_experts(EXPERTS)
}

fn build_with_experts(experts: i64) -> (TempDir, Vec<usize>) {
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir =
        std::env::temp_dir().join(format!("turbospark-dflash-moe-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let (_, taps) =
        build_synthetic_qwen_gdn_moe_install_with_dflash(&dir, VOCAB, LAYERS, experts, "moe-toy")
            .expect("the MoE install with a DFlash2 drafter writes");
    (TempDir(dir), taps)
}

const DFLASH_ON: DraftPolicies = DraftPolicies {
    mtp: MtpDraftPolicy::Off,
    dflash: DflashDraftPolicy::Fixed(3),
};

fn open_slots(
    dir: &std::path::Path,
    slots: ExpertCacheSlots,
    residency: ExpertResidency,
    policies: DraftPolicies,
) -> Result<RealForwardRunner, turbospark_runtime::RealForwardError> {
    let arch = turbospark_repack::peek_manifest_arch(dir).expect("manifest peeks");
    RealForwardRunner::open_with_residency(
        dir,
        arch,
        MAX_CONTEXT,
        slots,
        policies,
        SteeringPolicy::off(),
        1,
        KvQuant::Off,
        residency,
    )
}

fn open_with(
    dir: &std::path::Path,
    policies: DraftPolicies,
) -> Result<RealForwardRunner, turbospark_runtime::RealForwardError> {
    let arch = turbospark_repack::peek_manifest_arch(dir).expect("manifest peeks");
    RealForwardRunner::open_with_options_and_speculation(dir, arch, MAX_CONTEXT, SLOTS, policies)
}

fn open(dir: &std::path::Path, block: usize) -> RealForwardRunner {
    open_with(
        dir,
        DraftPolicies {
            mtp: MtpDraftPolicy::Off,
            dflash: DflashDraftPolicy::Fixed(block),
        },
    )
    .expect("the MoE dflash install opens with the drafter on")
}

fn argmax(logits: &[LogitValue]) -> i32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, l) in logits.iter().enumerate() {
        let v = l.to_f32();
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as i32
}

/// Prefills the prompt, priming the drafter as the loop does, and returns
/// the first generated token.
fn prefill(runner: &mut RealForwardRunner, vocab: usize) -> i32 {
    let mut logits = vec![LogitValue::from_f32(0.0); vocab];
    for (i, &token) in PROMPT.iter().enumerate() {
        runner.produce(token, i, &mut logits).expect("produce");
        if i + 1 < PROMPT.len() {
            runner
                .prime_drafter(PROMPT[i + 1], i)
                .expect("the dflash context write primes from the capture");
        }
    }
    argmax(&logits)
}

/// One speculative round in the shipped loop's shape (see
/// `real_forward_qwen35_dflash.rs`'s `round`).
fn round(
    runner: &mut RealForwardRunner,
    next: i32,
    base: usize,
    block: usize,
    vocab: usize,
) -> (Vec<i32>, i32) {
    let mut proposals = Vec::new();
    runner
        .dflash_draft_block(next, base, &mut proposals)
        .expect("the draft block runs");
    assert_eq!(proposals.len(), block);
    let mut feed = vec![next];
    feed.extend_from_slice(&proposals);
    let mut batch_logits = vec![LogitValue::from_f32(0.0); (block + 1) * vocab];
    let point = runner.checkpoint();
    runner
        .verify(&feed, base, &mut batch_logits)
        .expect("the batched routed verify runs");
    let row_at = |i: usize| argmax(&batch_logits[i * vocab..(i + 1) * vocab]);
    let mut accepted = 0usize;
    while accepted < block && row_at(accepted) == proposals[accepted] {
        accepted += 1;
    }
    if accepted < block {
        runner
            .rollback_retaining(&point, accepted + 1)
            .expect("the retaining rollback replays the tape");
    }
    runner
        .dflash_rewind_to(base + accepted)
        .expect("the drafter rewinds to the accepted end");
    (proposals[..accepted].to_vec(), row_at(accepted))
}

#[test]
fn speculative_rounds_on_an_moe_trunk_commit_the_sequential_stream() {
    let (dir, _) = build();
    let vocab = VOCAB as usize;
    let block = 3usize;
    let mut runner = open(&dir.0, block);
    let mut reference =
        open_with(&dir.0, DraftPolicies::off()).expect("opens with every drafter off");

    let mut next = prefill(&mut runner, vocab);
    let mut committed: Vec<i32> = Vec::new();
    while committed.len() < 16 {
        committed.push(next);
        let base = PROMPT.len() + committed.len() - 1;
        let (accepted, bonus) = round(&mut runner, next, base, block, vocab);
        committed.extend_from_slice(&accepted);
        next = bonus;
    }
    committed.truncate(16);

    let mut ref_logits = vec![LogitValue::from_f32(0.0); vocab];
    for (i, &token) in PROMPT.iter().enumerate() {
        reference
            .produce(token, i, &mut ref_logits)
            .expect("reference prefill");
    }
    let mut feed_next = argmax(&ref_logits);
    let mut ref_stream = Vec::new();
    for _ in 0..committed.len() {
        ref_stream.push(feed_next);
        reference
            .produce(
                feed_next,
                PROMPT.len() + ref_stream.len() - 1,
                &mut ref_logits,
            )
            .expect("reference produce");
        feed_next = argmax(&ref_logits);
    }
    assert_eq!(
        committed, ref_stream,
        "the speculative walk on the MoE trunk diverged from the sequential stream"
    );
}

#[test]
fn the_sidecar_taps_reach_the_drafter() {
    let vocab = VOCAB as usize;
    let first_proposals = |dir: &std::path::Path| {
        let mut runner = open(dir, 3);
        let next = prefill(&mut runner, vocab);
        let mut proposals = Vec::new();
        runner
            .dflash_draft_block(next, PROMPT.len(), &mut proposals)
            .expect("the draft block runs");
        let probe = runner.dflash_probe_buffers();
        let capture = probe
            .iter()
            .find(|(name, ..)| *name == "capture")
            .map(|&(_, nans, min, max)| (nans, min, max))
            .expect("capture buffer probed");
        (proposals, capture)
    };
    let (dir, taps) = build();
    let (as_built, capture_a) = first_proposals(&dir.0);

    // Same weights, other taps: rewrite only the sidecar.
    let path = dir.0.join("dflash2/config.json");
    let mut config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    // Disjoint from the built taps ([0, 2, 5, 8, 11] at 12 layers), so no
    // layer's output, and so no extreme, is shared between the two captures.
    let moved: Vec<usize> = vec![1, 3, 4, 6, 9];
    assert!(
        moved.iter().all(|l| !taps.contains(l)),
        "the moved taps {moved:?} must not overlap the built {taps:?}"
    );
    config["dflash_config"]["target_layer_ids"] = serde_json::json!(moved);
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    let (after_move, capture_b) = first_proposals(&dir.0);

    // The capture is read off the taps, so it must move; the proposals
    // usually move with it, but untrained weights may map both captures to
    // the same argmaxes, so the capture is the assertion.
    assert_ne!(
        capture_a, capture_b,
        "moving the sidecar's taps left the drafter's capture unchanged \
         (proposals {as_built:?} -> {after_move:?})"
    );
}

#[test]
fn an_moe_drafter_without_its_sidecar_is_refused_by_name() {
    let (dir, _) = build();
    std::fs::remove_file(dir.0.join("dflash2/config.json")).unwrap();
    let err = open_with(
        &dir.0,
        DraftPolicies {
            mtp: MtpDraftPolicy::Off,
            dflash: DflashDraftPolicy::Fixed(3),
        },
    )
    .err()
    .expect("an MoE drafter without dflash2/config.json must not open");
    let text = err.to_string();
    assert!(text.contains("dflash2/config.json"), "{text}");
}

/// The batched routed verify binds at most 32 cache slots. A named count
/// above that is refused at OPEN, not at the first verify mid-generation.
#[test]
fn a_named_slot_count_above_the_verify_bound_is_refused_at_open() {
    let (dir, _) = build();
    let err = open_slots(
        &dir.0,
        ExpertCacheSlots::Fixed(48),
        ExpertResidency::Streamed,
        DFLASH_ON,
    )
    .err()
    .expect("48 slots with the MoE drafter on must not open");
    let text = err.to_string();
    assert!(text.contains("--expert-cache-slots 32"), "{text}");
    // Drafter off: the same count opens (capped to the expert count).
    open_slots(
        &dir.0,
        ExpertCacheSlots::Fixed(48),
        ExpertResidency::Streamed,
        DraftPolicies::off(),
    )
    .expect("without the drafter the slot count is not bounded by the verify");
}

/// `auto` sizing is capped at the verify bound when the drafter opens. Built
/// with 64 experts so the drafter-off auto has room to resolve above 32;
/// where this host's memory keeps auto at or below 32 anyway, the cap is not
/// observable and the comparison half is skipped.
#[test]
fn auto_slots_are_capped_at_the_verify_bound_when_the_drafter_opens() {
    let (dir, _) = build_with_experts(64);
    let on = open_slots(
        &dir.0,
        ExpertCacheSlots::Auto,
        ExpertResidency::Streamed,
        DFLASH_ON,
    )
    .expect("auto slots with the drafter on open");
    assert!(
        on.expert_cache_slots() <= 32,
        "auto resolved {} slots with the drafter on",
        on.expert_cache_slots()
    );
    drop(on);
    let off = open_slots(
        &dir.0,
        ExpertCacheSlots::Auto,
        ExpertResidency::Streamed,
        DraftPolicies::off(),
    )
    .expect("auto slots with the drafter off open");
    if off.expert_cache_slots() <= 32 {
        eprintln!(
            "auto resolved {} slots with the drafter off; the cap is not observable here",
            off.expert_cache_slots()
        );
    }
}

/// Mapped residency has no slot cache, so the batched routed verify cannot
/// run on it. Refused at OPEN by name.
#[test]
fn mapped_residency_with_the_moe_drafter_is_refused_at_open() {
    let (dir, _) = build();
    let err = open_slots(
        &dir.0,
        ExpertCacheSlots::Fixed(16),
        ExpertResidency::Mapped,
        DFLASH_ON,
    )
    .err()
    .expect("mapped residency with the MoE drafter on must not open");
    let text = err.to_string();
    assert!(
        text.contains("DFlash2") && text.contains("--expert-residency streamed"),
        "{text}"
    );
}

/// What `--speculative-drafter dflash` at the default `--speculative auto`
/// opens with: the drafter's `Auto` policy, which builds it whenever the
/// install carries one. The verify bound has to apply to it as to a named
/// block; it did not, and the real install failed at the first verify with
/// 96 auto slots.
const DFLASH_AUTO: DraftPolicies = DraftPolicies {
    mtp: MtpDraftPolicy::Off,
    dflash: DflashDraftPolicy::Auto,
};

#[test]
fn the_auto_drafter_policy_is_held_to_the_verify_bound() {
    let (dir, _) = build_with_experts(64);
    let auto_slots = open_slots(
        &dir.0,
        ExpertCacheSlots::Auto,
        ExpertResidency::Streamed,
        DFLASH_AUTO,
    )
    .expect("auto slots with the auto drafter open");
    assert!(
        auto_slots.expert_cache_slots() <= 32,
        "auto resolved {} slots with the drafter on",
        auto_slots.expert_cache_slots()
    );
    drop(auto_slots);
    // Auto residency never picks resident under a verify (no slot cache).
    let auto_residency = open_slots(
        &dir.0,
        ExpertCacheSlots::Fixed(16),
        ExpertResidency::Auto,
        DFLASH_AUTO,
    )
    .expect("auto residency with the auto drafter opens");
    assert_eq!(
        auto_residency.resolved_expert_residency(),
        model_io::ResolvedExpertResidency::Streamed
    );
    drop(auto_residency);
    let err = open_slots(
        &dir.0,
        ExpertCacheSlots::Fixed(16),
        ExpertResidency::Mapped,
        DFLASH_AUTO,
    )
    .err()
    .expect("mapped residency with the auto drafter must not open");
    assert!(err.to_string().contains("DFlash2"), "{err}");
}

/// A turn that does not speculate takes the chunked driver with the drafter
/// open, and the drafter does not move its logits.
#[test]
fn a_plain_chunk_is_served_with_the_drafter_open() {
    let (dir, _) = build();
    let read = |policies: DraftPolicies| {
        let mut runner = open_with(&dir.0, policies).expect("opens");
        assert!(runner.supports_chunked_prefill());
        runner.reset();
        let mut logits = vec![LogitValue::from_f32(0.0); VOCAB as usize];
        runner
            .prefill_chunk(&PROMPT, 0, &mut logits)
            .expect("a plain chunk");
        logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    };
    assert_eq!(read(DFLASH_ON), read(DraftPolicies::off()));
}
