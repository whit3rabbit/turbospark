#![cfg(target_os = "macos")]
//! Resident experts on the `qwen` (`QwenGdnMoe`) flow
//! (`--expert-residency resident`, `docs/EXPERT_RESIDENCY.md`): the mapped
//! layer buffers plus decode routing on the GPU, through the real `open`.
//!
//! Its own test binary for the reason `mapped_expert_residency_qwen.rs`
//! gives: the residency seams are process-global environment variables
//! read at open.
//!
//! Claims:
//! - `resident` opens and reports itself, and decode really takes the GPU
//!   arm (`qwen_gpu_routed_layers` counts its layers), since the host arm
//!   over the same mappings would produce the same tokens.
//! - Logits track the host-routed mapped arm. Not bit-equal by contract:
//!   the GPU's `exp` rounds a routing weight one f16 ulp away from the
//!   host's on about 1 in 8,000 weights (`crates/gpu/tests/
//!   qwen_gpu_route_parity.rs`), so this asserts the greedy pick and a
//!   small bound, not equality.
//! - A DFlash2 drafter is refused at open, by the residency's name.

use half::f16;
use model_io::{mapped_residency_fits, ResolvedExpertResidency};
use turbospark_runtime::{
    recommended_max_working_set, DraftPolicies, ExpertCacheSlots, ExpertResidency, KvQuant,
    LogitProducer, RealForwardRunner, SteeringPolicy,
};

const VOCAB: i64 = 128;
const LAYERS: i64 = 5;
const EXPERTS: i64 = 8;

fn open(
    dir: &std::path::Path,
    arch: model_io::ArchConfig,
    residency: ExpertResidency,
    drafts: DraftPolicies,
) -> Result<RealForwardRunner, String> {
    RealForwardRunner::open_with_residency(
        dir,
        arch,
        4096,
        ExpertCacheSlots::Fixed(8),
        drafts,
        SteeringPolicy::off(),
        1,
        KvQuant::Off,
        residency,
    )
    .map_err(|e| e.to_string())
}

/// Greedy-feeds `steps` tokens from `first` and returns every step's logits.
fn walk(runner: &mut RealForwardRunner, first: i32, steps: usize) -> Vec<Vec<f32>> {
    let vocab = VOCAB as usize;
    let mut token = first;
    let mut out = Vec::new();
    for pos in 0..steps {
        let mut logits = vec![f16::from_f32(0.0); vocab];
        runner
            .produce(token, pos, &mut logits)
            .expect("produce succeeds");
        let row: Vec<f32> = logits.iter().map(|v| v.to_f32()).collect();
        token = row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
            .map(|(i, _)| i as i32)
            .unwrap();
        out.push(row);
    }
    out
}

#[test]
fn resident_routes_on_the_gpu_and_tracks_mapped() {
    let working_set_bytes = recommended_max_working_set().map_or(0, |(bytes, _)| bytes);
    if !mapped_residency_fits(working_set_bytes, 0, 0) {
        eprintln!("host Metal working set below the mapped reserve; skipping");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "turbospark-resident-routing-qwen-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::env::remove_var("TURBOSPARK_EXPERT_RESIDENCY");

    let arch = turbospark_repack::build_synthetic_qwen_gdn_moe_install_with_dflash(
        &dir,
        VOCAB,
        LAYERS,
        EXPERTS,
        "tiny-qwen36-resident",
    )
    .expect("a MoE qwen3_5 install with a DFlash2 drafter builds")
    .0;

    let mut mapped = open(
        &dir,
        arch.clone(),
        ExpertResidency::Mapped,
        DraftPolicies::off(),
    )
    .expect("mapped opens");
    assert_eq!(mapped.qwen_gpu_routed_layers(), None);
    let want = walk(&mut mapped, 5, 12);
    assert_eq!(
        mapped.qwen_gpu_routed_layers(),
        None,
        "mapped must keep host routing"
    );
    drop(mapped);

    let mut resident = open(
        &dir,
        arch.clone(),
        ExpertResidency::Resident,
        DraftPolicies::off(),
    )
    .expect("resident opens on a qwen MoE install that fits");
    assert_eq!(
        resident.resolved_expert_residency(),
        ResolvedExpertResidency::Resident
    );
    assert_eq!(resident.qwen_gpu_routed_layers(), Some(0));
    let got = walk(&mut resident, 5, 12);
    let routed = resident.qwen_gpu_routed_layers().unwrap();
    assert_eq!(
        routed,
        12 * LAYERS as u64,
        "every decode step must route every MoE layer on the GPU"
    );

    for (step, (g, w)) in got.iter().zip(&want).enumerate() {
        let argmax = |r: &[f32]| {
            r.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                .map(|(i, _)| i)
        };
        assert_eq!(argmax(g), argmax(w), "step {step}: greedy pick moved");
        let scale = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
        let worst = g.iter().zip(w).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 0.02 * scale,
            "step {step}: logits moved {worst} against a scale of {scale}"
        );
    }
    drop(resident);

    // The drafter verifies through the slot-bound batched pass; resident has
    // no slot cache, so the open refuses and names the residency.
    let err = open(
        &dir,
        arch,
        ExpertResidency::Resident,
        DraftPolicies {
            mtp: turbospark_runtime::MtpDraftPolicy::Off,
            dflash: turbospark_runtime::DflashDraftPolicy::Dflash2(4),
        },
    )
    .err()
    .expect("a DFlash2 drafter on resident experts is refused at open");
    assert!(
        err.contains("resident expert residency"),
        "the refusal names the residency: {err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}
