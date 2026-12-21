//! Which arm a Muse prefill chunk takes, and how wide. The exact arm lands on
//! the per-token loop's bits and the Steel arm close to them
//! (`tests/real_forward_museglimmer_chunked.rs`), so only the choice itself
//! can show that a default or an off switch moved.

use half::f16;
use model_io::{ExpertCacheSlots, KvQuant};
use turbospark_repack::build_synthetic_muse_glimmer_install;

use crate::producer::{ChunkedPrefillRunner, LogitProducer};
use crate::real_forward::RealForwardRunner;
use crate::vision::{PromptVision, VisionEmbedding};

const VOCAB: i64 = 64;
const PROMPT: [i32; 4] = [5, 9, 2, 7];

fn open_runner(tag: &str, kv_quant: KvQuant) -> RealForwardRunner {
    open_runner_at(tag, kv_quant, 64)
}

fn open_runner_at(tag: &str, kv_quant: KvQuant, max_context: usize) -> RealForwardRunner {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-muse-prefill-arm-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let arch = build_synthetic_muse_glimmer_install(&dir, VOCAB, 8, "tiny-muse")
        .expect("muse_glimmer install builds");
    let mut runner = RealForwardRunner::open_with_kv_quant(
        &dir,
        arch,
        max_context,
        ExpertCacheSlots::Fixed(4),
        crate::families::qwen::DraftPolicies::off(),
        crate::steering::SteeringPolicy::off(),
        1,
        kv_quant,
    )
    .expect("a muse_glimmer install opens");
    // The knob unset, whatever the shell running the tests exports.
    runner.batched_gemv_prefill = false;
    runner.batched_gemv_prefill_auto = true;
    runner.prefill_steel = true;
    runner
}

/// Runs one chunk and says whether it went through the batched arm.
fn ran_batched(runner: &mut RealForwardRunner) -> bool {
    runner.reset();
    runner.real_muse.as_mut().unwrap().prefill_batch = None;
    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    runner.prefill_chunk(&PROMPT, 0, &mut logits).unwrap();
    runner.real_muse.as_ref().unwrap().prefill_batch.is_some()
}

#[test]
fn a_text_prompt_takes_the_batched_arm_unless_switched_off() {
    let mut runner = open_runner("text", KvQuant::Off);
    assert!(ran_batched(&mut runner), "unset takes the batched arm");
    runner.set_batched_gemv_prefill(false);
    assert!(!ran_batched(&mut runner), "=0 keeps the per-token loop");
}

#[test]
fn an_image_prompt_keeps_the_per_token_loop() {
    let mut runner = open_runner("image", KvQuant::Off);
    let hidden = runner.arch.hidden_size as usize;
    let image = VisionEmbedding {
        rows: vec![f16::from_f32(0.25).to_bits(); 2 * hidden],
        merged_tokens: 2,
        out_hidden: hidden,
        deepstack: Vec::new(),
        grid: turbospark_vision_io::GridThw::new(1, 2, 4),
    };
    let positions = turbospark_vision_io::MropePositions {
        triples: vec![(0, 0, 0); PROMPT.len()],
        spans: vec![turbospark_vision_io::ImageSpan { start: 1, len: 2 }],
        rope_delta: 0,
    };
    let vision = PromptVision::new(&[image], &positions, PROMPT.len(), hidden).unwrap();
    runner.prompt_vision = Some(vision);
    assert!(!runner.muse_takes_batched_prefill().unwrap());
    runner.prompt_vision = None;
    assert!(runner.muse_takes_batched_prefill().unwrap());
}

#[test]
fn a_quantized_cache_falls_back_when_the_knob_is_unset() {
    let mut runner = open_runner(
        "kv",
        KvQuant::TurboQuant {
            k_bits: 3,
            v_bits: 4,
        },
    );
    assert!(!ran_batched(&mut runner));
}

#[test]
fn the_steel_switch_picks_the_micro_batch_width() {
    let mut runner = open_runner_at("width", KvQuant::Off, 256);
    assert_eq!(runner.ensure_muse_prefill_batch().unwrap(), 64);
    // Switching after the scratch exists must replace it, or the exact arm
    // would run Steel.
    runner.set_prefill_steel(false);
    assert_eq!(runner.ensure_muse_prefill_batch().unwrap(), 16);
    runner.set_prefill_steel(true);
    assert_eq!(runner.ensure_muse_prefill_batch().unwrap(), 64);
}

/// M rows are written before the first attends, so a ring of R slots over a
/// window of W (8 here) has room for R - W + 1 of them.
#[test]
fn a_tight_ring_narrows_the_steel_batch_then_drops_it() {
    for (ring, width) in [(64, 57), (24, 17), (23, 16)] {
        let mut runner = open_runner_at(&format!("ring-{ring}"), KvQuant::Off, ring);
        assert_eq!(runner.kv.ring_capacity(0), ring);
        assert_eq!(runner.ensure_muse_prefill_batch().unwrap(), width);
    }
}

/// The family default, which the fixture's 64-wide heads then fall back from
/// at dispatch: only the choice can show here.
#[test]
fn muse_asks_for_the_gqa_shared_decode_kernel() {
    if std::env::var_os("TURBOSPARK_ATTN_DECODE_KERNEL").is_some() {
        eprintln!("TURBOSPARK_ATTN_DECODE_KERNEL is set; skipping");
        return;
    }
    let runner = open_runner("gqa", KvQuant::Off);
    assert_eq!(
        runner.decode_attention_kernel(),
        gpu::DecodeAttentionKernel::GqaShared
    );
}
