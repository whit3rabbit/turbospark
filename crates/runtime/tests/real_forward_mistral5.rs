//! The `mistral_large5` decode flow on a synthetic install, against a CPU
//! forward pass transcribed from the reference implementation
//! (`common/mistral5_reference.rs`).
//!
//! The weights are untrained, so nothing here judges text; a logit comparison
//! does not need them to be trained. **What this cannot show:** that the
//! transcription reads oMLX correctly, how the real checkpoint behaves
//! (stream magnitudes, quality, memory, speed), or the kernels at its widths.

#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use model_io::ArchConfig;
use turbospark_repack::{build_synthetic_mistral5_install_with, SyntheticMistral5};
use turbospark_runtime::{
    ChunkedPrefillRunner, DraftPolicies, ExpertCacheSlots, KvQuant, LogitProducer,
    RealForwardRunner, SteeringPolicy,
};

// The draft head's half is for `mistral5_mtp.rs`.
#[allow(dead_code)]
#[path = "common/mistral5_reference.rs"]
mod mistral5_reference;
use mistral5_reference::Reference;

/// Five past the fixture's `index_top_k` of 8, so positions 8..13 take the
/// sparse path, and past the conv's 4 taps.
const TOKENS: [i32; 13] = [5, 17, 3, 60, 22, 41, 9, 33, 50, 2, 28, 14, 47];
/// A selection margin rounding can flip (`Reference::margin`). The two flips
/// seen on an M4 Max had margins of 0.0022 and 0.0038.
const NEAR_TIE: f32 = 0.01;
/// Bounds on a step's largest logit error over its largest logit. On an M4
/// Max the median is 0.0017 at every depth and the worst of 168 is 0.0063:
/// rounding, as the flow keeps FP16 between dispatches and the reference does
/// not. The median bound is the one a small systematic error trips.
const MAX_REL_ERR: f32 = 0.01;
const MEDIAN_REL_ERR: f32 = 0.0025;

struct Install {
    dir: PathBuf,
    arch: ArchConfig,
}

impl Install {
    fn new() -> Self {
        Self::with(SyntheticMistral5::default())
    }

    fn with(options: SyntheticMistral5) -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-ml5-flow-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let arch = build_synthetic_mistral5_install_with(&dir, 64, "ml5-toy", options)
            .expect("write install");
        Self { dir, arch }
    }

    fn open(&self) -> RealForwardRunner {
        let mut runner =
            RealForwardRunner::open(&self.dir, self.arch.clone()).expect("the install opens");
        runner.reset();
        runner
    }

    /// Writes a BF16 NaN at the start of one part of a resident tensor.
    fn poison(&self, suffix: &str, part: fn(&model_io::ResidentIndexEntry) -> u64) {
        let path = self.dir.join("model_weights.bin");
        let index = model_io::load_resident_index(&path).unwrap();
        let at = part(&index.entries[&format!("language_model.model.{suffix}")]) as usize;
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[at..at + 2].copy_from_slice(&0x7FC0u16.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
    }
}

impl Drop for Install {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

/// The open and the memory check in front of it must agree on the capped
/// count. 64 experts a layer, as the usual 8 would hide the cap.
#[test]
fn auto_takes_at_most_32_slots_and_a_named_count_is_kept() {
    let install = Install::with(SyntheticMistral5 {
        experts: Some(64),
        ..Default::default()
    });
    let layout = model_io::load_packed_experts_layout(
        &install.dir,
        model_io::PACKED_EXPERTS_LAYOUT_DEFAULT_MAX_BYTES,
    )
    .unwrap();
    let bytes_per_slot: u64 = layout.layers.iter().map(|l| l.expert_stride).sum();
    for (slots, want) in [
        (ExpertCacheSlots::Auto, 32),
        (ExpertCacheSlots::Fixed(64), 64),
    ] {
        let counted = model_io::committed_breakdown(&install.dir, 36 << 30, slots);
        assert_eq!(counted.slot_cache, want as u64 * bytes_per_slot);
        let runner =
            RealForwardRunner::open_with_slot_policy(&install.dir, install.arch.clone(), 64, slots)
                .expect("the install opens");
        assert_eq!(runner.expert_cache_slots(), want);
    }
}

fn step(runner: &mut RealForwardRunner, token: i32, position: usize) -> Vec<f16> {
    let mut logits = vec![f16::from_f32(0.0); 64];
    runner
        .produce(token, position, &mut logits)
        .unwrap_or_else(|e| panic!("produce failed at position {position}: {e}"));
    logits
}

fn run(runner: &mut RealForwardRunner, tokens: &[i32]) -> Vec<Vec<f16>> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| step(runner, t, i))
        .collect()
}

fn rel_err(got: &[f16], want: &[f32]) -> f32 {
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .map(|(g, w)| (g.to_f32() - w).abs())
        .fold(0.0f32, f32::max);
    assert!(
        worst.is_finite() && peak > 0.0,
        "non-finite or all-zero logits"
    );
    worst / peak
}

/// Every sublayer of the flow against the CPU forward, on both sides of the
/// indexer's budget.
///
/// The router and the indexer turn their inputs into a choice, so rounding
/// can flip a near tie and move the logits by 10% with nothing wrong (checked
/// by making the reference take the other key: the error fell back to 0.3%).
/// A sequence is therefore compared only up to its first near tie, which the
/// REFERENCE decides, and many short ones run instead of a long one.
#[test]
fn the_flow_matches_the_reference_forward() {
    let install = Install::new();
    let top_k = install.arch.mistral5.index_top_k as usize;
    let mut runner = install.open();
    let (mut dense, mut sparse, mut errs) = (0, 0, Vec::new());
    for seed in 0..48i32 {
        let mut reference = Reference::load(&install.dir, &install.arch);
        runner.reset();
        for position in 0..20 {
            let token = (seed * 29 + position as i32 * 37 + 5) % 64;
            let want = reference.step(token as usize);
            if reference.margin < NEAR_TIE {
                break;
            }
            let err = rel_err(&step(&mut runner, token, position), &want);
            assert!(
                err <= MAX_REL_ERR,
                "seed {seed} position {position}: relative error {err}, margin {}",
                reference.margin
            );
            errs.push(err);
            if position < top_k {
                dense += 1;
            } else {
                sparse += 1;
            }
        }
        assert!(reference.selections.iter().all(|p| p.len() == top_k));
    }
    errs.sort_by(f32::total_cmp);
    let (median, worst) = (errs[errs.len() / 2], errs[errs.len() - 1]);
    println!("{dense} dense, {sparse} sparse, median error {median}, worst {worst}");
    assert!(median <= MEDIAN_REL_ERR, "median relative error {median}");
    assert!(
        dense >= 200 && sparse >= 50,
        "{dense} dense, {sparse} sparse"
    );
}

/// The producer returns raw logits; the sampler owns the one softmax.
#[test]
fn the_logits_are_not_normalized() {
    let install = Install::new();
    let logits = step(&mut install.open(), TOKENS[0], 0);
    let sum: f32 = logits.iter().map(|v| v.to_f32()).sum();
    assert!(logits.iter().any(|v| v.to_f32() < 0.0), "probabilities?");
    assert!((sum - 1.0).abs() > 0.1, "logits sum to {sum}");
}

/// `reset` must clear every GDP state and conv tail and leave no trace of
/// longer history in the indexer. A leftover state is fluent, not an error.
#[test]
fn reset_replays_bit_for_bit_after_a_different_history() {
    let install = Install::new();
    let mut runner = install.open();
    let first = run(&mut runner, &TOKENS);
    runner.reset();
    let reversed: Vec<i32> = TOKENS.iter().rev().copied().collect();
    let other = run(&mut runner, &reversed);
    assert_ne!(first.last(), other.last(), "history must reach the logits");
    runner.reset();
    assert_eq!(run(&mut runner, &TOKENS), first, "state survived a reset");
}

/// Prefill skips only the head: the states it leaves are the ones `produce`
/// leaves, across the sparse budget.
#[test]
fn headless_prefill_leaves_the_state_produce_leaves() {
    let install = Install::new();
    let mut runner = install.open();
    let want = run(&mut runner, &TOKENS);
    runner.reset();
    let last = TOKENS.len() - 1;
    for (i, &t) in TOKENS[..last].iter().enumerate() {
        let mut unused = vec![f16::from_f32(0.0); 64];
        runner.produce_prefill(t, i, &mut unused).expect("prefill");
        assert!(unused.iter().all(|v| v.to_f32() == 0.0), "the head ran");
    }
    assert_eq!(step(&mut runner, TOKENS[last], last), want[last]);
}

/// Every token reuses the buffers made at open.
#[test]
fn decoding_allocates_no_gpu_buffers() {
    let install = Install::new();
    let mut runner = install.open();
    step(&mut runner, TOKENS[0], 0);
    let before = runner.gpu_buffer_allocations();
    for (i, &t) in TOKENS.iter().enumerate().skip(1) {
        step(&mut runner, t, i);
    }
    assert_eq!(runner.gpu_buffer_allocations(), before);
}

#[allow(clippy::too_many_arguments)]
fn open_with(
    install: &Install,
    context: usize,
    slots: usize,
    sessions: usize,
    kv: KvQuant,
) -> Result<RealForwardRunner, String> {
    RealForwardRunner::open_with_kv_quant(
        &install.dir,
        install.arch.clone(),
        context,
        ExpertCacheSlots::Fixed(slots),
        DraftPolicies::off(),
        SteeringPolicy::off(),
        sessions,
        kv,
    )
    .map_err(|e| e.to_string())
}

/// Which cache slot an expert lands in must not reach the output: two slots
/// evict on almost every token, eight never do.
#[test]
fn the_expert_cache_size_does_not_change_a_bit() {
    let install = Install::new();
    let mut runs = [2, 8].map(|slots| {
        let mut runner = open_with(&install, 64, slots, 1, KvQuant::Off).expect("opens");
        run(&mut runner, &TOKENS)
    });
    let [tight, roomy] = &mut runs;
    assert_eq!(tight, roomy);
}

#[test]
fn unwired_options_are_refused_by_name() {
    let install = Install::new();
    for (sessions, kv, needle) in [
        (
            1,
            KvQuant::TurboQuant {
                k_bits: 4,
                v_bits: 4,
            },
            "--kv-bits does not reach mistral_large5",
        ),
        (
            2,
            KvQuant::Off,
            "--session-slots > 1 is not supported for mistral_large5",
        ),
    ] {
        let err = open_with(&install, 64, 8, sessions, kv)
            .err()
            .unwrap_or_else(|| panic!("{needle}: opened"));
        assert!(err.contains(needle), "{err}");
    }
}

/// A prompt long enough for full 16-row blocks, short tails, and the sparse
/// attention past 8 positions.
fn long_prompt(len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * i + 3 * i + 5) % 64) as i32)
        .collect()
}

/// `prompt` in chunks of `chunk`, then three decoded tokens: every logits row
/// the caller sees. The decoded ones read all the state the prompt left.
fn prefill_then_decode(
    runner: &mut RealForwardRunner,
    prompt: &[i32],
    chunk: usize,
) -> Vec<Vec<u32>> {
    let mut logits = vec![f16::from_f32(0.0); 64];
    let mut at = 0;
    for tokens in prompt.chunks(chunk) {
        let last = at + tokens.len() == prompt.len();
        runner
            .prefill_chunk_with_status(tokens, at, &mut logits, last)
            .expect("chunk");
        at += tokens.len();
        if !last {
            assert!(
                logits.iter().all(|l| l.to_f32() == 0.0),
                "a chunk that does not end the prompt ran the head"
            );
        }
    }
    let mut out = vec![logits.iter().map(|l| u32::from(l.to_bits())).collect()];
    for (i, token) in [7, 11, 2].into_iter().enumerate() {
        runner.produce(token, at + i, &mut logits).expect("decode");
        out.push(logits.iter().map(|l| u32::from(l.to_bits())).collect());
    }
    out
}

/// The same rows from `produce` alone.
fn walk_then_decode(runner: &mut RealForwardRunner, prompt: &[i32]) -> Vec<Vec<u32>> {
    let mut logits = vec![f16::from_f32(0.0); 64];
    let mut rows = Vec::new();
    for (i, &token) in prompt.iter().chain(&[7, 11, 2]).enumerate() {
        runner.produce(token, i, &mut logits).expect("produce");
        if i + 1 >= prompt.len() {
            rows.push(logits.iter().map(|l| u32::from(l.to_bits())).collect());
        }
    }
    rows
}

#[test]
fn chunked_prefill_is_the_token_walk_bit_for_bit() {
    let install = Install::new();
    let runner = install.open();
    assert!(runner.supports_chunked_prefill());
    assert_eq!(runner.default_prefill_chunk(), 1024);
    // 45 rows: full blocks and short tails. 16: the logits are a row of the
    // block that goes from dense to sparse attention, whose trace is below
    // rounding 30 rows later.
    for (len, chunks) in [(45, &[1, 5, 16, 31, 45][..]), (16, &[5, 16][..])] {
        let prompt = long_prompt(len);
        let want = walk_then_decode(&mut install.open(), &prompt);
        assert_eq!(want.len(), 4);
        // 2 slots: no room to read one bank beside another's experts.
        for slots in [2, 3, 8] {
            let mut runner = open_with(&install, 64, slots, 1, KvQuant::Off).expect("opens");
            for &chunk in chunks {
                runner.reset();
                let got = prefill_then_decode(&mut runner, &prompt, chunk);
                assert!(
                    got == want,
                    "{len} tokens, {slots} slots, chunks of {chunk}"
                );
            }
        }
    }
}

/// A bank here holds more pairs than one dispatch covers (1,024).
#[test]
fn a_bank_wider_than_one_dispatch_is_the_token_walk_too() {
    let install = Install::new();
    let prompt = long_prompt(1500);
    let mut runner = open_with(&install, 1600, 8, 1, KvQuant::Off).expect("opens");
    let want = walk_then_decode(&mut runner, &prompt);
    runner.reset();
    assert!(prefill_then_decode(&mut runner, &prompt, 1500) == want);
}

#[test]
fn a_chunk_is_refused_before_the_state_moves_or_needs_a_reset_after() {
    let install = Install::new();
    let prompt = long_prompt(20);
    let mut runner = install.open();
    let want = prefill_then_decode(&mut runner, &prompt, 20);
    runner.reset();
    let mut logits = [f16::from_f32(0.0); 64];
    for (tokens, position, len) in [
        (&[][..], 0, 64),
        (&[3, 64][..], 0, 64),
        (&[3, -1][..], 0, 64),
        (&[3, 4][..], 1, 64),
        (&[3, 4][..], 0, 63),
    ] {
        assert!(
            runner
                .prefill_chunk(tokens, position, &mut logits[..len])
                .is_err(),
            "{tokens:?} at {position} with {len} logits"
        );
    }
    assert!(prefill_then_decode(&mut runner, &prompt, 20) == want);

    install.poison("layers.3.mlp.gate.weight", |e| e.scale_offset);
    let mut runner = install.open();
    let mut fail =
        |r: &mut RealForwardRunner| r.prefill_chunk(&prompt, 0, &mut logits).unwrap_err();
    assert!(fail(&mut runner).contains("non-finite router logit"));
    assert!(fail(&mut runner).contains("reset before decoding again"));
    runner.reset();
    assert!(fail(&mut runner).contains("non-finite router logit"));
}

#[test]
fn a_nan_indexer_score_fails_the_chunk_that_passes_the_budget() {
    let install = Install::new();
    install.poison("layers.1.self_attn.indexer.weights_proj.weight", |e| {
        e.file_offset
    });
    let mut runner = install.open();
    let prompt = long_prompt(20);
    let mut logits = vec![f16::from_f32(0.0); 64];
    runner.prefill_chunk(&prompt[..8], 0, &mut logits).unwrap();
    let err = runner
        .prefill_chunk(&prompt[8..], 8, &mut logits)
        .unwrap_err();
    assert!(err.contains("NaN at or before position 19"), "{err}");
}

#[test]
fn a_bad_call_is_refused_before_the_state_moves() {
    let install = Install::new();
    let mut runner = install.open();
    let want = run(&mut runner, &TOKENS[..3]);
    runner.reset();
    run(&mut runner, &TOKENS[..2]);
    let mut logits = [f16::from_f32(0.0); 64];
    for (token, position, len) in [(3, 1, 64), (3, 3, 64), (64, 2, 64), (-1, 2, 64), (3, 2, 63)] {
        assert!(
            runner.produce(token, position, &mut logits[..len]).is_err(),
            "token {token} at {position} with {len} logits"
        );
    }
    assert_eq!(step(&mut runner, TOKENS[2], 2), want[2]);
}

/// A token that fails half way leaves some layers one token ahead. The runner
/// must refuse to go on from there, not decode from it.
#[test]
fn a_token_that_failed_part_way_needs_a_reset() {
    let install = Install::new();
    // The SECOND MoE layer's router, past two GDP layers.
    install.poison("layers.3.mlp.gate.weight", |e| e.scale_offset);
    let mut runner = install.open();
    let mut logits = vec![f16::from_f32(0.0); 64];
    let mut fail =
        |r: &mut RealForwardRunner| r.produce(5, 0, &mut logits).unwrap_err().to_string();
    assert!(fail(&mut runner).contains("non-finite router logit"));
    assert!(fail(&mut runner).contains("reset before decoding again"));
    runner.reset();
    assert!(fail(&mut runner).contains("non-finite router logit"));
}

/// A NaN score would otherwise select an arbitrary set of keys. It can only
/// appear once the indexer selects, so the dense positions decode.
#[test]
fn a_nan_indexer_score_is_an_error_past_the_budget() {
    let install = Install::new();
    install.poison("layers.1.self_attn.indexer.weights_proj.weight", |e| {
        e.file_offset
    });
    let mut runner = install.open();
    run(&mut runner, &TOKENS[..8]);
    let mut logits = vec![f16::from_f32(0.0); 64];
    let err = runner.produce(TOKENS[8], 8, &mut logits).unwrap_err();
    assert!(
        err.to_string().contains("NaN at or before position 8"),
        "{err}"
    );
}

/// The GDP state has no snapshot, so a prompt that extends what was decoded
/// continues, and one that diverges earlier starts over.
#[test]
fn prefix_reuse_continues_but_never_rewinds() {
    let install = Install::new();
    let mut runner = install.open();
    runner.set_prefix_reuse(true);
    let want = run(&mut runner, &TOKENS);
    runner.reset();
    run(&mut runner, &TOKENS[..10]);
    assert_eq!(runner.try_reuse_prefix(&TOKENS), 10);
    assert_eq!(step(&mut runner, TOKENS[10], 10), want[10]);
    let mut diverged = TOKENS;
    diverged[6] = 1;
    assert!(!runner.supports_prefix_rewind());
    assert_eq!(runner.try_reuse_prefix(&diverged), 0);
}

/// The MXFP4 kernels would read any bytes of the right length.
#[test]
fn experts_of_another_dtype_are_refused_at_open() {
    let install = Install::new();
    let path = install.dir.join("packed_experts").join("layout.json");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("\"mxfp4\""));
    std::fs::write(&path, text.replace("\"mxfp4\"", "\"iq4_nl\"")).unwrap();
    let err = RealForwardRunner::open(&install.dir, install.arch.clone())
        .err()
        .expect("foreign expert blobs opened")
        .to_string();
    assert!(err.contains("expected") && err.contains("mxfp4"), "{err}");
}
