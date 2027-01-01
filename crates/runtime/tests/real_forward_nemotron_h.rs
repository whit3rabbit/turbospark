//! The `nemotron_h` decode flow on a synthetic install, against a CPU forward
//! pass transcribed from mlx-lm (`common/nemotron_h_reference.rs`).
//!
//! The weights are untrained, so nothing here judges text; a logit comparison
//! does not need them to be trained. **What this cannot show:** that the
//! transcription reads mlx-lm correctly, or how the real checkpoint behaves
//! (activation peaks, quality, memory, speed). The real-model gates do that
//! (`docs/NEMOTRON_H_PHASE0.md`).

#![cfg(target_os = "macos")]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use model_io::ArchConfig;
use turbospark_repack::{
    build_synthetic_nemotron_h_gguf, build_synthetic_nemotron_h_install, parse_gguf_header,
    write_gguf_install_streamed, MemoryRangeSource, GGUF_DEFAULT_MAX_HEADER_BYTES,
};
use turbospark_runtime::{
    ChunkedPrefillRunner, DraftPolicies, ExpertCacheSlots, KvQuant, LogitProducer,
    RealForwardRunner, SteeringPolicy,
};

#[path = "common/nemotron_h_reference.rs"]
mod nemotron_h_reference;
use nemotron_h_reference::Reference;

const VOCAB: usize = 64;
/// Past the conv's 4 taps.
const TOKENS: [i32; 13] = [5, 17, 3, 60, 22, 41, 9, 33, 50, 2, 28, 14, 47];
/// A selection margin rounding can flip (`Reference::margin`).
const NEAR_TIE: f32 = 0.01;
/// Bounds on a step's largest logit error over its largest logit.
const MAX_REL_ERR: f32 = 0.01;
const MEDIAN_REL_ERR: f32 = 0.0025;

struct Install {
    dir: PathBuf,
    arch: ArchConfig,
}

impl Install {
    /// Affine 4-bit, from the MLX conversion's names.
    fn new() -> Self {
        let mut install = Self::empty();
        install.arch =
            build_synthetic_nemotron_h_install(&install.dir, VOCAB as i64, "nemotron-h-toy")
                .expect("write install");
        install
    }

    /// Mixed Q5_0, Q8_0 and Q4_1, through the GGUF walk.
    fn from_gguf() -> Self {
        let mut install = Self::empty();
        let (bytes, _) = build_synthetic_nemotron_h_gguf(VOCAB as i64);
        let header = parse_gguf_header(&bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("header");
        install.arch = write_gguf_install_streamed(
            &install.dir,
            &header,
            &MemoryRangeSource::new(&bytes),
            "nemotron-h-gguf-toy",
            |_| {},
        )
        .expect("write install");
        install
    }

    fn empty() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-nemotron-h-flow-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let arch = turbospark_repack::tiny_nemotron_h_arch(VOCAB as i64);
        Self { dir, arch }
    }

    fn open(&self) -> RealForwardRunner {
        let mut runner =
            RealForwardRunner::open(&self.dir, self.arch.clone()).expect("the install opens");
        runner.reset();
        runner
    }

    fn open_with(
        &self,
        context: usize,
        slots: usize,
        sessions: usize,
        kv: KvQuant,
    ) -> Result<RealForwardRunner, String> {
        RealForwardRunner::open_with_kv_quant(
            &self.dir,
            self.arch.clone(),
            context,
            ExpertCacheSlots::Fixed(slots),
            DraftPolicies::off(),
            SteeringPolicy::off(),
            sessions,
            kv,
        )
        .map_err(|e| e.to_string())
    }

    /// Writes a NaN as the first FP32 of a resident tensor.
    fn poison(&self, suffix: &str) {
        let path = self.dir.join("model_weights.bin");
        let index = model_io::load_resident_index(&path).unwrap();
        let at = index.entries[&format!("language_model.model.{suffix}")].file_offset as usize;
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
    }
}

impl Drop for Install {
    fn drop(&mut self) {
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

fn blank() -> Vec<f16> {
    vec![f16::from_f32(0.0); VOCAB]
}

fn step(runner: &mut RealForwardRunner, token: i32, position: usize) -> Vec<f16> {
    let mut logits = blank();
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
    let errors = got.iter().zip(want).map(|(g, w)| (g.to_f32() - w).abs());
    let worst = errors.fold(0.0f32, f32::max);
    assert!(
        worst.is_finite() && peak > 0.0,
        "non-finite or all-zero logits"
    );
    worst / peak
}

/// Every layer kind of the flow against the CPU forward.
///
/// The router turns its input into a choice, so rounding can flip a near tie
/// and move the logits with nothing wrong. A sequence is therefore compared
/// only up to its first near tie, which the REFERENCE decides, and many short
/// ones run instead of a long one.
#[test]
fn the_flow_matches_the_reference_forward() {
    check_against_the_reference(&Install::new());
}

/// The same on GGUF blocks, whose `down` type differs between routed layers.
#[test]
fn the_flow_matches_the_reference_forward_on_a_gguf() {
    check_against_the_reference(&Install::from_gguf());
}

fn check_against_the_reference(install: &Install) {
    let mut runner = install.open();
    let mut reference = Reference::load(&install.dir, &install.arch);
    let mut errs = Vec::new();
    let mut deepest = 0;
    for seed in 0..32i32 {
        reference.reset();
        runner.reset();
        for position in 0..20 {
            let token = (seed * 29 + position as i32 * 37 + 5) % VOCAB as i32;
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
            deepest = deepest.max(position);
        }
    }
    errs.sort_by(f32::total_cmp);
    let (median, worst) = (errs[errs.len() / 2], errs[errs.len() - 1]);
    println!(
        "{} steps to position {deepest}, median error {median}, worst {worst}",
        errs.len()
    );
    assert!(median <= MEDIAN_REL_ERR, "median relative error {median}");
    assert!(
        errs.len() >= 200 && deepest >= 8,
        "{} steps to position {deepest}",
        errs.len()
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

/// A leftover Mamba-2 state or conv tail is fluent, not an error.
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

/// Prefill skips only the head: the state it leaves is the one `produce`
/// leaves.
#[test]
fn headless_prefill_leaves_the_state_produce_leaves() {
    let install = Install::new();
    let mut runner = install.open();
    let want = run(&mut runner, &TOKENS);
    runner.reset();
    let last = TOKENS.len() - 1;
    for (i, &t) in TOKENS[..last].iter().enumerate() {
        let mut unused = blank();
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

/// Which cache slot an expert lands in must not reach the output: two slots
/// evict on almost every token, eight never do.
#[test]
fn the_expert_cache_size_does_not_change_a_bit() {
    let install = Install::new();
    let [tight, roomy] = [2, 8].map(|slots| {
        let mut runner = install
            .open_with(64, slots, 1, KvQuant::Off)
            .expect("opens");
        run(&mut runner, &TOKENS)
    });
    assert_eq!(tight, roomy);
}

#[test]
fn unwired_options_are_refused_by_name() {
    let install = Install::new();
    let quant = KvQuant::TurboQuant {
        k_bits: 4,
        v_bits: 4,
    };
    for (sessions, kv, needle) in [
        (1, quant, "--kv-bits is not gated on nemotron_h"),
        (
            2,
            KvQuant::Off,
            "--session-slots > 1 is not supported for nemotron_h",
        ),
    ] {
        let err = install
            .open_with(64, 8, sessions, kv)
            .err()
            .unwrap_or_else(|| panic!("{needle}: opened"));
        assert!(err.contains(needle), "{err}");
    }
}

fn long_prompt(len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * i + 3 * i + 5) % VOCAB) as i32)
        .collect()
}

/// `prompt` in chunks of `chunk`, then three decoded tokens: every logits row
/// the caller sees. The decoded ones read all the state the prompt left.
fn prefill_then_decode(
    runner: &mut RealForwardRunner,
    prompt: &[i32],
    chunk: usize,
) -> Vec<Vec<f16>> {
    let mut logits = blank();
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
    let mut out = vec![logits];
    for (i, token) in [7, 11, 2].into_iter().enumerate() {
        out.push(step(runner, token, at + i));
    }
    out
}

/// The same rows from `produce` alone.
fn walk_then_decode(runner: &mut RealForwardRunner, prompt: &[i32]) -> Vec<Vec<f16>> {
    let tokens: Vec<i32> = prompt.iter().chain(&[7, 11, 2]).copied().collect();
    run(runner, &tokens).split_off(prompt.len() - 1)
}

#[test]
fn chunked_prefill_is_the_token_walk_bit_for_bit() {
    check_chunked_prefill(&Install::new());
}

#[test]
fn chunked_prefill_is_the_token_walk_bit_for_bit_on_a_gguf() {
    check_chunked_prefill(&Install::from_gguf());
}

fn check_chunked_prefill(install: &Install) {
    let runner = install.open();
    assert!(runner.supports_chunked_prefill());
    assert_eq!(runner.default_prefill_chunk(), 1024);
    // Full 16-row blocks and every short tail.
    let prompt = long_prompt(45);
    let want = walk_then_decode(&mut install.open(), &prompt);
    assert_eq!(want.len(), 4);
    // 2 slots: no room to read one bank beside another's experts.
    for slots in [2, 3, 8] {
        let mut runner = install
            .open_with(64, slots, 1, KvQuant::Off)
            .expect("opens");
        for chunk in [1, 5, 16, 31, 45] {
            runner.reset();
            let got = prefill_then_decode(&mut runner, &prompt, chunk);
            assert!(got == want, "{slots} slots, chunks of {chunk}");
        }
    }
}

/// A bank here holds more pairs than one dispatch covers (1,024).
#[test]
fn a_bank_wider_than_one_dispatch_is_the_token_walk_too() {
    let install = Install::new();
    let prompt = long_prompt(1500);
    let mut runner = install.open_with(1600, 8, 1, KvQuant::Off).expect("opens");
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
    let mut logits = blank();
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
}

/// A pass that fails half way leaves some layers ahead of others. The runner
/// must refuse to go on from there, not decode from it.
#[test]
fn a_pass_that_failed_part_way_needs_a_reset() {
    let install = Install::new();
    // The SECOND MoE layer's router, past a Mamba-2 and an attention layer.
    install.poison("layers.4.mlp.gate.weight");
    let mut runner = install.open();
    for prompt in [&long_prompt(20)[..], &[5]] {
        let mut fail = || {
            let mut logits = blank();
            runner.prefill_chunk(prompt, 0, &mut logits).unwrap_err()
        };
        assert!(fail().contains("non-finite router logit"));
        assert!(fail().contains("reset before decoding again"));
        runner.reset();
    }
}

#[test]
fn a_bad_call_is_refused_before_the_state_moves() {
    let install = Install::new();
    let mut runner = install.open();
    let want = run(&mut runner, &TOKENS[..3]);
    runner.reset();
    run(&mut runner, &TOKENS[..2]);
    let mut logits = blank();
    for (token, position, len) in [(3, 1, 64), (3, 3, 64), (64, 2, 64), (-1, 2, 64), (3, 2, 63)] {
        assert!(
            runner.produce(token, position, &mut logits[..len]).is_err(),
            "token {token} at {position} with {len} logits"
        );
    }
    assert_eq!(step(&mut runner, TOKENS[2], 2), want[2]);
}

/// The Mamba-2 state has no snapshot, so a prompt that extends what was
/// decoded continues, and one that diverges earlier starts over.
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

/// A format with no gateless kernel would be read as another one.
#[test]
fn experts_of_another_dtype_are_refused_at_open() {
    let install = Install::new();
    let path = install.dir.join("packed_experts").join("layout.json");
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.contains("\"u32\""));
    std::fs::write(&path, text.replace("\"u32\"", "\"q4_k\"")).unwrap();
    let err = RealForwardRunner::open(&install.dir, install.arch.clone())
        .err()
        .expect("foreign expert blobs opened")
        .to_string();
    assert!(err.contains("no gateless expert kernel"), "{err}");
}
