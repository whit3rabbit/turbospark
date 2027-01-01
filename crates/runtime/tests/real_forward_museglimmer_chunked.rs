#![cfg(target_os = "macos")]
//! Chunked prefill for `muse_glimmer`: the third [`ChunkedPrefillRunner`]
//! implementation, structurally the same shape as the dense half of `llama`
//! (`crates/runtime/src/families/museglimmer/prefill.rs`'s header explains
//! why: no router at all, so a whole micro-batch fits in ONE command
//! buffer, exactly as the dense llama driver).
//!
//! **The bar is byte-identity against the SEQUENTIAL path, not coherence**,
//! exactly as `real_forward_gemma4_chunked.rs` and
//! `real_forward_llama_dense_chunked.rs` establish: two chunked runs can
//! agree with each other while both are wrong the same way, so every case
//! here compares against `produce_prefill` / `produce` and never against
//! another chunked arm.

use half::f16;
use turbospark_repack::{build_synthetic_muse_glimmer_install, build_synthetic_muse_optiq_install};
use turbospark_runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};

const VOCAB: i64 = 64;
/// A multiple of 4 so the `[0, 0, 0, 1]` window pattern is whole: layers 0-2
/// slide and layer 3 is FULL and NoPE, over two periods, matching
/// `real_forward_muse.rs`'s own fixture sizing.
const LAYERS: i64 = 8;
/// Longer than the sliding window (8, see `synthetic_muse.rs`) so the ring
/// is exercised, and long enough to cross several chunk-span boundaries.
const PROMPT: [i32; 11] = [5, 9, 2, 7, 1, 3, 8, 4, 6, 0, 11];

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-muse-chunked-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_runner(tag: &str) -> RealForwardRunner {
    let dir = temp_dir(tag);
    let arch = build_synthetic_muse_glimmer_install(&dir, VOCAB, LAYERS, "tiny-muse")
        .expect("muse_glimmer install builds");
    RealForwardRunner::open(&dir, arch).expect("a muse_glimmer install opens")
}

/// The reference: every prompt token through `produce_prefill` but the
/// last, which goes through `produce`, exactly as `run_raw_completion` does.
fn sequential_prefill(runner: &mut RealForwardRunner, tokens: &[i32]) -> Vec<f32> {
    runner.reset();
    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    let last = tokens.len() - 1;
    for (position, &token) in tokens.iter().enumerate() {
        if position == last {
            runner.produce(token, position, &mut logits)
        } else {
            runner.produce_prefill(token, position, &mut logits)
        }
        .expect("sequential prefill succeeds");
    }
    logits.iter().map(|v| v.to_f32()).collect()
}

/// The same prompt through `prefill_chunk`, split into spans of `chunk`.
fn chunked_prefill(runner: &mut RealForwardRunner, tokens: &[i32], chunk: usize) -> Vec<f32> {
    runner.reset();
    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    let mut offset = 0usize;
    while offset < tokens.len() {
        let take = (tokens.len() - offset).min(chunk);
        runner
            .prefill_chunk(&tokens[offset..offset + take], offset, &mut logits)
            .expect("chunked prefill succeeds");
        offset += take;
    }
    logits.iter().map(|v| v.to_f32()).collect()
}

#[test]
fn a_muse_glimmer_install_reports_chunked_prefill_support() {
    let runner = open_runner("supports");
    assert!(
        runner.supports_chunked_prefill(),
        "a muse_glimmer install must be servable by the chunked driver"
    );
}

#[test]
fn a_chunked_prefill_is_byte_identical_to_the_sequential_one() {
    let mut runner = open_runner("whole-chunk");
    // The per-token loop, which image prompts and `=0` still take.
    runner.set_batched_gemv_prefill(false);

    let expected = sequential_prefill(&mut runner, &PROMPT);
    assert!(
        expected.iter().all(|v| v.is_finite()),
        "the reference itself must be finite before anything is compared to it"
    );
    // The fixture has to be able to SEE a difference: a prompt whose logits
    // never move cannot distinguish a working driver from a broken one.
    assert!(
        expected.iter().any(|&v| v != expected[0]),
        "degenerate reference logits: this fixture cannot discriminate"
    );

    let actual = chunked_prefill(&mut runner, &PROMPT, PROMPT.len());
    assert_eq!(
        actual, expected,
        "chunked prefill must reproduce the sequential logits exactly"
    );
}

#[test]
fn the_chunk_boundary_does_not_move_the_logits() {
    // The same question one level out, and the one that would catch a
    // driver whose per-token row leaked across a micro-batch, a layer, or
    // the sliding-window ring: splitting the SAME prompt at different
    // points must land on one answer, and that answer must be the
    // sequential one. Spans of 1 also cover the degenerate micro-batch of a
    // single token.
    let mut runner = open_runner("boundary");
    // The per-token loop, which image prompts and `=0` still take.
    runner.set_batched_gemv_prefill(false);

    let expected = sequential_prefill(&mut runner, &PROMPT);
    for chunk in [1usize, 2, 3, 4, 7, 11] {
        let actual = chunked_prefill(&mut runner, &PROMPT, chunk);
        assert_eq!(
            actual, expected,
            "chunk span {chunk} changed the logits; a per-token scratch row is a \
             function of the chunk boundary"
        );
    }
}

/// The exact batched arm (Steel off) runs its projections once per
/// micro-batch, and it must land on the sequential logits
/// byte for byte at every chunk boundary: the exact arm promises
/// bit-identity, not a distribution bound.
#[test]
fn the_batched_arm_is_byte_identical_to_the_sequential_one() {
    let mut runner = open_runner("batched");
    let expected = sequential_prefill(&mut runner, &PROMPT);
    runner.set_batched_gemv_prefill(true);
    runner.set_prefill_steel(false);
    for chunk in [1usize, 2, 3, 7, 11] {
        let actual = chunked_prefill(&mut runner, &PROMPT, chunk);
        assert_eq!(
            actual, expected,
            "chunk span {chunk}: the batched arm moved the logits"
        );
    }
}

/// A prompt longer than the sliding layers' ring (window 8 plus the chunk
/// headroom), so a 16-row batch would wrap it. The driver must cut the batch
/// at the wrap, and the rows written ahead of a row's own attention must
/// never overwrite one still inside its window.
#[test]
fn the_batched_arm_survives_a_ring_wrap() {
    let mut runner = open_runner("batched-wrap");
    let prompt: Vec<i32> = (0..150).map(|i| ((i * 7 + 3) % VOCAB) as i32).collect();
    let expected = sequential_prefill(&mut runner, &prompt);
    runner.set_batched_gemv_prefill(true);
    runner.set_prefill_steel(false);
    for chunk in [prompt.len(), 37] {
        let actual = chunked_prefill(&mut runner, &prompt, chunk);
        assert_eq!(
            actual, expected,
            "chunk span {chunk}: the batched arm moved the logits across the ring wrap"
        );
    }
}

/// A text prompt's default arm runs its INT4 GEMMs on the matrix units at a
/// 64-row micro-batch, which rounds in another order. So it must NOT land on
/// the sequential bits (the proof that Steel ran on this fixture), it must
/// pick the same next token, and it must stay within the bound below. The
/// prompt wraps the 136-slot ring, and span 37 starts batches off the 64-row
/// grid.
#[test]
fn the_steel_arm_stays_close_to_the_sequential_logits_across_a_ring_wrap() {
    for var in ["TURBOSPARK_BATCHED_GEMV", "TURBOSPARK_PREFILL_STEEL"] {
        if std::env::var_os(var).is_some() {
            eprintln!("{var} is set, which replaces the default arm; skipping");
            return;
        }
    }
    let mut runner = open_runner("steel-wrap");
    let prompt: Vec<i32> = (0..150).map(|i| ((i * 7 + 3) % VOCAB) as i32).collect();
    let expected = sequential_prefill(&mut runner, &prompt);
    let argmax = |v: &[f32]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b]));
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for chunk in [prompt.len(), 128, 37] {
        let actual = chunked_prefill(&mut runner, &prompt, chunk);
        assert_ne!(
            actual, expected,
            "chunk span {chunk}: bit-identical logits, so Steel did not run"
        );
        assert_eq!(argmax(&actual), argmax(&expected), "chunk span {chunk}");
        let worst = actual
            .iter()
            .zip(&expected)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("chunk span {chunk}: worst |dlogit| {worst}, max |logit| {scale}");
        assert!(
            worst <= 0.01 * scale,
            "chunk span {chunk}: worst |dlogit| {worst} against max |logit| {scale}"
        );
    }
}

/// A 40-slot ring over the 8-token window leaves room for 33 rows, still wide
/// enough for Steel. A wider batch would overwrite slots its own first rows
/// attend over, which moves the logits far past Steel's rounding.
#[test]
fn a_steel_batch_never_overruns_a_tight_ring() {
    let dir = temp_dir("steel-tight-ring");
    let arch = build_synthetic_muse_glimmer_install(&dir, VOCAB, LAYERS, "tiny-muse")
        .expect("muse_glimmer install builds");
    let mut runner = RealForwardRunner::open_with_kv_ring_override(&dir, arch, 256, 4, Some(40))
        .expect("a muse_glimmer install opens");
    runner.set_prefill_steel(true);
    let prompt: Vec<i32> = (0..150).map(|i| ((i * 7 + 3) % VOCAB) as i32).collect();
    let expected = sequential_prefill(&mut runner, &prompt);
    let actual = chunked_prefill(&mut runner, &prompt, prompt.len());
    assert_ne!(actual, expected, "Steel did not run");
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = actual
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("tight ring: worst |dlogit| {worst}, max |logit| {scale}");
    assert!(worst <= 0.01 * scale, "worst |dlogit| {worst} of {scale}");
}

/// An OptiQ install mixes INT4, INT5, INT6, INT8 and Q4_1 projections. The
/// exact batched arm must land on the sequential bits across a ring wrap.
/// Asking for the batched arm outright makes a projection without an M-row
/// kernel an error instead of a silent per-token run. With Steel on, the INT4
/// projections take it and the rest stay on their exact kernels, so the
/// logits move but stay within the all-INT4 arm's bound.
#[test]
fn a_mixed_width_optiq_install_prefills_batched_on_both_arms() {
    let dir = temp_dir("optiq");
    let arch =
        build_synthetic_muse_optiq_install(&dir, VOCAB, LAYERS, "tiny-optiq").expect("builds");
    let index = model_io::load_resident_index(&dir.join("model_weights.bin")).expect("index");
    let dtype = |n: &str| index.entries[&format!("language_model.{n}.weight")].dtype;
    assert_eq!(dtype("model.layers.0.self_attn.q_proj"), 5);
    assert_eq!(
        dtype("model.layers.0.mlp.gate_proj"),
        27,
        "group 32 is Q4_1"
    );
    assert_eq!(dtype("model.layers.0.mlp.up_proj"), 4);
    // 5 and 6 bits keep their own width, at both group sizes.
    assert_eq!(dtype("lm_head"), 38);
    assert_eq!(dtype("model.layers.0.self_attn.k_proj"), 38);
    assert_eq!(dtype("model.layers.0.self_attn.o_proj"), 38);
    assert_eq!(dtype("model.layers.1.self_attn.q_proj"), 37);
    assert_eq!(dtype("model.layers.1.self_attn.o_proj"), 37);

    let mut runner = RealForwardRunner::open(&dir, arch).expect("opens");
    let prompt: Vec<i32> = (0..150).map(|i| ((i * 7 + 3) % VOCAB) as i32).collect();
    let expected = sequential_prefill(&mut runner, &prompt);
    assert!(expected.iter().all(|v| v.is_finite()));
    assert!(expected.iter().any(|&v| v != expected[0]));
    runner.set_batched_gemv_prefill(true);
    for chunk in [prompt.len(), 37] {
        runner.set_prefill_steel(false);
        let actual = chunked_prefill(&mut runner, &prompt, chunk);
        assert_eq!(actual, expected, "chunk span {chunk}");
        runner.set_prefill_steel(true);
        let actual = chunked_prefill(&mut runner, &prompt, chunk);
        assert_ne!(actual, expected, "chunk span {chunk}: Steel did not run");
        let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = actual
            .iter()
            .zip(&expected)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            worst <= 0.01 * scale,
            "chunk span {chunk}: {worst} of {scale}"
        );
    }
}
