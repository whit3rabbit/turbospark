#![cfg(target_os = "macos")]
//! Chunked prefill on the DENSE half of the qwen linear-attention flow
//! (`qwenGdnDense`, ROADMAP's 1-bit entry): the sixth
//! [`ChunkedPrefillRunner`] implementation, and the same "step 1" shape as
//! `real_forward_llama_dense_chunked.rs` -- loop the EXISTING per-token
//! kernels inside a micro-batch, batching command buffers rather than GEMVs
//! (`crates/runtime/src/families/qwen/prefill.rs`'s header has the full
//! design argument, including why the GDN recurrent state's ordering is
//! unaffected by chunking).
//!
//! **The bar is byte-identity against the SEQUENTIAL path, not coherence**,
//! exactly as the llama and Gemma 4 chunked tests establish: every case here
//! compares against `produce_prefill` / `produce`, never against another
//! chunked arm. That reference is not a fresh baseline invented for this
//! file -- it is the same sequential flow `real_forward_qwen35.rs` already
//! pins with its own frozen digest, so what THIS file is proving is narrower
//! and deliberately so: that grouping tokens into fewer command buffers does
//! not change the bytes, not that the underlying math is right (that
//! question belongs to `real_forward_qwen35.rs` and `qwen38_quality_gate`).
//! The fixture's weights are deterministic but not trained.

use half::f16;
use turbospark_repack::{
    build_synthetic_qwen_gdn_dense_install, build_synthetic_qwen_gdn_dense_install_at_bits,
    build_synthetic_qwen_gdn_moe_install,
};
use turbospark_runtime::{ChunkedPrefillRunner, LogitProducer, RealForwardRunner};
use turbospark_vision_io::MropePositions;

const VOCAB: i64 = 128;
const LAYERS: i64 = 4;
const MOE_EXPERTS: i64 = 8;
/// The width the batched arm needs. `encode_gemm_any` is INT4-affine only,
/// so the 1-bit default this file's other cases use cannot reach the M-row
/// GEMM at all -- which is what
/// [`the_batched_gemv_seam_is_refused_at_a_width_with_no_kernel`] pins.
const INT4: u32 = 4;
/// Same length as the llama/Gemma 4 chunked fixtures: enough to cross
/// several micro-batch boundaries at the smaller spans in the sweep below
/// and to leave the last one partial. This architecture's fixture mask is
/// `qwen_hybrid_layer_mask(4)` (matching `real_forward_qwen35.rs`'s own
/// comment): layers 0-2 are gated DeltaNet (mask-2, linear) and layer 3 is
/// full attention (mask-1), so every chunk span below exercises the GDN
/// recurrent state crossing a `prefill_chunk` boundary at least once.
const PROMPT: [i32; 11] = [5, 9, 2, 7, 1, 3, 8, 4, 6, 0, 11];

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "turbospark-qwen35-dense-chunked-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn open_runner(tag: &str) -> RealForwardRunner {
    let dir = temp_dir(tag);
    build_synthetic_qwen_gdn_dense_install(&dir, VOCAB, LAYERS, "tiny-bonsai")
        .expect("dense qwen3_5 install builds");
    let peeked = turbospark_repack::peek_manifest_arch(&dir)
        .expect("a dense manifest peeks against the qwen3_5 baseline");
    RealForwardRunner::open(&dir, peeked).expect("a dense qwen3_5 install opens")
}

/// The same install at INT4, which is the only width the batched arm's
/// `encode_gemm_any` has a kernel for.
fn open_int4_runner(tag: &str) -> RealForwardRunner {
    let dir = temp_dir(tag);
    build_synthetic_qwen_gdn_dense_install_at_bits(&dir, VOCAB, LAYERS, "tiny-int4", INT4)
        .expect("an INT4 dense qwen3_5 install builds");
    let peeked = turbospark_repack::peek_manifest_arch(&dir)
        .expect("a dense manifest peeks against the qwen3_5 baseline");
    RealForwardRunner::open(&dir, peeked).expect("an INT4 dense qwen3_5 install opens")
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
fn a_dense_qwen_install_reports_chunked_prefill_support() {
    let runner = open_runner("supports");
    assert!(
        runner.supports_chunked_prefill(),
        "a dense qwen install must be servable by the chunked driver"
    );
}

#[test]
fn a_chunked_prefill_is_byte_identical_to_the_sequential_one() {
    let mut runner = open_runner("whole-chunk");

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
    // driver whose per-token row leaked across a micro-batch, across
    // layers, or across the GDN recurrent state's own crossing of a
    // `prefill_chunk` boundary. Spans of 1 also cover the degenerate
    // micro-batch of a single token.
    let mut runner = open_runner("boundary");

    let expected = sequential_prefill(&mut runner, &PROMPT);
    for chunk in [1usize, 2, 3, 4, 7, 11] {
        let actual = chunked_prefill(&mut runner, &PROMPT, chunk);
        assert_eq!(
            actual, expected,
            "chunk span {chunk} changed the logits; a per-token scratch row or the GDN \
             state's ordering is a function of the chunk boundary"
        );
    }
}

/// `TURBOSPARK_BATCHED_GEMV` is WIRED on this family since 2026-08-29, so what
/// stays refused is the WIDTH rather than the family: `encode_gemm_any` has
/// an INT4-affine kernel and nothing else, and the 1-bit and 2-bit
/// checkpoints of this same architecture reach no M-row GEMM at all.
///
/// The refusal has to name BOTH -- the seam the caller set and the width
/// that defeats it -- because either half alone sends the reader somewhere
/// useless: the seam alone reads as "this family cannot", which stopped
/// being true, and the width alone does not say which request produced it.
#[test]
fn the_batched_gemv_seam_is_refused_at_a_width_with_no_kernel() {
    let mut runner = open_runner("batched-gemv-refused");
    runner.set_batched_gemv_prefill(true);

    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    let err = runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect_err("the batched resident-GEMV seam must be refused at a width with no kernel");
    let text = err.to_string();
    assert!(
        text.contains("TURBOSPARK_BATCHED_GEMV"),
        "the refusal must name the seam the caller set; got {text}"
    );
    assert!(
        text.contains("INT4"),
        "the refusal must name the width that has a kernel; got {text}"
    );
}

/// The batched arm against the SEQUENTIAL path, at INT4.
///
/// **WHAT THIS PINS IS THE WIRING, NOT THE ARITHMETIC**, and the difference
/// is measured rather than hedged. On the REAL install the M-row and
/// per-token paths differ by 6.2e-8 to 1.5e-5 nats with the argmax agreeing
/// on every row -- a batched-vs-cached shape floor every engine has
/// (`crates/bench/tests/batched_forward_probe.rs`, commit `e8deb6c`). This
/// fixture is BLIND to that floor: `real_forward_qwen35_batched_onset.rs`
/// sweeps the same two paths on the same builder at the same width and reads
/// 0 differing logits of 128 at every span, because untrained weights at
/// this scale do not land near a rounding boundary.
///
/// So byte-identity here is achievable and worth asserting -- it catches a
/// wrong row offset, a norm reading the wrong slot, a residual landing in
/// the wrong row, a GDN state advanced out of order -- and it must NOT be
/// read as evidence that the two arms agree numerically on a real install.
/// That question belongs to `qwen38_quality_gate`.
#[test]
fn the_batched_gemv_arm_reproduces_the_sequential_logits() {
    let mut runner = open_int4_runner("batched-gemv-identity");

    let expected = sequential_prefill(&mut runner, &PROMPT);
    assert!(
        expected.iter().all(|v| v.is_finite()),
        "the reference itself must be finite before anything is compared to it"
    );
    assert!(
        expected.iter().any(|&v| v != expected[0]),
        "degenerate reference logits: this fixture cannot discriminate"
    );

    runner.set_batched_gemv_prefill(true);
    let actual = chunked_prefill(&mut runner, &PROMPT, PROMPT.len());
    assert_eq!(
        actual, expected,
        "the batched-GEMV arm must reproduce the sequential logits on a fixture blind to the \
         shape floor; a difference here is a wiring bug, not the floor"
    );
}

/// The same question across micro-batch boundaries. Spans of 1 exercise the
/// degenerate M-row GEMM of a single row, which is where a batched kernel
/// that indexed its rows wrongly would still look right.
#[test]
fn the_batched_gemv_arm_is_span_invariant() {
    let mut runner = open_int4_runner("batched-gemv-spans");

    let expected = sequential_prefill(&mut runner, &PROMPT);
    runner.set_batched_gemv_prefill(true);
    for chunk in [1usize, 2, 3, 4, 7, 11] {
        let actual = chunked_prefill(&mut runner, &PROMPT, chunk);
        assert_eq!(
            actual, expected,
            "chunk span {chunk} moved the batched arm's logits; a row offset or the GDN \
             state's ordering is a function of the micro-batch boundary"
        );
    }
}

/// The batched arm on an INT8-affine install (the lossless form of a 6-bit
/// MLX checkpoint): its GEMMs run `dequant_int8_gemm` in 16-row slices,
/// bit-exact against the GEMV the per-token arm runs, so on this fixture the
/// arm must reproduce the sequential logits at every span, including spans
/// that cross the 64-row Steel-sized micro-batch (INT8 never takes Steel).
///
/// MUTATION: refuse dtype 5 again in `qwen_dense_batched_prefill_refusal`.
/// The forced arm then errors and this case reddens by name.
#[test]
fn the_batched_gemv_arm_serves_an_int8_install_at_every_span() {
    let dir = temp_dir("batched-gemv-int8");
    build_synthetic_qwen_gdn_dense_install_at_bits(&dir, VOCAB, LAYERS, "tiny-int8", 8)
        .expect("an INT8 dense qwen3_5 install builds");
    let peeked = turbospark_repack::peek_manifest_arch(&dir).expect("peeks");
    let mut runner = RealForwardRunner::open(&dir, peeked).expect("an INT8 install opens");
    let prompt = long_prompt();

    let expected = sequential_prefill(&mut runner, &prompt);
    assert!(
        expected.iter().any(|&v| v != expected[0]),
        "degenerate reference logits: this fixture cannot discriminate"
    );
    runner.set_batched_gemv_prefill(true);
    for chunk in [1usize, 3, 16, 17, prompt.len()] {
        let actual = chunked_prefill(&mut runner, &prompt, chunk);
        assert_eq!(
            actual, expected,
            "chunk span {chunk}: the INT8 batched arm moved the sequential logits"
        );
    }
}

/// The batched arm's KV-wrap backstop, reached by shrinking the context
/// until a micro-batch cannot fit below it.
///
/// `encode_full_attention_block_batched`'s k/v projections write M ADJACENT
/// cache slots in one dispatch, so a micro-batch straddling the ring's wrap
/// would scatter into row 0 -- finite, fluent, and attending to the wrong
/// keys. `produce_batched` carries the same check; this is the chunked
/// driver's copy of it.
///
/// It is UNREACHABLE at any real context (a prompt longer than the window is
/// refused upstream, so the modulo is the identity), which is exactly why it
/// needs a test that manufactures the condition: a guard whose only evidence
/// is an argument that it cannot fire is a guard nobody has run.
#[test]
fn the_batched_arm_refuses_a_micro_batch_that_wraps_the_kv_ring() {
    let dir = temp_dir("batched-gemv-wrap");
    build_synthetic_qwen_gdn_dense_install_at_bits(&dir, VOCAB, LAYERS, "tiny-int4", INT4)
        .expect("an INT4 dense qwen3_5 install builds");
    let peeked = turbospark_repack::peek_manifest_arch(&dir).expect("a dense manifest peeks");
    // A window narrower than the prompt, so the first micro-batch alone
    // overruns it.
    let mut runner = RealForwardRunner::open_with_options(&dir, peeked, 8, 16)
        .expect("an INT4 dense install opens at a narrow context");
    let _ = std::fs::remove_dir_all(&dir);
    runner.set_batched_gemv_prefill(true);

    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    let err = runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect_err("a micro-batch wider than the KV ring must be refused");
    let text = err.to_string();
    assert!(
        text.contains("wraps") && text.contains("KV capacity"),
        "the refusal must name what it cannot do; got {text}"
    );
}

/// The per-token arm must allocate no M-row scratch, and the batched arm must
/// allocate it exactly once.
///
/// This is the memory claim in `families/qwen/prefill.rs`'s header stated as
/// a test rather than as an argument. `BatchedScratch` is ~10 MiB on the real
/// install (mostly its `batch * vocab` logits plane, which this driver never
/// reads -- the head stays a single-row GEMV), so it is allocated on the
/// first chunk that takes the batched arm and never at open:
/// `qwen38_memory_oracle` decodes without the chunked driver, so its frozen
/// row does not see it. A counter is what catches a second copy; a
/// footprint ceiling with 87 MiB of headroom would not.
#[test]
fn the_m_row_scratch_is_allocated_only_when_the_seam_is_on_and_only_once() {
    let mut runner = open_int4_runner("batched-gemv-alloc");
    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];

    // The per-token arm, chosen explicitly: unset is now the automatic pick,
    // which takes the batched arm on this INT4 install.
    runner.set_batched_gemv_prefill(false);
    // Warm every lazy allocation the per-token path has, so the baseline
    // below is a steady state rather than a first run.
    runner.reset();
    runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect("the per-token arm prefills");
    let default_arm = runner.gpu_buffer_allocations();

    runner.reset();
    runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect("the per-token arm prefills again");
    assert_eq!(
        runner.gpu_buffer_allocations(),
        default_arm,
        "the per-token arm allocated a buffer on a second identical chunk"
    );

    runner.set_batched_gemv_prefill(true);
    runner.reset();
    runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect("the batched arm prefills");
    let after_first = runner.gpu_buffer_allocations();
    assert!(
        after_first > default_arm,
        "the batched arm allocated nothing, so either the scratch was already built on the \
         per-token path or the arm never ran"
    );

    runner.reset();
    runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect("the batched arm prefills again");
    assert_eq!(
        runner.gpu_buffer_allocations(),
        after_first,
        "ensure_batched_prefill is not idempotent: a second chunk reallocated the M-row \
         scratch, which leaks one copy per chunk on a long prompt"
    );
}

/// **THIS USED TO BE `a_vision_prompt_is_refused_by_name`.** The dense qwen
/// driver mirrors both halves of the sequential flow's vision handling since
/// 2026-09-06, so the presence of a `prompt_vision` map no longer refuses
/// anything and no longer suppresses `supports_chunked_prefill`.
///
/// The construction is kept exactly as the refusal test had it, because it
/// is worth more as an equivalence than it was as a refusal: the position
/// table is DEGENERATE (`(p, p, p)` triples, `rope_delta` 0, no spans) and
/// no image embedding is attached, so this is the CHUNKED mirror of
/// `vision_inject_synthetic.rs`'s
/// `a_degenerate_position_table_is_byte_identical_to_no_table_at_all` --
/// every row takes the table lookup and every angle is the one a text-only
/// prompt would have got.
///
/// It therefore pins the half of the change that must move NOTHING. The
/// image cases live in `vision_chunked_synthetic.rs`, which needs a tower.
#[test]
fn an_image_free_map_reproduces_the_sequential_logits() {
    let mut runner = open_runner("vision-image-free-map");
    let positions = MropePositions {
        triples: (0..PROMPT.len() as i32).map(|p| (p, p, p)).collect(),
        rope_delta: 0,
        spans: Vec::new(),
    };
    runner
        .set_prompt_vision(&[], &positions, PROMPT.len())
        .expect("an image-free map validates");
    assert!(
        runner.supports_chunked_prefill(),
        "an image prompt chunks now: a live prompt_vision map must not suppress support"
    );

    let reference = sequential_prefill(&mut runner, &PROMPT);
    for chunk in [1usize, 2, 3, 4, 7, 11] {
        let got = chunked_prefill(&mut runner, &PROMPT, chunk);
        assert_eq!(
            got, reference,
            "chunk {chunk} moved the logits under a degenerate position table"
        );
    }
}

/// An open drafter is refused by name on the PLAIN entry point
/// (`families/qwen/prefill.rs`'s header): only the priming entry point
/// primes a drafter over the prompt, so silently prefilling through the
/// plain one would leave the drafter's cache empty.
#[test]
fn an_open_drafter_is_refused_by_name() {
    let dir = temp_dir("drafter-refused");
    turbospark_repack::build_synthetic_qwen_gdn_dense_install_with_mtp(
        &dir, VOCAB, LAYERS, "mtp-toy", 1,
    )
    .expect("a dense qwen3_5 install WITH an MTP head builds");
    let peeked = turbospark_repack::peek_manifest_arch(&dir).expect("a manifest with a head peeks");
    let mut runner = RealForwardRunner::open_with_options_and_speculation(
        &dir,
        peeked,
        4096,
        16,
        turbospark_runtime::DraftPolicies::mtp(turbospark_runtime::MtpDraftPolicy::Fixed(2)),
    )
    .expect("install with a head opens with the head asked for");
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        !runner.supports_chunked_prefill(),
        "an install with an open drafter must not report chunked-prefill support"
    );

    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    let err = runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect_err("an open drafter must be refused by the chunked driver");
    assert!(
        err.to_string().contains("prefill_chunk_priming_drafter"),
        "the refusal must name the reason; got {err}"
    );
}

/// The MoE half (`qwenGdnMoe`) has its own driver since 2026-10-14
/// (`families/qwen/moe_prefill.rs`, tested in `real_forward_qwen_moe_chunked.rs`).
/// What this case pins is the DISPATCH: a MoE install must reach that driver
/// and never this file's dense one. `TURBOSPARK_ROUTED_BATCH` with the batched
/// arm forced OFF tells them apart: the MoE driver serves the routed seam only
/// on top of its batched arm and refuses it by that arm's name otherwise,
/// where the dense driver has no routed half and would refuse the install as
/// non-dense instead. (`TURBOSPARK_BATCHED_GEMV` alone told them apart until
/// the MoE driver gained its batched arm, and the routed seam alone until it
/// gained its batched routed half.)
#[test]
fn a_moe_qwen_install_is_dispatched_to_the_moe_driver() {
    let dir = temp_dir("moe-dispatch");
    let arch =
        build_synthetic_qwen_gdn_moe_install(&dir, VOCAB, LAYERS, MOE_EXPERTS, "tiny-qwen36")
            .expect("MoE qwen install builds");
    let mut runner = RealForwardRunner::open(&dir, arch).expect("MoE qwen install opens");
    let _ = std::fs::remove_dir_all(&dir);

    assert!(
        runner.supports_chunked_prefill(),
        "a MoE qwen install now reports chunked-prefill support"
    );
    runner.set_batched_gemv_prefill(false);
    runner.set_routed_batch_prefill(true);
    let mut logits = vec![f16::from_f32(0.0); VOCAB as usize];
    let err = runner
        .prefill_chunk(&PROMPT, 0, &mut logits)
        .expect_err("the MoE driver refuses the routed seam without its batched arm");
    assert!(
        err.to_string().contains("qwen MoE batched arm"),
        "a MoE install must reach the MoE driver, not the dense one; got {err}"
    );
}

/// Two full 16-row micro-batches and a 5-row tail, so the batched arm runs
/// both a full-width and a ragged GEMM.
fn long_prompt() -> Vec<i32> {
    (0..37).map(|i| ((i * 7 + 3) % VOCAB) as i32).collect()
}

/// With `TURBOSPARK_BATCHED_GEMV` unset and no setter call, the driver picks
/// the batched arm by itself on a qualifying (INT4, unfolded, text-only)
/// install and still reproduces the sequential logits, across full
/// micro-batches and a ragged tail. The allocation count is how the test
/// knows which arm ran: only the batched arm builds its M-row scratch, so a
/// fresh auto runner must end with more buffers than a fresh runner held to
/// the per-token arm. The 1-bit
/// fixture's byte-identity cases above are the other half: auto falls back
/// to the per-token arm there, silently, where forcing the batched arm is
/// refused.
#[test]
fn an_unset_seam_takes_the_batched_arm_where_it_qualifies() {
    if std::env::var_os("TURBOSPARK_BATCHED_GEMV").is_some() {
        eprintln!("TURBOSPARK_BATCHED_GEMV is set, which replaces the automatic pick; skipping");
        return;
    }
    let prompt = long_prompt();
    let mut per_token = open_int4_runner("auto-arm-per-token");
    per_token.set_batched_gemv_prefill(false);
    let expected = sequential_prefill(&mut per_token, &prompt);
    let _ = chunked_prefill(&mut per_token, &prompt, prompt.len());
    let per_token_buffers = per_token.gpu_buffer_allocations();

    let mut auto = open_int4_runner("auto-arm");
    // The scalar batched arm, which is exact, so the comparison below can be
    // bit for bit; the Steel arm has its own case below.
    auto.set_prefill_steel(false);
    let _ = sequential_prefill(&mut auto, &prompt);
    let actual = chunked_prefill(&mut auto, &prompt, prompt.len());
    assert!(
        auto.gpu_buffer_allocations() > per_token_buffers,
        "the automatic pick built no M-row scratch, so it took the per-token arm on a \
         qualifying install"
    );
    assert_eq!(
        actual, expected,
        "the automatically chosen batched arm must reproduce the sequential logits on the fixture"
    );
}

/// The default batched arm runs its INT4 GEMMs on the vendored Steel kernel
/// at a 64-row micro-batch, which rounds each weight to an FP16 operand and
/// reduces in the matrix units' order. So it must NOT reproduce the
/// sequential logits bit for bit (that is the proof the Steel path ran on
/// this fixture), it must pick the same next token, and it must stay within
/// the bound below of them.
#[test]
fn the_steel_prefill_arm_stays_close_to_the_sequential_logits() {
    for var in ["TURBOSPARK_BATCHED_GEMV", "TURBOSPARK_PREFILL_STEEL"] {
        if std::env::var_os(var).is_some() {
            eprintln!("{var} is set, which replaces the default arm; skipping");
            return;
        }
    }
    let prompt = long_prompt();
    let mut per_token = open_int4_runner("steel-ref");
    per_token.set_batched_gemv_prefill(false);
    let expected = sequential_prefill(&mut per_token, &prompt);

    let mut steel = open_int4_runner("steel-arm");
    let actual = chunked_prefill(&mut steel, &prompt, prompt.len());
    assert_ne!(
        actual, expected,
        "bit-identical logits: the Steel GEMM did not run"
    );
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (i, &x)| if x > b.1 { (i, x) } else { b },
            )
            .0
    };
    assert_eq!(
        argmax(&actual),
        argmax(&expected),
        "the Steel arm changed the next token"
    );
    let scale = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = actual
        .iter()
        .zip(&expected)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("steel prefill: worst |logit diff| {worst} against max |logit| {scale}");
    assert!(
        worst <= 0.01 * scale,
        "worst logit diff {worst} against max {scale}"
    );
}
