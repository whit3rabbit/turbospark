#![cfg(target_os = "macos")]
//! `TURBOSPARK_INT4_STRIPS=1` rearranges the INT4 weights at open and nothing
//! else: a DFlash2 run gives the bits it gave on row-major weights, chunked
//! prefill included. The fixture's matrices are small enough that the tile
//! splits K the same way on both layouts, so the comparisons are `==`
//! (`int4_strips_k_split`).
//!
//! The switches are read once per process or at open, so this file owns its
//! process and runs one test.

use foundation::LogitValue;
use turbospark_repack::{
    build_synthetic_qwen_gdn_dense_install_with_dflash_wide_heads, peek_manifest_arch,
};
use turbospark_runtime::{
    run_raw_completion, run_raw_completion_speculative, set_int4_strips, DflashDraftPolicy,
    DraftPolicies, GenerationConfig, Int4Strips, LogitProducer, MtpDraftPolicy, RateControl,
    RealForwardRunner, SpeculativeProducer,
};

const VOCAB: usize = 248_100;
const CONTEXT: u32 = 256;
/// One Steel micro-batch of 64 rows, then a tail too short for Steel.
const PROMPT: usize = 75;

fn prompt() -> Vec<i32> {
    (0..PROMPT as i32).map(|i| 5 + 2 * i).collect()
}

fn bits(logits: &[LogitValue]) -> Vec<u16> {
    logits.iter().map(|v| v.to_bits()).collect()
}

fn walk(runner: &mut RealForwardRunner) -> Vec<LogitValue> {
    let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
    runner.reset();
    for (at, &id) in prompt()[..40].iter().enumerate() {
        runner.produce(id, at, &mut logits).expect("a step");
    }
    logits
}

fn chunked(runner: &mut RealForwardRunner) -> Vec<LogitValue> {
    let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
    runner.reset();
    runner
        .prefill_chunk_priming_drafter(&prompt(), 0, &mut logits, None)
        .expect("chunked prefill");
    logits
}

#[test]
fn a_speculative_run_keeps_its_bits_on_strips() {
    std::env::remove_var("TURBOSPARK_INT4_MMA8");
    std::env::remove_var("TURBOSPARK_INT4_STRIPS");
    std::env::set_var("TURBOSPARK_INT4_MMA8_MIN_ROWS", "1");
    std::env::set_var("TURBOSPARK_BATCHED_GEMV", "1");
    let dir = std::env::temp_dir().join(format!("turbospark-strips-e2e-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    build_synthetic_qwen_gdn_dense_install_with_dflash_wide_heads(
        &dir,
        VOCAB as i64,
        64,
        "int4-strips",
        4,
    )
    .expect("the install writes");
    let weights = std::fs::read(dir.join("model_weights.bin")).unwrap();
    let open = |dflash| {
        RealForwardRunner::open_with_options_and_speculation(
            &dir,
            peek_manifest_arch(&dir).unwrap(),
            CONTEXT as usize,
            16,
            DraftPolicies {
                mtp: MtpDraftPolicy::Off,
                dflash,
            },
        )
        .expect("the install opens")
    };
    let tokenizer = tokenizer::MfTokenizer::load_from_dir(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tokenizer/tests/fixtures/ChatMLTokenizer"),
    )
    .expect("fixture tokenizer");
    let greedy = GenerationConfig {
        shaping: selection::ShapingConfig::new(0.0, 0, None, 1.0, None).unwrap(),
        max_new_tokens: 24,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: RateControl::default(),
    };

    let mut row_major = open(DflashDraftPolicy::Auto);
    std::env::set_var("TURBOSPARK_INT4_STRIPS", "1");
    let mut strips = open(DflashDraftPolicy::Auto);
    assert_eq!(row_major.int4_strips().reason.as_deref(), Some("off"));
    assert!(strips.int4_strips().active, "the switch did nothing");
    assert_eq!(
        strips.dflash_speculation_blocker(),
        None,
        "the drafter must accept weights in strips"
    );

    // A speculative run's kernels, one row at a time and chunked.
    row_major.set_speculating(true);
    strips.set_speculating(true);
    let want = walk(&mut row_major);
    assert!(want.iter().all(|v| v.to_f32().is_finite()));
    assert!(bits(&walk(&mut strips)) == bits(&want), "one-row decode");
    assert!(
        bits(&chunked(&mut strips)) == bits(&chunked(&mut row_major)),
        "chunked prefill"
    );
    let sequential = run_raw_completion(
        &mut strips,
        &tokenizer,
        &prompt(),
        &greedy,
        CONTEXT,
        VOCAB,
        |_| {},
    )
    .expect("the sequential run")
    .kv_backed_token_ids;
    strips.set_speculating(false);
    row_major.set_speculating(false);
    assert!(sequential.len() > PROMPT + 8, "{}", sequential.len());

    // The speculative loop, against that and against row-major weights.
    let speculate = |runner: &mut RealForwardRunner| {
        let block = runner.dflash_serving_block();
        run_raw_completion_speculative(
            runner,
            &tokenizer,
            &prompt(),
            &greedy,
            CONTEXT,
            VOCAB,
            block,
            |_| {},
        )
        .expect("a speculative run")
        .kv_backed_token_ids
    };
    assert_eq!(speculate(&mut strips), sequential);
    assert_eq!(speculate(&mut row_major), sequential);

    // Plain decode on the same runner takes the strip GEMV, which rounds in
    // its own order: close to the shipped GEMV, never garbage.
    let (plain, strip) = (walk(&mut row_major), walk(&mut strips));
    let peak = plain.iter().fold(0f32, |m, v| m.max(v.to_f32().abs()));
    let worst = plain
        .iter()
        .zip(&strip)
        .fold(0f32, |m, (a, b)| m.max((a.to_f32() - b.to_f32()).abs()));
    assert!(peak > 0.0 && worst <= 0.02 * peak, "{worst} of {peak}");

    // Without a drafter that takes the tile, the switch changes nothing.
    for policy in [DflashDraftPolicy::Off, DflashDraftPolicy::Fixed(2)] {
        assert!(!open(policy).int4_strips().active, "{policy:?}");
    }

    // A front end's request does the same, under the variable.
    std::env::remove_var("TURBOSPARK_INT4_STRIPS");
    set_int4_strips(Int4Strips::On, None);
    assert!(open(DflashDraftPolicy::Auto).int4_strips().active);
    std::env::set_var("TURBOSPARK_INT4_STRIPS", "0");
    assert!(!open(DflashDraftPolicy::Auto).int4_strips().active);
    std::env::remove_var("TURBOSPARK_INT4_STRIPS");
    set_int4_strips(Int4Strips::Auto, Some("sampled output"));
    let idle = open(DflashDraftPolicy::Auto);
    assert_eq!(idle.int4_strips().reason.as_deref(), Some("sampled output"));
    // With a use for them it is the machine's memory that decides, and either
    // answer has to be reported as what happened.
    set_int4_strips(Int4Strips::Auto, None);
    let auto = open(DflashDraftPolicy::Auto);
    let outcome = auto.int4_strips();
    eprintln!("{outcome}");
    assert!(outcome.active || outcome.reason.as_ref().unwrap().contains("memory"));
    assert!(
        std::fs::read(dir.join("model_weights.bin")).unwrap() == weights,
        "the install's file changed"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
