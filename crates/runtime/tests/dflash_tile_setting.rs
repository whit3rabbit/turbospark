#![cfg(target_os = "macos")]
//! Under `TURBOSPARK_INT4_MMA8=dflash` the 8-row INT4 tile is on for the
//! length of a DFlash2 speculative run and off for everything else the same
//! runner does (`dflash_tile_mode`).
//!
//! The switches are read once per process, so this file owns its process: it
//! lowers the tile's minimum width to serve the fixture's narrow matrices,
//! and pins the per-token prefill arm so that the plain and the speculative
//! run prefill alike.

use foundation::LogitValue;
use turbospark_repack::{
    build_synthetic_qwen_gdn_dense_install_with_dflash_wide_heads, peek_manifest_arch,
};
use turbospark_runtime::{
    run_raw_completion, run_raw_completion_speculative, DflashDraftPolicy, DraftPolicies,
    GenerationConfig, LogitProducer, MtpDraftPolicy, RateControl, RealForwardRunner,
    SpeculativeProducer,
};

const VOCAB: usize = 248_100;
const CONTEXT: u32 = 256;
const PROMPT: [i32; 9] = [5, 7, 9, 11, 13, 15, 17, 19, 21];

/// One token-at-a-time walk over the prompt, as the last row's bits.
fn walk(runner: &mut RealForwardRunner) -> Vec<u16> {
    let mut logits = vec![LogitValue::from_f32(0.0); VOCAB];
    runner.reset();
    for (at, &id) in PROMPT.iter().enumerate() {
        runner.produce(id, at, &mut logits).expect("a step");
    }
    logits.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn a_speculative_run_takes_the_tile_and_gives_it_back() {
    std::env::set_var("TURBOSPARK_INT4_MMA8", "dflash");
    std::env::set_var("TURBOSPARK_INT4_MMA8_MIN_ROWS", "1");
    std::env::set_var("TURBOSPARK_BATCHED_GEMV", "0");
    let dir = std::env::temp_dir().join(format!(
        "turbospark-dflash-tile-setting-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    build_synthetic_qwen_gdn_dense_install_with_dflash_wide_heads(
        &dir,
        VOCAB as i64,
        64,
        "dflash-tile",
        4,
    )
    .expect("the install writes");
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

    let headless = walk(&mut open(DflashDraftPolicy::Off));
    let mut runner = open(DflashDraftPolicy::Auto);
    let block = runner.dflash_serving_block();
    assert_eq!(block, 7, "auto opens at the block measured with the tile");
    assert!(
        walk(&mut runner) == headless,
        "a drafter that is only open must not move plain decode"
    );

    runner.set_speculating(true);
    assert!(
        walk(&mut runner) != headless,
        "the tile never ran, so the comparisons below would prove nothing"
    );
    let want = run_raw_completion(
        &mut runner,
        &tokenizer,
        &PROMPT,
        &greedy,
        CONTEXT,
        VOCAB,
        |_| {},
    )
    .expect("the plain run")
    .kv_backed_token_ids;
    runner.set_speculating(false);
    assert!(want.len() > PROMPT.len() + 8, "{} tokens", want.len());

    let speculate = |runner: &mut RealForwardRunner, block| {
        run_raw_completion_speculative(
            runner,
            &tokenizer,
            &PROMPT,
            &greedy,
            CONTEXT,
            VOCAB,
            block,
            |_| {},
        )
        .map(|run| run.kv_backed_token_ids)
    };
    assert_eq!(speculate(&mut runner, block).expect("a run"), want);
    assert!(
        walk(&mut runner) == headless,
        "a finished run left the tile on for plain decode"
    );
    speculate(&mut runner, 0).expect_err("block 0 proposes nothing");
    assert!(
        walk(&mut runner) == headless,
        "a refused run left the tile on for plain decode"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
