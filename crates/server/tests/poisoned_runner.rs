//! A panic while the runner's lock is held costs one reset, not prefix reuse
//! for the life of the process. A real `RealChatModel` over a synthetic
//! install; no download.
#![cfg(target_os = "macos")]

use std::panic::{catch_unwind, AssertUnwindSafe};

use turbospark_server::{ChatModel, RealChatModel};

const TOKENIZER: &str = include_str!("fixtures/ChatMLTokenizer/tokenizer.json");

#[test]
fn prefix_reuse_returns_after_a_panicked_generation() {
    let dir = std::env::temp_dir().join(format!("turbospark-poison-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    repack::build_synthetic_internvl_install(&dir, TOKENIZER, 2, "tiny").expect("builds");
    let model = RealChatModel::open(
        &dir,
        Some(512),
        None,
        Default::default(),
        runtime::Speculation::Off,
        runtime::SpeculativeDrafter::Auto,
        turbospark_server::GuardrailConfig::OFF,
        runtime::SteeringPolicy::off(),
        runtime::LoadPolicy::default(),
        tokenizer::ReasoningEffort::Off,
        None,
        true,
        1,
        None,
        runtime::KvQuant::default(),
        runtime::ExpertResidency::default(),
    )
    .expect("opens");
    let config = runtime::GenerationConfig {
        shaping: selection::ShapingConfig::new(0.0, 0, None, 1.0, None).expect("greedy"),
        max_new_tokens: 2,
        stop_strings: Vec::new(),
        extra_stop_tokens: Vec::new(),
        rate: Default::default(),
    };
    let long = model.tokenizer().encode(&"h i ".repeat(40), false);
    let short = &long[..long.len() / 2];
    let reused = |ids: &[foundation::TokenId]| {
        model
            .run_completion(ids, &config, None, &|| false, &mut |_| {})
            .expect("generates")
            .reused_prefix_tokens
    };

    reused(short);
    let before = reused(&long);
    assert!(before > 0, "a longer prompt continues from the shorter one");

    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let panicked = catch_unwind(AssertUnwindSafe(|| {
        let _ = model.run_completion(&long, &config, None, &|| false, &mut |_| panic!("boom"));
    }));
    std::panic::set_hook(hook);
    assert!(panicked.is_err());

    assert_eq!(reused(short), 0, "the panicked turn's cache is not trusted");
    assert_eq!(reused(&long), before, "reuse is back");
    let _ = std::fs::remove_dir_all(&dir);
}
