#![cfg(target_os = "macos")]
//! The quality gate for `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`.
//!
//!   TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR=~/.turbospark/models/text/museglimmer-1.5-ij.gturbo \
//!     cargo test -p turbospark-bench --test museglimmer15_quality_gate --release -- --ignored --nocapture
//!
//! The assistant prefix is 1.0's, for 1.0's reason (`museglimmer_quality_gate.rs`):
//! 1.5's generation prompt also ends at `<|start|>assistant`, so the reference
//! answer needs a ` to=user<|message|>` header or it lands in no message.
//! The perplexity is not comparable to 1.0's row: the 1.5 template renders a
//! different preamble in front of the same text.

mod quality_common;

const MUSE_ASSISTANT_PREFIX: &str = " to=user<|message|>";

/// Per-chip rows, MOST SPECIFIC SUBSTRING FIRST.
const BASELINES: &[quality_common::ChipQuality] = &[
    // Two fresh processes agreed on every value. The constrained (8 slot)
    // digest equals the greedy one, as it must on a dense model.
    quality_common::ChipQuality {
        brand_substr: "Apple M4 Max",
        perplexity: 4.6681,
        greedy_digest: "13c10960df0401f276095fac39d29cd2b7c6eb89df14c9829cc3fe5d5000d059",
        sampled_digest: "dfbe8aa5db117ce50aaa378be0f272fe50ed856f0082b8f15f570019be3ef35d",
        source: "this port, 2026-12-20, Apple M4 Max, AC, 4096 context, 16 slots",
    },
];

#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B install via TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR"]
fn real_muse_glimmer_15_install_quality_holds() {
    let Some(dir) = std::env::var_os("TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR is not set");
        return;
    };
    quality_common::run_quality_gate_with_assistant_prefix(
        std::path::Path::new(&dir),
        BASELINES,
        MUSE_ASSISTANT_PREFIX,
    );
}
