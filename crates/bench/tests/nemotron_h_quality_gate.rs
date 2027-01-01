#![cfg(target_os = "macos")]
//! `nemotron_h` quality and determinism gate for the pinned MLX 4-bit artifact
//! (`mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` @ 4c140920).
//!
//!   TURBOSPARK_NEMOTRON_H_INSTALL_DIR=~/.turbospark/models/text/nemotron-cascade3.gturbo \
//!     cargo test -p turbospark-bench --test nemotron_h_quality_gate --release -- --ignored --nocapture
mod quality_common;

const BASELINES: &[quality_common::ChipQuality] = &[
    // Two fresh processes agreed on every value, and the constrained (8 slot)
    // digest equals the greedy one.
    quality_common::ChipQuality {
        brand_substr: "Apple M4 Max",
        perplexity: 6.9195,
        greedy_digest: "fc93ef23104123b12564255bbb40bd924d4c8116dd9fcd8124acde9d2badbcb7",
        sampled_digest: "2cebd10e9d0f75e10f2d3b7d68a05f4287a42050fe5d4397b568d24263c888af",
        source: "this port, 2027-01-01, Apple M4 Max, AC, 8192 context, 16 slots",
    },
];

#[test]
#[ignore = "needs the pinned Cascade 3 MLX 4-bit install via TURBOSPARK_NEMOTRON_H_INSTALL_DIR"]
fn nemotron_h_quality_and_determinism() {
    let Some(dir) = std::env::var_os("TURBOSPARK_NEMOTRON_H_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_NEMOTRON_H_INSTALL_DIR is not set");
        return;
    };
    quality_common::run_quality_gate_with_assistant_prefix_and_context(
        std::path::Path::new(&dir),
        BASELINES,
        "",
        8192,
    );
}
