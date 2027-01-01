#![cfg(target_os = "macos")]
//! `nemotron_h` quality and determinism gate for the GGUF install
//! (`bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` @ c7f1d2f6, Q4_K_M).
//!
//!   TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR=~/.turbospark/models/text/nemotron-cascade3-q4km.gturbo \
//!     cargo test -p turbospark-bench --test nemotron_h_gguf_quality_gate --release -- --ignored --nocapture
mod quality_common;

const BASELINES: &[quality_common::ChipQuality] = &[];

#[test]
#[ignore = "needs the pinned Cascade 3 Q4_K_M install via TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR"]
fn nemotron_h_gguf_quality_and_determinism() {
    let Some(dir) = std::env::var_os("TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR is not set");
        return;
    };
    quality_common::run_quality_gate_with_assistant_prefix_and_context(
        std::path::Path::new(&dir),
        BASELINES,
        "",
        8192,
    );
}
