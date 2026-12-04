#![cfg(target_os = "macos")]
//! Quality gate for the pinned unsloth Qwen4-35B-A3B UD-Q4_K_XL GGUF
//! (catalog `qwen4-35b-a3b-q4kxl`). A separate row from the Flash-Next
//! ones: same `qwen4exp` family, different checkpoint and quantization.
//!
//! No row is frozen yet, so this measures and prints everything and asserts
//! only determinism. Freezing needs agreement across independent fresh
//! release processes on AC power, and is a human decision.
//!
//!   TURBOSPARK_QWEN4_35B_A3B_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
//!     cargo test -p turbospark-bench --test qwen4_35b_a3b_quality_gate \
//!     real_qwen4_35b_a3b_quality_holds --release -- --ignored --nocapture --exact

mod quality_common;

const BASELINES: &[quality_common::ChipQuality] = &[];

#[test]
#[ignore = "needs the pinned Qwen4-35B-A3B UD-Q4_K_XL .gturbo install"]
fn real_qwen4_35b_a3b_quality_holds() {
    let Some(dir) =
        std::env::var_os("TURBOSPARK_QWEN4_35B_A3B_INSTALL_DIR").map(std::path::PathBuf::from)
    else {
        eprintln!("skipping: TURBOSPARK_QWEN4_35B_A3B_INSTALL_DIR is not set");
        return;
    };
    let max_context =
        turbospark_bench::real_model::protocol_parameters(model_io::ModelFamily::Qwen4Exp)
            .max_context;
    quality_common::run_quality_gate_full(&dir, BASELINES, "", max_context, None);
}
