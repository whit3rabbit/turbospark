#![cfg(target_os = "macos")]
//! `nemotron_h_memory_oracle.rs` for the GGUF install
//! (`bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` @ c7f1d2f6, Q4_K_M). Its
//! experts are Q5_0 and Q8_0, 8.3 MiB each, so 16 slots on 23 layers are
//! 3,054 MiB where the MLX install's are 1,970.
//!
//!   TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR=~/.turbospark/models/text/nemotron-cascade3-q4km.gturbo \
//!     cargo test -p turbospark-bench --test nemotron_h_gguf_memory_oracle --release -- --ignored --nocapture

mod oracle_common;

const BASELINES: &[oracle_common::ChipBaseline] = &[];

/// Ceiling for an unlisted chip: the slots, the state and the KV, plus the MLX
/// install's residual and about 8 percent.
const UNKNOWN_CHIP_CEILING_MIB: u64 = 3700;

#[test]
#[ignore = "needs a real nemotron_h GGUF install (TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR)"]
fn real_nemotron_h_gguf_install_peak_footprint_and_throughput_hold_streamed() {
    let Some(dir) = std::env::var_os("TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR is not set");
        return;
    };
    let params =
        turbospark_bench::real_model::protocol_parameters(model_io::ModelFamily::NemotronH);
    oracle_common::run_oracle_with_budget(
        std::path::Path::new(&dir),
        BASELINES,
        UNKNOWN_CHIP_CEILING_MIB,
        params.max_context,
        params.max_new,
    );
}
