#![cfg(target_os = "macos")]
//! Memory oracle for the pinned unsloth Qwen4-35B-A3B UD-Q4_K_XL GGUF
//! (catalog `qwen4-35b-a3b-q4kxl`), separate from the Flash-Next oracles
//! because the expert stride and footprint differ.
//!
//! It runs the same two protocol cases as the Swift oracle, at the family's
//! protocol context and expert-slot count. No chip row is frozen yet: the
//! unknown-chip ceiling below is a loose sanity bound, not a measured one,
//! and tok/s is only reported.
//!
//!   TURBOSPARK_QWEN4_35B_A3B_INSTALL_DIR=~/.turbospark/models/text/qwen4-35b-a3b-q4kxl.gturbo \
//!     cargo test -p turbospark-bench --test qwen4_35b_a3b_memory_oracle \
//!     real_qwen4_35b_a3b_memory_holds --release -- --ignored --nocapture --exact

mod oracle_common;

const BASELINES: &[oracle_common::ChipBaseline] = &[];
/// Loose until a row is frozen: a tslab profile at 128 auto slots peaked at
/// 10.55 GiB, and the protocol runs fewer slots than that.
const UNKNOWN_CHIP_CEILING_MIB: u64 = 12_000;

#[test]
#[ignore = "needs the pinned Qwen4-35B-A3B UD-Q4_K_XL .gturbo install"]
fn real_qwen4_35b_a3b_memory_holds() {
    let Some(dir) = std::env::var_os("TURBOSPARK_QWEN4_35B_A3B_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_QWEN4_35B_A3B_INSTALL_DIR is not set");
        return;
    };
    let max_context =
        turbospark_bench::real_model::protocol_parameters(model_io::ModelFamily::Qwen4Exp)
            .max_context;
    oracle_common::run_oracle_over_cases(
        std::path::Path::new(&dir),
        BASELINES,
        UNKNOWN_CHIP_CEILING_MIB,
        max_context,
        turbospark_bench::protocol::PROTOCOL_MAX_NEW,
        &turbospark_bench::protocol::PROTOCOL_CASES[..2],
    );
}
