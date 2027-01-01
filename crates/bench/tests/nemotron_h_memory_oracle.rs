#![cfg(target_os = "macos")]
//! The memory oracle for Nemotron Labs Cascade 3 30B-A3B (`nemotron_h`),
//! against a REAL `.gturbo` install, streamed at the protocol's 16
//! expert-cache slots. Same body and assertions as `memory_oracle.rs`
//! (`oracle_common`).
//!
//! Static accounting at 16 slots and 8,192 context, from shapes:
//!   slots  16 x 23 layers x 5.4 MiB expert stride              = 1,970 MiB
//!   state  23 layers x 64 heads x 64 x 128 x 4 B               =    46 MiB
//!   KV     6 layers x 2 x 2 heads x 128 x 2 B x 8,192          =    48 MiB
//!   sum                                                          2,064 MiB
//! The mapped trunk is not in it: this counter does not see clean mapped
//! pages.
//!
//! Not run by default (use --release or the tok/s numbers mean nothing):
//!
//!   TURBOSPARK_NEMOTRON_H_INSTALL_DIR=~/.turbospark/models/text/nemotron-cascade3.gturbo \
//!     cargo test -p turbospark-bench --test nemotron_h_memory_oracle --release -- --ignored --nocapture

mod oracle_common;

const BASELINES: &[oracle_common::ChipBaseline] = &[
    // Measured 2,344.8 MiB and 39.3, 44.5 and 49.6 tok/s. All three cases
    // ended at EndOfTurn and a replay grew the peak by 0.02 MiB. The floor is
    // 0.73 of the slowest case, as the Muse Glimmer rows take it.
    oracle_common::ChipBaseline {
        brand_substr: "Apple M4 Max",
        footprint_ceiling_mib: 2600,
        tok_s_floor: 28.5,
        source: "this port, 2027-01-01, Apple M4 Max, AC, 8192 context, 16 slots",
    },
];

/// Ceiling for an unlisted chip: shapes, window and slot count set the
/// footprint, not the chip.
const UNKNOWN_CHIP_CEILING_MIB: u64 = 2600;

#[test]
#[ignore = "needs a real nemotron_h .gturbo install (TURBOSPARK_NEMOTRON_H_INSTALL_DIR)"]
fn real_nemotron_h_install_peak_footprint_and_throughput_hold_streamed() {
    let Some(dir) = std::env::var_os("TURBOSPARK_NEMOTRON_H_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_NEMOTRON_H_INSTALL_DIR is not set");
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

/// The catalog half of this row, checked offline on every `cargo test`.
#[test]
fn the_baselines_agree_with_the_catalogs_measured_rows() {
    let params =
        turbospark_bench::real_model::protocol_parameters(model_io::ModelFamily::NemotronH);
    oracle_common::assert_agrees_with_catalog(
        "nemotron-cascade3",
        BASELINES,
        params.max_context,
        turbospark_bench::protocol::PROTOCOL_EXPERT_CACHE_SLOTS as u32,
    );
}
