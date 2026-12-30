#![cfg(target_os = "macos")]
//! Memory oracles for the four `SimeronAI/Marlin` catalog rows (`qwen35`).
//!
//! One model per process: set exactly one of the four variables.
//!
//!   TURBOSPARK_MARLIN4B_MTP_INSTALL_DIR=~/.turbospark/models/text/marlin4b-mtp.gturbo \
//!     cargo test -p turbospark-bench --test marlin_memory_oracle --release -- --ignored --nocapture
//!
//! The weights are mapped and absent from these peaks, as on every dense
//! install (`ornith9b_memory_oracle`).

mod marlin_common;
mod oracle_common;

// This target decodes without speculation, where all four installs peak at 450 to
// 460 MiB. The two MTP ceilings are higher because the catalog records those rows
// as a user runs them, speculating, which peaks at 548 to 552 MiB.
const MARLIN4B: &[oracle_common::ChipBaseline] = &[oracle_common::ChipBaseline {
    brand_substr: "Apple M4 Max",
    footprint_ceiling_mib: 520,
    // About 0.73 of the slowest reading (58.328).
    tok_s_floor: 42.0,
    source: "this port, 2026-12-30, Apple M4 Max, AC, 4096 context",
}];
const MARLIN9B: &[oracle_common::ChipBaseline] = &[oracle_common::ChipBaseline {
    brand_substr: "Apple M4 Max",
    footprint_ceiling_mib: 520,
    // About 0.73 of the slowest reading (37.660).
    tok_s_floor: 27.0,
    source: "this port, 2026-12-30, Apple M4 Max, AC, 4096 context",
}];
const MARLIN4B_MTP: &[oracle_common::ChipBaseline] = &[oracle_common::ChipBaseline {
    brand_substr: "Apple M4 Max",
    footprint_ceiling_mib: 600,
    // About 0.73 of the slowest reading (96.134).
    tok_s_floor: 70.0,
    source: "this port, 2026-12-30, Apple M4 Max, AC, 4096 context",
}];
const MARLIN9B_MTP: &[oracle_common::ChipBaseline] = &[oracle_common::ChipBaseline {
    brand_substr: "Apple M4 Max",
    footprint_ceiling_mib: 600,
    // About 0.73 of the slowest reading (59.523).
    tok_s_floor: 43.0,
    source: "this port, 2026-12-30, Apple M4 Max, AC, 4096 context",
}];

const UNKNOWN_CHIP_CEILING_MIB: u64 = 600;

#[test]
#[ignore = "needs one Marlin install (TURBOSPARK_MARLIN4B_INSTALL_DIR and siblings)"]
fn real_marlin_install_peak_footprint_and_throughput_hold() {
    let Some((alias, dir)) = marlin_common::install() else {
        eprintln!("marlin_memory_oracle: no Marlin install variable is set; skipping");
        return;
    };
    let rows = match alias {
        "marlin4b" => MARLIN4B,
        "marlin9b" => MARLIN9B,
        "marlin4b-mtp" => MARLIN4B_MTP,
        "marlin9b-mtp" => MARLIN9B_MTP,
        other => panic!("no memory row for {other}"),
    };
    oracle_common::run_oracle(&dir, rows, UNKNOWN_CHIP_CEILING_MIB);
}

/// The catalog half, checked offline on every `cargo test`.
#[test]
fn the_baselines_agree_with_the_catalogs_measured_rows() {
    for (alias, rows) in [
        ("marlin4b", MARLIN4B),
        ("marlin9b", MARLIN9B),
        ("marlin4b-mtp", MARLIN4B_MTP),
        ("marlin9b-mtp", MARLIN9B_MTP),
    ] {
        oracle_common::assert_agrees_with_catalog(
            alias,
            rows,
            turbospark_bench::protocol::PROTOCOL_MAX_CONTEXT,
            turbospark_bench::protocol::PROTOCOL_EXPERT_CACHE_SLOTS as u32,
        );
    }
}
