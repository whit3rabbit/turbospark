#![cfg(target_os = "macos")]
//! Quality and determinism gates for the four `SimeronAI/Marlin` catalog rows
//! (`qwen35`): the Q4_K_M GGUFs and the INT4 quantize-on-install rows that
//! carry the Qwen3.5 MTP head.
//!
//! One model per process: set exactly one of the four variables.
//!
//!   TURBOSPARK_MARLIN4B_MTP_INSTALL_DIR=~/.turbospark/models/text/marlin4b-mtp.gturbo \
//!     cargo test -p turbospark-bench --test marlin_quality_gate --release -- --ignored --nocapture
//!
//! No assistant prefix, for the reason `ornith9b_quality_gate` records: the
//! template closes an empty `<think>` block when thinking is off.

mod marlin_common;
mod quality_common;

// Each row was frozen after two fresh processes agreed on every digit and hex
// character. The INT4 rows score about 5% worse perplexity than the Q4_K_M rows
// of the same model: different quantizers, not a defect in either install. Both
// were checked against the other engine on the same weights (docs/BENCHMARKS.md).
const MARLIN4B: &[quality_common::ChipQuality] = &[quality_common::ChipQuality {
    brand_substr: "Apple M4 Max",
    perplexity: 10.1474,
    greedy_digest: "99324db057b2224ef9a0d193d67b7a3f3bdf2a3c52aaee4225737f49d3c09753",
    sampled_digest: "e6980215be9dc6a20baf7a6902bb357f8ed1fbc66abe0d5d69248720acb1dde5",
    source: "this port, 2026-12-30, GGUF Q4_K_M, Apple M4 Max, AC, 16 slots",
}];
const MARLIN9B: &[quality_common::ChipQuality] = &[quality_common::ChipQuality {
    brand_substr: "Apple M4 Max",
    perplexity: 7.8321,
    greedy_digest: "671c2e32044dbf65e641909d0a4760e299eeaa93f91726b53b29bcaa4542693f",
    sampled_digest: "8f3564ddeac6837f591357fb3cbd4ab63e9d0640a730a45a116060ce99b8c390",
    source: "this port, 2026-12-30, GGUF Q4_K_M, Apple M4 Max, AC, 16 slots",
}];
const MARLIN4B_MTP: &[quality_common::ChipQuality] = &[quality_common::ChipQuality {
    brand_substr: "Apple M4 Max",
    perplexity: 10.7101,
    greedy_digest: "c2a9271b81489c1e29c416238c69c2711ca6168f3010f2e749350f689be78f3b",
    sampled_digest: "d8b3c6edaeec8c87747e03ccbb558d1b4aed233b7aef98803736106041faddc4",
    source: "this port, 2026-12-30, INT4 group 64, Apple M4 Max, AC, 16 slots",
}];
const MARLIN9B_MTP: &[quality_common::ChipQuality] = &[quality_common::ChipQuality {
    brand_substr: "Apple M4 Max",
    perplexity: 8.2605,
    greedy_digest: "ea6ee9340fe499c531dde0041e2a3294d6520b61253fc94fccc955cab8414cf3",
    sampled_digest: "8342759a1d36a90a2fddef1bac55dee737e8163e36f159aba8b6f9b9826461e3",
    source: "this port, 2026-12-30, INT4 group 64, Apple M4 Max, AC, 16 slots",
}];

#[test]
#[ignore = "needs one Marlin install (TURBOSPARK_MARLIN4B_INSTALL_DIR and siblings)"]
fn real_marlin_install_quality_holds() {
    let Some((alias, dir)) = marlin_common::install() else {
        eprintln!("marlin_quality_gate: no Marlin install variable is set; skipping");
        return;
    };
    let rows = match alias {
        "marlin4b" => MARLIN4B,
        "marlin9b" => MARLIN9B,
        "marlin4b-mtp" => MARLIN4B_MTP,
        "marlin9b-mtp" => MARLIN9B_MTP,
        other => panic!("no quality row for {other}"),
    };
    quality_common::run_quality_gate(&dir, rows);
}
