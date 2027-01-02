#![cfg(target_os = "macos")]
//! Quality and determinism gates for the two `pewdsiepie/Ajax-9B` catalog rows
//! (`qwen35`), which merge the publisher's LoRA into an already-quantized MLX
//! base while they install.
//!
//! One model per process: set exactly one of the two variables.
//!
//!   TURBOSPARK_AJAX9B_4BIT_INSTALL_DIR=~/.turbospark/models/text/ajax-9b-4bit.gturbo \
//!     cargo test -p turbospark-bench --test ajax_quality_gate --release -- --ignored --nocapture
//!
//! An install that skipped the adapter still opens and talks, so nothing but a
//! number notices. `logit_dump` with `scripts/kld.py` measures the merge itself
//! (`docs/LORA_MERGE.md`).

mod quality_common;

use std::path::PathBuf;

const INSTALLS: [(&str, &str); 2] = [
    ("ajax-9b-4bit", "TURBOSPARK_AJAX9B_4BIT_INSTALL_DIR"),
    ("ajax-9b-8bit", "TURBOSPARK_AJAX9B_8BIT_INSTALL_DIR"),
];

/// The catalog alias and directory of the one install named by the
/// environment. Both is an error: a digest describes a process that
/// opened a single model.
fn install() -> Option<(&'static str, PathBuf)> {
    let mut set = INSTALLS
        .iter()
        .filter_map(|(alias, var)| std::env::var_os(var).map(|dir| (*alias, PathBuf::from(dir))));
    let first = set.next();
    assert!(
        set.next().is_none(),
        "set exactly one Ajax install variable per process"
    );
    first
}

// Each row was frozen after two fresh processes agreed on every digit and hex
// character.
const AJAX_4BIT: &[quality_common::ChipQuality] = &[quality_common::ChipQuality {
    brand_substr: "Apple M4 Max",
    perplexity: 7.9374,
    greedy_digest: "9a9a9b43ca6ba28ca6e6322e9ebda73f6a47b4787effab73fa8986a6e6373662",
    sampled_digest: "de91c867e071d462468649239818650b0197ee36c7f3dbcc6b7feb679b9d6e05",
    source: "this port, 2027-01-02, 8-bit with 4-bit group-128 matrices, Apple M4 Max, battery, 16 slots",
}];
const AJAX_8BIT: &[quality_common::ChipQuality] = &[quality_common::ChipQuality {
    brand_substr: "Apple M4 Max",
    perplexity: 7.1258,
    greedy_digest: "69ff4e34a5f7c8ae92b07ea4ebfb8f5bd32c6c85674d9f2119160552fdbfa32e",
    sampled_digest: "ec1b8187b87f5173c94aba8e23ca3633e3ba6b4694b40cfde7331af5390da821",
    source: "this port, 2027-01-02, INT8 group 64, Apple M4 Max, battery, 16 slots",
}];

#[test]
#[ignore = "needs one Ajax install (TURBOSPARK_AJAX9B_4BIT_INSTALL_DIR or its sibling)"]
fn real_ajax_install_quality_holds() {
    let Some((alias, dir)) = install() else {
        eprintln!("ajax_quality_gate: no Ajax install variable is set; skipping");
        return;
    };
    let rows = match alias {
        "ajax-9b-4bit" => AJAX_4BIT,
        "ajax-9b-8bit" => AJAX_8BIT,
        other => panic!("no quality row for {other}"),
    };
    quality_common::run_quality_gate(&dir, rows);
}
