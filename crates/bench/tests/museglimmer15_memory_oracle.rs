#![cfg(target_os = "macos")]
//! The memory oracle for `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit`,
//! against a REAL `museGlimmer` `.gturbo` install.
//!
//! A SEPARATE TARGET from `museglimmer_memory_oracle`, because the footprint
//! assertion is a whole-session peak: two models in one process would measure
//! against each other's high-water mark.
//!
//!   TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR=~/.turbospark/models/text/museglimmer-1.5-ij.gturbo \
//!     cargo test -p turbospark-bench --test museglimmer15_memory_oracle --release -- --ignored --nocapture
//!
//! **ITS OWN BUDGET, NOT THE FAMILY'S.** 1.5 is a checkpoint of the same
//! `museGlimmer` family as 1.0, so `protocol_parameters` gives it 1.0's
//! 8,192 / 2,048. That row was sized for 1.0's `Reasoning strength: high`.
//! 1.5's template defaults to `xhigh` and its preamble is longer, so on the
//! real install (greedy, 2026-12-20, all three endOfTurn):
//!   short-explanation   198 prompt + 2,551 new
//!   medium-review       560 prompt + 3,476 new
//!   long-synthesis    2,916 prompt + 4,320 new
//! At 2,048 none of them finishes. 8,192 is 1.9x the longest greedy
//! completion, and the oracle samples, so it can run longer than greedy.
//! 12,288 is what `2,916 + 8,192` needs. Raising the family row instead would
//! re-freeze every 1.0 number, which is a separate decision. Until it is
//! taken, `turbospark-bench --model` on 1.5 still runs at 2,048 and stops on
//! maxTokens.

mod oracle_common;

/// Per-chip rows, MOST SPECIFIC SUBSTRING FIRST. Empty until two readings on
/// this machine agree: an unlisted chip reports tok/s without asserting it.
const BASELINES: &[oracle_common::ChipBaseline] = &[];

/// 1.0's ceiling plus 50 MiB for the wider window: the 13 full-attention
/// layers hold 12,288 rows instead of 8,192, which is 52 MiB more KV. The 39
/// sliding layers ring at their 2,048 window either way.
const UNKNOWN_CHIP_CEILING_MIB: u64 = 700;

const MUSE15_MAX_CONTEXT: u32 = 12288;
const MUSE15_MAX_NEW: u32 = 8192;

#[test]
#[ignore = "needs a real Muse-Glimmer-1.5-30B install via TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR"]
fn real_muse_glimmer_15_install_peak_footprint_and_throughput_hold() {
    let Some(dir) = std::env::var_os("TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_MUSEGLIMMER15_INSTALL_DIR is not set");
        return;
    };
    oracle_common::run_oracle_with_budget(
        std::path::Path::new(&dir),
        BASELINES,
        UNKNOWN_CHIP_CEILING_MIB,
        MUSE15_MAX_CONTEXT,
        MUSE15_MAX_NEW,
    );
}
