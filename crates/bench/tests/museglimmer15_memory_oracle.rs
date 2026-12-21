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

/// Per-chip rows, MOST SPECIFIC SUBSTRING FIRST.
const BASELINES: &[oracle_common::ChipBaseline] = &[
    // Three fresh processes, 2026-12-20/21, all cases endOfTurn, same token
    // counts:
    //   peak footprint     584 / 588 / 589 MiB, replay +0.00 MiB in each
    //   short-explanation  17.110 / 17.052 / 17.264 tok/s, 2,406 new
    //   medium-review      15.642 /  4.071 / 15.766 tok/s, 4,596 new
    //   long-synthesis     14.439 / 14.444 / 14.488 tok/s, 4,449 new
    //
    // THE 4.071 IS LEFT OUT OF THE FLOOR AND IS NOT EXPLAINED. Only that one
    // measured case was slow: the cases before and after it in the same
    // process match the first run to 0.4%, macOS logged no thermal or sleep
    // event, and the third run did not reproduce it. A floor under it could
    // not catch a regression, so a rerun that hits it fails here, and should
    // be repeated.
    //
    // Those ran barrier attention. One run on the GQA default, 2026-12-21:
    // 560 MiB; 19.846 / 19.554 / 19.481 tok/s; 2,708 / 5,815 / 4,036 new. The
    // floor is not raised on a single run.
    //
    // The protocol prefills per token, so the peak does not cover the batched
    // prefill the CLI, server and app use for text prompts.
    //
    // KV is 13 full layers x 12,288 (156.0 MiB) plus 39 sliding layers x
    // 2,176 (82.9 MiB); the ~349 MiB left over is 1.0's residual too.
    oracle_common::ChipBaseline {
        brand_substr: "Apple M4 Max",
        footprint_ceiling_mib: 700,
        // 0.73 of the slowest clean case, the margin 1.0's row takes.
        tok_s_floor: 10.5,
        source: "this port, 2026-12-20, Apple M4 Max, AC, 12288 context, 8192 budget",
    },
];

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

/// The catalog half of this row, checked offline on every `cargo test`.
#[test]
fn the_baselines_agree_with_the_catalogs_measured_rows() {
    oracle_common::assert_agrees_with_catalog(
        "museglimmer-1.5",
        BASELINES,
        MUSE15_MAX_CONTEXT,
        turbospark_bench::protocol::PROTOCOL_EXPERT_CACHE_SLOTS as u32,
    );
}
