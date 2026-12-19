#![cfg(target_os = "macos")]
//! The memory oracle for NemoChonk Nano (`mistral_large5`), against a REAL
//! `.gturbo` install, streamed at the protocol's 16 expert-cache slots. Same
//! body and assertions as `memory_oracle.rs` (`oracle_common`).
//!
//! Static accounting at 16 slots and 8,192 context, from shapes:
//!   slots  16 x 28 layers x 3,342,336 B expert stride          = 1,428 MiB
//!   KV     8 full layers x (256 K + 256 V + 128 indexer key)
//!          x 2 B = 10 KiB/token x 8,192                        =    80 MiB
//!   GDP    32 linear layers x 24 heads x 64 x 128 x 4 B        =    24 MiB
//!   conv   32 x 3 x 16,896 x 2 B                               =     3 MiB
//!   sum                                                          1,535 MiB
//! The mapped trunk (about 5 GiB) is not in it: this counter does not see
//! clean mapped pages. The MTP head stays closed here, as `auto` leaves it.
//!
//! Not run by default (use --release or the tok/s numbers mean nothing):
//!
//!   TURBOSPARK_MISTRAL5_INSTALL_DIR=~/.turbospark/models/text/nemochonk-nano.gturbo \
//!     cargo test -p turbospark-bench --test mistral5_memory_oracle --release -- --ignored --nocapture

mod oracle_common;

/// No row is frozen. Two sessions on 2026-12-19 (M4 Max 36 GB, AC), in tok/s
/// for short-explanation, medium-review and long-synthesis:
///   1: peak 1,922 MiB; 11.651, 12.077, 11.882
///   2: peak 1,926 MiB; 13.952, 11.324, 12.494
/// Every case stopped at end of turn with the same token counts, and the warm
/// replay grew +0.00 MiB. The oracle walks the prompt token by token, so the
/// batched prefill's scratch is not in these peaks.
const BASELINES: &[oracle_common::ChipBaseline] = &[];

/// Ceiling for an unlisted chip: shapes, window and slot count set the
/// footprint, not the chip.
const UNKNOWN_CHIP_CEILING_MIB: u64 = 2800;

#[test]
#[ignore = "needs a real mistral_large5 .gturbo install (TURBOSPARK_MISTRAL5_INSTALL_DIR)"]
fn real_mistral5_install_peak_footprint_and_throughput_hold_streamed() {
    let Some(dir) = std::env::var_os("TURBOSPARK_MISTRAL5_INSTALL_DIR") else {
        eprintln!("skipping: TURBOSPARK_MISTRAL5_INSTALL_DIR is not set");
        return;
    };
    let params =
        turbospark_bench::real_model::protocol_parameters(model_io::ModelFamily::MistralLarge5);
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
        turbospark_bench::real_model::protocol_parameters(model_io::ModelFamily::MistralLarge5);
    oracle_common::assert_agrees_with_catalog(
        "nemochonk-nano",
        BASELINES,
        params.max_context,
        turbospark_bench::protocol::PROTOCOL_EXPERT_CACHE_SLOTS as u32,
    );
}
