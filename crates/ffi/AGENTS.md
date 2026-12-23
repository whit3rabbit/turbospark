# turbospark-ffi

The C ABI used by the Swift package and macOS app.

## Read first

- [Detailed module guide](../../.claude/docs/modules/ffi.md)
- [Swift binding contract](../../docs/SWIFT_BINDINGS.md)
- [Audio bindings](../../docs/SWIFT_BINDINGS.md#audio)

## Rules

- Unsafe code is expected here because the ABI receives raw pointers. Every
  exported entry point must stay inside the ABI guard and must not unwind across
  `extern "C"`. The two deliberate exceptions are `ts_last_error` (it must not
  clear the slot it reads) and `ts_peak_footprint_bytes` (nothing in it can
  fail), both unguarded in `api/core.rs`; add no third.
- Keep the handwritten `turbospark.h` synchronized with the Rust wire
  contract. Rust tests alone do not validate the copied Swift header.
- Trace enum strings and capability predicates through both Rust and Swift.
  Hardware detection symbols (`ts_chip_supports_ane_prefill`) and wire options
  (`OpenOptions.anePrefill`, `SessionInfo.anePrefill`,
  `OpenOptions.expertSlotsWiring`, `SessionInfo.expertSlotsWiring`,
  `OpenOptions.int4Strips`, `SessionInfo.int4Strips`) must be mirrored across
  `turbospark.h`, `wire.rs`, `open.rs`, `testing.rs`, and `swift/TurboSpark`.
- Server posture options in `ServerOptions` (`guardrails`, `prefixReuse`) are
  process-level, never per request: one engine's KV cache and guardrail posture
  are shared by every client and are not partitioned by API key. Apply
  `prefixReuse` at attach on both attach paths: `ts_server_start` sets it
  before attaching the startup session, so no request sees the session's own
  default (which is reuse on: `open.rs` uses `prefix_reuse.unwrap_or(true)`,
  the opposite of the standalone server's off default), and
  `Server::attach` applies it again at the attach point both
  paths share. A model a request opened never goes through those two, so
  `HostLoader` passes the setting to its open. A JSON `null` leaves the session's open-time decision alone; a
  wrong-typed value is refused by `ts_server_start` (`tests/c_surface.rs`),
  never dropped.
- Enum-valued options (`speculativeDrafter`: auto, mtp, dflash, dflash2; `kvBits`; `anePrefill`) are validated in `open.rs` and mirrored in the header comments and `swift/TurboSpark` `Options.swift` and `SessionTypes.swift`. Change all four together.
- Streams (`ts_stt_stream_*`, `ts_audio_stream_*`, `ts_audio_enhance_stream_*`) take no heavy-work permit. Hosts that run audio jobs, generation or MLX work share `ts_heavy_work_try_acquire`/`ts_heavy_work_release`.
- `ts_hf_token_get` and `ts_hf_token_info_json` return the raw token. Never log them, and never store the token anywhere except through `ts_hf_token_set`.
- `include/turbospark.h` is canonical. `swift/TurboSpark/Sources/CTurboSpark/turbospark.h` is a copy made by `scripts/swift-lib.sh` and must stay byte-identical.
- `make swift-lib` stages the static library and canonical header before
  SwiftPM tests.

## Checks

```sh
cargo test -p turbospark-ffi
make swift-lib
make swift-test
```

Real binding tests need a pinned install and the second blocked install
described in the verification reference.
