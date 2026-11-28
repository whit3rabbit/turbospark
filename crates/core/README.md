# turbospark-core

Shared primitives, error types, runtime configuration, allowed numeric parameter sets, automatic chunk-size resolution, prefill chunking primitives, directional steering mode definitions, the humanizer rewrite prompt and audit primitives, and opt-in engagement lines for the turbospark workspace.

Downstream workspace crates import this package via the `foundation` alias:

```toml
[dependencies]
foundation = { package = "turbospark-core", path = "../core" }
```

## Purpose & Role

`turbospark-core` is the root leaf crate of the workspace. It defines the universal primitive types and configuration invariants shared by all compute, runtime, GPU, and packaging crates, with zero internal workspace dependencies.

## Safety

- `#![forbid(unsafe_code)]` is enforced in `lib.rs`.
- Deterministic logic with no filesystem or network I/O. The one side effect is `engagement.rs`, which reads `TURBOSPARK_ENGAGEMENT` and prints to stderr.

## Key Modules

- `primitives.rs`: Defines workspace-wide primitive types:
  - `pub type TokenId = i32`: Signed 32-bit token identifier used across tokenizers, KV cache, and runtime dispatch.
  - `LogitValue = f16` (backed by the `half` crate): Half-precision (IEEE-754 binary16) logit element.
  - `LogitsView<'a>`: Non-owning view over a contiguous run of half-precision logits.
- `runtime_config.rs`: Canonical allowed parameter sets and defaults:
  - `ALLOWED_CACHE_SLOTS = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]` (default: 16)
  - `ALLOWED_CHUNK_SIZES = [32, 64, 128, 256, 512, 1024, 2048, 4096]` (default: 128)
  - `ALLOWED_SPECULATION_BLOCKS = 1..=15`, the speculative-decoding block sizes both option parsers validate against.
  - `DEFAULT_MAX_CONTEXT = 4096`: the context-window default has no allowed set; memory bounds it at runtime.
  - `DEFAULT_ADAPTIVE_CAP = 4` and `MIN_ADAPTIVE_CAP = 3` bound the opt-in adaptive speculative draft depth.
  - Enforces ascending order and valid defaults at compile time via `const` assertions.
- `chunk_sizing.rs`: Pure 3-state chunk-size resolution algorithm mapping a known-or-unknown input length to an allowed chunk size: the smallest allowed size that covers it, the largest allowed size when it exceeds the set, or the fixed default when the length is unknown.
- `prefill.rs`: Prefill chunk span planning (`prefill_chunk_spans`, `PrefillChunkSpan`) and chunked-runner commit-state tracking (`PrefillChunkCommitState`, `PrefillError`) for partitioning long prompt token sequences; defines `MAX_CHUNK_TOKENS = 4096`.
- `steering.rs`: `SteeringMode` enum (`Ablate`, `Add`, `Clamp`, `Renorm`), the directional steering edit modes shared between CPU reference kernels (`turbospark_compute::steering`) and Metal dispatch (`turbospark_gpu::encode_steer_direction`).
- `engagement.rs`: `engaged!("NAME")` macro, `enabled()` and `line()`. With `TURBOSPARK_ENGAGEMENT=1` each call site prints `[engaged] NAME` to stderr once per process, so an A/B arm can prove its opt-in lane ran (the lab checks for the line).
- `humanizer.rs`: Pure primitives for the humanizer rewrite flow: the byte-exact completion prompt wrapper (`build_humanize_prompt`, fingerprint-checked), the publisher's sampling recipe constants, and the rewrite audit (`audit_rewrite`, `RewriteAudit`).

## Development & Test Commands

```sh
# Run unit and integration tests for turbospark-core
cargo test -p turbospark-core
```

## Tests

- `tests/chunk_sizing.rs`: Verifies 3-state chunk-size resolution bounds, the largest-size fallback, and edge cases.
- `tests/runtime_config.rs`: Validates allowed set boundaries (nonempty, positive, strictly increasing) and the re-exported primitive widths.

## Crate Gotchas

1. **Allowed Sets, Not Panicking Setters**: Runtime configuration parameters are checked against explicit sorted allowed sets (`ALLOWED_CACHE_SLOTS`, `ALLOWED_CHUNK_SIZES`) rather than open integer ranges.
2. **Token Interchange Width**: Token IDs are signed 32-bit integers (`pub type TokenId = i32`). Negative values are reserved for sentinel error codes or unassigned positions.
3. **Workspace Import Alias**: Workspace crates import `turbospark-core` using `foundation` as the dependency alias (`foundation::...`).
4. **Steering Renorm Invariant**: `SteeringMode::Renorm` projects out the steered direction and then rescales the residual row back to its original L2 norm. The norm repair is computed analytically without a second reduction pass.
