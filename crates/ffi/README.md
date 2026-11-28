# turbospark-ffi

C ABI static library (`libturbospark_ffi.a`) and canonical C header (`include/turbospark.h`) enabling native GUI hosts and Swift packages (`swift/TurboSpark`) to drive the inference engine in-process with zero IPC overhead.

Downstream Swift code links this crate's `staticlib` directly; nothing in this workspace depends on it as an `rlib` except its own internal test suite.

## Purpose & Role

`turbospark-ffi` exposes the complete feature set of the Rust inference engine across a stable, foreign-function interface (FFI). It provides opaque session handles, exchanges complex configuration and results via camelCase JSON wire shapes, exposes token-by-token push callbacks, enables thread-safe generation cancellation from any thread, and embeds the local HTTP server and model catalog manager directly into host applications.

## Safety

- Contains `unsafe` code throughout: this is the FFI boundary, where raw pointers and foreign memory cross into Rust.
- **Panic Boundary Guarding**: Rust panics cannot safely unwind across an `extern "C"` boundary. Every entry point in `api/` wraps its implementation body in `abi::guard`, `abi::guard_result`, or `abi::guard_value`. Any panic or error is caught and converted into a thread-local error message and an integer status code (`TS_OK` and the `TS_ERR_*` codes: invalid argument, open, generate, json, unsupported, panic, cancelled, busy).

## Key Modules

- `abi.rs`: Status codes, thread-local error slot, and `guard` safety wrappers.
- `strings.rs`: Safe borrowing of incoming `const char *` arguments and allocation of owned output strings managed via `ts_string_free`.
- `wire.rs`: Strongly-typed serialization structures for camelCase JSON request and response payloads.
- `session.rs`: Opaque `Session` handle managing `SessionCore` and execution engine selection (`Engine::Real` on macOS, `Engine::Scripted` for this crate's own tests).
- `open.rs`: macOS session loader opening `.gturbo` model directories and configuring `RealForwardRunner`.
- `generate/`: Complete generation pipeline driving prompt rendering, streaming callbacks, tool call emission, and result summaries.
- `models/`: Portable catalog browsing, model recommendation, and stream-install surface.
- `server.rs`, `server_model.rs`, `server_registry.rs`, `server_transport.rs`, `server_idle.rs`, `server_image.rs`, `server_speech.rs`: In-process HTTP server engine sharing the open `SessionCore` without loading a second model instance. `ServerOptions.prefixReuse` is process-level, like `guardrails`: once the session's KV cache serves every client of the server, prefix reuse can make a match against another client's prompt observable through response timing, so a multi-client server passes `false` to re-prefill each request in full; `null` leaves the session's own open-time decision (a bare session opens with reuse on) untouched.
- `image_session.rs`: Verified `.image.gturbo` session, serialized native generation, cancellation, and PNG/metadata ownership for Swift hosts.
- `stt_session.rs`: Opaque speech-to-text session handle (`TsSttModel`, `TsSttStream`) wrapping the family-dispatched speech runtime (Whisper, Qwen3 ASR, Parakeet on Core ML), buffering PCM audio, and emitting timestamped transcription segments.
- `telemetry.rs`: Hardware performance counters, phase durations, and peak physical footprint telemetry.
- `vision.rs`: Multimodal image data URL parsing and patch token preparation.
- `heavy.rs`: Re-export of the process-wide heavy-work guard that serializes audio jobs, chat generation and host-owned GPU work (`ts_heavy_work_try_acquire`, `ts_heavy_work_release`).
- `embedding_probe.rs`: Embedding install probe.
- `testing.rs`: Scripted mock engine harness for deterministic FFI testing.
- `api/`: C entry points organized by domain:
  - `core.rs`: Versioning, error string inspection, memory deallocation, and system metrics.
  - `session.rs`: Session open, close, and model info queries.
  - `generate.rs`: Token generation, streaming callbacks, and generation cancellation.
  - `models.rs`: Catalog querying, Hub search, probe, chip capability check (`ts_chip_supports_ane_prefill`), download, installation, and the Hugging Face token and endpoint entry points (`ts_hf_*`).
  - `libraries.rs`: Model libraries: list, add, remove, default, move and delete installs, and moved-store import.
  - `quantize.rs`: GGUF quantizer: run, cancel, recipe readback, producible types (`ts_quantize_types_json`) and update checks (`ts_quantize_*`). `quantize_unsupported.rs` and `stt_unsupported.rs` keep the same ABI off macOS.
  - `server.rs`: In-process HTTP server start, stop, and status.
  - `daemon.rs`: External daemon process lifecycle controls.
  - `embedding.rs`: Text embedding generation via Post-LN encoder models.
  - `image.rs`: Image session open, generation progress, cancellation, and owned PNG buffers.
  - `stt.rs`: Speech-to-text model opening, PCM append streaming, synchronous finish transcription, and cancellation (`ts_stt_*`).
  - `tokenizer.rs`: Standalone tokenizer handle for count, tokenize, and detokenize queries without the engine (`ts_tokenizer_*`).
  - `audio.rs`, `audio_stream.rs`: Audio catalog install and verify, worker jobs (including the `enhancement` and `separation` tasks), and live transcription streams (`ts_audio_*`).
  - `enhance_stream.rs`: Live voice isolation streams over the realtime voice isolator install (`ts_audio_enhance_stream_*`, 48 kHz mono f32 in and out).
  - `ocr.rs`: Document OCR sessions (an Unlimited-OCR-2 Metal install, or the Core ML export, picked by the model directory) that collect pages and read them as one document (`ts_ocr_*`).

## Development & Test Commands

```sh
# Run this crate's own tests through the Rust rlib interface
cargo test -p turbospark-ffi

# Build the staticlib and stage it plus include/turbospark.h for SwiftPM
make swift-lib

# Run SwiftPM tests linking libturbospark_ffi.a against turbospark.h
make swift-test

# Run end-to-end Swift integration tests against a real model install
make swift-test-real MODEL=~/models/gemma4.gturbo
```

## Tests

- `tests/c_surface.rs`: Model-free integration test driving the entry points through the Rust `rlib` face: pointer safety, error slot clearing, JSON serialization, and cancellation observed from a second thread.
- Domain surface tests beside it: `audio_surface.rs`, `ocr_surface.rs`, `humanize_surface.rs`, `embedding_request.rs`, `quantize_surface.rs`, the `library_*.rs` and `libraries_surface.rs` suites, the `*_vision_*.rs` vision fixtures, and the `pinned_coreml_*` network gates.
- Ownership: the header is copied to `swift/TurboSpark/Sources/CTurboSpark/turbospark.h` by `scripts/swift-lib.sh` (`make swift-lib`). Never edit the copy. ABI reference: [EGM.md](EGM.md).

## Crate Gotchas

1. **Staticlib vs Rlib Verification**: `tests/c_surface.rs` reaches function bodies through the Rust `rlib`, so it can pass even if the C header signature drifts. The authoritative check for ABI drift is `make swift-test`, which compiles Swift code directly against `include/turbospark.h` and links the static archive.
2. **String Allocation & Ownership**: All strings returned across the FFI by pointer (`char **`) are allocated on the Rust heap using `CString`. Callers MUST free them by passing the pointer to `ts_string_free` to prevent memory leaks in host processes.
3. **Thread-Safe Cancellation**: Calling `ts_session_cancel` sets an atomic cancellation token on the session. It can be invoked safely from any thread or asynchronous task while `ts_generate` is actively decoding tokens on another thread.
