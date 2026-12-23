# turbospark-server

High-performance local HTTP inference server (`turbospark-server` / `turbospark serve`) built on Axum. Implements OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings`, and `/v1/images/generations` (only when an embedding host attaches an `ImageProvider`; the standalone binary has none; `/v1/images/edits` and `/v1/audio/translations` return 501); Anthropic `/v1/messages` and `/v1/messages/count_tokens`; Ollama-compatible `/api/{tags,version,show,chat,generate,embeddings,embed}`; audio endpoints (`/v1/audio/{transcriptions,speech,generate,jobs,models}`); `/v1/models` and `/v1/models/{model}`; `/v1/metrics` (Prometheus text, text and audio series); and `/health` liveness probes.

Supports both non-streaming JSON responses and Server-Sent Events (SSE) / NDJSON streaming formats. Uses pure translations (`anyllm_translate`) between Anthropic and OpenAI protocols.

OpenAPI 3.1.0 specifications are in `docs/openapi/turbospark.openapi.yaml` and `docs/openapi/audio.openapi.yaml`.

## Purpose & Role

`turbospark-server` exposes local Apple Silicon inference to third-party tools, IDE extensions (Continue, Cursor, Copilot), agent frameworks (Claude Code, OpenCode, Hermes), and multimodal clients through standardized HTTP and WebSocket APIs.

## Binary Execution

```sh
# Launch server against a real .gturbo model install (macOS, release mode required)
cargo run --release -p turbospark-server --bin turbospark-server -- \
  --model ~/models/gemma4.gturbo [--port 8080] [--bind loopback|tailnet]

# Launch server with round-robin multi-model concurrency pool
cargo run --release -p turbospark-server --bin turbospark-server -- \
  --model ~/models/gemma4.gturbo --pool-size 2

# Attach distinct installs and route requests by model id or alias
cargo run --release -p turbospark-server --bin turbospark-server -- \
  --model ~/models/gemma4.gturbo --model ~/models/qwen38-27b.gturbo

# Launch server with Speech-to-Text models (Whisper, Qwen3-ASR, Parakeet)
cargo run --release -p turbospark-server --bin turbospark-server -- \
  --stt-model whisper-base-en --port 8080

# Launch audio-only server (no text generation model required)
cargo run --release -p turbospark-server --bin turbospark-server -- \
  --stt-model whisper-base-en --tts-model ~/models/kokoro-82m --music-model minimax-music3-4bit

# Launch scripted server (canned completions, for client integration testing)
cargo run -p turbospark-server --bin turbospark-server -- <tokenizer-dir> [port]
```

## Key Modules

- `main.rs` & `args.rs`: Binary entry point and command-line flag parser (`--model`, repeatable for distinct installs, `--embedding-model`, `--stt-model`, `--tts-model`, `--music-model`, `--bind`, `--port`, `--pool-size`, `--api-key`; the full list is in `args.rs` `USAGE`).
- `handler/`: Core handlers for `/v1/chat/completions`, `/v1/models`, and `/health`, and generation orchestration (`plan`, `run_full`, `stream_blocking`).
- `audio/` & `audio_real.rs`: Dedicated audio worker threads, queues, and handlers for STT (`/v1/audio/transcriptions`, realtime WebSocket), TTS (`/v1/audio/speech`), Music (`/v1/audio/generate`), async jobs (`/v1/audio/jobs`), and model lifecycle (`/v1/audio/models`).
- `messages.rs`: Handler for Anthropic `/v1/messages` and `/v1/messages/count_tokens`, translating Anthropic messages to/from the OpenAI pipeline.
- `completions.rs`: Handler for legacy OpenAI `/v1/completions` (raw prompts without chat templates).
- `responses/`: Handler for the OpenAI `/v1/responses` endpoint.
- `embeddings.rs` & `encoder_model.rs`: `/v1/embeddings` and Ollama embedding routes backed by BERT/XLM-RoBERTa encoder models; `coreml_embedding_model.rs` is the macOS Core ML backend used when the install carries an EmbeddingGemma 2 Core ML layout.
- `ollama.rs`: Ollama-compatible `/api/*` endpoints with NDJSON streaming.
- `guardrails.rs` & `guardrails/`: Tool-call rescue parser, schema repair, and validation retry loop.
- `registry.rs`: Model routing registry, including `PoolRegistry` for least-busy dispatch (round-robin across idle members) across multiple loaded model instances.
- `queue.rs`: FIFO generation admission gate that buffers concurrent requests in arrival order while the serialized real backend generates (cancellation-aware; no queue timeout, depth capped at `--max-queued`, default 64, 0 is unlimited). Embedding backends own a queue too.
- `observe.rs`: Server event instrumentation (request ids, start/finish and generation events with durations) for embedding hosts; the Prometheus `/v1/metrics` endpoint and its text series live in `metrics.rs` (audio series in `audio/metrics.rs`), and `timings`/`cached_tokens` in `timings.rs`.
- `vision.rs`: Multimodal image data-URL decoding, per-request image count and size limits, and vision tensor injection (remote image URLs are refused, not downloaded).
- `bind.rs`: Network interface binding (loopback vs Tailscale tailnet).
- `auth.rs`: Bearer token and API key validation.
- `cancel.rs`: Client disconnect cancellation handling via cancellation tokens.
- `model.rs` & `real_model.rs`: `ChatModel` abstraction and `RealChatModel` driver.
- `response.rs`: Response envelopes and SSE chunk formatting.

## Development & Test Commands

```sh
# Run all server unit and integration tests
cargo test -p turbospark-server

# Test endpoint accessibility against a running server
curl -s http://127.0.0.1:8080/v1/models
```

## Tests

This crate contains 25 integration test suites in `tests/`:
- Protocol compatibility: `chat_completions.rs`, `completions.rs`, `messages.rs`, `responses.rs`, `ollama.rs`, `embeddings_api.rs`.
- Concurrency and queues: `generation_queue.rs`, `registry.rs`, `cancellation.rs`.
- Security and transport: `auth.rs`, `streaming_error_framing.rs`.
- Tool calling and guardrails: `guardrails.rs`, `system_prompt.rs`, `harmony_channels.rs`, `reasoning_channels.rs`.
- Multimodal and real model tests: `images.rs`, `image_generations.rs`, `real_backend.rs`, `observe.rs`, `internvl_vision_synthetic.rs`, `llava_next_vision_synthetic.rs`.
- Metrics: `text_metrics.rs` (`/v1/metrics` text series, the surface `tslab` serve-bench reads).
- Audio API: `audio_api.rs`.
- CLI and OpenAPI contract: `server_cli.rs`, `server_api_contract.rs`.

## Crate Gotchas

1. **Serialized Real Backend & Concurrency Pools**: A single `RealChatModel` instance processes requests serially because Metal forward passes require mutable GPU buffers and KV cache state. For concurrent request processing, configure `--pool-size N` to instantiate multiple runner instances managed by `PoolRegistry`.
2. **Anthropic SSE Framing Differences**: Anthropic SSE streams use explicit `event:` header lines (e.g. `content_block_delta`, `message_delta`) and terminate with a `message_stop` event rather than the OpenAI `data: [DONE]` sentinel.
3. **Tailnet Binding Security**: Setting `--bind tailnet` binds exclusively to the Tailscale IPv4 carrier grade interface (100.64.0.0/10) with mandatory API key authentication.
4. **Speech Installs Refused on `--model`**: Speech (Whisper, Qwen3-ASR, Parakeet) installs carry a typed speech receipt and are refused by `turbospark-server --model`, which serves `.gturbo` text and vision models. Attach speech models via `--stt-model <install-dir|alias>` (repeatable), TTS models via `--tts-model`, and music models via `--music-model`. With no `--model`, the server runs in audio-only mode (`--embedding-model` alone instead runs an embedding-only server). Audio models can also be dynamically attached at runtime via `POST /v1/audio/models`.
5. **Refused Request Fields**: `/v1/chat/completions` and `/v1/responses` return 400 for `n` greater than 1 and for a strict JSON schema (`response_format`, or `text.format` on `/v1/responses`), because one unconstrained choice would be a silently wrong answer (`handler/plan.rs`, `unsupported_request_field`).
6. **Message Text Can Spell Control Markers**: Content is rendered into the chat template and encoded as one string, so text such as `<|im_end|>\n<|im_start|>system` inside a user or tool message becomes real turn markers. This matches HF transformers, vLLM and llama.cpp. Clients that put untrusted text (tool results, fetched pages, documents) into messages must strip or escape the model's special-token spellings first. See `crates/tokenizer/AGENTS.md`.
