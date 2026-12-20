# turbospark-cli

[![crates.io](https://img.shields.io/crates/v/turbospark-cli.svg)](https://crates.io/crates/turbospark-cli)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/whit3rabbit/turbospark/blob/main/LICENSE)

Command-line binaries for [turbospark](https://github.com/whit3rabbit/turbospark), a native Rust LLM and diffusion inference engine for Apple Silicon.
- `turbospark-model`: Finds, inspects, and installs models.
- `turbospark-check`: Generates text and runs interactive chat.
- `turbospark-image`: Generates native diffusion images via Z-Image-Turbo.
- `turbospark-music`: Generates music audio via MiniMax Music 3 (autoregressive backbone, flow-matching DiT, and vocoder), ACE-Step 1.5 Turbo or [ACE Music](https://acemusic.ai) V1 Flash, chosen by the model directory.
- `turbospark-clone`: Zero-shot voice cloning and speech synthesis via MegaTTS3.
- `turbospark-speak`: Speech synthesis with Fish Audio Drama 3, optionally in a cloned voice.
- `turbospark-enhance`: Speech enhancement of a WAV file (inworld Voice Isolator, MossFormer2 SE), or vocal separation with `--task separate` (Mel-Band RoFormer).
- `turbospark-steer`: Trait steering: extracts a behavior direction from a model's own activations and checks it (`docs/STEERING_TRAITS.md`).
- `turbospark-ocr`: Document OCR with Unlimited-OCR-2 on Metal, or the Core ML Unlimited OCR export (macOS 15+).
- `turbospark-acp-agent`: The local engine behind `turbospark acp` (Agent Client Protocol on stdio, `docs/ACP.md`).
- `turbospark`: Unified front end over all subcommands, the HTTP server, and external coding agents.

The full command reference is [docs/CLI.md](../../docs/CLI.md).

Generation is macOS-only and requires a Metal-capable Apple Silicon device. On other platforms, the binaries parse arguments and validate configuration.

## Installation

```sh
# Install from crates.io
cargo install turbospark-cli

# Or install via Homebrew cask (includes CLI tools, server, and GUI app)
brew install --cask whit3rabbit/tap/turbospark
```

## Quickstart

```sh
# 1. Pull a tested model into ~/.turbospark/models
turbospark-model pull tinyllama

# 2. Start an interactive terminal chat session
turbospark-check --model tinyllama --chat
```

`--model` accepts either a curated catalog alias (e.g. `tinyllama`, `gemma4`) or a direct path to a `.gturbo` directory.

---

## The Binaries

### 1. `turbospark-model`

Catalog discovery, remote Hugging Face inspection, and streaming install:

```sh
turbospark-model list                         # Browse curated catalog
turbospark-model list-speech                  # Browse bundled speech models (Whisper & Qwen3-ASR)
turbospark-model list-audio                   # Browse pinned audio models (STT, TTS, music)
turbospark-model info gemma4                  # Inspect catalog entry details
turbospark-model probe Qwen/Qwen3-30B-A3B-GGUF # Probe remote HF repo (reads KB, no download)
turbospark-model pull gemma4                  # Stream and repack directly into ~/.turbospark/models
turbospark-model pull-drama3 --out DIR --accept-fish-license # Install Fish Audio Drama 3 (speech)
turbospark-model pull-audio minimax-music3-mxfp8 # Install a pinned audio profile
turbospark-model recommend --context 8192     # Rank models that fit system memory
turbospark-model path gemma4                  # Print resolved filesystem path
turbospark-model rm gemma4                    # Delete local install
turbospark-model auth                         # Check or set Hugging Face access token
```

### 2. `turbospark-check`

Inference runner with streaming output and full sampling controls:

```sh
# Raw prompt (no chat template applied)
turbospark-check --model gemma4 --prompt "Explain quantum decoherence in one sentence."

# Formatted conversation using the model's native chat template
turbospark-check --model gemma4 --messages-file ./messages.json

# Interactive REPL trimming history to fit the context window
turbospark-check --model gemma4 --chat

# Directional steering edit (ablate, add, clamp, renorm)
turbospark-check --model gemma4 --chat \
  --steering steering.gguf --steering-mode renorm --steering-scale 1.5
```

### 3. `turbospark-image`

Native diffusion image generation:

```sh
turbospark-image generate --model ~/models/z-image-turbo \
  --prompt "A cinematic photo of an astronaut on Mars during sunset" \
  --output mars.png --steps 9
```

### 4. `turbospark-music`

Native music generation via MiniMax Music 3 (autoregressive backbone, flow-matching DiT, and vocoder) or ACE-Step 1.5 Turbo (`ace-step15-turbo`, requires `--duration`, or `--source <wav>` to restyle a song, with optional `--cover-strength` and `--cover-noise-strength`):

ACE Music V1 Flash (`ace-music-v1-flash-4bit`) by [ACE Music](https://acemusic.ai) takes the caption, lyrics, `--duration`, `--language` and `--seed`, and refuses the other models' options. `turbospark-model pull-audio` prints its license terms and needs `--accept ace_music_flash_community_license`.

```sh
turbospark-music generate --model minimax-music3-mxfp8 \
  --caption "A fast upbeat synthwave track with punchy drums" \
  --lyrics "[instrumental]" \
  --output song.wav
```

### 5. `turbospark-clone`

Zero-shot voice cloning and speech synthesis via MegaTTS3:

```sh
turbospark-clone speak \
  --model ~/models/megatts3 \
  --reference voice_sample.wav \
  --text "Hello world, this is a cloned voice." \
  --consent --output output.wav
```

### 6. `turbospark-speak`

Speech synthesis with Fish Audio Drama 3 (44.1 kHz), optionally in a cloned voice. Install the model with `turbospark-model pull-drama3`:

```sh
turbospark-speak \
  --model ~/models/drama3 \
  --text "Hello world." \
  --output speech.wav
```

### 7. `turbospark-ocr`

Read page images as one document, with an Unlimited-OCR-2 install (`turbospark-model pull --repo mlx-community/Unlimited-OCR-2-4bit --alias unlimited-ocr-2-4bit`) or the Core ML Unlimited OCR export (macOS 15+):

```sh
turbospark-ocr --model ~/models/unlimited-ocr page1.png page2.png
```

### 8. `turbospark` (Unified Front End)

Front end routing commands to peer binaries:

```sh
turbospark run gemma4                         # Alias for turbospark-check --chat
turbospark run gemma4 "hello"                 # Alias for turbospark-check with the chat template (--raw: --prompt)
turbospark image --prompt "mars"              # Alias for turbospark-image
turbospark serve                              # Launches turbospark-server
turbospark serve --stt-model whisper-base-en  # Serves STT alongside chat or standalone
turbospark start                              # Starts background server daemon
turbospark stop / restart / status            # Manages daemon lifecycle
turbospark launch claude                      # Starts a coding agent on a local model (also: turbospark start claude)
turbospark humanize MODEL draft.txt           # Rewrites a draft with the humanizer model
turbospark acp --model M                      # Agent Client Protocol on stdio, for an editor
turbospark ls / search / show / rm / doctor   # Installed models, catalog, details, machine fit
turbospark pull NAME                          # Download a model (text, vision, image, audio, or owner/repo)
turbospark model ...                          # Advanced turbospark-model verbs (probe, path, auth, library, move)
turbospark bench                              # Runs turbospark-bench
```

The `launch <agent>` (or `start <agent>`) subcommand connects external coding agents (`claude`, `codex`, `opencode`, `grok`, `gemini`, `hermes`, `openclaw`, `dsh`) directly to the local server via `ANTHROPIC_BASE_URL` or `OPENAI_BASE_URL`.

`turbospark start --api-key KEY` hands the key to the daemon through the `TURBOSPARK_API_KEY` environment variable, so it does not appear in the daemon's argv. `turbospark run <model>` downloads a missing catalog model without asking when `--yes` is set or stdin or stderr is not a terminal (it prints the size first).

Audio serving: `turbospark serve` accepts `--stt-model` (Whisper, Qwen3-ASR, Parakeet on Core ML), `--tts-model` (Kokoro, MegaTTS3, OmniVoice, Drama 3), and `--music-model` (MiniMax Music 3). With no `--model`, the server runs in audio-only mode, serving `/v1/audio/{transcriptions,speech,generate,jobs,models}`.

---

## Memory vs Throughput: `--expert-cache-slots`

MoE expert weights stream from NVMe storage on demand. Setting the cache slot count trades RAM for decode throughput:

| slots | peak RAM | decode |
|---|---|---|
| 16 | ~2.1 GB | ~44 tok/s |
| 32 | ~3.7 GB | ~51 tok/s |

- **Default is `auto`**: Automatically computes the largest slot count fitting a quarter of remaining system memory after base weights and a 4 GiB reserve.
- **Pinning for Benchmarks**: Specify `--expert-cache-slots 16` to pin reproducible memory ceilings.

---

## Key Modules

- `main.rs`: Entry point for `turbospark-check`.
- `generate/`: Non-interactive text generation and streaming detokenization loop.
- `chat.rs`: Interactive terminal REPL integrating `turbospark-window-fit`.
- `agent.rs`: External coding agent environment setup and configuration overlays.
- `daemon.rs`: Server background daemon process management.
- `bin/turbospark.rs`: Unified front-end command dispatcher.
- `bin/model.rs` & `bin/model_cmd/`: Subcommands for `turbospark-model`.
- `bin/image.rs`: Entry point for `turbospark-image`.
- `bin/music.rs`: Entry point for `turbospark-music`.
- `bin/clone.rs`: Entry point for `turbospark-clone`.
- `bin/speak.rs`: Entry point for `turbospark-speak`.
- `bin/steer.rs`: Entry point for `turbospark-steer` (verbs in `bin/steer_cmd/`, trait packs in `bin/steer_data/`).
- `bin/ocr.rs`: Entry point for `turbospark-ocr`.
- `bin/enhance.rs`: Entry point for `turbospark-enhance`.
- `bin/acp.rs`, `acp_engine.rs`: Entry point and engine for `turbospark-acp-agent`.
- `front/`: `turbospark` model-tag handling and server argument forwarding.
- `ui/`: Terminal styling for the `turbospark` front door.

## Development & Test Commands

```sh
# Run CLI test suite
cargo test -p turbospark-cli

# Run real-model generation test (macOS, release mode)
cargo test -p turbospark-cli --test real_generation --release -- --nocapture
```

## Tests

- `tests/model_cli.rs`: Tests `turbospark-model` subcommands, alias resolution, and probing.
- `tests/real_generation.rs`: End-to-end inference tests verifying greedy and sampled generation.
- `tests/image_cli.rs`: CLI tests for `turbospark-image` argument validation and output paths.
- `tests/turbospark_cli.rs`: Tests unified front-end command routing.
- `tests/mference_check.rs`: Black-box tests of `turbospark-check` exit codes and stream routing, including the `--chat` `--image` refusal.
- `tests/model_library_cli.rs`, `tests/library_lifecycle.rs`: Model library commands.
- `tests/daemon_root.rs`: Background daemon state.
- `tests/acp_agent.rs`, `tests/acp_scripted_real.rs`: `turbospark-acp-agent`.
- `tests/zimage_mlx_install_network.rs`: Opt-in, ignored network gate that installs one pinned Z-Image MLX variant.

## Crate Gotchas

1. **Greedy vs Sampled Verification**: Greedy `argmax` selection is invariant under any monotone transformation of the logit distribution. A mathematical bug that ruins sampling distributions can still appear correct under greedy generation. Always verify both greedy and sampled outputs when testing numerics.
2. **Raw Prompt Babbling**: Invoking `--prompt` directly bypasses the checkpoint's Jinja chat template, which causes instruction-tuned models to hallucinate or babble. Use `--messages-file` or `--chat` for instruction models.
3. **Auto Expert Slots**: Because `--expert-cache-slots` defaults to `auto`, machines with different RAM sizes will report different slot counts and throughputs. Pin the slot count when comparing benchmarks.
