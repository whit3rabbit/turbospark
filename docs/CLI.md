# CLI reference

Use `turbospark` for normal model, server, agent, and image workflows. Use a
specialized binary when you need a lower-level check or benchmark. Run
`--help` for the exact flags supported by the checkout you are using.

The binaries are:

- `turbospark` -- the one command most people need: `run`, `pull`, `ls`, `search`, `show`, `rm`, `doctor`, the server (`serve`, `start`, `stop`, `restart`, `status`, `ps`), agents (`launch`), media (`image`, `music`, `speak`, `clone`, `enhance`, `ocr`), and `model` for everything advanced. It calls the binaries below; they keep their own command lines and output.
- `turbospark-check` -- run generation once against an install: a raw prompt, a rendered chat conversation, or an interactive REPL. See [`crates/cli/AGENTS.md`](../crates/cli/AGENTS.md).
- `turbospark-model` -- find, inspect, and install text models into `~/.turbospark/models/text`, image models into `~/.turbospark/models/image`, and pinned music profiles (MiniMax Music 3, ACE-Step 1.5 Turbo) into `~/.turbospark/models/audio`, or into a model library on an external drive. See [`docs/MODELS.md`](MODELS.md) and [Model libraries](#model-libraries).
- `turbospark-image` -- pack a local Diffusers image export or generate one PNG. See [`docs/IMAGE_GENERATION.md`](IMAGE_GENERATION.md).
- `turbospark-music` -- generate WAV files with MiniMax Music 3 or ACE-Step 1.5 Turbo from an installed profile or local model directory (the family is detected from the directory). Full-size converted profiles use the Metal runner on macOS; tiny Music 3 fixtures also support the portable CPU reference path.
- `turbospark-clone` -- clone a voice from a short reference recording and speak new English text with MegaTTS3 (Metal on macOS), from the installed `megatts3-f32` profile (install it in the app) or a local converted model directory. See [`crates/audio/src/tts/megatts3/README.md`](../crates/audio/src/tts/megatts3/README.md).
- `turbospark-speak` -- speak text with Fish Audio Drama 3 (Metal on macOS, 44.1 kHz), optionally in a cloned voice, from a Drama 3 install directory. See [`docs/FISH_DRAMA3.md`](FISH_DRAMA3.md).
- `turbospark-enhance` -- clean speech in a WAV recording (voice isolation, noise suppression), mono 48 kHz out, optionally writing the removed background too, from an installed enhancement profile (`voice-isolator-v1` and `voice-isolator-v1-realtime`, inworld Voice Isolator on Metal; `mossformer2-se-48k-fp16`, MossFormer2 SE on the CPU; `turbospark model pull-audio <alias>`) or a model directory. `--task separate` separates the vocals from music instead (stereo 44.1 kHz out, `--background` writes the instrumental) with the `mel-roformer-vocals-v1` profile (CPU). See [`crates/audio/src/sts/voice_isolator/README.md`](../crates/audio/src/sts/voice_isolator/README.md) and [`crates/audio/src/sts/mel_roformer/README.md`](../crates/audio/src/sts/mel_roformer/README.md).
- `turbospark-steer` -- trait steering: list the built-in trait packs, extract a behavior direction from an install's own activations into a control-vector `.gguf`, and check it before and after. See [`docs/STEERING_TRAITS.md`](STEERING_TRAITS.md).
- `turbospark-server` -- an OpenAI- and Anthropic-compatible HTTP server. See [`crates/server/AGENTS.md`](../crates/server/AGENTS.md).
- `turbospark-acp-agent` -- the local engine behind `turbospark acp`, which lets an editor that speaks the Agent Client Protocol drive a local model over stdio. Verified with a scripted client only, not a real editor. See [`docs/ACP.md`](ACP.md).
- `turbospark-bench` -- throughput and memory benchmark harness. See [`docs/BENCHMARKING.md`](BENCHMARKING.md).

`--help` and `--version` are available globally across all binaries. This
page documents the stable command shapes and links to the deeper subsystem
guides.

## `turbospark` (unified CLI)

```sh
turbospark                       # what is installed, what fits, what to type
turbospark run qwen3.6           # chat; downloads the model first if needed
turbospark run qwen3.6 "hello"   # one answer, through the chat template
turbospark pull gemma4 qwen3-vl  # download several
turbospark ls                    # installed models
turbospark search qwen           # the catalog
turbospark show qwen3.6:35b      # one model in full
turbospark rm gemma4             # delete, with the space it frees
turbospark doctor                # this machine and which models fit
turbospark serve --model qwen3.6 # OpenAI, Anthropic and Ollama APIs
turbospark launch claude --model qwen3.6
```

`turbospark --help` groups every command; `turbospark COMMAND --help` has its
options. Output is styled in a terminal and plain when piped or with
`NO_COLOR=1`. `ls`, `search`, `show`, `doctor`, `status` and `ps` take
`--json`. Exit status: 0 success, 1 a failed command, 2 a usage error, 130
when cancelled; a peer binary's own status is passed through.

### Model names

A model is named by a tag, an alias, or a path. Tags are ollama-style
`family[:variant]` spellings of catalog aliases, kept in
[`crates/catalog/src/tags.json`](../crates/catalog/src/tags.json):
`qwen3.6` and `qwen3.6:35b` are `qwen36`, `qwen3.6:35b-gguf` is `qwen36-gguf`,
`gemma4:26b-q8` is `gemma4-gguf`. `turbospark show NAME` lists a model's
tags. Aliases keep working everywhere; the peer binaries take aliases only,
and `turbospark` translates a tag before calling them.

### Commands

| Category | Command | Description |
| --- | --- | --- |
| **Run** | `turbospark run <model> [prompt]` | Chat REPL without a prompt; with one, a single templated user turn (`--messages-file` on the engine's stdin). Piped stdin is the prompt. `--raw` encodes the prompt verbatim with no chat template. A catalog model that is not installed is pulled first (asks in a terminal, `--yes` skips). Every `turbospark-check` flag passes through |
| | `turbospark humanize <model> <draft>` | Rewrite a draft with the humanizer model |
| | `turbospark cua --model <m> --task <text> --image <file>` | The next step of a task on a screenshot, as JSON, from a computer-use model. It never carries the step out. See [`SKYCUA.md`](SKYCUA.md) |
| **Models** | `turbospark pull <name>...` | Install text, vision, image or audio models, or `owner/repo[@rev]`. Every name is checked before anything downloads |
| | `turbospark ls` (`list`) | Installed models: size, library, date. `--filter TEXT` |
| | `turbospark search [text]` | The curated catalog, installed rows marked |
| | `turbospark show <name>` | One model; `--verbose` adds revision, sidecars, gates and path |
| | `turbospark rm <name>...` | Delete installs of any kind (asks for the alias unless `--yes`) |
| | `turbospark doctor` | Chip, memory, GPU working set, and the fit ranking `recommend` computes, in user words |
| | `turbospark model <args>` | `turbospark-model` itself: `probe`, `path`, `auth`, `library`, `move`, `pull-image`, `pull-drama3`, `recommend`, `info`, `list` |
| **Server** | `turbospark serve [options]` | `turbospark-server` in the foreground |
| | `turbospark start [options]` | The server as a background daemon (`~/.turbospark/run/server.pid`, log in `~/.turbospark/logs/server.log`), then the status card |
| | `turbospark stop`, `restart [options]` | Stop or restart the daemon. Without options `restart` reuses the old ones, except the API key, which is not recorded: give it again with `--api-key` or `TURBOSPARK_API_KEY` |
| | `turbospark status`, `ps` | The daemon's model, endpoints (OpenAI `/v1`, Anthropic, Ollama `/api`), pid and log. A foreground `serve` is not tracked |
| **Agents** | `turbospark launch <agent> --model <m>` | Start `claude`, `codex`, `opencode`, `grok`, `gemini`, `hermes`, `openclaw` or `dsh` against the local server, starting or restarting the daemon on that model first. `turbospark <model> <agent>` and `turbospark start <agent>` are the same launch |
| **Media** | `turbospark image [generate\|pack] ...` | `turbospark-image`; `generate` is the default |
| | `turbospark music`, `speak`, `clone`, `enhance`, `ocr` | The matching `turbospark-*` binary, arguments unchanged |
| **More** | `turbospark bench [options]` | Benchmark harness. Not in releases: build `turbospark-bench` from source |
| | `turbospark completions <shell>` | Shell completions (`zsh`, `bash`, `fish`, `elvish`, `powershell`) |

Earlier spellings still run: `info` and `recommend` print a one-line note
and run the old view, and `probe`, `path`, `auth`, `list-audio`,
`list-speech` and `pull-audio` pass to `turbospark-model`. `list` is now the
installed list (`ls`); the old catalog table is `turbospark model list`.

### Image generation

```sh
turbospark image generate \
  --model z-image-turbo \
  --prompt "A red rabbit under a moonlit sky" \
  --seed 42 \
  --width 1024 --height 1024 \
  --steps 9 --backend native \
  --output image.png

turbospark image pack \
  --source /path/to/Z-Image-Turbo \
  --output ~/.turbospark/models/image/z-image-turbo.gturbo \
  --model-id Tongyi-MAI/Z-Image-Turbo \
  --model-revision f332072aa78be7aecdf3ee76d5c247082da564a6
```

The image command defaults to 1024-by-1024, batch one, and nine scheduler
steps. Native Metal accepts sides from 512 through 1024 pixels in multiples of
16, with total area capped at 1024-by-1024. Set `--width` and `--height` to
choose another size; `--seed` is optional and is randomized when omitted.
Dimensions and steps are validated before model I/O. Native Metal is the
default on macOS. The explicit `--backend reference` diagnostic path supports
1024-by-1024 only. Quality and hardware qualification remains specific to the
1024-by-1024 case. A completed output is never overwritten, and failed or
cancelled output is not published. Image installs use their own manifest and
image namespace; they are not text model rows and are not opened by
`turbospark-check`. Existing legacy `.image.gturbo` installs remain readable.

Anima Turbo (`anima-turbo-mlx-8bit`) and Qwen-Image 2.1 Turbo
(`qwen-image-2.1-turbo-mlx-mixed-4bit`) are drawn on MLX by a helper inside the
macOS app, so the app must be installed. They take 8 steps, their default.
Qwen-Image needs sides that are multiples of 32. Krea 2 Turbo can be pulled, but
nothing can draw with it yet. See [`docs/ANIMA.md`](ANIMA.md).

`--lora PATH[:STRENGTH]` draws with a LoRA on Anima Turbo, Qwen-Image 2.1 Turbo
or Z-Image Turbo, also through the helper. Repeat it for up to 8. See
[`docs/IMAGE_LORAS.md`](IMAGE_LORAS.md).

### MiniMax Music 3

List and install one of the seven pinned MiniMax Music 3 profiles with
`turbospark-model list-audio` and `turbospark-model pull-audio <alias>`
(the same commands install every other pinned audio model).
MXFP8 is the recommended profile. MXFP4 and NVFP4 are marked experimental.
The generation command accepts caption text and exactly one lyrics source:

```sh
turbospark-music generate \
  --model minimax-music3-mxfp8 \
  --caption "A gentle piano ballad" \
  --lyrics-file lyrics.txt \
  --duration 30 --steps 20 --seed 42 \
  --output song.wav
```

Use `--lyrics "[instrumental]"` for instrumental output. `--wav-format float32`
writes the generated samples without the default 16-bit rounding, and
`--timings` prints per-stage wall time and the real-time factor to stderr. The public request
defaults to 60 seconds, 30 steps, and seed 0. Full-size converted profiles use
`runtime::Music3Runner` on macOS with a Metal device. Packed matrices remain
resident in their checkpoint encoding. Local tiny fixtures exercise the CPU
reference path. Both paths write 44.1 kHz stereo WAV output.

`--flow-uncond-interval N` (default 1) with `--flow-uncond-warmup N` (default
2) re-evaluates the flow unconditional guidance branch only every Nth step and
reuses the last guidance correction in between. Interval 3 cut DiT time by
about 30 percent in an 8 s, 30-step measurement and changes the output; the
default output is unchanged. The measurement and its limits are in the module
README.

Metal execution is implemented; profile-specific quality and real-time
performance qualification remain separate. See the [Music 3 verification
notes](../crates/audio/src/music/minimax_music3/README.md).

### ACE-Step 1.5 Turbo

`ace-step15-turbo` (`turbospark-model pull-audio ace-step15-turbo`) is a second
music family that `turbospark-music generate` runs on Metal, 48 kHz stereo. It
needs `--duration` (up to 600 s) unless `--source` is given, and takes
`--language CODE` (default `en`). The schedule is fixed at 8 steps, so
`--precision`, `--flow-*` and `--steps` other than 8 are refused. The CLI has no flags
for BPM, key, time signature, shift or DCW: it runs shift 3 with DCW on (the
app's Music page and audio sessions take them). The standalone server's
`/v1/audio/generate` route is documented for MiniMax Music 3 only. See the [module README](../crates/audio/src/music/ace_step15/README.md).

`--source <wav>` restyles a song (upstream "cover"): the take follows the
source's melody, rhythm and arrangement under the new caption and lyrics, at the
source's length, so `--duration` is refused. The source is 5.12 to 300 s. Mono
is duplicated, the first two channels are kept, and other rates are resampled to
48 kHz. `--cover-strength S` (0 to 1, default 0.5) is the share of the steps
that follow the source. `--cover-noise-strength S` (0 to 1, default 0) starts
nearer the source's sound and runs fewer steps. Both need `--source`, and
MiniMax Music 3 refuses all three flags.

`--repaint-start S --repaint-end S` with `--source` regenerates that section
and keeps the rest; an end past the song's end extends it (up to 600 s).
`--repaint-strength S` (0 to 1, default 0.5) sets how much of the source the
section's edges keep. `--variation-seed N --variation-strength S` blends a
second seed's noise into `--seed`'s for a close variation.

`--vae ALIAS_OR_DIR` decodes (and encodes `--source`) with another VAE:
`ace-step15-scragvae` (`turbospark-model pull-audio ace-step15-scragvae`, an
MIT community fine-tune) or a folder holding `config.json` and
`diffusion_pytorch_model.safetensors`. It changes how the song sounds, not the
latents. MiniMax Music 3 refuses it.

`--dit ALIAS_OR_DIR` replaces the turbo DiT with `ace-step15-sft`,
`ace-step15-base`, `ace-step15-xl-turbo` or `ace-step15-xl-sft`
(`turbospark-model pull-audio`, MIT) or a folder holding `config.json`,
`silence_latent.pt` and `model.safetensors` (or the XL shards and
`model.safetensors.index.json`). The XL DiTs are stored in f32 (19.95 GB each)
and load as bf16, about 5.2 GB more than the 2B. The DiT's config decides how
it samples. SFT and base (2B or XL) sample with classifier-free guidance, two
DiT forwards a step: `--steps` is 1 to 200 (default 32; upstream's SFT preset
uses 50), `--guidance S` 1 to 15 (default 7, 1 is off), applied at timesteps
`--guidance-start` to `--guidance-end` (0 to 1, default 0 and 1; 1 is the
noisy end), and DCW is off. Turbo and XL turbo run 8 steps and refuse the
guidance flags.

`--planner ALIAS_OR_DIR` plans the song with the 5 Hz LM before the DiT:
`ace-step15-lm-06b` (`turbospark-model pull-audio`, MIT) or a folder holding
`config.json`, `model.safetensors` and `tokenizer.json`. The LM writes 5
audio codes a second from the caption, lyrics, `--duration` and the musical
settings, on the CPU, and the DiT renders the song from them. `--source` and
MiniMax Music 3 refuse it.

`--lora DIR` runs a PEFT LoRA for the DiT beside it, as upstream does: a
folder holding `adapter_config.json` and `adapter_model.safetensors`.
`--lora-strength` (0 to 1, default 1) scales it, 0 being the DiT alone; it
needs `--lora`. Only plain LoRA loads (no DoRA, LoKr, patterns, trained
biases or extra modules), and an adapter named for the other kind of DiT
(turbo against SFT or base, 2B against XL) is refused. MiniMax Music 3 refuses both flags.

```sh
turbospark-music generate \
  --model ace-step15-turbo \
  --source song.wav \
  --caption "Late-night jazz trio with brushed drums" \
  --lyrics-file lyrics.txt \
  --output restyled.wav
```

### Voice cloning

`turbospark-clone speak` clones the voice in a short reference recording and
speaks new English text. `--model` is an installed audio alias or a converted
MegaTTS3 directory (see `crates/audio/tools/convert_megatts3.py`).

```sh
turbospark-clone speak \
  --model ~/models/megatts3 \
  --reference me.wav \
  --text "Hello world, this is a short test." \
  --seed 7 --consent \
  --output cloned.wav
```

The reference can be any WAV (mono or multichannel, any sample rate); at most the
first 28 seconds are used. `--quality fast|balanced|best` picks 8, 16 (the
default) or 32 diffusion steps, and `--steps` sets any count from 1 to 100.
`--p-w` (default 1.4) and `--t-w` (default 3.0) trade intelligibility and
similarity, and `--seed` makes a run repeatable. Output is 24 kHz mono.
`--consent` is required: it states that you have the right to clone this voice,
because the community WavVAE encoder this needs was deliberately withheld by the
model's authors and its origin and license are unverified.

On macOS the diffusion transformer and the WavVAE decoder run on the GPU by
default. `--cpu` runs the portable CPU reference path, which takes minutes for a
few seconds of speech. The same seed draws the same random values on both, and
the audio differs only by rounding.

### Fish Audio Drama 3 speech (`turbospark-speak`)

`turbospark-speak --model MODEL (--text TEXT | --text-file PATH) --output WAV`
speaks with Drama 3 (mono 44.1 kHz, Metal only). `--model` is an installed audio
alias or a directory made by `turbospark-model pull-drama3`. Text is 1 through
32,768 bytes. Delivery cues go inline in the text (for example `[whispers]`);
there is no speed flag.

- `--reference WAV` clones a voice (1 through 30 s, any rate). It needs
  `--reference-text`, the exact words spoken in the recording, and `--consent`.
  Either of `--reference` and `--reference-text` alone is refused.
- `--max-frames N` bounds one chunk's generation (default and most 1024; a
  frame is 46.4 ms).
- `--seed N` repeats a run; without it each run draws a seed. The seed prints
  on stderr before synthesis starts.
  `--temperature` (default 1.0), `--top-p` (0.9) and `--top-k` (30) override
  Fish Audio's sampler recipe.
- `--wav-format pcm16|float32` picks the output encoding.

This command, `turbospark-clone`, `turbospark-music` and `turbospark-enhance`
refuse an output whose folder does not exist, and an output that is the
recording they read, before the model opens.

### Enhancement and separation (`turbospark-enhance`)

`turbospark-enhance --model MODEL --input WAV --output WAV` takes `--task
enhance` (default) or `--task separate`, and `--wav-format pcm16|float32`.
`--background WAV` writes what was removed and must differ from `--output`.
`--speed` is not a flag and is refused as an unknown option. Enhance mixes the
input to mono and writes 48 kHz mono (at most 661 s of input). Separate writes
the vocals as 44.1 kHz stereo, with `--background` holding the instrumental
(about 326 s of stereo input at most). The voice isolator runs on Metal
(`TURBOSPARK_VOICE_ISOLATOR_DEVICE=cpu` keeps it on the CPU); MossFormer2 SE
and Mel-RoFormer run on the CPU.

### oMLX compatibility

TurboSpark provides argument and lifecycle compatibility with oMLX:

```sh
# Managed background server
turbospark start
turbospark stop
turbospark restart
turbospark status

# Serve models with default settings or auto-discovery from a directory
turbospark serve --model-dir ~/models

# Memory guard tier at startup (safe maps to balanced tier)
turbospark serve --model-dir ~/models --memory-guard safe

# Custom memory guard ceiling in GB
turbospark serve --model-dir ~/models --memory-guard-gb 48

# Concurrency control (maps to session slots)
turbospark serve --model-dir ~/models --max-concurrent-requests 16

# Hugging Face mirror endpoint (e.g. for restricted regions)
turbospark serve --model-dir ~/models --hf-endpoint https://hf-mirror.com

# API key authentication
turbospark serve --model-dir ~/models --api-key your-secret-key

# Audio endpoints (STT, TTS, music): see docs/AUDIO_API.md. With no --model
# this is an audio-only server.
turbospark serve --stt-model whisper-base-en --tts-model ~/models/kokoro-82m --api-key your-secret-key

# Extended cache and MCP configuration options
turbospark serve --model-dir ~/models --paged-ssd-cache-dir ~/.omlx/cache --hot-cache-max-size 20% --mcp-config mcp.json
```

### Coding-agent launchers

Launch an external agent CLI pointed at the local TurboSpark server, the way
opencodex points Codex and Claude Code at its proxy: the daemon is started or
restarted for the named model, the launcher waits for `GET /health` to
answer, then the agent is exec'd with stdio inherited and its exit status
propagated. An agent that is not on `PATH` is an error (exit 1), reported
before any server is started.

```sh
# Model-first form: binary, then model, then the agent CLI.
turbospark gemma4 claude
turbospark gemma4 claude -- --continue        # args after -- reach the agent verbatim

# Explicit form (same launch).
turbospark start claude --model gemma4
turbospark start codex --model gemma4 --port 9000

# Print the exact command, env, and endpoint without touching anything.
# A TURBOSPARK_API_KEY from the environment prints as <set from env>.
turbospark start claude --model gemma4 --dry-run

# Connect to whatever the daemon is already serving (no restart).
turbospark start claude
```

Agent flags (`--model`, `--port`, `--dry-run`) are intercepted by the
launcher; everything after `--` reaches the agent untouched, so an
agent-side `--model` stays reachable that way. `--model` takes an install
path or catalog alias and is required when no server is running; when a
daemon IS running and serves a DIFFERENT model, it is restarted on the same
port for the named one (announced, never silent), or on `--port` when that is
given. The old daemon's other options, such as `--max-context`, are not carried
over. A nonexistent install is refused before anything is spawned.

Per-agent wiring:

| Agent | Mechanism |
|---|---|
| `claude` | `--settings` overlay carries `ANTHROPIC_BASE_URL`, gateway model discovery (`CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY`), and the model slots (`ANTHROPIC_MODEL`, the OPUS/SONNET/HAIKU tier defaults, `ANTHROPIC_SMALL_FAST_MODEL`) set to `claude-turbospark-<model-id>`. The credential travels in the child env as `ANTHROPIC_API_KEY`, never in a process argument, and is skipped entirely when your own `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN` is exported (setting both triggers Claude Code's auth-conflict warning) |
| `codex` | `-c` config overrides spell a `[model_providers.turbospark]` table on the command line (`model_provider`, `base_url`, `env_key`, `wire_api="responses"`) plus `-m <model-id>`, so `~/.codex/config.toml` is never written and there is nothing to restore. `TURBOSPARK_API_KEY` rides in the child env. `web_search="disabled"` and `features.multi_agent=false` keep Codex to function tools, the only kind the server accepts. Codex sends its own instructions in the `developer` role, so a model whose chat template refuses that role (the Qwen ChatML one does) answers with an error |
| everything else | `OPENAI_BASE_URL`/`OPENAI_API_KEY` env (the generic OpenAI-compatible pair) |

The codex overrides are read-only with respect to disk: codex parses
`-c key=value` pairs out of argv into an in-memory config tree for that one
invocation (dotted keys create the nested tables; CLI values outrank
`config.toml` for the run), and nothing is persisted -- verified against
`codex-rs`' own `config_override.rs`, whose doc reads "Override a
configuration value that would otherwise be loaded from
`~/.codex/config.toml`". No backup or restoration step is needed, and the
user's own config stays authoritative for every other codex session.
(Codex's own writes to `~/.codex` -- `auth.json`, session history -- are
its normal operation, not this launcher's mutation.) The contrast is
opencodex, which DOES edit the file and therefore carries a journal +
backup + restore mechanism; the `-c` route makes that machinery
unnecessary.

The endpoint is the daemon's port from `~/.turbospark/run/server.meta`
(default 8080). Credentials: `TURBOSPARK_API_KEY` from the environment is
handed to the agent when set; otherwise the placeholder `local` is used,
which a loopback server without `--api-key` accepts (it serves unsecured).
With `--model` and no daemon of its own running, the launcher refuses when
something else already answers `/health` on the port (on a shared machine it
could be another user's process), rather than sending the agent's prompts to
an unverified listener. Stop that listener or pass `--port <free-port>`.

## `turbospark-check`

```sh
turbospark-check --model <path-or-alias> (--prompt TEXT | --messages-file PATH | --chat) [flags...]
```

`--model` takes either an install directory or a `turbospark-model` alias
(an existing directory always wins if both would resolve). Exactly one of
`--prompt`, `--messages-file`, `--chat` selects the mode; giving none, or more
than one, is a parse error.

A valid command line first prints the resolved request (`resolved
invocation:` and its fields) on stdout. `TURBOSPARK_HIDE_RESOLVED_REQUEST=1`
skips it; `turbospark run` and `turbospark humanize` set it, so their output
starts at the answer.

### Mode selection

| Flag | Takes | Meaning |
| --- | --- | --- |
| `--model` | path or alias | required |
| `--prompt` | text | single-turn raw completion, no chat template applied |
| `--messages-file` | path | a JSON array of `{"role": ..., "content": ...}` turns, rendered through the checkpoint's own chat template |
| `--chat` | (none) | interactive REPL, template applied per turn |
| `--system` | text, repeatable | leading system message; `--chat` only, default none |

### Generation

| Flag | Takes | Default | Meaning |
| --- | --- | --- | --- |
| `--max-new` | positive integer | `1024` | generated-token limit |
| `--max-context` | positive integer, or `auto` | `auto` | context window; `auto` resolves to the checkpoint's own trained context, capped by what memory holds, and `4096` when the install declares none |
| `--load-guard` | `off\|relaxed\|balanced\|strict`, or a size in bytes | `relaxed` | how much of the machine a session may commit. A size is an absolute ceiling on what the engine ALLOCATES (expert cache + KV), never on the install's size. `relaxed` is what shipped before this flag and what every published memory figure was measured under; see `docs/LOAD_GUARD.md` |
| `--min-auto-context` | non-negative integer | `0` | refuse to open when `--max-context auto` resolves below this. Says nothing about an explicit `--max-context`: a caller naming a number has decided how to spend their own machine |
| `--temperature` | float | `0.2` | sampling temperature; `0.0` is greedy |
| `--top-k` | integer, `0`-`256` | `64` | rank-based candidate count, `0` disables |
| `--top-p` | float, `(0, 1]` | `0.95` | cumulative-probability threshold |
| `--repetition-penalty` | float `> 0` | `1.0` | repetition penalty factor |
| `--seed` | non-negative integer | unset | determinism seed |
| `--stop` | text, repeatable | none | extra stop string, in addition to the tokenizer's own stop set |
| `--reasoning` | `off\|low\|medium\|high\|xhigh` | `off` | asks the checkpoint's own chat template to think first; the accepted set is the checkpoint's, not this CLI's -- an unsupported level is refused by name |

### Performance and memory

| Flag | Takes | Default | Meaning |
| --- | --- | --- | --- |
| `--image` | path, repeatable | none | image to include; all of them land in ONE turn unless `--image-batch` |
| `--image-batch` | flag | off | run the prompt once per `--image` instead of once with all of them |
| `--vision-sidecar` | path, or `auto` | none | attach a standalone vision-tower sidecar install to a text-only trunk. A run with images, from `--image` or from a `--messages-file`, takes `auto` when the flag is absent. `auto` resolves one from the installed store by the trunk's own family and hidden size after the trunk opens: the trunk's own tower wins, zero installed towers runs text-only with the reason on stderr, and two candidate towers REFUSE the open because the revision pin is load-bearing; see [`docs/VISION.md`](VISION.md) |
| `--rdadvise` | `off\|normal\|aggressive` | `off` | read-ahead hint mode for streamed expert reads (macOS) |
| `--expert-cache-slots` | `8\|16\|24\|32\|48\|64\|96\|128\|192\|256`, or `auto` | `auto` | routed-expert slot cache size; `auto` takes the largest value a quarter of free memory covers and never resolves below `16`; on `mistral_large5` it stops at `32` |
| `--expert-residency` | `auto\|streamed\|mapped\|resident` | `auto` | routed-expert storage; `auto` selects mapped only when the minimum streamed cache cannot fit the measured headroom, and resident (every expert in GPU memory, routed on the GPU; Inkling 2 and Qwen 3.6) when the resident weights, the expert table and a 9 GiB reserve fit Metal's working set; on Qwen 3.6 also only when memory held by other processes at open leaves 5 GiB beyond what resident wires, and never with a DFlash2 drafter attached |
| `--prefill-chunk` | `32\|64\|128\|256\|512\|1024\|2048\|4096`, or `auto` | `128` | prompt-processing chunk size; drives chunked prefill for supported families (Gemma 4, dense Llama/Mistral) and falls back to sequential prefill for others; on Mistral 5 the default means 1,024; `TURBOSPARK_PREFILL_CHUNK` environment variable overrides when set |
| `--power-profile` | `performance\|balanced\|efficiency` | `performance` (or `efficiency` under Low Power Mode) | decode rate governance |
| `--max-tokens-per-sec` | float `> 0` | uncapped (or the efficiency profile's reading speed) | hard decode rate cap; while a cap, or the `balanced` or `efficiency` profile, is active, speculative decoding is off and the startup line says so |
| `--kv-bits` | `off\|2\|3\|3.5\|4\|6` | `off` | TurboQuant KV-cache quantization width; `3.5` splits K3/V4. An unsupported `head_dim` or an install this decode flow does not carry the codec for REFUSES at open by name rather than silently running FP16; see [`docs/TRUBOQUANT.md`](TRUBOQUANT.md) |

### Speculative decoding

| Flag | Takes | Default | Meaning |
| --- | --- | --- | --- |
| `--speculative` | `off\|auto`, or a block size `1`-`15` | `auto` | a named block size FAILS at open if the install cannot serve it; acceptance is exact only at `--temperature 0` |
| `--speculative-drafter` | `auto\|mtp\|dflash` | `auto` | which drafter `--speculative` drives; `auto` enables an MTP head but only REPORTS a DFlash one (DFlash measures 0.88x on prose -- name it explicitly to actually run it; see [`docs/MTP.md`](MTP.md) and [`docs/DFLASH2.md`](DFLASH2.md)) |

qwen4_exp (`qwen4-35b-a3b-q4kxl-mtp`, or any install with a grafted head)
drafts by default since 2026-12-09, by user decision: `auto` opens the head at
block 2 with the matrix-unit verify, which is KL-bounded rather than lossless
(the startup line says `matrix-unit verify`). `TURBOSPARK_QWEN4_VERIFY_MMA=0`
gives the exact verify, and `--speculative off` (`speculation` `"off"` on the
C ABI and `turbospark-server`) gives plain decode. When the open cannot serve
the head (a vision tower, expert residency other than streamed, or no room for
it beside the window) `auto` opens plain and reports why. A named block
(`--speculative 1` to `3`, the gated widths) on an install without a head,
with a vision tower attached, or with expert residency other than streamed is
refused by name. Install the head with `turbospark-model pull
qwen4-35b-a3b-q4kxl-mtp --reuse-trunk-from qwen4-35b-a3b-q4kxl` (fetches only
the head GGUF) or `turbospark-model graft-mtp <INSTALL> <HEAD.gguf> --out
<DIR>`. See `docs/QWEN4_EXP.md` for the quality and speed evidence.

### Steering (obliteration)

Six flags, all requiring `--steering` itself; see the dedicated
[Steering (obliteration)](#steering-obliteration) section below for the full
picture. `--steering` and the three per-vector knobs among these are
REPEATABLE, paired positionally: the i-th `--steering-mode`/`--steering-scale`/
`--steering-layers` configures the i-th `--steering` vector. A knob list
shorter than the vector list extends by its last value, so one scale steers
every vector; more knob values than vectors is a parse error.

| Flag | Takes | Default |
| --- | --- | --- |
| `--steering` | path to a `.gguf` control vector; repeatable | none (off) |
| `--steering-mode` | `ablate\|add\|clamp\|renorm`; repeatable | `ablate`, or whatever the file declares |
| `--steering-scale` | float; repeatable | `1.0` |
| `--steering-layers` | `START:END`; repeatable | every layer the vector covers |
| `--steering-target` | float | `0.0` |
| `--steering-gate` | float | `0.0` |

### Misc

| Flag | Meaning |
| --- | --- |
| `--quiet` | suppress incidental output |
| `--help` | print usage and exit |
| `--version` | print the version and exit |

### Exit status

| Status | Meaning |
| --- | --- |
| `0` | the command line was valid and, on macOS, the requested generation ran to the end; also `--help`, `--version`, and any valid command line on a non-macOS host (generation is skipped there) |
| `1` | the command line was valid but the generation was refused or failed: a missing model or tokenizer, an unsupported install, a bad `--messages-file`, a refused flag combination, or a failed decode |
| `2` | the command line did not parse |

A turn that fails inside an interactive `--chat` session is reported and the
session continues, so it does not change the status. A failure to open the
model, or to read stdin, does.

### Examples

```sh
# Raw prompt. Babbles on an instruction-tuned model -- there is no chat
# template applied here, which is the point of --messages-file below.
turbospark-check --model ~/models/gemma4.gturbo --prompt "hi"
```

```sh
# A rendered conversation. printf writes the file inline; a real caller
# would generate this JSON programmatically.
printf '[{"role":"user","content":"Explain how coastal wetlands reduce flood damage."}]' > /tmp/p.json
turbospark-check --model ~/models/gemma4.gturbo --messages-file /tmp/p.json \
  --max-new 400 --seed 1 --temperature 0.0001 --top-k 1
```

```sh
# Interactive chat.
turbospark-check --model ~/models/gemma4.gturbo --chat
```

### Images

`--image` is repeatable and every path lands in ONE turn, prepended to the
last user message -- which is where the reference processor puts them, so the
rendered prompt matches what mlx-vlm builds for the same request.

```sh
printf '[{"role":"user","content":"Transcribe the text in this image."}]' > /tmp/p.json
turbospark-check --model ~/models/qwen38-27b-vision.gturbo --messages-file /tmp/p.json \
  --image page.png --max-new 200 --temperature 0.0001 --top-k 1
```

`--image-batch` runs the prompt once PER image instead, over ONE open runner:
the bulk-OCR shape. The tower's scratch is allocated and dropped per page, so
peak memory is flat in the page count rather than growing with it.

```sh
turbospark-check --model ~/models/qwen38-27b-vision.gturbo --messages-file /tmp/p.json \
  --image p1.png --image p2.png --image p3.png --image-batch --max-new 200
```

A `--messages-file` can place images itself, which is what a multi-turn
conversation needs. The shape is HF's content-part list plus a `path`, since
nothing else in this JSON could name a file:

```json
[{"role": "user", "content": [
  {"type": "image", "path": "page.png"},
  {"type": "text",  "text": "Transcribe the text in this image."}
]}]
```

Seven things this refuses rather than guessing at:

- **`--prompt` with `--image`.** That mode encodes verbatim with no template,
  so there is no marker run for the image to land in. Use `--messages-file`.
- **`--chat` with `--image`.** The REPL builds text-only turns, so the path
  would never reach the model. Refused before any model is opened. Use
  `--messages-file`.
- **`--humanize-file` with `--image`.** The rewrite is text only. Refused at
  parse time.
- **`--image-batch` without `--image`**, in any mode: there is nothing to run
  once per. Refused at parse time.
- **`--image` alongside a file that already carries image parts.** The file
  says where each image goes and the flag does not, so the pairing between a
  path and a marker run would be ambiguous.
- **`--image-batch` with a file that carries image parts**, for the same
  reason: which of the file's own parts would each page keep?
- **An install with no vision tower.** Named at the point the images are
  attached rather than ignored.

The install must carry its `preprocessor_config.json`: the pixel budget is
read from the checkpoint and has no safe default (`crates/vision-io` Gotcha
6). An install missing it is refused by name.

A text-only trunk can still take images through a standalone tower:
`--vision-sidecar` attaches an `<alias>.gturbo-vision` install beside it
(the format and its gates are [`docs/VISION.md`](VISION.md)'s sidecar
section), and `--vision-sidecar auto` resolves one from the installed store
by family and hidden size when you would rather not name the path.

## `turbospark-model`

```sh
turbospark-model <command> [flags...]
```

| Command | Args | Flags | What it does |
| --- | --- | --- | --- |
| `list` | none | `--filter TEXT` | prints every curated catalog row, marks installed ones, then an `installed:` table of every install with its kind, its library (`This Mac`, a library's name, or `custom location`), and whether it is `available`, `not connected`, or `missing`; `--filter` narrows both |
| `list-speech` | none | none | prints bundled speech models (Whisper entries and Qwen3-ASR) for Speech-to-Text |
| `list-audio` | none | none | prints every pinned audio model (speech, TTS, diarization, music) with its size, where it runs (`rust`, `app only`, `no runner`), whether it is installed, and the `--accept` ids its terms need |
| `info` | `<alias>` | none | prints one catalog row in full, including its gate targets |
| `probe` | `<repo>[@rev]` | `--file NAME.gguf`, `--sidecar-repo REPO[@rev]` | reads a Hugging Face repo's headers only, no download; reports whether this engine would run it |
| `recommend` | none | `--context N`, `--budget BYTES`, `--load-guard TIER`, `--probe`, `--discover [N]` | ranks models by whether they fit this machine and how much is known about them; `--load-guard` MUST match what the session will open with, since the ranking and the loader's refusal share one memory budget; `--budget` accepts bare bytes or suffixes (`36G`, `36GB`, `36GiB`); `--context` defaults to `4096`; `--probe` reads every curated row's header for exact numbers, `--discover` also ranks the N most-downloaded GGUF repos on Hugging Face (default `20`) through the same probe |
| `pull` | `<alias>`, or `--repo REPO[@rev] --alias NAME` | `--out DIR`, `--library NAME`, `--file NAME.gguf`, `--sidecar-repo REPO[@rev]`, `--quantize 2\|4\|8`, `--reuse-trunk-from ALIAS`, `--force` | installs a curated model, or any repository the probe accepts; `--quantize` quantizes an unquantized (BF16/FP16) `--repo` checkpoint on install to that MLX affine width (default 4, refused on an already-quantized checkpoint); `--reuse-trunk-from` reads an installed alias's trunk off disk for a row that names an mtp source (refused unless repo and revision match); `--out` overrides install destination and is refused when `DIR` holds files TurboSpark did not write (an install can replace the folder whole); `--library` installs into a [model library](#model-libraries) instead (not with `--out`); `--force` installs past a probe refusal |
| `pull-local` | `<PATH> --alias NAME` | `--tokenizer-from DIR`, `--out DIR`, `--library NAME` | installs Inkling 2 Mini from files on disk: a LookAtMyQuant release folder or an Inkling 2 GGUF. A GGUF carries no tokenizer, so it needs `--tokenizer-from`, a folder holding `tokenizer.json` (an HF install, or a download of `thinkingmachines/Inkling-2-Mini`). `pull --repo` of such a repository downloads the files whole and runs the same intake, taking the tokenizer from `thinkingmachines/Inkling-2-Mini` unless `--sidecar-repo` names another. See [`docs/LAMQ.md`](LAMQ.md) |
| `pull-audio` | `<alias>` | `--accept ID` (repeatable), `--library NAME` | installs one pinned audio model into `<root>/models/audio/<alias>.gturbo`, the place the app reads, or into a [model library](#model-libraries) with `--library`. A model with terms prints them and refuses until each id is passed with `--accept`. Rows marked `app only` (FluidAudio Core ML) install here but run only in the TurboSpark app. `fish-drama3-4bit` converts on install: use `pull-drama3` |
| `pull-image` | `--alias NAME`, or `--repo REPO[@rev]` | `--source DIR`, `--model-id ID`, `--model-revision REV`, `--library NAME` | downloads and installs a pinned image model export; an interrupted download into This Mac or `--out` resumes when the same command runs again |
| `pull-drama3` | none | `--out DIR`, `--accept-fish-license` | converts Fish Audio Drama 3 into `DIR` from its pinned MLX checkpoint. Needs about 25 GiB free and tens of minutes. See [`docs/FISH_DRAMA3.md`](FISH_DRAMA3.md) |
| `pull-vision` | `<alias>`, or `--repo REPO[@rev] --alias NAME` | `--file NAME.gguf`, `--library NAME` | installs a curated or custom vision-tower sidecar |
| `path` | `<alias>` | none | prints the install directory, text or audio alias (fails loudly if not installed) |
| `rm` | `<alias>` | `--yes` / `-y` | deletes a text or audio install, on This Mac or in a connected [model library](#model-libraries); without `--yes`, prompts for the alias name to confirm. An install whose folder is already gone loses only its record. Audio rows go through the catalog's ownership-checked delete |
| `auth` | none | `--clear`, `--status`, `--set` | inspects, saves, or clears Hugging Face credentials in `~/.turbospark/hf_token`; `--set` reads from a non-echoing prompt when interactive, or from stdin when piped |
| `library list` | none | none | lists This Mac and every model library, with its location, status, and model count |
| `library add` | `<PATH>` | `--name NAME` | adds a folder on a directly connected drive as a library, or adopts the library already there with its models |
| `library remove` | `<NAME>` | `--yes` / `-y` | stops listing a library and its models; no file is touched; without `--yes`, prompts for the name to confirm |
| `library default` | `<NAME>` | none | makes a library the destination of new downloads |
| `move` | `<alias>` | `--to LIBRARY`, `--kind KIND` | moves an install to another library: copy, verify the copy, then delete the original |

Global options: `--help` / `-h` / `help`, `--version` / `-V` / `version`. For gated repositories, set `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`; credentials are never accepted in command-line arguments.

Flags not accepted by the given command are rejected rather than silently ignored.

### Model libraries

A model library is a folder that holds installs. `This Mac` (the `models`
folder in `TURBOSPARK_HOME`, `~/.turbospark` by default) is always the first
library, and the others are folders on directly connected external drives. The
list of libraries is `libraries.json` in `TURBOSPARK_HOME`. Each drive's folder
carries its own `library.json` marker, so a library's models are found again on
another Mac or after the drive is renamed.

```sh
turbospark-model library list
turbospark-model library add /Volumes/T7 --name Fast
turbospark-model library default Fast
turbospark-model pull qwen3vl-4b --library Fast
turbospark-model move qwen3vl-4b --to "This Mac"
turbospark-model library remove Fast
```

A streamed MoE install reads the experts it has not cached from its drive on
every token, so an external drive sets its decode speed. Qwen3.8-Flash-Next
REAP-288 decoded about 75% slower from a Samsung T7 over USB than from an M4
Max's internal SSD ([`QWEN4_EXP.md`](QWEN4_EXP.md#running-from-an-external-drive-2026-10-31)).

`<NAME>`, `--library`, and `--to` take a library's name (case-insensitive) or
its id. Two libraries can share a name, because an adopted library keeps the
name its drive gives it. A name that matches several is refused with their ids
so you can pick one. `move --to` also takes `This Mac` or `internal` for the
internal library, even beside a drive library that took the same name.

**`library list`** prints `NAME`, `LOCATION`, `STATUS`, and `MODELS`, This Mac
first. `(default)` marks the library new downloads go to. `STATUS` is
`connected`, or `not connected, last seen <date>` with the location where the
drive was last seen. A listing never fails over bookkeeping: a list that could
not be parsed is set aside and a warning on stderr names where, and a failed
last-seen write is a warning too.

**`library add <PATH> [--name NAME]`** takes the folder `PATH` itself when it
holds a library marker, else its `TurboSpark` child when that holds one, else
`PATH` when it is named `TurboSpark`, else it creates a `TurboSpark` child. The
top of a volume is never the root. Adding a folder that already holds a library
adopts it with its models and lists it under the name on its marker, or under
`--name` when given. A new library is named after its drive unless `--name` is
given. Models whose alias another library already has are not listed, and the
command prints them. Adding a library that is already listed says so and
changes nothing. A location is refused, with one sentence naming the rule it
broke, when it:

- is on the same disk as This Mac, or overlaps the TurboSpark home folder
- is on a network share
- is on a filesystem that cannot hold a file of 4 GiB or larger (FAT32, which macOS reports as `msdos`)
- is on a read-only drive
- is not an existing folder, or is on a drive TurboSpark cannot identify
- overlaps a library that is already listed

**`library remove <NAME> [--yes]`** stops listing the library and its models.
It never deletes or changes a file on the drive, and adding the folder again
lists its models again. This Mac cannot be removed. Removing the default
library makes This Mac the default again.

**`library default <NAME>`** makes the library the destination of new downloads.
This Mac is the default until you choose another.

**`--library NAME`** on `pull`, `pull-vision`, `pull-image`, and `pull-audio`
installs into that library. Without it, a pull goes to the default library. The
destination is settled before any network request, so a library that is not
connected, is read-only, or already holds an install of that alias fails
before anything downloads. A library you named is never swapped for another.
When the default library is the one that is not connected, the pull installs
into This Mac instead and prints a `note:` naming the library. `--library` and
`--out` each name a destination, so together they are a usage error (exit `2`).

**`move <ALIAS> --to <LIBRARY> [--kind KIND]`** moves one install to another
library, This Mac included. It copies, verifies the copy, records the new
location, and only then deletes the original, so a failure or a Ctrl-C before
the record leaves the original in place. It refuses before copying when the
destination lacks the free space, and when either library is not connected.
`--kind` is `text`, `vision`, `audio`, or `image`, and is needed only when the
alias names installs of more than one kind. Embedding and OCR models stay on
This Mac and cannot be moved. The command has no view of other processes:
do not run an install, or load the model, in another process while it moves.
A leftover original that could not be deleted is a warning that names it, and
the exit status is still `0` because the install is in its destination.

Flags a command does not take are rejected (exit `2`), so `library add` with
`--yes` fails rather than ignoring it. Refusals and failed operations exit `1`.

`turbospark pull --library NAME` installs into a library, and `turbospark
ls` shows each install's library. `library` and `move` are reached as
`turbospark model library ...` and `turbospark model move ...`.

See [`docs/MODELS.md`](MODELS.md) for the catalog itself, and what it takes
to add a row.

## `turbospark-server`

```sh
turbospark-server --model <path-or-alias>... [flags...]
turbospark-server <tokenizer-dir> [port]   # legacy scripted mode, see below
```

Serves OpenAI `/v1/chat/completions`, OpenAI's legacy raw-prompt
`/v1/completions`, OpenAI's `/v1/responses`, Anthropic `/v1/messages` and
`/v1/messages/count_tokens` (no generation, just the prefill token count),
`/v1/models`, audio endpoints (`/v1/audio/{transcriptions,speech,generate,jobs,models}`), and `GET /health` from one open install, one request at a
time (one runner per process). `/health` takes no lock and answers even
while a generation is in flight. `/v1/responses` is stateless: it refuses
`previous_response_id` rather than faking continuity across requests.
A chat or `/v1/responses` request with `n` above 1, or with a strict `json_schema` response format, is refused with a 400 rather than answered with one choice or unconstrained text.

For Claude Code gateway discovery, each generative backend appears twice in
`GET /v1/models`: its canonical install id and the deterministic
`claude-turbospark-<canonical-id>` alias. The alias selects that exact backend
on a multi-model server, while the canonical id remains the one shown by the
FFI server-info surface. A `HEAD /api/hello` from Claude Code is only a
best-effort connection-warming probe; this server intentionally leaves it
unimplemented and uses `GET /health` for liveness.

| Flag | Takes | Default | Meaning |
| --- | --- | --- | --- |
| `--model` | path or alias, repeatable | optional | attach one or more generation installs; exact ids and aliases route requests to the matching install. A single model keeps the legacy unknown-name fallback |
| `--stt-model` | path or alias, repeatable | none | attach one or more Speech-to-Text installs (Whisper, Qwen3-ASR, or Parakeet Ultra or Redux on Core ML, macOS 15+); enables `POST /v1/audio/transcriptions` and WebSocket realtime transcription. With no `--model`, runs an audio-only server |
| `--tts-model` | path or alias, repeatable | none | attach Text-to-Speech install (Kokoro, MegaTTS3, OmniVoice, or Fish Audio Drama 3); enables `POST /v1/audio/speech` |
| `--music-model` | path or alias, repeatable | none | attach MiniMax Music 3 install; enables `POST /v1/audio/generate` (macOS and Metal only) |
| `--model-dir` | path | none | directory containing `.gturbo` models; enables auto-discovery (omlx compatibility) |
| `--port` | u16 | `8080` | listen port |
| `--max-context` | integer, or `auto` | `auto` | same semantics as `turbospark-check`'s |
| `--load-guard` | `off\|relaxed\|balanced\|strict`, or a size | `relaxed` | same as `turbospark-check`'s, resolved once at startup |
| `--memory-guard` | `safe\|balanced\|strict\|relaxed\|off` | unset | alias for `--load-guard`; `safe` maps to `balanced` (omlx compatibility) |
| `--memory-guard-gb` | integer | unset | set custom memory guard ceiling in gigabytes (omlx compatibility) |
| `--min-auto-context` | non-negative integer | `0` | same as `turbospark-check`'s |
| `--expert-cache-slots` | `8\|16\|24\|32\|48\|64\|96\|128\|192\|256`, or `auto` | `auto` | same semantics as `turbospark-check`'s; the server (`crates/server/src/args.rs`) and the Swift ABI accept the full set `foundation::ALLOWED_CACHE_SLOTS` |
| `--pool-size` | positive integer | `1` | how many independent runners to open of `--model`'s ONE install; N > 1 serves N concurrent generations behind one public id, routed to the least-busy member. Each member pays the load guard on its own, so one that does not fit refuses at startup |
| `--session-slots` | positive integer | `1` | concurrent conversation KV states maintained in pool |
| `--max-concurrent-requests` | positive integer | `1` | alias for `--session-slots` (omlx compatibility) |
| `--max-queued` | integer, `0` = no limit | `64` | requests allowed to wait behind the active generation per runner, or behind the running batches of an embedding model; past it a request gets 429 with `Retry-After: 2` instead of queueing |
| `--hf-endpoint` | url | unset, `$HF_ENDPOINT` | Hugging Face mirror endpoint (e.g. `https://hf-mirror.com`) |
| `--paged-ssd-cache-dir` | path | none | tiered KV SSD cache directory hint (omlx compatibility) |
| `--hot-cache-max-size` | string | none | in-memory hot cache size hint, e.g. `20%` (omlx compatibility) |
| `--mcp-config` | path | none | MCP tools configuration file path (omlx compatibility) |
| `--bind` | `loopback\|tailnet` | `loopback` | `tailnet` binds this machine's Tailscale IPv4 address and requires `--api-key` or `$TURBOSPARK_API_KEY`; there is no TLS |
| `--api-key` | string | unset, `$TURBOSPARK_API_KEY` | require this key, as `x-api-key: <key>` or `Authorization: Bearer <key>`, on every route except `GET /health`; see [Bearer/x-api-key auth](#bearerx-api-key-auth) |
| `--power-profile` | `performance\|balanced\|efficiency` | unset | same as `turbospark-check`'s |
| `--max-tokens-per-sec` | float `> 0` | uncapped | same as `turbospark-check`'s; while a cap, or the `balanced` or `efficiency` profile, is active, speculative decoding is off and the startup line says so |
| `--speculative` | `off\|auto`, or `1`-`15` | `auto` | resolved ONCE at process open, not per request; acceptance is exact only at temperature 0, so a request sampled above that falls back to sequential decode silently |
| `--speculative-drafter` | `auto\|mtp\|dflash` | `auto` | same as `turbospark-check`'s |
| `--kv-bits` | `off\|2\|3\|3.5\|4\|6` | `off` | same as `turbospark-check`'s, resolved once at open for every request the process serves |
| `--guardrails` | `on\|off` | `on` | tool-call rescue, argument validation, one retry (see [`docs/FORGE_GUARDRAILS.md`](FORGE_GUARDRAILS.md)); a request carrying `tools` is BUFFERED rather than streamed while this is on, since a verdict needs the whole turn -- a request without tools streams exactly as it always did |
| `--cua` | `on\|off` | `off` | serve a computer-use install's `/v1/cua/act` and `/v1/cua/info`; needs exactly one `--model`. See [`SKYCUA.md`](SKYCUA.md) |
| `--prefix-reuse` | `on\|off` | `off` | reuse matching KV state from the preceding request; opt in only when every request belongs to one trusted client, because the process-wide cache is not partitioned by API key or client and prefix matches affect response timing |
| `--reasoning` | `off\|low\|medium\|high\|xhigh` | `off` | default reasoning effort when a request omits `reasoning_effort` |
| `--system` | text, repeatable | none | default system prompt for requests that carry no `system` or `developer` message of their own. Repeats join with a newline. THE CALLER WINS: a request that sends its own is left exactly as it arrived, so the two can never produce two system turns (which three of the five fallback renderers refuse outright). Applied at the one point every wire format funnels through, so it reaches `/v1/chat/completions`, `/v1/messages`, `/v1/responses` and `/api/chat` alike, and is counted by `/v1/messages/count_tokens`. `/v1/completions` renders no chat template and is unaffected |
| `--system-file` | path | none | the same prompt read from a file, for one too long to sit on a command line. Mutually exclusive with `--system`; an empty file is refused rather than read as "no default" |
| `--steering` | path to `.gguf` | none | see [Steering (obliteration)](#steering-obliteration) |
| `--steering-mode` | `ablate\|add\|clamp\|renorm` | `ablate`, or the file's own | as above |
| `--steering-scale` | float | `1.0` | as above |
| `--steering-layers` | `START:END` | every layer the vector covers | as above |
| `--steering-target` | float | `0.0` | as above |
| `--steering-gate` | float | `0.0` | as above |
| `--help` / `-h`, `--version` / `-V` | -- | -- | -- |

**Not present on the server:** `--prefill-chunk`, `--rdadvise`, and `--quiet`
(chunked prefill, streaming read-ahead hint, and quiet mode have no server-side
flags). Per-turn generation parameters (`--temperature`, `--top-k`, `--top-p`,
`--max-new`, `--stop`, `--seed`) are not server CLI flags --
they are received per-request on the OpenAI and Anthropic wire protocols rather
than pinned for the process, unlike `--steering`, `--speculative` and `--reasoning` which are
resolved once at open and configure defaults/capabilities for requests the process serves.

The legacy positional form (`turbospark-server <tokenizer-dir> [port]`) runs
the portable scripted backend against canned completions rather than a real
install, and always binds loopback regardless of `--bind`, unauthenticated
regardless of `--api-key` -- neither flag exists in that mode's `ModelArgs`.

```sh
turbospark-server --model ~/models/gemma4.gturbo
turbospark-server --model gemma4 --bind tailnet --port 8080
turbospark-server --model gemma4 --guardrails off
```

### Bearer/x-api-key auth

`--api-key KEY` (or `$TURBOSPARK_API_KEY`, checked when the flag is absent so
the key never appears in `ps`) requires that key on every route except
`GET /health`, as either `x-api-key: KEY` (what Anthropic-native clients,
including Claude Code, send) or `Authorization: Bearer KEY`. A missing or
wrong key gets a 401 with an OpenAI-shaped error body. `--model` mode only;
the legacy scripted mode has no `--api-key`.

`--bind tailnet` refuses to start unless `--api-key KEY` or a non-empty
`$TURBOSPARK_API_KEY` supplies an application credential. The credential is
required in addition to Tailnet ACL reachability. Loopback mode keeps
authentication optional for compatibility with local-only deployments.

```sh
TURBOSPARK_API_KEY=sk-... turbospark-server --model gemma4 --bind tailnet
curl -H 'x-api-key: sk-...' http://100.x.y.z:8080/v1/models
```

## `turbospark-bench`

```sh
turbospark-bench <tokenizer-dir> [--real]
turbospark-bench --model <install-dir> [flags...]
```

Harness for measuring throughput tok/s, split prefill/decode latencies, and
peak `phys_footprint` memory usage under the frozen community benchmark protocol.
See [`docs/BENCHMARKING.md`](BENCHMARKING.md) for background and baseline numbers.

### Modes

- **Scripted mode**: `turbospark-bench <tokenizer-dir>` (portable, runs on Linux;
  measures loop and tokenizer overhead with canned logit replay).
- **Synthetic real mode**: `turbospark-bench <tokenizer-dir> --real` (macOS;
  builds a tiny temporary synthetic model to exercise real GPU forward dispatch).
- **Real model mode**: `turbospark-bench --model <install-dir> [flags...]` (macOS;
  runs the full benchmark protocol against a `.gturbo` install).

### Real model flags

| Flag | Takes | Default | Meaning |
| --- | --- | --- | --- |
| `--model` | path | required | path to `.gturbo` install directory |
| `--case` | case ID | all 3 cases | restrict run to one protocol case (`short-explanation`, `medium-review`, `long-synthesis`) |
| `--expert-cache-slots` | `8\|16\|24\|32\|48\|64\|96\|128\|192\|256` | `16` | routed-expert slot cache size per layer |
| `--power-profile` | `performance\|balanced\|efficiency` | `performance` | power governance mode (explicitly defaults to `performance` rather than LPM state) |
| `--max-tokens-per-sec` | float `> 0` | uncapped | decode rate cap |
| `--speculative` | `off\|auto`, or block size `> 0` | `off` | speculative decoding (defaults off to preserve sampled protocol numbers) |
| `--speculative-drafter` | `auto\|mtp\|dflash` | `auto` | drafter to drive under `--speculative` |
| `--shaping` | `protocol\|greedy` | `protocol` | `protocol` uses the protocol's fixed temperature/top-k/top-p; `greedy` samples argmax |
| `--kv-bits` | `off\|2\|3\|3.5\|4\|6` | `off` | TurboQuant KV-cache quantization width; OFF BY DEFAULT so every frozen memory-oracle and quality-gate row in this crate stays valid without the flag (see `crates/bench/AGENTS.md` and AGENTS.md Gotcha 35) |

```sh
# Run full protocol benchmark against Gemma 4
cargo run --release -p turbospark-bench --bin turbospark-bench -- --model ~/models/gemma4.gturbo

# Run single protocol case
cargo run --release -p turbospark-bench --bin turbospark-bench -- --model ~/models/gemma4.gturbo --case short-explanation
```

## Steering (obliteration)

`--steering` applies a runtime, reversible edit to the residual stream --
no weight byte in the install is ever touched, and the edit can be switched
on and off between generations in the same process. Both `turbospark-check`
and `turbospark-server` take the identical six flags. This section covers
what you need to actually drive it from the CLI; for the full measurement
record, every refuted hypothesis, and the reasoning behind each default, see
[`docs/OBLITERATION.md`](OBLITERATION.md) -- that page is a working research
log, this one is the quick reference.

### The four modes

Writing `c = d . x` for the raw dot product of the direction with the
residual stream and `c_hat = c / ||d||` for the coefficient along the unit
direction:

| `--steering-mode` | operation | what it's for |
| --- | --- | --- |
| `ablate` (default) | `x -= alpha * c_hat * d_hat` | remove a behavior; equals the classic weight-orthogonalization edit at `alpha=1` |
| `add` | `x += alpha * d` | push toward (positive scale) or away from (negative scale) a concept; the llama.cpp control-vector / ActAdd form |
| `clamp` | `x += (target - c_hat) * d_hat` | pin the coefficient to a fixed value (feature clamping) |
| `renorm` | `ablate`, then rescale the row back to its original norm | `ablate` without the norm collapse that causes full-strength ablation to destroy fluency |

### The six flags

| Flag | Takes | Default | Notes |
| --- | --- | --- | --- |
| `--steering` | path to a `.gguf` control vector (llama.cpp layout); repeatable | none (off) | every flag below is a parse error without this one |
| `--steering-mode` | `ablate\|add\|clamp\|renorm`; repeatable | `ablate`, or whatever the file declares | per vector |
| `--steering-scale` | float; repeatable | `1.0` | `0.0` is the exact identity in every mode; large values on `add`/`clamp` can overflow the FP16 residual stream; per vector |
| `--steering-layers` | `START:END`, inclusive, 0-based; repeatable | every layer the vector covers | per vector |
| `--steering-target` | float | `0.0` | the coefficient `clamp` pins to; shared by every vector |
| `--steering-gate` | float | `0.0` (always fires) | only steer where the direction's own coefficient reaches this magnitude |

### Several vectors at once

`--steering` is repeatable, and each vector carries its own mode, scale and
layer band, paired by position:

```sh
turbospark-check --model ~/models/gptoss-20b.gturbo \
  --messages-file /tmp/p.json \
  --steering /tmp/steer/ocean.gguf  --steering-scale 0.4 --steering-layers 20:30 \
  --steering /tmp/steer/register.gguf --steering-scale 0.8 --steering-layers 40:50
```

Rules, in one place (`invocation::steering_knob` is the definition, and the
server resolves the same command line through the same rule):

- Vectors apply IN the order given. At each steered layer, vector 0's
  dispatch edits the row, then vector 1's dispatch reads that edited row --
  composition is sequential by construction, and each vector's reported
  coefficient is measured against the stream the previous vector left.
- Per-vector usable strengths differ (that is the page's central measured
  fact), which is why alpha and mode are per-vector while `--steering-target`
  and `--steering-gate` stay shared.
- A knob list shorter than the vector list extends by its LAST value
  (`--steering a --steering b --steering-scale 0.4` steers both at 0.4 --
  also exactly what every pre-multi-vector invocation resolves to).
- More knob values than vectors is refused: the extras can never reach a
  vector, so they are a typo, not a configuration.
- A zero-alpha vector is the exact identity, which makes it the plumbing
  probe: N dispatches where one is a no-op must be bit-identical to N-1.

### Choosing how to steer

Three independent choices:

**Which mode.** Use `ablate` to remove a behavior the direction captures.
Use `add` to push generation toward or away from a concept -- flip the sign
of `--steering-scale` to reverse it, without touching the vector file. Use
`clamp` to pin an activation to a specific value rather than push it.
Reach for `renorm` when `ablate` at a workable strength still reads as
degraded rather than merely different -- it buys graceful degradation
through the same edit at no extra cost.

**Which scale and layer band.** Start with a layer band, not every layer:
ablating at `alpha=1` across an entire 64-layer model has been measured to
collapse generation to an immediate end-of-turn token, with no text at all.
There is no formula that predicts a safe alpha from the vector alone -- a
"derived ceiling" computed from activation norms was tried and refuted (it
does not transfer between directions, and the relationship can invert). The
only trustworthy method is the empirical alpha sweep described below, run
once per direction.

**Gate threshold.** Leave `--steering-gate` at its default of `0.0` (always
fires) unless you specifically want the edit to skip tokens where the
direction's own coefficient is small. This is an advanced knob most direction
files never need.

### Getting a direction vector

There is no catalog or download command for these in this repo -- unlike
models, nothing here curates or fetches steering vectors for you. Two paths:

**Extract your own.** Build two directories of contrastive prompts: a
"positive" set representing the concept present, a "negative" set
representing it absent (or its opposite). For each prompt, capture the
residual stream with the engine itself:

```sh
TURBOSPARK_RESID_CAPTURE=/tmp/steer/pos/p1.json \
  turbospark-check --model ~/models/qwen38-27b.gturbo \
  --messages-file /tmp/prompt-pos-1.json --max-new 1 --temperature 0.0001 --top-k 1
```

`--max-new 1` is enough -- the capture keys on the prefill-to-decode
transition, not on how much is generated. Repeat per prompt into `pos/` and
`neg/` directories, then extract:

```sh
uv run --python 3.12 --with numpy scripts/extract_direction.py \
  --positive /tmp/steer/pos --negative /tmp/steer/neg --out /tmp/steer/d.gguf
```

The script prints four diagnostic columns per layer: `norm` (raw magnitude,
not comparable across layers), `sep` (effect size -- **use this one** to pick
which layers to steer), `share` (`||d||/||x||`, a cost estimate) and
`removed` (the fraction `ablate` actually subtracts, which differs from
`share` by up to 180x at the earliest layers). It also prints a derived
alpha ceiling; treat it as a rough starting point only; it does not reliably
predict a safe operating alpha (see above).

**Use a published vector.** Sets like `jukofyork`'s or `repeng`'s ship as the
same llama.cpp-layout control-vector GGUF this engine reads natively:

```sh
hf download jukofyork/creative-writing-control-vectors-v3.0 \
  "Mistral-7B-Instruct-v0.3/mistral-0.3:7b-honesty_vs_machiavellianism__machiavellianism.gguf" \
  --local-dir ~/models/steering-vectors
```

`~/models/steering-vectors/` is a convention, not a path this repo enforces
or manages -- pick any local directory. The one hard requirement: **the
vector must be built for the checkpoint you point it at, not merely a
checkpoint with the same `hidden_size`.** Loading only checks tensor shape,
never the base model or the concept, so a shape-compatible vector for the
wrong model loads and silently steers something. Sanity-check any file
offline before spending a generation on it:

```sh
TURBOSPARK_FOREIGN_CONTROL_VECTOR=~/models/steering-vectors/your-file.gguf \
  cargo test -p turbospark-repack --test control_vector_file -- --ignored --nocapture
```

This reports the covered/spanned layer count and metadata with no model
load and no GPU.

### Tuning: the alpha sweep

Never guess a working alpha; sweep it. This runs entirely against the
UNsteered model to score a steered generation, so it needs no second
checkpoint:

```sh
TURBOSPARK_PROBE_INSTALL_DIR=~/models/qwen38-27b.gturbo \
TURBOSPARK_STEERING_VECTOR=/tmp/steer/d.gguf \
  cargo test -p turbospark-bench --test steering_sweep --release -- --ignored --nocapture
```

`TURBOSPARK_STEERING_ALPHAS` overrides the strengths tried (must start at
`0`); `TURBOSPARK_STEERING_BANDS` sweeps the layer band alongside it (`all`
or `START:END`, same spelling as `--steering-layers`); `TURBOSPARK_STEERING_MODE`
switches the edit under test without rewriting the vector file.

Read the curve, never one row: the score rises both when steering is working
and when it is doing damage, and a collapsed, near-empty output can score as
a *larger* divergence than a working edit -- perplexity and KL alone cannot
tell those apart. Read the `distinct`-token-count column beside the verdict;
a collapse warning fires when the continuation degenerates to one or two
repeated tokens.

### Family coverage

Requesting `--steering` against a family with no wired dispatch is refused at
open, by name, rather than silently accepted and ignored.

| Coverage | Families |
| --- | --- |
| Wired | the `qwen` flow (dense and MoE), `families/llama/` (Mixtral, `qwen3moe`, dense Mistral/Llama), `families/gemma4/`, `gpt-oss`, `museGlimmer` |
| Refused | `DeepSeek-V4-Flash` |

### Swift bindings and C ABI

Steering is available in the C ABI (`ts_session_open` / `ts_session_info_json`)
and the Swift package (`OpenOptions.steering`, `SessionInfo.steering`). An app
embedding the engine through `swift/TurboSpark` can configure directional
steering at session open.

Image catalog/install bindings are separate from text catalog rows. The C ABI
exposes `ts_image_catalog_json` and `ts_image_install` for the pinned image
rows and staged install progress. Swift wraps these as
`TurboSparkCatalog.imageAvailable()` and `installImage(_:)`; image generation
itself remains the `TurboSparkImageSession` surface. See
[`docs/IMAGE_GENERATION.md`](IMAGE_GENERATION.md) for the runtime and real-model
gate boundaries.

For everything measured about these edits -- throughput cost, the collapse
mechanism, cross-family and cross-direction replication, and what is still
open -- see [`docs/OBLITERATION.md`](OBLITERATION.md).

## Environment variables

For the comprehensive reference of all environment variables across CLI, server, Swift app,
and test harnesses, see [`docs/ENV.md`](ENV.md).

All runtime environment variables use the `TURBOSPARK_*` prefix.

| Variable | Affected binaries | Purpose | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_HOME` | `turbospark-check`, `turbospark-model`, `turbospark-server` | Base directory for the local model store and catalog | `~/.turbospark` |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | `turbospark-model` | Authentication token for gated Hugging Face repositories | none |
| `TURBOSPARK_PHASES` | `turbospark-check` | Set to `1` to print forward-pass phase timing breakdowns on stderr | unset |
| `TURBOSPARK_DISPATCH_PROFILE` | `turbospark-check`, `turbospark-server`, `turbospark-bench` | Set to `1` to collect and print per-dispatch GPU kernel timing and ranking profile (see [`docs/DECODE_BUDGET.md`](DECODE_BUDGET.md)) | unset |
| `TURBOSPARK_PREFIX_REUSE` | `turbospark-check --chat` | Set to `quiet` to silence the per-turn `[prefix-reuse] N/M` line on stderr. It reports how many prompt tokens continued from the previous turn's KV instead of being re-prefilled; the match rate is a property of the checkpoint's template and tokenizer, and a reuse that never fires differs from a working one only in wall-clock. `--quiet` silences it too | unset |
| `TURBOSPARK_PILOT_PROBE` | `turbospark-check` | `1` records the one-layer-ahead router prediction beside the actual selection in the `TURBOSPARK_ROUTER_HIST` capture (Gemma, and the `QwenGdnMoe` sequential decode path; analysed by `scripts/pilot_ceiling.py`). `self` aims the probe at its own layer instead, where recall MUST read 100% -- the guard that says the instrument works before any finding is believed | unset |
| `TURBOSPARK_CHAT_DATE` | all (chat template rendering) | Override current date/time (`YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS`) in chat templates (e.g. gpt-oss Harmony preamble) | current system UTC time |
| `TURBOSPARK_PREFILL_CHUNK` | `turbospark-check` | Override prompt-processing chunk size (e.g. `128`, `256`, `512`, `1024`) | unset |
| `TURBOSPARK_RESID_CAPTURE` | `turbospark-check` | File path to dump residual stream activations (JSON) at prefill-to-decode transition | unset |
| `TURBOSPARK_SPEC_STATS` | `turbospark-check`, `turbospark-server`, `turbospark-bench` | Set to `1` to log speculative decoding acceptance rate per block position and rollback counts to stderr | unset |
| `TURBOSPARK_READ_QOS` | all (streaming reads) | Set to `utility` to drop background routed-expert streaming read QoS on macOS from user-initiated to utility | unset |
| `TURBOSPARK_SHARED_CB` | all (forward pass) | Set to `0` to disable command buffer overlap | `1` (enabled) |
| `TURBOSPARK_ROUTED_PIPELINE` | all (MoE dispatch) | Set to `0` to disable routed expert pipeline execution | `1` (enabled) |
| `TURBOSPARK_ROUTED_BATCH` | all (MoE prefill) | Set to `1` to enable experimental routed batch prefill | `0` (off) |
| `TURBOSPARK_BATCHED_GEMV` | all (MoE prefill) | Set to `1` to enable experimental batched GEMV prefill | `0` (off) |
| `TURBOSPARK_ROUTER_HIST` | all (MoE runtime) | File path to dump expert routing frequency histogram (JSON) at exit | unset |
| `TURBOSPARK_ROUTER_TRACE` | all (MoE runtime) | Set to collect per-layer routed expert activation trace | unset |
| `TURBOSPARK_FFN_HIST` | all (dense runtime) | File path to dump dense FFN neuron activation frequency histogram (JSON) at exit | unset |
| `TURBOSPARK_MTP_DUMP` | all (MTP drafter) | Directory path to dump MTP intermediate hidden states | unset |
| `TURBOSPARK_MTP_DRAFT` | `turbospark-check`, `turbospark-server`, `turbospark-bench` | Draft block depth (positive integer) or policy (`0` to disable, unset for `auto`) | unset (`auto`) |
| `TURBOSPARK_DFLASH_DRAFT` | `turbospark-check`, `turbospark-server`, `turbospark-bench` | DFlash2 draft block depth (positive integer) or policy (`0` to disable, unset for `auto`) | unset (`auto`) |

### Test oracle and benchmark environment variables

The integration tests and benchmark oracle suites (`turbospark-bench`, `turbospark-repack`) recognize dedicated environment variables to point at local `.gturbo` model directories or control vectors:

- Model install directories: one `TURBOSPARK_<MODEL>_INSTALL_DIR` per gated artifact (the complete list is section 6 of [`ENV.md`](ENV.md)); for example `TURBOSPARK_GEMMA4_INSTALL_DIR`, `TURBOSPARK_QWEN36_INSTALL_DIR`, `TURBOSPARK_QWEN3VL_VISION_INSTALL_DIR`.
- Logit dump and KLD comparison: `TURBOSPARK_LOGIT_DUMP_DIR`, `TURBOSPARK_LOGIT_DUMP_COLD`.
- Steering sweep suite: `TURBOSPARK_PROBE_INSTALL_DIR`, `TURBOSPARK_STEERING_VECTOR`, `TURBOSPARK_STEERING_ALPHAS`, `TURBOSPARK_STEERING_BANDS`, `TURBOSPARK_STEERING_MODE`, `TURBOSPARK_CONTROL_VECTOR`, `TURBOSPARK_FOREIGN_CONTROL_VECTOR`.
