# Music Generation Models

Music generation models in TurboSpark produce polyphonic musical compositions and songs from text prompts, tags, and lyrics.

## Implemented Model Families

### MiniMax Music 3 (`minimax_music3`)

- **In-Crate Directory**: [`crates/audio/src/music/minimax_music3/`](../../crates/audio/src/music/minimax_music3/)
- **Documentation**: [`crates/audio/src/music/minimax_music3/README.md`](../../crates/audio/src/music/minimax_music3/README.md)
- **Engineering notes** (speed, MLX parity, the dense-matmul finding, pitfalls, how to verify): [`minimax_music3.md`](minimax_music3.md). Run `scripts/verify-music3.sh` before and after changing a kernel.
- **Upstream URLs**:
  - Reference: [`mlx_audio/music/models/minimax_music3/`](https://github.com/Blaizzy/mlx-audio/tree/main/mlx_audio/music/models/minimax_music3)
  - Hugging Face Repositories: `MiniMaxAI/MiniMax-Music3`, `mlx-community/MiniMax-Music3-8bit`, `mlx-community/MiniMax-Music3-4bit`
  - Upstream Attribution: [mikolaj92/minimax-music3-mlx](https://github.com/mikolaj92/minimax-music3-mlx) (Apache-2.0)
- **Architecture**:
  - **Autoregressive (AR) Backbone**: Qwen3-based language model with time-major KV cache generating hierarchical semantic tokens.
  - **Residual Depth Decoder (RVQ)**: Expands semantic tokens into multi-codebook latent acoustic frames.
  - **Condition Encoder**: Fuses text prompts and timing tokens into DiT condition vectors.
  - **Diffusion Transformer (DiT)**: Continuous-time flow-matching diffusion network operating on latent chunks with Euler ODE stepping.
  - **Vocoder**: DAC-style multi-scale convolutional vocoder generating 44.1 kHz stereo audio.
- **Benchmarks & Timing**:
  - Apple M4 Max (CPU f32 software path):
    - Tiny AR (9000 frames): 64.3 s
    - Tiny Flow per chunk: 169.1 ms
    - Full-size converted models use `runtime::Music3Runner` on macOS with packed resident Metal weights. Real-time performance remains unqualified.
  - Apple M4 Max, Metal, cached 4-bit profile, indicative (host not quiet, not a frozen row): 1 s of audio at 2 flow steps generates in about 12 s (118 s before the kernel work, byte-identical output); 8 s at 1 flow step takes 75 s (RTF 9.4) with peak footprint 11.7 GiB, which stays at 11.8 GiB through 16 s. The AR stage runs at about 0.3 s per frame, and a default 30-step DiT chunk projects to about 250 s, so the default request is far from real time. Method, instruments, and rejected experiments are in the [family README](../../crates/audio/src/music/minimax_music3/README.md#metal-performance).
- **Numeric Contracts**:
  - Bit-exact RNG reproduction of MLX keys, splits, and uniforms.
  - Audio output: 44.1 kHz, stereo (2 channels).

### ACE Music V1 Flash (`ace_flash`)

By [ACE Music](https://acemusic.ai).

- **In-Crate Directory**: [`crates/audio/src/music/ace_flash/`](../../crates/audio/src/music/ace_flash/) (pins, parity gates, what is not ported)
- **Upstream**: [`ACE-Music/ACE-Music-V1-Flash`](https://github.com/ACE-Music/ACE-Music-V1-Flash) at `7b525551` (Apache 2.0), weights at `24af681c` under the ACE Music v1 Flash Community License ([what it asks](ace_music_flash.md#license-obligations-weights))
- **Architecture**: a looped Qwen3.5-2B language model writes a plan and 25 music tokens per second, a 2B flow-matching DiT renders them in windows of up to 30.72 s (16 midpoint steps, 32 evaluations), and a decoder makes 48 kHz stereo.
- **Install**: catalog `ace-music-v1-flash-4bit` (`turbospark-model pull-audio ace-music-v1-flash-4bit --accept ace_music_flash_community_license`). The pinned files are checked, then the 4-bit language model is converted into `lm/` on this Mac and upstream's copy of it is dropped. The receipt records the hash of every converted file.
- **Surfaces**: `turbospark-music generate`, audio music sessions (runtime family `ace_flash`, also through the C ABI and Swift), and the app's [Music page](../AUDIO_WORKSPACE.md). Metal only. `POST /v1/audio/generate` is documented for MiniMax Music 3 only.
- **Session request settings**: `caption` and `lyrics` (4,074 characters together), and optionally `duration_seconds` (to 600; unset, the model picks), `bpm`, `key_scale`, `time_signature`, `language` and `seed`. Any other setting is refused, as is source audio. The CLI takes the duration, language and seed.
- **Output**: a song that peaks above 1 is divided by its peak, as ACE-Step's is. Upstream's loudness export is not ported.
- **Memory and speed**: peak memory footprint 6.61 to 6.87 GB for songs of 12, 31 and 89 s (M4 Max). They took 119, 272 and 712 s to generate on a heavily loaded host, 8 to 10 times their length. Indicative, not a frozen row; slower than real time on a quiet host too ([family README](../../crates/audio/src/music/ace_flash/README.md#not-verified)).

### ACE-Step 1.5 Turbo (`ace_step15`)

- **In-Crate Directory**: [`crates/audio/src/music/ace_step15/`](../../crates/audio/src/music/ace_step15/)
- **Documentation**: [`crates/audio/src/music/ace_step15/README.md`](../../crates/audio/src/music/ace_step15/README.md) (pins, parity gates, pitfalls) and [`DEVIATIONS.md`](../../crates/audio/src/music/ace_step15/DEVIATIONS.md)
- **Upstream**: [`ACE-Step/ACE-Step-1.5`](https://github.com/ACE-Step/ACE-Step-1.5) at `ca1e85fe`, checkpoint `ACE-Music/Ace-Step1.5` at `19671f40` (MIT)
- **Architecture**: Qwen3-Embedding-0.6B caption encoder and lyric embeddings, lyric and timbre encoders, a 24-layer flow-matching DiT (hidden 2048, GQA 16/8, alternating 128-patch sliding and full attention, AdaLN) over 25 Hz latents, an 8-step turbo Euler schedule at shift 3 with upstream's DCW wavelet correction, and the Oobleck VAE (48 kHz stereo). Cover (restyle) hints come from a 5 Hz FSQ round trip of the source latents.
- **Surfaces**: catalog `ace-step15-turbo` (`turbospark-model pull-audio`), `turbospark-music generate`, audio music sessions (runtime family `ace_step15`, also through the C ABI and Swift `AudioRequest`), and the macOS app's Music page ([page behavior](../AUDIO_WORKSPACE.md)). Text2music, restyle (upstream "cover": `--source` on the CLI, the job's PCM in a session, the Restyle mode on the Music page) and repaint are wired, as is the 0.6B 5 Hz LM planner (below); reference audio is not, and `POST /v1/audio/generate` is documented for MiniMax Music 3 only.
- **Session request settings** (ACE-Step only, except that `ace_flash` takes the first three; refused by other families): `bpm`, `key_scale`, `time_signature`, `shift`, `dcw`. Ranges are in the [capability audit](../AUDIO_WORKSPACE_CAPABILITIES.md#input-output-and-limits). The CLI has no flags for them. Restyle adds `cover_strength` (0 to 1, default 0.5) and `cover_noise_strength` (0 to 1, default 0), CLI `--cover-strength` and `--cover-noise-strength`; the source is 5.12 to 300 s and sets the length. A variation adds `variation_seed` and `variation_strength` (0 to 1, set together), CLI `--variation-seed` and `--variation-strength`: the run's noise mixes the seed's draw with the variation seed's (upstream retake), so a small strength gives a take close to the seed's. A repaint adds `repaint_start_seconds` and `repaint_end_seconds` (set together, with the source as PCM and no cover strengths) and `repaint_strength` (0 to 1, default 0.5), CLI `--repaint-start`, `--repaint-end` and `--repaint-strength`: the section is generated again and the rest is the source, and an end past the source end extends the song, to at most 600 s. The result reports `caption_truncated` and `lyrics_truncated`.
- **Decoder (ScragVAE)**: catalog `ace-step15-scragvae` is an optional MIT community fine-tune of the VAE. It is never a model of its own. A session opened with the `vae` option (C ABI), `AudioSession(vaePath:)` (Swift), `--vae` (CLI) or the Music page's **Decoder** setting encodes sources and decodes songs with it instead of the checkpoint's VAE. The sampled latents are unchanged, and only the sound differs. Parity against diffusers with its weights and memory are in the [family README](../../crates/audio/src/music/ace_step15/README.md#scragvae-decoder-choice).
- **SFT and base DiTs**: catalog `ace-step15-sft` and `ace-step15-base` (MIT, 4.79 GB each) replace the turbo DiT; they are never models of their own. A session opened with the `dit` option (C ABI), `AudioSession(ditPath:)` (Swift) or `--dit` (CLI) samples with classifier-free guidance (APG), two DiT forwards a step: `steps` 1 to 200 (unset 32), `shift` 1 to 5, `dcw` off unless set, and `guidance_scale` (1 to 15, unset 7) applied at timesteps `guidance_interval_start` to `guidance_interval_end` (unset 0 to 1), CLI `--guidance`, `--guidance-start` and `--guidance-end`. Turbo refuses the guidance settings. Parity and why the guided repaint is gated at 2 steps are in the [family README](../../crates/audio/src/music/ace_step15/README.md#sft-and-base-dits-guidance).
- **XL DiTs**: catalog `ace-step15-xl-turbo` and `ace-step15-xl-sft` (MIT, 19.95 GB each, stored in f32 as four shards) replace the DiT with upstream's XL one (about 5B parameters: hidden 2560, 32 layers, 32 heads; the condition encoder and FSQ stay 2048 wide, and the timbre encoder reads a learned CLS token). They load through the same `dit` option, rounded to bf16 at load (about 9.97 GB, 5.2 GB more than the 2B), and the DiT's config decides the sampler: XL turbo runs turbo's 8 steps and refuses guidance, XL SFT takes the guided settings above. Restyle and repaint run on XL too, but only text2music has an end-to-end upstream reference (the DiT stage gate covers the cover sampler); parity and memory are in the [family README](../../crates/audio/src/music/ace_step15/README.md#xl-dits).
- **5 Hz LM planner**: catalog `ace-step15-lm-06b` (MIT, 1.35 GB) is never a model of its own. A session opened with the `planner` option (C ABI), `AudioSession(plannerPath:)` (Swift) or `--planner` (CLI) takes `plan_with_lm` on text2music requests (the Music page's **Plan with LM**): the LM writes 5 audio codes a second from the caption, lyrics, duration and musical settings with upstream's sampling (CFG 2, temperature 0.85, top-p 0.9), on the CPU, and the DiT follows them as upstream's Cover task does. Only upstream's codes phase is ported, not its metadata phase. Parity and deviations are in the [family README](../../crates/audio/src/music/ace_step15/README.md#5-hz-lm-planner-plannerrs-plan-with-lm).
- **LoRA**: a PEFT LoRA folder for the DiT (`adapter_config.json`, `adapter_model.safetensors`, as upstream's trainer writes it) opens with the session: the `lora` option (C ABI), `AudioSession(loraPath:)` (Swift), `--lora` (CLI), or **LoRA** in the Music page's Generation settings. It runs unmerged beside the DiT's projections as PEFT does, and each request sets `lora_strength` (0 through 1, unset 1). Only plain LoRA loads; the refusals and the open parity gate are in the [family README](../../crates/audio/src/music/ace_step15/README.md#lora-lorars).
- **Length**: requests go up to 600 s, and the session's output bound matches. Memory admission refuses long songs first on smaller Macs.
- **Numeric Contracts**: every stage matches the upstream PyTorch reference on the real checkpoint within 2e-5 relative on CPU and Metal; the end-to-end waveform matches an upstream-path render from the same noise (DCW audio within 3e-4, see the README for why). The initial noise is not torch's generator, so a seed gives a different song than upstream.
- **Indicative timing** (M4 Max, loaded host, not a frozen row): 30 s of audio in about 19 s through the CLI.
