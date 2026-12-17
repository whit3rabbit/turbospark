# ACE-Step 1.5 (`ace_step15`)

Second music family: flow-matching DiT over 25 Hz Oobleck VAE latents,
48 kHz stereo. The target is text2music plus audio-to-audio restyle
("cover", for example rap to classical) and repaint, which MiniMax
Music 3 cannot do.

Status: **text2music and restyle (upstream "cover") run through the runtime, CLI, the C ABI and Swift audio sessions, and the macOS Music page, over the catalog install; flow-edit, repaint and ACE-Step request handling in the server are not wired.** CPU f32: VAE,
Qwen3-Embedding text encoder, condition encoder, DiT and the turbo
text2music sampler match the reference on tiny fixtures and on the real
checkpoint, and so do the FSQ tokenizer, detokenizer and the cover
sampler (strength switch). Text2music runs end to end
(`pipeline.rs`: prompt assembly and tokenization, text encoder,
conditioning, sampling, tiled decode) and matches an upstream-path
reference waveform from the same noise, with or without upstream's DCW
sampler correction (`dcw.rs`). The runtime serves it: an audio music
session opened on an ACE-Step checkpoint root dispatches to
`crates/runtime/src/ace_step15.rs` (family `ace_step15`, Metal, or the
host when the caller allows a portable engine) with upstream's turbo
recipe (8 steps, shift 3, DCW). The catalog lists it as
`ace-step15-turbo` (9 pinned files with sizes and SHA-256, 6.33 GB,
`turbospark-model pull-audio ace-step15-turbo`), and `turbospark-music
generate` runs it (`--duration` required, `--language`, fixed 8 steps).
Audio session requests also take `bpm`, `key_scale`, `time_signature`,
`shift` and `dcw`; the CLI has no flags for those. Restyle takes the
source song as the job's PCM (`--source` on the CLI). Not yet: repaint and
reference audio. Metal: the condition encoder,
DiT, sampler and FSQ path run with projections resident on
`gpu::Music3Device` and pass the same real-checkpoint gate (test-local
backend in `crates/runtime/tests/ace_step15_metal.rs`), and so does the
VAE (device convolutions, tiled decode). The text encoder is still CPU
only. The C ABI and Swift
reach the family through the generic audio session; the server has no
ACE-Step-specific request handling.

## Pinned references

| What | Pin |
|---|---|
| Upstream code | `ACE-Step/ACE-Step-1.5` at `ca1e85fe9430179831e6bc6be790c332190a3866` (2026-08-29), MIT |
| Checkpoint | `ACE-Music/Ace-Step1.5` at `19671f406d603126926c1b7e2adc169acbcade22`, MIT (model card) |
| Model reference | the checkpoint's own `modeling_acestep_v15_turbo.py`, transformers 4.57.6, torch 2.15.0, CPU f32, SDPA |
| FSQ reference | vector-quantize-pytorch 1.27.20 `ResidualFSQ` (upstream `uv.lock`) |
| VAE reference | diffusers 0.37.1 `AutoencoderOobleck` (upstream `uv.lock`) |
| Second reference | upstream `acestep/models/mlx/` (MLX VAE and DiT ports) and `ServeurpersoCom/acestep.cpp` (MIT, GGML) |
| ScragVAE (optional decoder) | `scragnog/Ace-Step-1.5-ScragVAE` at `0547ba36ff72b94ca3db3fa9194a59899ca37e5c`, MIT (model card); the pin ACE-Music's `addons.json` uses |
| SFT DiT (optional) | `ACE-Music/acestep-v15-sft` at `c410d249e71ea9385a7b586865e65b1473e1098d`, MIT (model card) |
| Base DiT (optional) | `ACE-Music/acestep-v15-base` at `e432212fec32b8965a14ffa57ae653438d6abd14`, MIT (model card) |
| Guided sampler reference | upstream `acestep/models/sft/modeling_acestep_v15_base.py` (`generate_audio`) and `acestep/models/common/apg_guidance.py` |
| XL turbo DiT (optional) | `ACE-Music/acestep-v15-xl-turbo` at `d4a0b288b83ebb7e25a8c0b32c573c22e134e8ee`, MIT (model card) |
| XL SFT DiT (optional) | `ACE-Music/acestep-v15-xl-sft` at `d06de46b4622f781cf07f4a013a67d591ca52819`, MIT (model card) |
| XL reference | each checkpoint's own `modeling_acestep_v15_xl_turbo.py` / `..._xl_base.py`; upstream `acestep/models/xl_turbo` and `xl_base` for DCW and the guided sampler |
| 5 Hz LM planner (optional) | `ACE-Music/acestep-5Hz-lm-0.6B` at `148d8ea0225bdab342ee1ae3a354275ccd60ca80`, MIT (model card) |
| Planner reference | upstream `acestep/llm_inference.py` (`LLMHandler`, pt backend) and `acestep/core/generation/handler/audio_codes.py` |

The Apple Silicon fork `clockworksquirrel/ace-step-apple-silicon` is a
PyTorch MPS fork behind upstream (no XL, old parameter names). It is
read for MPS pitfalls only, not ported.

Checkpoint files used (sizes and SHA-256 from the Hugging Face LFS
metadata at the pinned revision, verified locally):

| File | Bytes | SHA-256 |
|---|---|---|
| `vae/diffusion_pytorch_model.safetensors` | 337431388 | `da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0` |
| `acestep-v15-turbo/model.safetensors` | 4787825604 | `3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7` |
| `Qwen3-Embedding-0.6B/model.safetensors` | 1191586416 | `0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd` |

Licensing: the checkpoint declares `license: mit` in its model card and
ships no separate license file at its root at the pinned revision (checked
2026-11-29). The card is a required file of the install, so it travels with
the weights. The upstream code's MIT notice and the other ported sources are
in the repository `NOTICE`.

## Architecture (from the pinned configs)

- VAE: Oobleck, strides `[2, 4, 4, 6, 10]` (hop 1920), 64 latent
  channels, 25 frames/s, weight-norm convs and Snake activations.
- DiT turbo: 24 layers, hidden 2048, GQA 16/8, head_dim 128, layers
  alternate sliding window 128 and full attention, RoPE theta 1e6,
  AdaLN timestep modulation, cross-attention to packed text, lyric and
  timbre states, input is a channel concat of context latents (source
  latents plus chunk mask) and noisy latents (192 channels, patch 2).
- Text: Qwen3-Embedding-0.6B. Lyric encoder (8 layers) and timbre
  encoder (4 layers) are inside the DiT checkpoint.
- Sampler: Euler ODE from t=1 to 0, shift 3 for turbo, 8 steps, no CFG
  on turbo (guidance forced to 1.0).

## Tasks and how they work upstream

- text2music: noise to latents from caption plus lyrics.
- cover: the source is VAE-encoded, then **round-tripped through the
  5 Hz FSQ tokenizer and detokenizer** (`prepare_condition`:
  `src_latents = detokenize(tokenize(src))` when `is_covers`), and that
  coarse version fills the context channels for the first
  `int(steps * audio_cover_strength)` steps, then the loop switches to
  the non-cover context (silence latents, and its own caption). With 8 turbo steps the strength
  has 9 distinct outcomes. Cover keeps vocals unless lyrics are
  `[Instrumental]`. Duration is locked to the source.
- flow-edit (`flow_edit_morph`, text2music task): paired source and
  target captions over the encoded source audio, a FlowEdit-style
  edit. Compare against cover in phase 4 before choosing the restyle
  default.
- repaint: a 0/1 mask over a time range in the context channels, a
  latent crossfade and a waveform splice.
- Base-model-only (deferred): extract stems, lego, complete.

## Phases

0. Pins, fixtures, this README. Done for the VAE.
1. VAE CPU f32 with parity gates. **Done** (`vae.rs`).
2. Text encoder, lyric and timbre encoders, DiT, turbo sampler: CPU
   parity **done** (`text.rs`, `transformer.rs`, `dit.rs`), FSQ
   tokenizer, detokenizer and cover sampling **done** (`tokenizer.rs`).
   Metal, first cut **done**: a `Loader` with a `ComputeBackend` makes
   every projection a resident bf16 device weight (tiled f32 GEMM,
   `tiled_for_f32`) and runs unmasked attention on the device. Sliding
   layers whose window is shorter than the sequence run banded on the
   host, because `music3_attention*` has no window parameter and its
   parameter block is shared with Music 3. VAE on Metal **done**:
   folded conv weights resident as F32 (`convolution_f32_grouped`),
   transposed convs split into `stride` kernel-2 phase convs so only
   real taps run, host Snake and interleave threaded, and upstream's
   overlap-discard tiled decode. Remaining: a windowed device attention
   in a new kernel (not by changing `music3.metal`), recording each DiT
   layer as one `Sequence`, an Oobleck Snake kernel so the VAE can stay
   on the device between convolutions, and faster F32 conv tiles.
3. Text2music end to end on Metal with the real checkpoint: parity,
   memory peak, timing, listening check. Only then can a catalog row
   become runnable.
4. Cover (restyle), flow-edit and repaint, and their request fields. The
   text2music and cover fields, FFI header and CLI are **done** (see
   Restyle below), as are the retake variation (see Variation) and
   repaint, extend and regenerate-from-here (see Repaint); flow-edit is
   not started.
5. Swift Music page Restyle and Repaint modes. The catalog row, the
   text2music page, Restyle and Repaint are **done**.
6. Server text2music with per-family limits. `POST /v1/audio/generate`
   now checks a request against the loaded family (ACE-Step: steps 8 only,
   up to 600 s), so its refusals are 400s. The route still has no fields
   for bpm, key, meter, shift, dcw, restyle or variation.

The SFT and base DiTs with guidance, the 0.6B 5 Hz LM planner, DiT LoRA
adapters and the XL turbo and XL SFT DiTs are **done** (see SFT and base
DiTs, 5 Hz LM planner, LoRA, XL DiTs). Later: the 4B planner, LoKr, the
planner's metadata phase, the base DiT's extract, lego and complete tasks,
quantized DiT, the XL base DiT.

## Text2music pipeline (`pipeline.rs`, `prompt.rs`)

What one request builds, from upstream's handler at the pinned commit:

- Caption prompt `SFT_GEN_PROMPT`: `# Instruction` (task instruction,
  colon appended if missing), `# Caption` (an SFT-formatted caption is
  unwrapped first), `# Metas` (`bpm`, `timesignature`, `keyscale`,
  `duration`, each `N/A` when empty or zero; duration is `int(seconds)`,
  default 30), then `<|endoftext|>`. Lyric prompt `# Languages` /
  `# Lyric` then `<|endoftext|>`.
- Tokenizer: the checkpoint `tokenizer.json`; its post-processor appends
  one more `<|endoftext|>`, and truncation (256 caption, 2048 lyric
  tokens) happens before that, so a cut prompt still ends with it.
- Latent frames `max(128, int(duration * 48000) // 1920)`; source
  latents `silence[:frames]`, chunk mask all ones, timbre reference
  `silence[:750]`; turbo shift 3 (upstream's default of 1.0 targets
  base/SFT; its docs say 3.0 for turbo).
- After decode, divide by the peak when it exceeds 1.
- `silence_latent.pt` is read by `silence.rs` without unpickling: the
  archive's entries are stored, `data.pkl` must equal the pinned
  166-byte record byte for byte (float32 `[1, 64, 15000]`, contiguous),
  `byteorder` must be `little`, and the 3,840,000-byte payload is copied
  and transposed. It equals the torch `weights_only` conversion bit for
  bit. It is not `VAE(silence)`: that differs by up to 0.027 and the
  shipped latent varies over time, so it cannot be recomputed. A
  `silence_latent.safetensors` from `tools/convert_ace_step15_silence.py`
  is accepted when no `.pt` is present.

DCW: upstream's loader copies its own `acestep/models/turbo` modeling
file over the checkpoint's whenever they differ
(`_sync_model_code_if_needed`), and that file applies DCW after every
turbo step by default (`double`, scaler 0.05, high scaler 0.02, Haar,
one level, zero padding, `denoised = x_before - v * t`, the final x0
step included). With DCW off it reproduces the checkpoint file exactly
(max difference 0.0, same noise). DCW is a large effect on this request:
latents differ by up to 5.1 against a 5.6 scale and the decoded peak
goes from 0.44 to 0.97. Callers pass `Dcw::TURBO` to match upstream's
default, `None` for the checkpoint's own sampler. If `pytorch_wavelets`
is missing upstream silently skips DCW; the reference generator refuses
that.

Remaining gap against upstream's handler: the initial noise is our seeded
generator, not torch's (same seed, different song). A variation's second
draw comes from the same generator.

## Restyle (upstream "cover" / Remix)

A source song plus a new caption and lyrics renders a take that keeps the
source's melody, rhythm, structure and length. `Text2Music::source`
(`pipeline.rs`) carries it; what it changes, from upstream's handler and
the turbo modeling file's `generate_audio`:

- Preparation (`source.rs`): mono duplicated, first two channels kept,
  resampled to 48 kHz, clamped. 5.12 s (128 latent frames) through 300 s,
  measured after resampling, 1 to 8 channels, 8 to 192 kHz. A silent
  source (every sample under 1e-6) is not encoded: the silence latent
  stands in, as upstream does.
- Encode (`vae.rs`, `encode_tiled`): 30 s windows with 2 s overlap, then a
  posterior *sample* (not the mean) from our seeded generator. Output
  length is the latent length, so up to one 40 ms frame (two on an
  unaligned tail, an upstream rounding quirk) shorter than the source.
- Context: the 5 Hz FSQ round trip of the source latents plus the all-ones
  chunk mask. The FSQ tokenizer and detokenizer load at the first restyle.
- Text: the cover instruction, `duration` from the source. After the switch
  step: silence context and the same caption under the default
  instruction, whose token ids are padded with `<|endoftext|>` or cut to
  the cover prompt's length (upstream's `_pad_sequences`; the DiT ignores
  masks, so it attends to the padding).
- `cover_strength` (upstream `audio_cover_strength`): the switch happens
  after `int(steps * strength)` steps. Default 0.5 here; upstream's API
  default is 1.0.
- `cover_noise_strength`: above 0, start at the turbo timestep nearest
  `1 - strength` from `t * noise + (1 - t) * source_latents` (the raw
  sample, not the hints) and drop the earlier steps, which also moves the
  switch. Upstream's MLX path never receives this value, so it is ported
  from the PyTorch modeling file only.
- Timbre reference: the silence latent, as upstream without reference
  audio.

Request fields: the source is the music job's PCM with
`input_sample_rate` and `input_channels`; `cover_strength` and
`cover_noise_strength` (0 to 1) are refused without it and by other
families; `duration_seconds` is not read. Progress adds `source`
(completed / total encode windows) before `text`.

Parity (M4 Max, 2026-11-29, replayed posterior and diffusion noise,
strength 0.5, 10 s source, DCW, upstream's turbo file; worst relative
error):

| Case, path | Source latents | Cover hints | Final latents | Audio |
|---|---|---|---|---|
| noise 0, CPU | 1.3e-5 | 1.0e-6 | 1.1e-4 | 9.4e-4 |
| noise 0, Metal | 7.7e-6 | 1.0e-6 | 4.1e-5 | 8.5e-4 |
| noise 0.2, CPU | 1.3e-5 | 1.0e-6 | 1.5e-4 | 6.8e-4 |
| noise 0.2, Metal | 7.7e-6 | 1.0e-6 | 1.7e-4 | 4.4e-4 |

Tiled encode, 33 s of real audio, two windows: means and sample 2.0e-5
(CPU), 2.1e-5 (Metal), standard deviations 6e-8; torch's own f32 encode of
the first window is 3.6e-5 from its f64 encode. Tiny fixtures: tiled encode
within 3e-6, source preparation within 1.8e-7 except 44.1 kHz at 1.0e-5
(torchaudio rounds each kernel phase offset through f32; the shared
resampler does not).

The final latent and audio gaps are larger than text2music's because this
request amplifies: upstream's own PyTorch, with its text states jittered
by 5e-6 (the text encoder gap), moves its latents 1.3e-3 without and
9.7e-5 with the noise strength, and its decoder turns a 1e-4 latent change
into up to 4.2e-3 of audio. Deliberate breaks (the second caption left on
the cover instruction, no switch, the switch counted on the full schedule,
renoise from the hints) give latent errors of 0.5 to 1.5.

Source use, one run each on the release CLI (a 30 s piano source, a heavy
metal caption), correlation between source and output of the 12-bin chroma
and of the 100 ms loudness envelope:

| Render | Chroma, seed 7 / 11 | Envelope, seed 7 / 11 |
|---|---|---|
| strength 1.0 | 0.64 / 0.32 | 0.70 / 0.36 |
| strength 0.5 | 0.59 / 0.17 | 0.65 / 0.37 |
| strength 0.0 | 0.25 / -0.07 | 0.52 / 0.36 |
| strength 0.5, noise 0.5 | 0.92 / 0.91 | 0.99 / 0.96 |
| text2music, no source | 0.23 / 0.00 | 0.52 / 0.36 |

Chroma shows the source at strength 0.5 and 1.0 on both seeds; the envelope
only on seed 7. Strength 0 is as unrelated as text2music. A noise strength
keeps far more of the source. Two seeds and two coarse measures say nothing
about how it sounds; nobody has listened yet.

## Variation (upstream "retake")

`Text2Music::variation` takes a second seed and a strength `v` (0 to 1).
The initial noise becomes `cos(v * pi/2) * noise(seed) + sin(v * pi/2) *
noise(variation seed)` (`vary`), as upstream's turbo modeling file does
before a restyle renoises. `v` 0 skips the second draw and repeats the
seed's take; 1 is the variation seed's take. The blend keeps unit
variance, so a small `v` is a take near the original. It applies to
text2music and restyle alike.

Request fields: `variation_seed` (u64) and `variation_strength` (0 to 1),
set together or not at all, refused by other families. CLI
`--variation-seed` and `--variation-strength`. The app's **Make a
variation** take action offers Subtle (0.1) and Strong (0.5), after the
hint on upstream's retake slider (0.05 to 0.15 subtle, 0.5 up strong).

Verification: `variation_follows_the_retake_formula` checks the identity
at 0, the swap at 1, the exact `FRAC_1_SQRT_2` mix at 0.5, and unit
variance at 0.3; replacing the mix with a linear blend fails it. No
end-to-end run against upstream was made: the blend acts on the noise
alone, before the steps that the text2music and restyle parity gates
already replay.

## Repaint (upstream "repaint", also extend)

`Text2Music::repaint` regenerates the source between `start_seconds` and
`end_seconds` and keeps the rest (`repaint.rs`). An end past the source
end extends the song: the source is right-padded with zeros to the end
(upstream `padding_utils`), so the run is `max(source, end)` long. The
turbo path follows upstream's `generate_audio` with a `repaint_mask`:

1. The source is VAE-encoded (the restyle encoder). The context is those
   latents with `[start_latent, end_latent)` replaced by the silence
   latent, plus a 0/1 mask (1 inside), as `conditioning_masks` builds it.
   `start_latent = floor(start * 48000 / 1920)`, clamped to the frames;
   `end_latent` is at least one frame past it. No FSQ hints, and the
   task instruction is the repaint one.
2. For the first `round(injection_ratio * steps)` steps (Python
   rounding, ties to even) the latents
   outside the region are replaced, after DCW, by the source noised to
   the next timestep: `t * noise + (1 - t) * source`
   (`_repaint_step_injection`).
3. After sampling, a soft mask with `crossfade_frames` linear ramps
   (torch `linspace`, reproduced bit for bit) on each side of the region
   blends the result into the clean source latents
   (`_repaint_boundary_blend`).
4. After decode and peak normalization, the waveform outside the region
   is the source again, with a `wav_crossfade_seconds` linear crossfade at
   each edge (`apply_repaint_waveform_splice`). The prediction's tail past
   the source end is kept.

`strength` (0 to 1, default 0.5) is upstream's "balanced" mode:
`injection_ratio = 1 - s`, `crossfade_frames = round(25 * (1 - s))`,
`wav_crossfade_seconds = 0.05 * (1 - s)`. At 1 the region is generated
with no injection or blend and only the splice remains. Upstream's
"aggressive" mode (no splice) is not exposed.

Request fields: `repaint_start_seconds` and `repaint_end_seconds` (set
together), `repaint_strength`, with the source as the job's PCM; no cover
strengths. Refused by other families. CLI `--repaint-start`,
`--repaint-end`, `--repaint-strength` with `--source`. The app has a
**Repaint** mode and three take actions: **Regenerate from here** (the
playhead to the end), **Repaint a section** (the second half), **Extend
this take** (30 s past the end, at most 600 s).

Verification: `repaint_tests.rs` covers the config values and their
ties, the latent region and its clamps, padding, refusals, torch's
`linspace` bits, the blend and the splice. `real_repaint_matches_reference`
replays upstream on the real checkpoint for a mid-song section at 0.5
(`r_s50`), an extend from 10 to 15 s of a 12 s source at 0.3 (`x_s30`)
and strength 1 (`r_s100`); worst on CPU 1.3e-5 source latents, 2.2e-4
latents, 6.1e-4 audio, and on Metal (`real_metal_repaint_matches_reference`)
1.5e-5, 2.5e-4, 5.3e-4, with source encode, sampling and decode of 2.5 to
3.3 s each for the 12 s source (15 s for the extend, M4 Max, one run). Removing the injection, the blend or the splice
each fails it (latents or audio off by 0.1 or more). Nobody has listened
to a repaint yet.

## ScragVAE (decoder choice)

ScragVAE is a community fine-tune of the official VAE: the same
`AutoencoderOobleck`, and a `config.json` byte-identical to the
checkpoint's. Its card calls it a decoder-only fine-tune with the encoder
frozen. Checked locally: all 365 tensors match in name and shape. ScragVAE
stores them in f32 and the official VAE in bf16. The encoder is not
bit-identical: 181 of 183 encoder tensors differ from the official bf16
after rounding to bf16 (worst relative 4.6e-3), and every decoder tensor
differs (median relative 4.2e-2). Upstream ACE-Music uses the chosen VAE
for both source encoding and decoding, so the port does too:
`AceStep15::load_with_vae` reads the folder in place of `vae/`. No new
loading code was needed, because `load_as_f32` already widens f32 and bf16
alike.

- Catalog: `ace-step15-scragvae` (family `ace_step15_vae`, `can_run`
  false). It is never a model of its own. The FFI `vae` open option takes
  its folder and verifies a managed one like the model. It refuses a
  managed install of any other family, and every model other than ACE-Step
  refuses the option. CLI `--vae ALIAS_OR_DIR`. In the app it is a
  **Decoder** choice in Generation settings, kept on the take's recipe.
- Admission counts a VAE by element count, so the f32 ScragVAE admits like
  the bf16 official one. Both widen to the same f32 weights. Measured peak
  footprint for a 20 s song on Metal: 14.49 GB with either decoder (M4 Max,
  one run each).
- Gates, with ScragVAE's own diffusers references (`--real` VAE fixtures,
  and the e2e generator's `--vae`):

  | Gate | CPU | Metal |
  |---|---|---|
  | VAE mean / std / sample / decode (2 s) | 2.7e-6 / 3.2e-8 / 2.7e-6 / 2.7e-6 | 2.8e-6 / 2.9e-8 / 2.8e-6 / 3.3e-6 |
  | Text2music DCW, latents / audio | not run | 1.1e-5 / 3.3e-5 |
  | Repaint r_s50, x_s30, r_s100 (audio) | not run | 5.5e-5, 2.5e-4, 1.4e-4 |

  The text2music reference's latents are bit-identical to the official
  run's, because the VAE does not feed sampling. Run against the ScragVAE
  reference with the official VAE, the same gate fails at 0.21 audio error.
  Nobody has listened to a ScragVAE take yet.

## SFT and base DiTs (guidance)

`acestep-v15-sft` and `acestep-v15-base` are the same 2B DiT as turbo: the
config differs only in `is_turbo: false`, every tensor name and shape
matches, and the silence latent is byte-identical. Both ship as a bare DiT
folder (`config.json`, `model.safetensors`, `silence_latent.pt`), which
`AceStep15::load_with_parts` reads in place of `acestep-v15-turbo/`; the
text encoder and VAE still come from the turbo install. A non-turbo DiT
also loads `null_condition_emb` ([1, 1, 2048], present in turbo too).

The guided sampler (`dit::sample` with `Guided`, `guidance.rs`) follows
upstream's non-turbo `generate_audio` with its UI defaults:

- Schedule: `linspace(1, 0, steps + 1)` in f32 with the shift map
  `s*t / (1 + (s-1)*t)`, `s - 1` taken in f64 from the typed decimal, as
  torch does with a Python float. Bit-identical to torch on six
  (steps, shift) pairs.
- Classifier-free guidance as a second forward with every encoder state
  replaced by `null_condition_emb` (same context and masks), combined by
  APG: momentum -0.75 created once per run and updated only on guided
  steps, norm threshold 2.5 per channel over time, projection in f64, eta
  0. Guidance applies only at timesteps inside `[start, end]`; outside,
  the conditional velocity is used and the null forward is skipped.
- Euler steps, the last one to t = 0. DCW off by default (upstream's
  non-turbo default); a request can still turn it on.
- Repaint injects the noised source on the final step too (t = 0);
  turbo's sampler does not, and keeps its behavior.
- Defaults: guidance 7 over 0 to 1, shift 3, steps 32 when unset (upstream's
  base preset; its SFT preset uses 50). Steps 1 to 200, shift 1 to 5,
  guidance 1 to 15. Turbo refuses steps other than 8 and any guidance.

- Catalog: `ace-step15-sft` and `ace-step15-base` (family `ace_step15_dit`,
  `can_run` false, 4 files, 4.79 GB each). The FFI `dit` open option takes
  the folder, verifies a managed one and refuses another family's install;
  every model but ACE-Step refuses it. CLI `--dit ALIAS_OR_DIR` with
  `--guidance`, `--guidance-start`, `--guidance-end` and a free `--steps`.
- Admission counts the replacing DiT's file, the same size as turbo's.
  Measured open footprint with the SFT DiT: 7.65 GiB against the 8.12 GiB
  estimate (M4 Max, one run). A guided step runs the DiT twice, so
  sampling takes about twice turbo's time per step: SFT at 50 steps
  rendered 10 s in 39 s of sampling on Metal (host on battery, one run).
- Gates (M4 Max, upstream references made by `--dit`):

  | Gate | CPU | Metal |
  |---|---|---|
  | APG, four cases over momentum steps | worst 1.7e-7 | n/a |
  | Schedule bits, six (steps, shift) pairs | identical | n/a |
  | Text2music SFT, 50 steps, guidance 7, latents / audio | not run | 2.0e-5 / 1.4e-4 |
  | Text2music base, 32 steps, guidance 5.5 over 0.2 to 0.85, shift 2.5 | not run | 8.4e-6 / 2.1e-5 |
  | Restyle SFT, 20 steps, s50_n00 / s50_n20, latents / audio | not run | 9.9e-5 / 2.1e-4, 2.3e-4 / 1.5e-3 |
  | Repaint SFT, 2 steps, r_s50 / r_s00, latents / audio | 1.7e-4 / 6.2e-4, 8.3e-5 / 6.3e-4 | 1.3e-4 / 5.7e-4, 7.3e-5 / 6.6e-4 |

  Mutations: dropping the APG momentum, the norm cap or the projection
  fails the APG fixture (momentum alone moves it by 0.60); dropping the
  last-step injection moves the 2-step r_s00 repaint latents by 0.28.
- The guided repaint is gated at 2 steps because the 50-step repaint
  trajectory amplifies f32 rounding. At 50 steps against upstream, Metal
  and CPU both land at latents 9.3e-4 (r_s50) and 1.0e-2 (r_s00), while
  Metal and CPU agree with each other to 2.6e-5. A per-step trace shows the
  Rust and torch velocities differing by 3e-5 to 5e-5 for 24 steps, then
  growing 3x to 10x per step over steps 25 to 29 and at step 46. Upstream
  itself, with its velocity nudged by a random 4e-5, diverges from its own
  run at the same steps (2.2e-5 to 5.4e-5 over 28 to 29, 8.7e-5 to 2.0e-4
  over 45 to 47). Feeding upstream's source latents (the VAE encode
  differs by 1.3e-5) cuts the r_s00 error from 1.0e-2 to 3.2e-3. So the
  long run measures the model's sensitivity, not the port; the 2-step
  references check the same logic at turbo's bounds.
- Nobody has listened to an SFT or base take yet.

## XL DiTs

`acestep-v15-xl-turbo` and `acestep-v15-xl-sft` are upstream's larger DiT
(4.99B parameters). The DiT is hidden 2560, intermediate 9728, 32 layers,
32 query heads of 128 (4096, wider than the hidden size) over 8 KV heads.
The lyric and timbre encoders, the FSQ tokenizer and detokenizer and
`null_condition_emb` keep the 2B widths (`encoder_hidden_size` 2048,
`encoder_intermediate_size` 6144, 16 heads over 8), and
`condition_embedder` maps 2048 to 2560. `AceConfig` reads the `encoder_*`
keys (`xl` is set when `encoder_hidden_size` is present) and refuses an
`auto_map` that disagrees, an `fsq_dim` other than the encoder width, and
uneven GQA. The XL timbre encoder prepends a learned CLS token
(`encoder.timbre_encoder.special_token`) and reads position 0; the 2B one
reads the first frame, as its config has the token commented out.

- Files: f32 in four shards with `model.safetensors.index.json` (19.95 GB
  each variant); `silence_latent.pt` is byte-identical to the 2B one. The
  loader opens every shard, refuses a tensor name found in two, and rounds
  each tensor to bf16 as it loads (`Loader::rounding_to_bf16`, the same
  rounding as torch): device weights upload as bf16, the CPU path keeps the
  rounded values in f32. The references round the model's parameters the
  same way (637 tensors change).
- The DiT's config decides the sampler: XL turbo is turbo (8 steps, no
  guidance, DCW on by default), XL SFT is guided like SFT. An adapter whose
  base model names an XL DiT is refused on the 2B DiT and the other way
  round.
- Catalog: `ace-step15-xl-turbo` and `ace-step15-xl-sft` (family
  `ace_step15_dit`, `can_run` false, 8 files each, every one with size and
  SHA-256). Admission counts an f32 DiT at half its bytes, as it loads bf16
  (9.97 GB, 5.19 GB more than the 2B). Measured open footprint (M4 Max,
  one run each): 12.51 GiB against the 12.95 GiB estimate, with XL turbo
  and with XL SFT. The CLI rendered 10 s with XL turbo on Metal in 11.0 s
  (load 34.1 s, whole-process peak 16.7 GB; 2B: 7.2 s), host loaded, one
  run.
- Stage gates (`real_checkpoint_matches_reference` and
  `real_metal_matches_reference` with `TURBOSPARK_ACE_STEP15_DIT` set to
  the XL turbo folder; reference from `gen_ace_step15_dit_fixtures.py
  --real`), bound 2e-5 as for the 2B:

  | Stage | CPU | Metal |
  |---|---|---|
  | Condition encoder | 5.3e-7 | 4.2e-7 |
  | DiT, one step | 9.9e-6 | 1.6e-5 |
  | Turbo text2music, 8 steps (48 frames) | 1.8e-5 | 1.4e-5 |
  | FSQ indices | exact | exact |
  | Cover, 8 steps | 1.0e-5 | 7.5e-6 |

  The CPU sampled latents keep only 1.1x headroom. CPU and Metal sit at
  the same level, so this is f32 reduction order over the deeper, wider
  model, not a CPU defect; the bound was not widened.
- End to end (10 s, replayed noise, `gen_ace_step15_e2e_reference.py --dit
  <xl turbo>`), bounds of their own (`XL_PLAIN_TOL`, `XL_DCW_TOL`):

  | XL turbo | Latents | Audio | Bound |
  |---|---|---|---|
  | Metal | 2.9e-5 | 6.4e-5 | 4e-5 / 2e-4 |
  | CPU | 3.87e-5 | 8.1e-5 | 4e-5 / 2e-4 |
  | Metal, DCW | 1.37e-4 | 8.0e-4 | 4e-4 / 2.5e-3 |
  | CPU, DCW | 1.28e-4 | 6.0e-4 | 4e-4 / 2.5e-3 |

  The CPU plain latents keep only 3% headroom under the unchanged 4e-5;
  this is the same free-running f32 gap (upstream on MPS against itself on
  CPU: 2.6e-5), and the bound was not widened for it.
  Why the DCW run is wider than the 2B's 4e-5: fed upstream's own pre-step
  latents at every step, the port's velocity matches within 2.5e-6 to
  4.0e-5 (step 4 is the worst; torch on MPS against torch on CPU differs
  by 2.0e-5 there). Run freely, the gap is 6e-6 entering step 4 (t = 0.75),
  where upstream's DiT itself moves its velocity by 1.5e-4 when given the
  port's input instead of its own: a 27x local gain on this trajectory.
  Without DCW the trajectory avoids it, and the port lands at upstream's
  own MPS-against-CPU gap (2.9e-5 against 2.6e-5). The audio bounds are
  wider for the decoder: nudging upstream's own velocities moves its XL
  audio by 2.7x (plain) to 3.3x (DCW) the latent change, against about 1x
  for the 2B plain run.
- XL SFT end to end is gated at 2 guided steps (guidance 7) at the 2B
  guided bounds, 4e-5 / 3e-4: Metal latents 1.6e-5, audio 9.0e-5. Longer
  free runs exceed those bounds, and so does upstream against itself:

  | XL SFT, Metal, free run | Port against upstream CPU | Upstream MPS against CPU |
  |---|---|---|
  | 8 steps, latents / audio | 2.0e-4 / 9.0e-5 | 8.0e-5 / not run |
  | 50 steps (upstream's preset) | 4.7e-4 / 2.3e-4 | 5.4e-4 / not run |

  Fed upstream's own pre-step latent at every one of the 50 steps, the
  port's next latent matches within 1.5e-7 to 3.3e-5 (median 7.4e-7; the
  worst is the final full step). So the long-run gap is the guided
  trajectory amplifying f32 rounding, as with the 2B guided repaint, and
  the 2-step reference checks the same logic at the 2B bounds. 50 steps
  sampled 10 s in 118 s on Metal (one run, host loaded).
- Only text2music has an end-to-end upstream reference; restyle and repaint
  run on XL, with the cover sampler covered by the DiT stage gate. The
  generator refuses `--cover`, `--repaint` and `--codes` with an XL DiT.
- Tiny XL fixtures (`testdata/ace_step15_dit_xl/`, two shards and an index,
  `tiny_xl_matches_reference` and `tiny_xl_metal_matches_reference`): worst
  velocity 2.8e-6 (CPU) and 2.6e-6 (Metal). Mutations: no bf16 rounding
  fails at 5.2e-3, never prepending the CLS token fails the encoder at
  0.96, always prepending it fails the 2B tiny gate at 0.73, and uploading
  the f32 bytes unconverted fails the Metal gate at 3.7e-3.
- Nobody has listened to an XL take yet.

## 5 Hz LM planner (`planner.rs`, "Plan with LM")

`acestep-5Hz-lm-0.6B` is a Qwen3 causal LM (hidden 1024, 28 layers, tied
head, vocab 217,204, BF16) whose vocabulary holds 64,000 audio code tokens
`<|audio_code_N|>`, one per 200 ms of song. Upstream's LM runs in two
phases; only the second is ported:

1. (Not ported) The metadata phase lets the LM write the missing bpm, key,
   meter, duration and language under a constrained decoder.
2. The codes phase. The prompt is the chat template with `# Instruction`
   (generate audio semantic tokens), `# Caption`, `# Lyric`, and the
   assistant turn opened with a `<think>` block holding the request's
   metadata as sorted YAML (bpm, duration as an integer, keyscale,
   timesignature; a "/4" meter suffix is dropped). The unconditional row
   is "NO USER INPUT" with an empty think block. Byte parity with
   upstream's `build_formatted_prompt_with_cot` on 33 metadata cases
   (`crates/audio/testdata/ace_step15_planner/`).

Each step runs both rows, applies CFG `u + 2 (c - u)` over EOS and the
64,000 code ids only, forbids EOS until `int(duration * 5)` codes and
allows only EOS after, keeps the top-p 0.9 nucleus, divides by temperature
0.85 and draws one code; both rows then take that code. The codes go
through the FSQ decode (the inverse of `Fsq::forward`) and the
detokenizer into 25 Hz hints, padded from the silence latent or cropped
to the song's length, and the DiT runs upstream's Cover task on every
step with them (`Text2Music.codes`).

- Catalog: `ace-step15-lm-06b` (family `ace_step15_lm`, `can_run` false,
  4 files, 1.35 GB). The FFI `planner` open option takes the folder,
  verifies a managed one and refuses another family's install; every model
  but ACE-Step refuses it. A request sets `plan_with_lm`; a session without
  the planner, a source song and every other family refuse it. CLI
  `--planner ALIAS_OR_DIR`. Progress reports one `plan` stage per code.
- The planner runs on the CPU in f32 (`qwen3::load`), with one KV cache
  per row. Admission counts twice its weight file.
- Measured (M4 Max, one run each, release): about 75 ms a code on the CPU;
  a session with the planner opened at 10.18 GiB against the 10.59 GiB
  estimate and reached 13.14 GiB after a planned 10 s song, which took
  11.2 s from request to audio.
- Gates (CPU f32, upstream references made by
  `gen_ace_step15_planner_reference.py` and `gen_ace_step15_e2e_reference.py --codes`):

  | Gate | Result |
  |---|---|
  | Prompt ids, both rows, two cases | identical |
  | Teacher-forced 24 steps, cond / uncond logits | 2.1e-6 / 1.8e-6 |
  | Filtered logits on the kept set | 0.0; probability mass at the top-p edge 4.5e-5 (see DEVIATIONS) |
  | Codes to DiT, 60 and 52 codes, hints / latents / audio | 1.5e-6 / 6.2e-5 / 3.6e-4, 1.1e-6 / 5.9e-5 / 2.8e-4 |

  Mutations: a code head offset by one row (edge mass 0.118 at step 0), a
  reversed FSQ digit order, dropping the Cover task (latents 0.49) and a
  zero pad in place of the silence latent (hints 1.0) all fail.
- Not run: a Metal planned-codes gate (the DiT path is the one the Metal
  text2music and restyle gates cover), the 4B planner, and a listening
  check.

## LoRA (`lora.rs`)

Upstream loads a LoRA with `PeftModel.from_pretrained(model.decoder, path)`
(`core/generation/handler/lora/lifecycle.py`, `add_lora`) and sets its
strength by scaling each LoRA layer (`core/lora/scaling.py`; the UI's
`set_lora_scale` clamps it to 0 through 1). PEFT then runs it unmerged:
`y = base(x) + lora_B(lora_A(x)) * alpha / r * strength` (`alpha /
sqrt(r)` with rsLoRA). The port does the same: each targeted DiT
projection loads as `Proj::Adapted`, the base projection with the two
factors beside it in f32 (device weights on Metal), and the scaling is read
from the shared adapter on every call, so a request sets the strength
without reloading. Strength 0 runs the base alone, exactly.

- Input: the folder upstream's trainer writes, `adapter_config.json`
  (PEFT, `peft_type` LORA) and `adapter_model.safetensors` with keys
  `base_model.model.<module>.lora_{A,B}.weight`, the module relative to
  the decoder (`decoder.` is prefixed to find the checkpoint projection).
  Upstream's default targets are the attention q, k, v and o projections;
  any DiT projection loaded through `linear()` can be adapted (the MLP and
  the time and condition embedders included). The condition encoder is
  never adapted, as upstream wraps only the decoder.
- Refused (the adapter is an untrusted file): another `peft_type` (LoKr,
  LoHa), DoRA, `fan_in_fan_out`, `modules_to_save`, `rank_pattern`,
  `alpha_pattern`, `layer_replication`, LoRA biases (`bias` other than
  `none`, `lora_bias`), QALoRA, trainable tokens and target parameters; a
  rank outside 1 to 1024 or a missing `lora_alpha`; any key that is not a
  PEFT factor (Diffusers `lora_down`/`lora_up` names included); a dtype
  other than BF16, F16 and F32; a factor that is not 2-D, is empty, has a
  rank other than the config's, or holds a value that is not finite; a
  factor twice for one projection; an A without its B or the other way
  round; a factor whose shape disagrees with its projection; a target the
  DiT never loads; and a `base_model_name_or_path` naming a turbo DiT on
  SFT or base (or the other way round). SFT and base share every shape
  and no config marker, so an adapter for one loads on the other.
- Runtime: the open option `lora` (FFI), `AudioSession(loraPath:)`
  (Swift), `--lora DIR` (CLI). It is never a managed install. A request's
  `lora_strength` is 0 through 1 (unset 1); each request sets it, so one
  never inherits another's. A session without a LoRA and every other
  family refuse `lora_strength`. Admission counts the adapter's values at
  8 bytes each (host f32 while loading plus the f32 device copy).
- Gates run: the unit tests in `lora_tests.rs` (config scaling and rsLoRA,
  every refusal above, the adapted projection against a dense f64 merge
  within 1e-5 at two strengths, strength 0 equal to the base, a wrong
  shape and an untaken target refused, the variant check). Mutations: the
  projection shape guard removed (the wide adapter then panics in
  `Linear::new`) and the app's strength gate removed both fail.
- Metal (`tiny_metal_lora_matches_cpu`, tiny DiT, five adapted projections
  the condition embedder included): velocity 4.4e-7 relative to the CPU
  path, the adapter moves it by 1.4e-2, and strength 0 equals the base
  exactly.
- Real checkpoint (M4 Max, Metal, CLI, one run each): an adapter shaped
  like upstream's trainer default (r 8, alpha 16, all 192 decoder q, k, v
  and o projections, random factors) loads on turbo; a 10 s song at
  strength 0 is byte-identical to the same song without the LoRA, strength
  1 differs; the same adapter on the SFT DiT is refused. Generate time
  7.7 s with the LoRA against 7.2 s without (single runs, not a benchmark).
- PEFT parity (`real_metal_lora_matches_peft`, M4 Max, Metal, 2026-12-16):
  the same adapter at strength 0.6 against upstream's own path, peft
  0.18.1 (upstream's lock) wrapping the f32 decoder with
  `PeftModel.from_pretrained` and scaling each of its 192 LoRA layers as
  `set_lora_scale` does. The generator checks that PEFT placed every
  factor in the file unchanged. Worst relative error: velocity 2.2e-6,
  text2music latents 9.4e-6, cover latents 4.1e-6 (bound 2e-5, as the
  plain gate); the LoRA moves the reference by 2.4e-2, 9.6e-2 and 5.5e-2.
  Mutation: the scaling 1% too high fails it (velocity 2.4e-4).
- That reference used the modeling file from upstream git (`ca1e85fe`,
  `acestep/models/turbo/`), whose `generate_audio` defaults
  `dcw_enabled=True`; `run()` never passes it, so DCW was forced off. A
  plain reference made the same way passes `real_metal_matches_reference`
  (latents 5.8e-6), so the harness matches the checkpoint copy's. With
  DCW left on, both sampled stages miss by 0.3 to 0.5 while velocity still
  matches: check that first if a reference made from the git copy fails.
- Not run: any real community adapter, and a listening check.

## Runtime session (`crates/runtime/src/ace_step15.rs`)

- Detection: a directory with `acestep-v15-turbo/` (config and weights),
  `vae/` and `Qwen3-Embedding-0.6B/` (tokenizer). Detection does not check
  the silence latent. Loading reads `silence_latent.pt` (see above), or a
  converted `silence_latent.safetensors`, and fails with neither.
- Request mapping (`native_audio::ace_step15_request`): `caption`,
  `lyrics`, `language` (default `en`, a short code), `duration_seconds`
  (required, (0, 600]), `seed`. Optional, and refused by other families:
  `bpm` (30 to 300), `key_scale` (non-blank, at most 32 bytes, no control
  characters), `time_signature` (`2`, `3`, `4`, `6`), `shift` (1, 2 or 3;
  default 3) and `dcw` (default on). `steps` must be unset or 8;
  a session opened with the `dit` option on a guided DiT (SFT, base or
  XL SFT; XL turbo stays turbo) instead takes
  `steps` 1 to 200, `shift` 1 to 5, `dcw` default off and
  `guidance_scale`, `guidance_interval_start` and `guidance_interval_end`,
  which a turbo session refuses;
  `context_size` and `max_frames` are refused, as are the Drama 3 sampler
  fields. PCM means restyle (above).
- Over-length caption or lyrics are truncated, as upstream does, and the
  result reports `caption_truncated` / `lyrics_truncated`.
- Progress stages: `running` (session), `source` (restyle only), `text`,
  `condition`, `dit_step` 0..8 of 8 (fewer with a noise strength),
  `decode`. Output: interleaved stereo f32 at 48 kHz, bounded by
  its own limit (600 s of stereo) instead of the shared audio output limit.
- Admission: `ace_step15::open_bytes` (DiT file + 2 x text encoder + 3 x
  VAE + 512 MiB) = 8.12 GiB against a measured 7.64 GiB open footprint
  on M4 Max; one 10 s song adds 2.45 GiB, inside the shared music run
  estimate (2 GiB + 64 MiB per second) with little margin.
  Indicative whole-process peaks of one `turbospark-music generate` (M4 Max,
  36 GB, 2026-11-29, load average about 4 to 8, one run each, not a frozen
  row): 30 s 12.6 GiB, 60 s 13.4 GiB, 120 s 14.5 GiB. The slope is far under
  the estimate's 64 MiB per second, so long requests are over-estimated,
  while a 30 s request is about 1 GiB under the open footprint plus its run
  estimate. The macOS app offers whatever its copy of the admission rule
  allows up to 600 s; nothing past 120 s has been measured.
- Restyle admission: `ace_step15::restyle_run_bytes`, 9.5 GiB + 8 MiB per
  second of source on top of the resident footprint (the shared
  duration-based music estimate is not used). Measured on M4 Max
  (2026-11-29, one run each, not frozen rows), footprint above the 7.7 GiB
  open session: 8.2 GiB at 30 s, 9.3 at 120 s (9.75 from the CLI's whole
  process peak), 10.1 at 300 s; whole peaks 15.9, 17.0 and 17.9 GiB. The
  30 s VAE encode windows set the peak at every length. About 12.7 to
  14.5 GiB stays resident after a restyle and is reused, but admission
  counts it as occupied, so on a 36 GB Mac a further long restyle in one
  session has little headroom, and 24 GB Macs are refused. Wall time at
  30 / 120 / 300 s, host load average 6 to 10: about 31 / 126 / 395 s, of
  which encode 7 / 30 / 72 s, FSQ hints (one device call per 200 ms window
  and layer) 5 / 15 / 35 s.
- Tests: `crates/runtime/tests/ace_step15_session.rs` (validation by
  default, a real session ignored).
- CLI, indicative: `turbospark-music generate` rendered 30 s in 19.2 s
  (RTF 0.64, load 2.8 s) on M4 Max at host load average 15. The music
  CLI now checks each family's own bounds after resolving the model; only
  model-agnostic checks (positive duration, steps at least 1) run while
  parsing.

## Pitfalls found

- Reference environment: upstream requires transformers `>=4.51,<4.58`.
  Under 5.x, `from_pretrained` leaves every `Qwen3RotaryEmbedding.inv_freq`
  at zero, so the reference silently runs without RoPE while models
  built directly (the tiny fixtures) are fine. The real-checkpoint gate
  failed at 0.3 relative until the venv matched upstream's `uv.lock`.
  `gen_ace_step15_dit_fixtures.py` now refuses both conditions.
- The DiT drops its own attention masks (`attention_mask = None`,
  `encoder_attention_mask = None` in `AceStepDiTModel.forward`), so
  cross-attention sees every packed encoder position. Batched padded
  requests therefore attend to padding upstream; the port takes one
  unpadded request.
- Sliding layers use a symmetric window `|i - j| <= 128` over patch
  indices (2 latent frames per patch, so about 10 s each way).
- `silence_latent.pt` is a torch pickle (`[1, 64, 15000]` f32). The
  runtime must never unpickle it: `silence.rs` reads the pinned archive
  structurally and refuses any other layout.
- Upstream truncates captions at 256 and lyrics at 2048 tokens silently.
  The pipeline truncates the same way but reports it
  (`Encoded::truncated`). Only `TextEncoder` itself refuses over-length
  ids.

## Not ported

Gradio UI, the DJ chat (network keys), LoRA training, PMI scoring,
vLLM paths, `torch.compile` toggles, the fork's RAM tiers (our memory
admission decides), `cover-nofsq`, precomputed audio codes, and
per-device VAE window sizes (the windows are fixed here). Precomputed
audio codes reach the pipeline only from the planner, not from a request.

## Verification

```sh
cargo test -p turbospark-audio --lib music::ace_step15
```

Restyle inputs (tiny fixtures in `crates/audio/testdata/ace_step15_cover/`;
the second line needs a venv with torch and torchaudio):

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_cover_fixtures.py --tiled ../ACE-Step-1.5
<torchaudio venv>/bin/python -I crates/audio/tools/gen_ace_step15_cover_fixtures.py --source ../ACE-Step-1.5
```

Restyle on the real checkpoint (`<wav>`: any 48 kHz 16-bit stereo song of
at least 34 s; references stay outside the repository):

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_cover_fixtures.py \
  --real-tiled ../ACE-Step-1.5 <ckpt>/vae <wav> <out>/tiled
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/cover --cover <wav>
export TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_VAE=<ckpt>/vae
export TURBOSPARK_ACE_STEP15_COVER_REF=<out>/cover TURBOSPARK_ACE_STEP15_COVER_TILED_REF=<out>/tiled
cargo test --release -p turbospark-audio --lib -- --ignored --test-threads=1 real_restyle real_tiled_encode
cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored --test-threads=1 restyle tiled_encode
```

Repaint on the real checkpoint (`<wav>`: a 48 kHz 16-bit stereo song of
at least 12 s; the generator cuts it to 12 s plus 1000 samples):

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/repaint --repaint <wav>
export TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_REPAINT_REF=<out>/repaint
cargo test --release -p turbospark-audio --lib -- --ignored --test-threads=1 real_repaint
cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored --test-threads=1 repaint
```

ScragVAE (`<scrag>`: its install or download folder). The Metal tests load
the VAE from `TURBOSPARK_ACE_STEP15_VAE_DIR` when it is set:

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_vae_fixtures.py --real <scrag> <out>/scrag-vae
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/scrag-t2m --dcw --vae <scrag>
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/scrag-repaint --repaint <wav> --vae <scrag>
export TURBOSPARK_ACE_STEP15_VAE=<scrag> TURBOSPARK_ACE_STEP15_VAE_REF=<out>/scrag-vae
cargo test --release -p turbospark-audio --lib -- --ignored real_checkpoint_matches_diffusers
export TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_VAE_DIR=<scrag>
TURBOSPARK_ACE_STEP15_E2E_DCW_REF=<out>/scrag-t2m TURBOSPARK_ACE_STEP15_REPAINT_REF=<out>/scrag-repaint \
  cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored --test-threads=1 \
  real_metal_vae_matches_reference text2music_dcw repaint
```

SFT and base (`<sft>`, `<base>`: their install or download folders).
`gen_ace_step15_guidance_fixtures.py` writes the APG and schedule fixtures
(`crates/audio/testdata/ace_step15_guidance/`, checked by default). The
Metal and CPU tests load the DiT from `TURBOSPARK_ACE_STEP15_DIT_DIR`. A
guided repaint reference uses `--steps 2` (see SFT and base DiTs):

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_guidance_fixtures.py ../ACE-Step-1.5
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/sft-t2m --dit <sft>
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/base-t2m --dit <base> --steps 32 --guidance 5.5 --interval 0.2 0.85 --shift 2.5
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/sft-cover --cover <wav> --dit <sft> --steps 20
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/sft-repaint --repaint <wav> --dit <sft> --steps 2
export TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_DIT_DIR=<sft>
TURBOSPARK_ACE_STEP15_GUIDED_REF=<out>/sft-t2m TURBOSPARK_ACE_STEP15_COVER_REF=<out>/sft-cover \
TURBOSPARK_ACE_STEP15_REPAINT_REF=<out>/sft-repaint \
  cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored --test-threads=1 \
  guided_text2music restyle_matches repaint_matches
TURBOSPARK_ACE_STEP15_DIT_DIR=<base> TURBOSPARK_ACE_STEP15_GUIDED_REF=<out>/base-t2m \
  cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored guided_text2music
cargo test --release -p turbospark-runtime --test ace_step15_session -- --ignored guided
```

XL (`<xl-turbo>`, `<xl-sft>`: their install or download folders). The tiny
fixtures need the XL turbo folder for its modeling file and config shape;
the real references hold the whole model in f32 (about 21 GB peak), so run
one at a time and never beside a resident gate:

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_dit_fixtures.py --tiny-xl <xl-turbo>
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_dit_fixtures.py --real <xl-turbo> <out>/xl-turbo-dit
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/xl-turbo-t2m --dit <xl-turbo>
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/xl-turbo-t2m-dcw --dit <xl-turbo> --dcw
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/xl-sft-t2m --dit <xl-sft> --steps 2
TURBOSPARK_ACE_STEP15_DIT=<xl-turbo> TURBOSPARK_ACE_STEP15_DIT_REF=<out>/xl-turbo-dit \
  cargo test --release -p turbospark-audio --lib -- --ignored real_checkpoint_matches_reference
TURBOSPARK_ACE_STEP15_DIT=<xl-turbo> TURBOSPARK_ACE_STEP15_DIT_REF=<out>/xl-turbo-dit \
  cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored --exact real_metal_matches_reference
export TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_DIT_DIR=<xl-turbo>
TURBOSPARK_ACE_STEP15_E2E_REF=<out>/xl-turbo-t2m TURBOSPARK_ACE_STEP15_E2E_DCW_REF=<out>/xl-turbo-t2m-dcw \
  cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored --test-threads=1 text2music
TURBOSPARK_ACE_STEP15_DIT_DIR=<xl-sft> TURBOSPARK_ACE_STEP15_GUIDED_REF=<out>/xl-sft-t2m \
  cargo test --release -p turbospark-runtime --test ace_step15_metal -- --ignored guided_text2music
TURBOSPARK_ACE_STEP15_XL_TURBO_DIR=<xl-turbo> TURBOSPARK_ACE_STEP15_DIT_DIR=<xl-sft> \
  cargo test --release -p turbospark-runtime --test ace_step15_session -- --ignored --test-threads=1 guided xl_turbo
```

Planner (`<lm>`: its install or download folder). The generator needs
transformers and loguru beside torch; `--grid-only` rewrites only the
checked-in metadata fixtures and loads no model:

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_planner_reference.py \
  ../ACE-Step-1.5 <lm> <out>/planner
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_e2e_reference.py \
  ../ACE-Step-1.5 <ckpt> <out>/planner-e2e/meta --codes <out>/planner/meta
TURBOSPARK_ACE_STEP15_LM=<lm> TURBOSPARK_ACE_STEP15_PLANNER_REF=<out>/planner \
  cargo test --release -p turbospark-audio --lib -- --ignored real_planner
TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_PLANNED_REF=<out>/planner-e2e \
  cargo test --release -p turbospark-audio --lib -- --ignored real_planned_codes
TURBOSPARK_ACE_STEP15_ROOT=<ckpt> TURBOSPARK_ACE_STEP15_LM=<lm> \
  cargo test --release -p turbospark-runtime --test ace_step15_session -- --ignored real_planner
```

Tiny fixtures (`crates/audio/testdata/ace_step15_vae/`, `ace_step15_dit/`):

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_vae_fixtures.py
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_dit_fixtures.py <ckpt>/acestep-v15-turbo
```

Real checkpoint (ignored tests, references outside the repository):

```sh
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_vae_fixtures.py --real <ckpt>/vae <ckpt>/reference/vae
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_dit_fixtures.py --real <ckpt>/acestep-v15-turbo <ckpt>/reference/dit
# LoRA parity (needs peft 0.18.1 in the venv; adapter_config.json plus
# adapter_model.safetensors in <adapter>):
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_dit_fixtures.py --real <ckpt>/acestep-v15-turbo <ckpt>/reference/lora --lora <adapter> --strength 0.6
../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_text_fixtures.py <ckpt>/Qwen3-Embedding-0.6B <ckpt>/reference/text
TURBOSPARK_ACE_STEP15_VAE=<ckpt>/vae TURBOSPARK_ACE_STEP15_VAE_REF=<ckpt>/reference/vae \
TURBOSPARK_ACE_STEP15_DIT=<ckpt>/acestep-v15-turbo TURBOSPARK_ACE_STEP15_DIT_REF=<ckpt>/reference/dit \
TURBOSPARK_ACE_STEP15_TEXT=<ckpt>/Qwen3-Embedding-0.6B TURBOSPARK_ACE_STEP15_TEXT_REF=<ckpt>/reference/text \
  cargo test --release -p turbospark-audio --lib music::ace_step15 -- --ignored --test-threads=1
TURBOSPARK_ACE_STEP15_DIT=<ckpt>/acestep-v15-turbo TURBOSPARK_ACE_STEP15_LORA=<adapter> \
TURBOSPARK_ACE_STEP15_LORA_REF=<ckpt>/reference/lora \
  cargo test --release -p turbospark-runtime --test ace_step15_metal real_metal_lora_matches_peft -- --ignored
```

Measured on M4 Max (2026-11-27), worst relative error per stage:

| Gate | Tiny | Real checkpoint |
|---|---|---|
| VAE encode mean / decode | 2.7e-6 (sample) | 4.8e-6 / 2.8e-6 (2 s stereo) |
| Condition encoder | 3.1e-7 | 2.6e-7 |
| DiT, one step at t=0.75 | 2.5e-6 | 3.5e-6 (48 frames) |
| Turbo text2music, 8 steps | 3.5e-7 | 7.3e-6 (48 frames) |
| Text encoder caption hidden | n/a | 5.0e-6 (69 tokens) |
| FSQ tokens / indices | 5.4e-8 / 3 of 3 exact | 1.5e-8 / 10 of 10 exact |
| Detokenized cover hints | 4.4e-7 | 1.2e-6 (tokenize to hints chained: 1.3e-6) |
| Cover, 8 steps at strength 0.5 | 4.2e-7 | 6.1e-6 |

These are CPU f32 numbers on bf16 weights widened to f32. They say
nothing about bf16 compute, quality or speed. The real DiT gate holds
about 13 GB resident and takes about 4 minutes on the CPU.

Metal path (`cargo test -p turbospark-runtime --test ace_step15_metal`,
real gates with `--ignored`), same reference arrays, M4 Max:

| Gate | Tiny | Real checkpoint |
|---|---|---|
| Condition encoder | 3.6e-7 | 2.7e-7 |
| DiT, one step | 2.1e-6 | 2.7e-6 |
| Turbo text2music, 8 steps | 3.7e-7 | 5.8e-6 |
| FSQ tokens / indices | 5.4e-8 / exact | 1.5e-8 / exact |
| Cover hints / cover 8 steps | 3.6e-7 / 3.8e-7 | 1.0e-6 / 3.0e-6 |

Indicative timing, not a frozen row (one run, host load average 8 to 17
from other sessions, warm-up forward discarded): 30 s of audio (750
frames, 300 encoder tokens), DiT resident 2.93 GiB, one forward 1.39 s,
the 8-step turbo loop 11.1 s.

Where the DiT time goes (one forward at 30 s, same caveats): device
linears 0.76 s (270 calls), device attention 0.23 s (36 calls), host
0.41 s, of which about 0.26 s is banded attention for the 12 sliding
layers (measured by rerunning with every layer full). The DiT is
GEMM-bound; a windowed device attention would save under 20%.

VAE on Metal, same reference arrays: tiny worst 2.3e-6, real 2 s
stereo worst 5.2e-6 (encoder mean), decode 3.0e-6. Tiled decode at
chunk 512 / overlap 64 latent frames is bit-identical to the untiled
decode (the receptive field fits inside the overlap). 30 s of audio,
indicative: host decode about 30 s (10.1 s measured at 10 s), Metal
decode 11.2 s with direct transposed convs, 8.7 s with phase-split
transposed convs, 7.6 s once the phase interleave is threaded (device
convs 6.9 s of it, 116 calls). Metal encode of 30 s is about 6 s. The
remaining VAE time is the F32 tiled conv kernel itself (roughly 0.4
TFLOP/s on these shapes).

End to end (`real_*_text2music_matches_reference`, reference from
`tools/gen_ace_step15_e2e_reference.py`, 10 s, replayed noise):

| Path | Latents | Audio | Wall time, 10 s song |
|---|---|---|---|
| CPU | 1.3e-5 | 9.7e-6 | text 0.6 s, condition 1.6 s, sampling 28.6 s, decode 10.0 s |
| Metal | 1.1e-5 | 6.7e-6 | 6.3 s total: text 0.42, condition 0.41, sampling 3.3, decode 2.2 |
| CPU, DCW | 1.3e-5 | 1.1e-4 | sampling 11.1 s (quieter host), decode 10.9 s |
| Metal, DCW | 1.1e-5 | 9.6e-5 | 6.7 s total: sampling 3.6, decode 2.3 |

The DCW audio gap is ten times the plain one with the same latent gap
because the decoder is ten times more sensitive at that louder operating
point: perturbing the reference latents by about 1e-4 moves the
diffusers decode by 1.1e-4 for the DCW latents and 1.1e-5 for the plain
ones. DCW itself matches upstream's `DCWCorrector` over pytorch-wavelets
within 1.1e-7 (`testdata/ace_step15_dcw/`, 8 cases, all modes, odd and
even lengths); its cost is negligible next to the DiT.

Metal timing is the second run after a warm-up, host load average 11 to
16, not a frozen row. Prompt strings match upstream's helpers in all 10
fixture cases (`testdata/ace_step15_prompt/`), and token ids match the
upstream tokenizer call exactly, including a lyric truncated from 4010
to 2048 tokens.
