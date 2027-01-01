# Anima Turbo: Swift app implementation and timings

Status: runs in the Swift app and through `turbospark image` on the vendored Swift + MLX package
`swift/TurboSparkApp/Vendor/Anima`. Text to image, one image at a time, no
guidance, 512 to 1024 pixel sides in multiples of 16. The native Rust/Metal
runtime in `crates/image` does not run it.

Anima is a 2B anime and illustration model built on NVIDIA Cosmos-Predict2.
It is not a general photo model. How steps, sampler and parity were decided is
in [ANIMA_PHASE0.md](ANIMA_PHASE0.md).

## Pinned inputs

- Repository `mflux-community/anima-turbo-mflux-q8`, revision
  `02978337f7bd0b32d5e0ce6c189b79300fe81ff2` (Turbo v1.1, 8-bit, 4.0 GB).
  Upstream has v1.2 and v1.2b. They are newer and have no parity evidence here.
- Catalog row `anima-turbo-mlx-8bit`, family `anima-turbo`. The family applies
  only to ids under `mflux-community/anima-turbo-mflux-`. Base and Aesthetic
  need guidance and about 30 steps, so they must not match it.
- An install is about 4 GB: the source tree the MLX runtime reads, plus a small
  `.gturbo` folder with the manifest and tensor indexes. Installs made before
  this also hold a 3 GB packed copy that nothing reads.
- License: CircleStone Labs Non-Commercial License. The model is for
  non-commercial use. Generated images may be used commercially. The mflux
  repository has no license file, so the app links the original at a pinned
  revision and shows "Built on NVIDIA Cosmos".

## From the command line

```sh
turbospark pull anima-turbo-mlx-8bit
turbospark image --model anima-turbo-mlx-8bit --output witch.png \
  --prompt "masterpiece, best quality, score_7, safe, 1girl, witch hat, lantern"
```

`turbospark-image` cannot run MLX itself. For this family it starts
`turbospark-image-mlx` (`swift/TurboSparkApp/Sources/TurboSparkImageMLX`), which
the app ships in `Contents/Helpers`. It looks in the app the command belongs to,
then in `/Applications/TurboSpark.app`. Without the app it says so and stops.
`TURBOSPARK_IMAGE_MLX_BIN` names another helper, for development.

MLX loads `mlx.metallib` beside the executable first, so the helper has a link
to the app's kernels (MLX 0.30.6) there. Up to v0.20.0 the OpenKind daemon's
file (MLX 0.32) sat beside the app, and the app's MLX models ran on it. With
those kernels the seed 42 image differs from the one below by a mean of 6 levels
in 255 (23 dB), with no visible loss of quality.

One command took 19.9 s, model load included, and drew the same PNG as the
benchmark. The CLI and the app share one install.

## LoRAs

A LoRA is a small add-on file that changes the style of the images. Up to 8 can
be used at once, each with its own strength.

- **App:** on the Images page, with Anima Turbo selected, the LoRA menu beside
  Style. Manage LoRAs adds a `.safetensors` file, and takes its trigger words
  and source link. Each LoRA in use has a strength slider (0 to 1.5). Trigger
  words go into the prompt only when clicked.
- **Command line:** `turbospark image --lora PATH[:STRENGTH]`, repeatable.
- **Image API:** `"loras": [{"name": "my-style", "strength": 0.6}]`, by the
  name shown in the app. A path is refused. See
  [API_WORKSPACE.md](API_WORKSPACE.md).

The app copies files to `~/.turbospark/loras/anima-turbo/`. The PNG's
Description field names the LoRAs and strengths used, and an image without
LoRAs holds no text. Each LoRA has its own license, and Anima's applies too. A
LoRA can make images more adult, even with `safe` in the prompt.

Plain LoRA files in the kohya and PEFT (ComfyUI) key styles work. LoKr, LoHa,
DoRA, text encoder LoRAs, and files for other models are refused with the
reason, and so is a file with any key that has no matching layer: nothing is
skipped silently. Files are treated as untrusted. Only `.safetensors` is read,
by a parser with size and shape limits
(`Vendor/Anima/Sources/Anima/AnimaLoRAFile.swift`).

The LoRA runs beside the 8-bit layer and is not merged into it. Merging and
rounding back to 8 bits loses 17 to 21 percent of the LoRA's effect. Adding,
removing or changing one needs no model reload. Strength 0 and removal give the
plain image again, bit for bit.

Checked with these files, all rank 32 over the same 448 transformer layers.
None changes the text encoder or the text adapter. Error is against mflux, as a
share of the LoRA's own effect.

| File | SHA-256 starts | Key style | Strength | Error |
| --- | --- | --- | --- | --- |
| Flat Style (`16.5flat 1V`), Civitai 3086714 | `c542ea8b` | kohya, alpha 32 | 0.6 | 3.4e-5 |
| Masterpiece v5.1, Civitai 929497 | `b330b46d` | PEFT, no alpha | 1.0 | 4.5e-5 |
| Highres Aesthetic Boost, Civitai 2540444 | `db5b2dcc` | PEFT, no alpha | 1.0 | 6.7e-5 |

Speed and memory, 1024 x 1024, one run each in a fresh process on the M4 Max
with other programs open. The time differences are within the noise.

| Run | Denoising | Peak |
| --- | --- | --- |
| No LoRA | 16.5 s | 9.6 GiB |
| One LoRA | 16.8 to 17.6 s | 9.8 to 9.9 GiB |
| All three | 16.9 s | 10.7 GiB |

Aesthetic Boost draws a fake signature or watermark in a corner, at strength
0.5 as well as 1. That is the LoRA, not the engine.

## How it differs from the other image families

- It has two tokenizers. `tokenizer/` is Qwen and `tokenizer_2/` is T5. The
  text adapter reads T5 ids over Qwen3 hidden states.
- The installer must not apply Z-Image configs. `normalize_mflux_source` would,
  so Anima has its own branch that writes only a scheduler record.
- The context is zero-padded to 512 tokens and the padding is not masked. It is
  part of the conditioning.
- The VAE is the 16-channel Qwen-Image one, not the 64-channel 2.1 one.
- Everything stays loaded between images. Loading takes about 2 s.

The composer shows the model card's recommended opening tags and says that
adult images are possible without `safe`. The app never changes the prompt.

## Measured on an M4 Max, 36 GB

`AnimaMLXBenchmark`, 1024 x 1024, 8 steps, `er_sde`, seed 42, one fresh process
per row, load time included, AC power.

| Run | Seconds | Denoising | Peak `phys_footprint` |
| --- | --- | --- | --- |
| First three, other apps busy | 18.0, 20.6, 19.1 | 15.3 to 16.2 s | 9.6 GiB |
| Four, quieter host | 17.2, 16.8, 17.3, 19.2 | 14.5 to 16.8 s | 9.6 GiB |

- Seven processes and three warm repeats gave the same PNG, byte for byte.
- The peak comes from the VAE decode. Denoising stays near 6 GiB.
- The frozen Z-Image Turbo row in [BENCHMARKS.md](BENCHMARKS.md) is 57.6 s. The
  two were not run side by side, and they draw different things.

## Speed experiments

Each was compared in alternating fresh processes, with the image checked by eye.

| Experiment | Result | Decision |
| --- | --- | --- |
| bf16 weights instead of 8-bit | Faster in all 8 pairs. Quiet pairs: 13.5 against 14.6 s of denoising (medians) | Not shipped yet. About 1 s saved for 1.6 GB more download and 1.6 GiB more memory (11.2 GiB) |
| One weighted token instead of the zero padding | 14.0 against 14.4 s, 4 pairs | Declined. About 2 percent, and bf16 rounding changes the image |
| 4-step community LoRA baked into Base, bf16, `euler` | 8.8 s in total, 6.5 s denoising | Declined: image defects. See below |

The 4-step model is `sorryhyun/anima-turbo-4step` v5 at
`98596547a42978a7a4572d1bdecc2e57c26e05bb`, merged locally into
`anima-base-v1.0`. On the 12 Phase 0 prompts it followed the prompt as well as
Turbo or better in most, and it kept the reader and cats in both bookshop
scenes. One sign read "HIELLO", and 3 of 12 images had a fake signature. Its
style differs from Turbo. Declined by user decision on 2026-12-31: the image
defects are not worth the time saved.

Not tried: caching steps or residuals. It darkened and softened Z-Image, and
mflux reports that it breaks Anima's composition.

## Checks

- `make swift-test-anima`: schedule, `er_sde` golden values, rotary table, patch
  order, tensor names, missing tensors, and the 2D decoder against `conv3d`.
  Wrong temporal tap, skipped missing-tensor check, wrong solver integral and
  wrong noise key were each introduced by hand, and each failed a test.
- `make swift-test-anima` also covers LoRAs: key names, limits, hostile files,
  layer math, and the compiled step after a change.
- LoRA parity on the real weights, `AnimaLoRAParityTests`. Set
  `ANIMA_TEST_MODEL`, `ANIMA_TEST_REFERENCE` and `ANIMA_TEST_LORAS`, a folder
  with one folder per LoRA. Each holds the file and a `reference.safetensors`
  with mflux's velocity for the `tags` prompt of the Phase 0 reference, drawn
  with the LoRA unmerged.
- `ServedImageMetalTests.testLoRAByNameThroughHTTP` with
  `TURBOSPARK_TEST_SERVED_LORA` and a scratch `TURBOSPARK_HOME`: a LoRA by name
  through the image API, an unknown name, and a plain image after it.
- Parity on the real weights: [ANIMA_PHASE0.md](ANIMA_PHASE0.md).
- `AnimaEndToEndTests` (`TURBOSPARK_ANIMA_E2E=1` and a scratch
  `TURBOSPARK_HOME`): catalog install, image, cancel, same-seed repeat, unload.
- `ServedImageMetalTests` with
  `TURBOSPARK_TEST_SERVED_IMAGE_ALIAS=anima-turbo-mlx-8bit`: the HTTP route.
