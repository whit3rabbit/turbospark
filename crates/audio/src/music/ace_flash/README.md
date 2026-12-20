# ACE Music V1 Flash (`ace_flash`)

The diffusion transformer and the audio decoder of ACE Music V1 Flash:
music tokens, a caption and lyrics in, 48 kHz stereo out. Nothing here
writes music tokens. The language model, its drafter, the install and every
user-facing surface are separate work (see
[the roadmap](../../../../../docs/audio/ace_music_flash.md)).

Status: both stages run on the CPU (this module) and on Metal
(`crates/runtime/src/ace_flash.rs`) and match upstream's own MLX code on tiny
seeded weights and on the released ones. Nothing calls them yet, and
[some things are not verified](#not-verified).

## Pins

[pins.json](pins.json) lists the size and git blob of every file of the
weights revision that the port will need, and the SHA-256 of those stored in
LFS or downloaded. Seven small language-model and drafter files still have
`"sha256": null`: Hugging Face publishes no SHA-256 for files outside LFS, so
it has to be computed from a download.

| What | Pin |
|---|---|
| Code | `ACE-Music/ACE-Music-V1-Flash` (GitHub) at `7b525551f3419b2e106d848f5ed413a2f0b0c84a`, Apache 2.0 |
| Weights | `ACE-Music/ACE-Music-V1-Flash` (Hugging Face) at `24af681c6be59f85cca8213a898de2e0b854ea04`, ACE Music v1 Flash Community License Agreement |

The weights license forbids training other models on the weights or on what
they produce. The committed fixtures hold neither: their weights are random.

## Files

- `prompt.rs`: caption and lyric texts, token caps (512 and 2048).
- `tower.rs`: the gated-delta and attention layers both towers share, the
  refiner, and `Placement`, which says where they run.
- `dit.rs`: text encoders, conditioning, one window, the sampler, the noise.
- `timeline.rs`: which frames each window covers and how windows are joined.
- `decoder.rs`: latents to PCM, with the 2-D stack behind `SpectrumStack`.

## What upstream really does

Read from the runtime code at the pin. Several of these differ from its
documentation or config files.

- **Sampler.** Midpoint, 16 intervals, two model calls each: **32
  evaluations per window**, shift 1.0. `dit/config.json` says 50 steps and
  `docs/HOW_IT_WORKS.md` says 16 evaluations. `cfg_scale` is 1.0, so there is
  no unconditional pass.
- **Windows.** The first window is 256 frames (10.24 s), not 768. Each later
  one is the previous length plus 512, capped at 768 (30.72 s), and repeats
  `min(previous, 256)` frames. All but the last `redo` (12, 16 or 32,
  default 16) repeated frames are held fixed.
- **Noise.** Every window draws the same `(768, 128)` normal array from the
  song's seed. A shorter window uses its first rows.
- **Refiner.** Layers 18 to 23 of the backbone carry extra tensors, and
  upstream refuses to render without them. So does this port.
- **Padding.** Upstream pads and masks batches. Padding never reaches a valid
  row, so the port runs only valid rows and has no masks.
- **Precision.** The shipped DiT is bf16 except `silence_latents` and the
  refiner scales. Upstream's MLX path runs it in bf16, quantizes both text
  encoders to 4 bits at load, and runs the decoder in fp16. This port
  computes in f32.
- **Decoder chunks.** The MLX audio worker decodes each window from its first
  new sample, with no extra tail.

## Not ported

Guidance (`cfg_scale` other than 1, refused when the config loads), the `ab3`
and `euler` samplers, `full_context` whole-song rendering, retakes, forks and
resume, and language detection (`py3langid`): the caller names the language.

## Parity

Error is the largest absolute difference over the reference's peak, on an
M4 Max, against upstream's code in f32 (MLX) or f64 (PyTorch). The bounds were
set before the Metal and MLX runs and have not been moved.

Tiny seeded weights, run by default:

| Stage | Against | CPU | Metal | Bound |
|---|---|---|---|---|
| Decoder, one chunk | MLX | 2.68e-6 | 2.73e-6 | 1e-5 |
| Decoder, three chunks | MLX | 2.26e-6 | 2.38e-6 | 1e-5 |
| Caption encoder | MLX / PyTorch | 5.5e-7 / 2.0e-7 | 7.0e-7 / 4.1e-7 | 5e-6 |
| Lyric encoder | MLX / PyTorch | 6.5e-7 / 3.2e-7 | 5.4e-7 / 2.5e-7 | 5e-6 |
| One velocity | MLX / PyTorch | 3.22e-6 / 2.21e-6 | 3.30e-6 / 2.72e-6 | 5e-6 |
| First window | MLX / PyTorch | 1.66e-6 / 1.45e-6 | 1.47e-6 / 2.06e-6 | 5e-6 |
| Window with overlap | MLX / PyTorch | 1.25e-6 / 8.3e-7 | 7.7e-7 / 1.10e-6 | 5e-6 |
| Window noise | MLX | 1.24e-7 | host | 5e-7 |

The released weights, run by hand. "Shipped" is how far upstream's default
precision (bf16, 4-bit text encoders, fp16 decoder) lands from its own f32
result. The gate asks the port to be ten times closer than that.

| Stage | CPU | Metal | Shipped |
|---|---|---|---|
| Decoder, 8 frames | 6.2e-6 | 9.1e-6 | 1.7e-3 |
| Decoder, 150 frames | not run | 1.07e-5 | 4.4e-3 |
| Caption encoder | 9.4e-6 | 7.6e-6 | 3.0e-1 |
| Lyric encoder | 6.1e-7 | 6.1e-7 | 1.2e-2 |
| One velocity, 256 frames | 2.3e-6 | 2.3e-6 | 1.4e-2 (own input) |
| First window, 256 frames, 32 evaluations | 1.31e-5 | 1.76e-5 | 3.1e-1 |
| Window of 768 frames, 256 repeated, 32 evaluations | not run | 6.5e-6 | 2.4e-2 |

These windows use random music tokens and noise, a fixed caption and lyrics.
Caption and lyric token ids equal upstream's exactly. The lyric and velocity
rows agree on both devices by chance: 9 in 10 of the values differ, by at
most 7e-7.

Texts, window spans and crossfades match upstream exactly or within 2e-7.

On the tiny weights upstream disagrees with itself by about as much: its
PyTorch transformer in f32 is 2.5e-6 from its f64 result on the velocity, and
its MLX f32 one is 4.0e-6 from the same.

The first transformer fixtures put the velocity at 5.3e-5 and failed the
bound. Upstream's own f32 was 4.9e-5 from its f64 on those weights, so they
amplified rounding rather than showing an error. The fixture's output
projections were scaled down; the bound was not touched.

The fixtures are too narrow to fill a Metal tile, so
`crates/runtime/tests/ace_flash_metal.rs` also holds the kernels to the CPU
port at larger shapes: the recurrence at head dimensions 128, 256 and 20
(6.7e-7 at worst, bound 2e-6) and convolutions across several partial tiles
(8.2e-7, bound 1e-5).

At the checkpoint's decoder width (128) on seeded weights, two frames differ
from the CPU port by 4.5e-6, and a whole 128-frame chunk (5.12 s) completes
on the device. That run is ignored by default.

Each gate fails when its step is broken: 48 edits were made one at a time (11
in the decoder, 22 in the transformer, sampler and timeline, 15 in the Metal
kernels and their setup) and a test caught every one. They include removing
the refiner, its scale or its row offset, dropping a mask, swapping midpoint
for Euler, and leaving out the second tile of a convolution. Where the
test measures an error, the edit left at least 1.6e-3.

```sh
cargo test -p turbospark-audio --lib ace_flash
cargo test -p turbospark-runtime --test ace_flash_metal

# full decoder width, seeded weights
cargo test --release -p turbospark-runtime --test ace_flash_metal -- --ignored full_width

# released weights; add TURBOSPARK_ACE_FLASH_DEVICE=cpu for the host
TURBOSPARK_ACE_FLASH=<weights root> TURBOSPARK_ACE_FLASH_REF=<references> \
  cargo test --release -p turbospark-runtime --test ace_flash_metal -- --ignored --nocapture released
```

Fixtures come from `crates/audio/tools/gen_ace_flash_{decoder,dit,session}_fixtures.py`,
which run upstream's code from a checkout of the pinned revision. With
`--real <weights root> --out <references>/decoder` (or `/dit`) the first two
write the references for the released weights, outside the repository.

## Not verified

- **How it sounds.** Real music tokens need the language model.
- **Speed and memory.** Nothing was measured on a quiet machine. On a busy one
  the Metal run took 73 s for a 10.24 s window and 127 s for a 30.72 s one, so
  it is far slower than real time. Every projection, attention and recurrence
  is its own round trip to the device, with the rest on the host.
- **The long window on the CPU**, skipped for time.
- **Linux.** This module has no platform code, but the cross-target check did
  not run here (the target is not installed).
