# ACE Music V1 Flash (`ace_flash`)

The three models of ACE Music V1 Flash: a language model writes a plan and
music tokens from a caption and lyrics, a diffusion transformer turns the
tokens into latents, and a decoder turns those into 48 kHz stereo. The
drafter is not ported. By [ACE Music](https://acemusic.ai); what its license
asks is in [its page](../../../../../docs/audio/ace_music_flash.md).

Status: the transformer and the decoder run on the CPU (this module) and on
Metal (`crates/runtime/src/ace_flash.rs`). The language model runs on Metal
only (`crates/runtime/src/ace_flash_lm.rs`); its stage rules are here. All
three match upstream's own MLX code on tiny seeded weights and on the
released ones. `crates/runtime/src/ace_flash_song.rs` runs all three for the
app, the command line and music sessions, and
`crates/catalog/src/ace_flash_install.rs` installs them.
[Some things are not verified](#not-verified).

## Pins

[pins.json](pins.json) lists the size and git blob of every file of the
weights revision that the port will need, and the SHA-256 of those stored in
LFS or downloaded. The drafter's small file still has `"sha256": null`:
Hugging Face publishes no SHA-256 for files outside LFS, so it has to be
computed from a download.

| What | Pin |
|---|---|
| Code | `ACE-Music/ACE-Music-V1-Flash` (GitHub) at `7b525551f3419b2e106d848f5ed413a2f0b0c84a`, Apache 2.0 |
| Weights | `ACE-Music/ACE-Music-V1-Flash` (Hugging Face) at `24af681c6be59f85cca8213a898de2e0b854ea04`, ACE Music v1 Flash Community License Agreement |

The weights license forbids training other models on the weights or on what
they produce. The committed fixtures hold neither: their weights are random.

## Files

- `plan.rs`: the language model's prompts, and the plan it writes.
- `stages.rs`: the sampling rule, the guard against a stuck sampler, and the
  driver that writes a plan and then music tokens.
- `lm.rs`: the constants of the language model's loop.
- `prompt.rs`: caption and lyric texts, token caps (512 and 2048).
- `tower.rs`: the gated-delta and attention layers both towers share, the
  refiner, and `Placement`, which says where they run.
- `dit.rs`: text encoders, conditioning, one window, the sampler, the noise.
- `timeline.rs`: which frames each window covers and how windows are joined.
- `decoder.rs`: latents to PCM, with the 2-D stack behind `SpectrumStack`.

## The language model

A dense Qwen 3.5 network of 24 layers whose layers 8 to 15 run `depth` times
per token (1 to 3, default 2). Every pass shares the weights and keeps its own
attention and recurrent state. In front of each pass a small update mixes the
stream with a vector written on the first one.

It is the model family `AceFlashLoop`, persisted as `ace_flash_loop`. Its
`config.json` says `qwen3_5` and its tensors are a plain Qwen 3.5's, so
nothing can tell it from one, and a Qwen run of it is fluent and wrong. The
family is therefore stated by the caller, never inferred:
`repack::write_ace_flash_lm_install` writes the install from the release's
`lm-mlx-4bit/` folder, and only `AceFlashLm::open` opens it. A chat open
refuses the family by name. The generic installer refuses the released
repository because its top-level `config.json` names no model type. It would
accept a copy of `lm-mlx-4bit/` published as a repository of its own, as a
plain Qwen: nothing checks for that.

The open lays the passes out as layers of a longer plain model (32 at depth
2) that point at the same weights, so the dense Qwen code runs unchanged
(`crates/runtime/src/families/qwen/looped.rs`). Attention uses the barrier
kernel and the prompt runs token by token: this family has no verdict of its
own for the faster arms.

**Starting state.** The first pass of position `n` starts from row `n` of a
table that the checkpoint does not contain: MLX's
`random.normal([24576, 2048], bfloat16, key(42)) / sqrt(2048)`. Upstream's
PyTorch backend draws a different one, so MLX is the reference. `lm.rs`
computes a row when it is needed. It follows MLX's rounding step by step; 40
of the 50,331,648 values differ, by one or two bf16 steps, because the GPU
rounds a logarithm differently. Moving one value in every row by a step
changes the depth 2 logits by a mean KL of 1e-12.

**Stages.** A plan (YAML between `<think>` tags, at most 1,024 tokens, five
attempts), then music tokens only, 25 per second. Fields the caller gives are
written into the plan, and the model goes on from there. The repetition
penalty is `penalty ^ count` over the last 50 music tokens. A run of 16 equal
tokens counts as a stuck sampler: it is cut and the stage restarted, up to
three times. Two things differ from upstream on purpose: text over 4,096
characters is refused instead of cut, and missing vocal language is an error
instead of a guess. Random draws differ too, so a seed does not repeat
upstream's song.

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
Of the language model: the ABC score stage, cover scores, the drafter, batched
songs and the 8-bit and PyTorch weights. Upstream's export, which sets
loudness to -16 LUFS and softens peaks, is not ported either: raw decoder
output can exceed 1.0 (the test song peaks at 1.20 and clips 36 samples).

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

### Language model

Every depth is compared in the same precision: upstream's network run in
float32 with the loop constants as shipped. Bounds were set before the port
produced a logit. "Shipped" is upstream's own bf16 run against the same.

| Weights | Measure | Depth 1 | Depth 2 | Depth 3 | Bound |
|---|---|---|---|---|---|
| Tiny, 40 positions | largest logit difference | 4.1e-3 | 5.2e-3 | 4.1e-3 | 2e-2 |
| Released, 120 positions | mean KL (nats) | 9.3e-6 | 8.7e-6 | 8.8e-6 | 1e-3 |
| | largest KL | 2.8e-5 | 1.7e-5 | 1.9e-5 | 1e-2 |
| | top-1 agreement | 1.0 | 1.0 | 0.992 | 0.97 |
| | shipped, mean KL | 6.3e-4 | 6.0e-4 | 5.6e-4 | |

Two kinds of input changed after the first runs, neither of them a bound:

- The first tiny fixture missed the bound by far (0.71). Upstream's own
  float16 run missed its float32 one by 1.9 to 4.5 on those weights, so they
  amplified rounding and could not have judged any port. The weights were made
  quieter twice: the second fixture still missed at depth 3, by a hair (0.02001),
  with upstream's float16 run at 0.011. The generator now refuses a fixture
  whose float16 run uses more than half the bound.
- The released weights were first scored on 24 positions, where a top-1 bound
  of 0.97 means all 24. Depth 3 missed it with 23: upstream's two best tokens
  there are 0.008 apart, half a step of the float16 logits this engine
  returns. The same text scored over 120 positions gives 119 of 120.

Prompt and stepped logits are byte-identical. The sampling rule, the prompts,
the plan and the guard are tested against cases recorded from upstream's own
functions (`testdata/ace_flash_lm/rules.json`), and the released tokenizer
gives upstream's ids for the reference prompt.

Edits were made one at a time here too: 28 in the loop and its setup, 35 in
the stage rules. The logit test catches a skipped second pass (0.93 against the
0.02 bound) and passes that share or swap their recurrent state, conv tail or
keys. The weakest catch is swapping keys at odd positions at depth 2 only,
0.024. Four stage-rule edits first survived (penalty applied once, penalty
window ignored, the same seed on a retry, unquoted `no`). Cases were added for
them, and each now fails a test.

### Edits that must fail

Each gate of the transformer and the decoder fails when its step is broken: 48
edits were made one at a time (11 in the decoder, 22 in the transformer, sampler and timeline, 15 in the Metal
kernels and their setup) and a test caught every one. They include removing
the refiner, its scale or its row offset, dropping a mask, swapping midpoint
for Euler, and leaving out the second tile of a convolution. Where the
test measures an error, the edit left at least 1.6e-3.

```sh
cargo test -p turbospark-audio --lib ace_flash
cargo test -p turbospark-runtime --test ace_flash_metal

cargo test -p turbospark-runtime --test ace_flash_lm

# full decoder width, seeded weights
cargo test --release -p turbospark-runtime --test ace_flash_metal -- --ignored full_width

# released weights; add TURBOSPARK_ACE_FLASH_DEVICE=cpu for the host
TURBOSPARK_ACE_FLASH=<weights root> TURBOSPARK_ACE_FLASH_REF=<references> \
  cargo test --release -p turbospark-runtime --test ace_flash_metal -- --ignored --nocapture released
TURBOSPARK_ACE_FLASH=<weights root> TURBOSPARK_ACE_FLASH_REF=<references> \
  cargo test --release -p turbospark-runtime --test ace_flash_lm -- --ignored --nocapture

# one song from text to WAV
TURBOSPARK_ACE_FLASH=<weights root> TURBOSPARK_ACE_FLASH_OUT=<folder> \
  cargo test --release -p turbospark-runtime --test ace_flash_song -- --ignored --nocapture
```

Fixtures come from
`crates/audio/tools/gen_ace_flash_{decoder,dit,session,lm}_fixtures.py`,
which run upstream's code from a checkout of the pinned revision. With
`--real <weights root> --out <references>/decoder` (or `/dit`, `/lm`) all but
`session` write the references for the released weights, outside the repository.

## Not verified

- **How it sounds, beyond one song.** One 30 second song was rendered at
  depth 2. One person listened and said it sounds great. Other styles,
  languages, depths and longer songs have not been judged by ear.
- **Songs as a whole against upstream.** Each stage is compared on its own.
  Draws differ, so whole songs cannot be.
- **Speed and memory.** Single readings on an M4 Max, not benchmarks.
  - Language model, depth 2, 750 tokens with their prompt: 95, 107 and 114
    tokens/s over three runs (25 per second is real time), after a plan of 4
    to 5 s. Peak memory footprint 1.16 GB.
  - Transformer: 44 s for the 256 frame window and 90 s for the 750 frame one,
    which adds 19.76 s of song. Slower than real time. Later, after the
    kernel change described below, the parity test's 750-frame stage took
    59 s against 91 s with `TURBOSPARK_ACE_FLASH_STEEL=0`, with both arms
    run back to back.
  - Decoder: 8 s and 20 s for the same windows. Peak memory footprint of
    transformer and decoder together 6.7 GB (6.5 in another run).
  - The 90 s were 61 s of GPU work, 7 s of submitting and waiting for 6,971
    command buffers, and 22 s on the host. The projections took about two
    thirds of the wall time on `music3_linear_tiled_32x32`, at about 2.8
    TFLOP/s of device time.
  - Now the projections run on a Steel GEMM (`Music3Weight::steel_for_f32`,
    `crates/gpu/src/dense_bf16_steel.rs`). It takes F32 activations against
    the BF16 weights, widened exactly as they are staged, and runs at about
    7.5 TFLOP/s at 1,000 rows. It gives the tiled kernel's bits: both step K
    through 8-wide matrix units in order. The real-weights test's errors are
    unchanged to the last digit.
  - Attention ran one threadgroup per query and head, 72 ms per backbone
    layer at 1,000 rows. It now runs as two Steel GEMMs and a row softmax
    (`Music3Device::attention_gemm_f32`) in 4.6 ms. It is still float32, in
    another summation order, and within 2e-7 of float64 like the old kernel.
  - `TURBOSPARK_ACE_FLASH_STEEL=0` restores both. `cargo run --release -p
    turbospark-gpu --example ace_flash_dit_bench` times old against new at
    the real shapes.
  - A CPU profile of the 750-frame stage after the change: about 47% of the
    calling thread waits on the GPU, and most of the rest copies activations
    into and out of Metal buffers (one upload and one readback per
    projection, about 4 ms of a 7 ms projection call). Keeping a layer's
    activations on the device in one command buffer is the next step.
- **The long window on the CPU**, skipped for time.
- **Linux.** This module has no platform code, but the cross-target check did
  not run here (the target is not installed).
