# Splash comparison: a faster verify tile, and M1/M2 handling

December 2026. A read of `incoai/splash`, a Metal engine for the Qwen and Muse
families, and of `paperniuk/splash`, a fork that ports it to M1 and M2. Two
questions: does either make Qwen3.8-27B with DFlash2 faster on an M3 or later,
and what does an M1 or M2 need from this engine.

- **Speed:** DFlash2 decode on the 27B is about 10% faster at the median, from
  running our 8-row INT4 tile only while the drafter is in use, as Splash does.
- **Splash is still ahead** on the same weights and drafter: 1.2 to 1.4x on
  decode and 2.5x on a cold 2,940-token prompt.
- **The layout lever:** the M1/M2 port has nothing for a newer Mac, and its README says
  so. Splash's weight layout does. In a kernel bench it takes the 8-row INT4
  tile from about 1.25x of a one-row GEMV to about 1.03x. On the 27B it adds 10
  to 13% to DFlash2 decode, for 16 GiB of process memory and a slower open. It turns
  on by itself when DFlash2 will run and enough memory is free
  ([rule](designs/int4-strips.md#when-it-turns-on)).
- **M1/M2:** this engine had two of the failures the port documents. Both are
  handled now, by GPU family. **None of it has run on an M1 or M2.**

## Pinned sources and license

- `incoai/splash` at `4250b866` (1.9.1), Apache-2.0.
- `paperniuk/splash`, branch `apple7-m1-1.8.2`, at `ddce98d8`, Apache-2.0.
- Ideas are reimplemented here and no code was copied, so there is no NOTICE
  entry. Speeds quoted from either repository are theirs, not ours.

## Decision table

| # | Idea | Status |
|---|---|---|
| 1 | Weights in 64-row strips, for the INT4 tile | **Auto**, rearranged at open when memory allows: +10 to 13% DFlash2 decode, 16 GiB of process memory. Muse Glimmer 1.5 gains 13% and takes it only when asked by name |
| 1b | The same for Qwen4's K-quant experts | Layout not adopted. Wider loads on today's layout get most of the gain and are the **default** ([QWEN4_EXP.md](QWEN4_EXP.md#weight-layout-for-the-matrix-unit-expert-pair-2026-12-22)) |
| 2 | Flat verify only while a drafter is in use | **Default** for DFlash2 on dense Qwen (+10% decode at the median) and Muse Glimmer 1.5, where drafting loses to plain decode without it ([DFLASH2.md](DFLASH2.md), section 11) |
| 3 | Report an aborted command buffer as an error | Adopted, every GPU |
| 4 | Bound the length of a prefill command buffer | Adopted below Apple9 |
| 5 | `precise::` trig in RoPE | Adopted below Apple9 |
| 6 | Check a pipeline's thread limit before using it | Adopted below Apple9, multi-row attention only |
| 7 | Fewer live registers in the prefill tile | Does not apply to our tile |
| 8 | The port's M1-tuned tiles and thresholds | Not adopted: no M1 to measure on |
| 9 | Narrow draft vocabulary, submitting the next draft early, blocked GDN prefill | Not built: 1.5 to 2% each by estimate |

## Splash and this engine on the same Mac

2026-12-22, M4 Max with 32 GPU cores and 36 GB, AC power. Both ran
`mlx-community/Qwen3.8-27B-4bit` with identical weight files (ours at `3e6447f0`,
Splash at `b935172e`, which differs only in `tokenizer.json` and an image
config) and the same DFlash2 file (sha256 `67fc76d6...`), over HTTP through `scripts/bench_api.py`:
256 tokens, temperature 0, thinking off. Servers alternated for two rounds of 3
runs per prompt, after a discarded warmup. Splash was 1.9.1 with its defaults,
apart from `--max-context 32K --language-only --max-cache-disk 0`.

Median decode tok/s, round 1 / round 2:

| Prompt | This engine, new default | Splash | Splash ahead by |
|---|---:|---:|---:|
| short-explanation | 36.7 / 37.1 | 42.5 / 47.2 | 1.16x / 1.27x |
| medium-review | 42.6 / 44.0 | 50.8 / 56.5 | 1.19x / 1.28x |
| long-synthesis | 38.7 / 41.3 | 51.1 / 57.3 | 1.32x / 1.39x |
| copy-heavy | 90.0 / 97.9 | 119.1 / 120.7 | 1.32x / 1.23x |

Time to first token on a cold 2,940-token prompt, 3 runs each: 17.1 to 17.7 s
here, 6.6 to 7.0 s for Splash, and 12.3 to 13.0 s for Splash with
`--disable-ane`. So its Neural Engine split accounts for a little over half
of its prefill lead, and its GPU kernels for the rest.

This is a reading, not a verdict. Other sessions were active (load average 3 to
11), Splash keeps an INT8 KV cache by default where ours is FP16, and its text
varied between runs on two prompts because it picks verify widths by measured
cost.

Where the decode gap sits: Splash logs 54 ms for an 8-row step, measured at its
own warmup. Our round on long-synthesis spends 69.5 ms in verify and 12 ms
drafting (`TURBOSPARK_SPEC_STATS=1`, 3.51 tokens committed a round). The two are
not measured at the same history length, but the gap is in the verify step, which
is what section 1 would shorten.

## 1. Interleaved weights for the INT4 tile

The 8-row tile ([INT4_SMALL_M_MMA.md](INT4_SMALL_M_MMA.md)) verifies 8 rows for
about the price of one, but one row costs it about 1.25x of the plain GEMV. The
ablation there blames weight streaming: with the weights cached the ratio is
0.99x. The layout was the one variable it never changed.

Row-major weights make a simdgroup read eight rows that sit a whole row apart.
In 64-row strips the same reads are one ascending run: codes ordered
`[strip][group][8-row tile][lane]`, scale and bias as one pair ordered
`[strip][group][row]`. Only addresses change, so the tile's output is
bit-identical (`the_interleaved_layout_keeps_the_tiles_bits`).

Kernel time over the shipped one-row GEMV in the same round, median of 7
interleaved rounds, M4 Max, AC power, two runs:

| Matrix | Tile today, 1 / 8 rows | Interleaved tile, 1 / 8 rows | One-row GEMV on the strips |
|---|---:|---:|---:|
| gate/up 17408x5120 | 1.23-1.25 / 1.24-1.26 | 1.02-1.03 / 1.04 | 0.98 |
| down 5120x17408 | 1.24-1.25 / 1.26 | 1.01 / 1.02 | 0.96 |
| packed q 12288x5120 | 1.26-1.27 / 1.27 | 1.04 / 1.04 | 0.98 |

The bar was 1.08x at one row and 1.12x at eight. These are 64-row strips with 8
K slices. Strips of 8 rows are within 0.02 of that, and fewer slices are slower.
The interleaved arm also reads aligned 8-byte words, so the control is the same
read on aligned row-major weights: it stays at 1.23-1.26x (`mma8_ablation`,
`uint2`). The gain is the layout.

What it would mean, priced over all of the 27B's trunk shapes with
`tslab project` (experiment `strips-27b`): about +8% on DFlash2 decode and
nothing on plain decode. An earlier version of this page said plain decode could
share the tile at almost no cost. That came from the three largest shapes: over
all of them it costs about 4%. Paired runs on the 27B then read +9.7% to +13.3%
on DFlash2 decode and no change on sampled decode.

An earlier version also said weights cannot be rearranged at open without a second
copy. They can: the copy replaces the file mapping. What that costs is memory
macOS can no longer drop. [designs/int4-strips.md](designs/int4-strips.md) has the
measurements, the models and chips it fits, and what a stored format would change.

```sh
cargo test -p turbospark-gpu --release --test int4_mma8_reg_bench -- \
  --ignored --nocapture interleaved_layout_sweep
```

## 2. The tile for DFlash2 runs only

Lever E1 of [MLX_SERVE_KERNELS.md](MLX_SERVE_KERNELS.md), which Splash also
does. The tile was opt-in because it slows plain decode, so DFlash2 served
3 tokens a round without it instead of 7 with it.

It now turns on when a DFlash2 speculative run starts and off when it ends, on
a dense trunk, and `auto` drafts 7 tokens a round. It follows the run and not
the open: a sampled request on the same runner cannot use the drafter, and would
only pay for the tile. `TURBOSPARK_INT4_MMA8=0` restores block 3 and the GEMV.

Decode tok/s on `qwen38-27b-dflash2` (2026-12-22, M4 Max 36 GB, AC power, 256
greedy tokens, 3 clean interleaved pairs per prompt):

| Prompt | Block 3, no tile | Block 7, tile | Median change |
|---|---:|---:|---|
| short-explanation | 35.4-36.5 | 36.5-36.9 | +1.1%, inside the noise floor |
| medium-review | 38.8-39.0 | 44.1-44.2 | +13.5%, CI [+13.4%, +13.8%] |
| long-synthesis | 33.2-39.1 | 36.7-43.1 | +10.3%, CI [+10.0%, +14.7%] |

The bar was +5% at the median with no prompt losing. The null run read +0.02%.
Experiments: `splash-b1-short-explanation`, `splash-b1-medium-review`,
`splash-b1-long2`, `splash-b1-null-medium`. A first long-synthesis run had one
clean pair, because other sessions were compiling, and is not counted. The two
arms differ in the block and the tile together, since that is the choice `auto`
makes.

Other gates on the same install:

- `dflash_generation_gate`: lossless at blocks 2, 3 and 7, with chains and with
  trees. Decode and verify share the tile inside a run. It also passes with
  `TURBOSPARK_GPU_FAMILY=7`, and a 2,940-token prompt then gives the same 160
  tokens as the tuned path.
- `qwen38_quality_gate`: perplexity 4.9444 and both digests, the same as the
  frozen row. Plain decode does not move.
- `qwen38_memory_oracle`: 664 MiB against a 750 MiB ceiling. It runs without the
  drafter. Between the two arms above, peak footprint grew by about 10 MB.

Text can differ from a non-speculative run where two tokens are nearly tied,
because the two use different kernels.

## 3 to 6. What older GPUs need

`crates/gpu/src/gpu_policy.rs` holds one table by Apple GPU family. Apple9 (M3,
M4) and later behave as before.

- **An aborted command buffer is an error, on every GPU.** macOS can abort a
  buffer that runs for seconds. The runner used to print a warning and continue
  on whatever the buffers held. The step now returns an error, and the KV cache
  is not reused until the runner is reset. The audio, image and encoder runners
  still only print the warning.
- **Shorter prefill buffers.** Dense Qwen, Muse and Inkling 2 put a whole chunk
  in one command buffer: 0.34 to 0.5 s on an M4 Max, so an estimated 1.4 to 5 s
  on an M1 or M2. The port reports aborts at 3 to 5 s. Below Apple9 the dense
  drivers commit every 4 layers without waiting. Output is bit-identical.
  `TURBOSPARK_PREFILL_LAYERS_PER_BUFFER` overrides the count on any GPU.
- **Precise RoPE trig.** The port found two kernels whose fast-math `cos` and
  `sin` differed at position 6,130, which would part decode from verify. Below
  Apple9 our RoPE kernels use `precise::`. This moves bits, so frozen digests do
  not hold there.
- **Thread limits.** A pipeline's thread limit falls when a GPU has fewer
  registers for it. Below Apple9 multi-row prefill attention is compiled and
  checked before it is chosen, and falls back to the per-row loop.

`TURBOSPARK_GPU_FAMILY=7` runs all of this on a newer Mac. It can only lower the
family. That shows the path works, not that it is fast or correct on an M1.

Not covered: the Inkling 2 split has never run, because there is no synthetic
install for it and no real one was on the host.

## 7. Fewer registers in the prefill tile

The port gained 3 to 10% on an M1 Pro by giving each lane one device pointer and
32-bit row offsets for its activations. Our Steel tile copies both operands to
threadgroup memory first and reads them at compile-time strides, so it has no
such addresses. Nothing was changed or timed.

## 8. For whoever has an M1 or M2

Measure prefill and decode first. Nothing here is tuned for those GPUs. The
port's documented techniques, in the order worth trying:

1. **Bound a prefill buffer by time, not layers.** It defaults to 2,000 ms and
   halves on each abort, down to 500 ms.
2. **Neural Engine share of the prefill FFN.** It reports about 1.5x on long
   27B prompts. Our ANE split is limited to M4 and later.
3. **Load activations before decoding weights in the 8-row tile**, and keep one
   widened activation fragment live at a time.
4. **A K split of its own** for the small-row tile, since ours was swept on an
   M4 Max.
