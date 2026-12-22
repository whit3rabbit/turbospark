# INT4 weights in 64-row strips: an install format

Status: step 1 passed, the format is not built. The kernels exist
(`dequant_int4_strips.rs`) and only `tslab` and the parity tests call them. No
install is stored this way.

## What it buys

Projected on `qwen38-27b-dflash2` from kernel times at the install's own shapes
(`tslab project`, 2026-12-22, M4 Max 36 GB, AC power, experiment `strips-27b`).
Trunk weights only. **A projection, not a paired run.**

| Path | Change | Why |
|---|---:|---|
| DFlash2 round, 8-row verify | **+8.1% tok/s** (6.7 of 89.5 ms) | the tile falls from about 1.2x to 1.03-1.13x of one GEMV |
| Plain decode, GEMV on strips | 0.0% | it already reads at memory speed |
| Plain decode, sharing the tile | -3.9% | cheaper than today's tile (-17%), still a loss |
| Prefill kernel | -3% to +2% time | measured, same bits: [step 1](#step-1-steel-prefill) |
| Resident memory | none expected | same bytes in another order |

The benched kernels are 55% of the round. The drafter's own layers are not
priced, so the real gain could be a little higher. It does not close the gap to
Splash: its 8-row step is 54 ms, our verify is about 75 ms, and about 25 ms of
ours is outside these matrices.

## Which models

- **Gain today: dense Qwen3.8 with DFlash2.** It is the only default that runs
  the tile.
- **Could be stored this way, with no gain:** any MLX affine 4-bit, group-64
  matrix read as a resident weight (Qwen2, Qwen3-VL, Muse Glimmer, LFM3, and the
  resident part of the MoE families). They would gain only if their speculative
  verify took the tile, which needs their own gates.
- **Not covered:** GGUF, MXFP4, 1-, 2-, 3- and 8-bit weights, and routed experts
  streamed from `packed_experts/`. Each has its own kernels and layout.

So this is not a format for every family. An install opts in.

## Which chips

Measured on an M4 Max only. The rest is reasoning.

- **M1, M2:** the kernels use `simdgroup_matrix` and BF16 loads, as today's tile
  does. The speed, and whether those GPUs keep half-precision subnormals exact in
  a matrix multiply, are unmeasured.
- **M3:** same GPU generation as the M4, so a similar gain is likely.
- **M5:** the tile should run, but it does not use the M5's matrix units. Those
  need `matmul2d` ([tensor-ops.md](tensor-ops.md)), which copies weights into
  threadgroup memory first, so a strip loader is an address change.
- Splash stores 64-row tiles for all its kernels, from the M1/M2 port to the M5
  and M6 ones. One layout can serve every chip; its speeds are not ours.

## The format

- Codes `[strip][group][8-row tile][lane]`, then BF16 scale and bias pairs
  `[strip][group][row]`, as `pack_int4_strips` writes them.
- Only matrices the tile serves: 4096 output rows and up. In the 27B each is a
  multiple of 64, so there is no padding. The small projections and the embedding
  table stay row-major.
- A new resident-index dtype, and a manifest minor stamped only on installs that
  use it. Older builds then refuse such an install by version, and every other
  install is unchanged.
- `turbospark-model` converts an existing install, one matrix at a time, into a
  second `model_weights.bin`, checks it by unpacking, then renames it. It needs
  free disk for that file (16.4 GB on the 27B). The reverse conversion ships with
  it.

## Order of work

Each step stops the plan if it fails.

1. **Steel prefill on strips. Passed 2026-12-22**, below.
2. **The other readers of those matrices:** the one-row GEMV, the batched GEMM,
   the fused FFN and GDN input kernels, the ANE split's GPU half, and
   `matmul2d`. Each is held to its row-major twin's bits, or to an f64 bound where
   the K split differs.
3. **Format and converter**, with a round-trip test and a refusal test on an
   older version number.
4. **Paired runs on the 27B:** DFlash2 decode, plain decode, prefill and peak
   memory. Bar: +5% DFlash2 decode at the median, and nothing else worse than the
   noise floor.
5. **Quality.** Strips use 8 K slices where today's tile uses 4 on the largest
   matrices, so the sums round differently. Run the lossless, KL and digest gates
   again. Keeping 4 slices keeps the bits and costs about 2% on those matrices.
6. **Default.** Strips for new DFlash2 installs is a separate decision.

## Step 1: Steel prefill

`encode_dequant_int4_strips_steel` is the shipped Steel tile with another weight
loader. Its output is bit-equal to the row-major kernel's
(`steel_on_strips_is_bit_equal_to_row_major`), so moving prefill to strips
changes no digest.

Kernel time over row-major in the same round, median of 9 rounds, two runs
(`strips_steel_sweep`, 32x32x32 tile, M4 Max, AC power, 2026-12-22). The null,
row-major against itself, read 0.995-1.006.

| Matrix | 32 rows | 128 rows | 512 rows |
|---|---:|---:|---:|
| gate/up 17408x5120 | 0.983 | 0.974-0.976 | 0.971-0.972 |
| down 5120x17408 | 1.013-1.015 | 0.979-0.987 | 0.970-0.972 |
| packed q 12288x5120 | 0.986 | 0.976-0.977 | 0.972-0.978 |
| o 5120x6144 | 1.013-1.018 | 0.984-0.985 | 0.977 |

The bar was 1.02. Matrices with 5120 outputs are 1 to 2% slower at 32 rows, which
only a short prompt or the tail of a long one hits. The loader needs aligned
32-bit reads: the first version read bytes and reached 1.022 on the down
projection at 32 rows, over the bar.

Not covered: the 64-row tile was checked for bits but not timed, the edge and
small-N variants have no strip loader (step 2), and no whole prompt has run.
