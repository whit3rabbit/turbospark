# INT4 weights in 64-row strips

Status: built 2026-12-22, **on when memory allows** (`auto`) in the app, the CLI
and the server, by user decision. The runtime rearranges the weights in memory
when it opens a model. The install's files are only read, and an existing install
works as it is.

## When it turns on

`auto` needs all of these when the model opens:

- A dense Qwen install (Muse Glimmer only with `1` or On, never `auto`), with
  the DFlash2 drafter chosen by name. No default picks that drafter.
- Greedy output. DFlash2 runs at temperature 0 only, and the app's default is 0.2.
  The app and the CLI know the temperature and keep the weights as they are for
  sampled output. The server does not, and assumes some requests are greedy.
- No tokens-per-second cap or pacing power profile, which keep DFlash2 from running.
- Room: what other programs hold, plus the weights, plus 5 GiB, within installed
  memory (`resident_auto_headroom_fits`, the rule resident experts use). The 27B
  needs 20.3 GiB, so a 36 GB Mac qualifies while other programs hold at most
  15.7 GiB. A 24 GB Mac would need them under 4 GiB, so in practice never.

| Where | Setting |
|---|---|
| App | Settings, Engine, "Faster DFlash2 Weights": Auto, On, Off |
| CLI, server | `auto`; `TURBOSPARK_INT4_STRIPS=0` turns it off, `1` forces it |
| C API, Swift package | `int4Strips`, **off** unless the host asks |
| `turbospark-bench`, tests, `tslab` model runs | off, so a result never depends on free memory |

`1` and On skip the free-memory check and are refused only when the weights could
not fit the Mac at all. The environment variable wins over every setting. The
outcome and its reason are in the CLI and server startup lines and in
`sessionInfo.int4Strips`.

Set the variable to `0` or `1` for any timing taken through the CLI or the server
(`tslab serve-bench`, `scripts/bench_api.py`). Otherwise the result depends on how
much memory was free.

Limits of the rule:

- It is read once, at open. Memory that other programs take later is not handled,
  and the same install can open either way on two different days. Greedy text can
  differ between the two (see Exactness).
- The 5 GiB is for the KV cache and scratch. The 27B's cache takes 64 KiB a token,
  so a context past about 80K tokens needs more than was checked.
- It is stricter than the runs below, which gained speed while pushing other
  programs' memory to swap. That is the trade it is there to avoid.

## What it buys and what it costs

`qwen38-27b-dflash2`, DFlash2 at 7 tokens a round, 256 tokens, against the same
build with strips off (`tslab ab`, 3 clean pairs per prompt, M4 Max 36 GB,
AC power, experiments `strips-load-*`). The null read -0.3%, inside +-0.7%.

| Prompt | Off | Strips | Change (95% CI) |
|---|---:|---:|---:|
| medium-review | 43.8 | 48.8 tok/s | **+11.4%** (+4.1 to +11.7) |
| short-explanation | 37.0 | 42.0 tok/s | **+13.3%** (+13.3 to +13.9) |
| long-synthesis | 42.5 | 46.7 tok/s | **+9.7%** (+9.0 to +10.3) |

On the medium and long prompts both arms ran the same number of rounds, so the
gain is kernel time: the verify falls by about 5 to 7 ms a round and the draft by
under 1 ms. On the short prompt the text differs, and about 2 points come from
90 rounds against 92.

| | Off | Strips |
|---|---:|---:|
| Peak process memory | 0.9 GiB | **16.2 GiB** |
| Open plus first token | 4.4-6.1 s | **8.3-12.1 s** |
| Sampled decode, drafter open | 45 ms a token | 45 ms a token |
| Prompt | 168-172 tok/s | about 1% faster |

- **Memory is the real cost.** Without strips the weights are a file mapping
  that macOS can drop and read again. Strips are ordinary memory, which it must
  compress or swap. Each open pushed 0.2 to 1.4 GB of other programs' memory to
  swap on this 36 GB machine.
- The open and first-token times are from a host with other work on it, 4 fresh
  processes per arm. One strips process decoded sampled text at 50 ms while 13
  compiler processes were running, and is left out of the 45.
- Reopening the model with strips several times in one process gave slower
  sampled steps on the second and third open (55 and 59 ms). Fresh processes did
  not repeat it, and the cause was not found.

The plan's bar was +5% DFlash2 decode at the median with nothing else worse than
the noise floor. The speed passes. The memory and the open time do not, which is
why it depends on free memory and not only on the model.

## How it works

`crates/runtime/src/int4_strips.rs`, called between mapping the weights and
wrapping them for Metal:

- The whole resident region is copied into anonymous memory with a new index, and
  the file mapping is dropped, so the weights are not held twice.
- **Matrices taken:** INT4 affine, group 64, 4096 output rows and up, a multiple
  of 64. Codes are `[strip][group][8-row tile][lane]`, then BF16 scale and bias
  pairs `[strip][group][row]`. Everything else is copied as it was, including the
  embedding table, which is read a row at a time.
- They carry an in-memory dtype (244) that no install may store. A reader that
  does not know it refuses by name instead of reading scrambled weights.
- **When:** dense Qwen, with a DFlash2 drafter whose runs take the 8-row tile, and
  the rule above. Every other open ignores it, and so does one with the Steel
  prefill off, with `TURBOSPARK_TENSOR_OPS`, or with
  `TURBOSPARK_ANE_PREFILL_DFLASH=1` (otherwise the ANE split steps aside for
  DFlash2). Forced on, it still needs the weights plus the usual 4 GiB reserve to
  fit in the Mac's memory.
- `[engaged] int4_strips` under `TURBOSPARK_ENGAGEMENT=1` proves it ran.

## Exactness

- Speculative output equals the sequential run on strips: blocks 2, 3 and 7, as
  trees and as chains, on the 27B (`dflash_generation_gate`).
- Strips use 8 K slices where the row-major tile uses 4 on the largest matrices,
  so sums round differently and greedy text can differ from strips off.
  `int4_strips_kl_gate` holds that to the drift of the tile DFlash2 already uses,
  over 196 rows of four prompts, each measured against plain decode:

| | Median KL | p90 KL | Top-1 |
|---|---:|---:|---:|
| Row-major tile, the shipped default | 7.7e-6 | 3.0e-5 | 196/196 |
| Tile on strips | 7.6e-6 | 3.1e-5 | 196/196 |
| GEMV on strips (sampled runs) | 8.1e-6 | 3.8e-5 | 195/196 |

The quality gate and memory oracle open without a drafter, so they do not
exercise strips and passing them says nothing here.

## Would a stored format be better?

Weights stored in strips could be mapped like today's, which should remove the
memory and open-time costs and keep the gain. It has not been built or measured.
It needs a new resident-index dtype, a manifest version that older builds refuse,
a converter with its reverse, and 16.4 GB of free disk to convert the 27B. That is
the route to having it on whatever else is running. Splash rearranges at open, as
this does.

## Which models

- **Gain today: dense Qwen3.8 with DFlash2.** It is the only default that runs
  the tile.
- **Would fit the layout, with no gain:** any MLX affine 4-bit, group-64
  matrix read as a resident weight (Qwen2, Qwen3-VL, Muse Glimmer, LFM3, and the
  resident part of the MoE families). They would gain only if their speculative
  verify took the tile, which needs their own gates.
- **Not covered:** GGUF, MXFP4, 1-, 2-, 3- and 8-bit weights, and routed experts
  streamed from `packed_experts/`. Each has its own kernels and layout.

So this is not a layout for every family.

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

## Steel prefill on strips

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
small-N variants have no strip loader. The runtime uses the 32-row tile from 32
rows up and the 8-row tile below that.
