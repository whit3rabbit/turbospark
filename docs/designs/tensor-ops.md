# Metal 4 tensor-op INT4 GEMM for M5-class GPUs

Status: phases 1 and 2 built, opt-in. Owner decision (2026-12-16): add the
path without an M5 to measure on; keep it opt-in until an M5 gate runs.

## Why

M5-class GPUs add a matrix unit per GPU core (Apple's "neural
accelerators", NAX in MLX and oMLX kernels). Metal 4's `matmul2d` tensor
op (MetalPerformancePrimitives, MPP) is the public way to reach them.
oMLX reports 1.27x to 2.09x on MoE prefill at 32 to 64 rows on an M5
Ultra (https://bleu.green/m5-nax-playbook/, 2026-12-15, several PRs
still open). Every kernel here was tuned on an M4 Max, which has no such
unit, and KERN-28 (`docs/designs/speedup-kern.md`) declined `matmul2d`
on M4 Max for lack of gain. That verdict says nothing about M5.

## What the spike established (M4 Max, macOS 26.5.2, toolchain 32023.928)

A standalone harness (not committed) ran a `matmul2d` INT4 kernel with
our resident layout and checked it against an FP64 CPU reference.

- The default `MTLCompileOptions` language version on this OS is 4.1, so
  the engine's runtime source compile path builds an MPP shader with no
  option changes.
- `matmul2d_descriptor`'s default mode is `multiply`, which overwrites
  the destination on each `run`. A K loop needs
  `mode::multiply_accumulate`. Without it only the last group survives.
- The header's comments are stale against the 32023 implementation:
  `cooperative_tensor` has `is_valid_element(i)`, not `get_mask(i)`, and
  `#pragma unroll full` does not parse.
- With the weight tile dequantized in FP32 from the BF16 scale and bias,
  rounded to FP16 in threadgroup memory (Steel's operand contract), X
  staged as FP16, FP32 accumulation, `transpose_right = true`, a 32 x 32
  output tile per 4 simdgroups and K stepped one 64-wide group at a time:
  max abs error against the reference was at FP16 output rounding
  (7.7e-3 at |y| up to 22, 64 x 4096 x 4096), edge tiles (M = 1, 40)
  included.
- `matmul2d` runs on M4 as shader code, so correctness is testable on
  this Mac. Speed on M5 is not.

## Constraints

- `crates/gpu/build.rs` precompiles every non-test static named `SOURCE`
  or `*_SOURCE` with `-std=metal3.1 -mmacosx-version-min=14.0`. An MPP
  shader must use another name (`TENSOR_OPS_MSL`) so it stays out of that
  inventory, or the build and the oldest-Xcode CI job break.
- macOS before 26 cannot compile it. The compile failure is the
  capability check. The route then reports unsupported and the caller
  keeps Steel. The failure is cached for the process.
- Numerics: same operands as Steel, different reduction order, so not bit
  exact against Steel. Prefill only, behind the same `steel` acceptance as
  `encode_gemm_rows`. Never M = 1 decode or speculative verify.
- `relaxed_precision` stays false. NAX hardware may still round
  differently from the M4 shader emulation. That cannot be checked here,
  so it is the first item of the M5 gate.

## Switch

`TURBOSPARK_TENSOR_OPS`, read once:

- unset or `0`: off (the default on every GPU, M5 included).
- `1`: route Steel-eligible INT4 prefill GEMMs through the tensor-op
  kernel when it compiled.

No `auto` until an M5 gate passes. When one does, `auto` keys on
`gpu::GpuCaps::neural_accelerators` (committed in `db46031e`; the
Apple10 boundary itself is still inferred).

## Phases

1. Dense INT4 GEMM, a drop-in for `encode_dequant_int4_gemm_steel`:
   `crates/gpu/src/dequant_int4_tensorop.rs` and
   `shaders/dequant_int4_tensorop.metal`, a parity test against the CPU
   reference and Steel, the env switch in `encode_gemm_rows`, and a
   `tensorop` arm in tslab's `int4_matmul` bench so an M5 owner measures
   it with one command.
2. MoE routed expert GEMM. Built for qwen4_exp's expert-grouped K-quant
   pair (see "Phase 2 status"). The INT4-affine batch pair
   (`moe_prefill_batch.rs`) is bit-identical to decode and runs one GEMV
   per route, so a tensor-op form there needs expert grouping first.
3. Per-family row thresholds (`STEEL_MIN_ROWS`, the INT4 batch cap) keyed
   on `GpuCaps`, filled from an M5 tslab sweep, not guessed.

## M5 gate (before any default)

1. Run the `GpuCaps` probe; confirm Apple10 and record it.
2. Run the phase 1 parity test on the M5.
3. tslab `int4_matmul`, interleaved, tensor-op against Steel at 16, 32,
   64, 128 and 512 rows on the install's shapes.
4. Real-model KL against the Steel path, per family that takes it.
5. Paired prefill A/B on a real install.

## Phase 1 status

Built: `dequant_int4_tensorop.rs` and its shader, the parity test
(`crates/gpu/tests/dequant_int4_tensorop_parity.rs`, mutation-checked on
the accumulate mode and the output mask), `TURBOSPARK_TENSOR_OPS` in
`encode_gemm_rows`, the `tensor_ops` tslab knob, and the `tensorop` arm of
the `int4_matmul` bench.

Exploratory M4 Max reading (one process, AC power, no thermal or CPU
screen, not a frozen row): at 4096 x 4096 the tensor-op kernel took 0.171,
0.174, 0.284, 0.508 and 1.855 ms at 16, 32, 64, 128 and 512 rows, against
Steel M32's 0.146, 0.142, 0.238, 0.431 and 1.603. About 1.15 to 1.2x
slower on M4, as KERN-28 predicts for a GPU without the matrix units.

## Phase 2 status

Built: `shaders/moe_prefill_grouped_tensorop.metal`, appended to the
grouped K-quant pair's own composition in a second static
(`GROUPED_TENSOR_OPS_MSL`, outside the build.rs inventory), so it reuses
the pair's row decoders, bindings, chunk lists and epilogues. Each chunk
(one expert, up to 32 pairs) gathers its pair rows and a 32-row weight
tile into threadgroup memory per 64-wide K block and runs one `matmul2d`
(two in phase 1, gate and up). Same F32 terms and rank-order reduce as the
matrix-unit pair.

Exactness: FP16 operands, where the matrix-unit pair keeps K-quant
weights in FP32. KL-bounded, row-independent. The parity test
(`moe_prefill_batch_kquant_parity.rs`, `grouped_tensorop_*`) holds it to
the decode oracle within 2e-3 of each row's max (the matrix-unit pair's
bound; measured on M4 Max 8.5e-4 to 9.6e-4, 1.78e-3 on the crowded Q5_K
case), bit-identical across chunk sizes 32, 7 and 1, and deterministic.
Mutation-checked: every pair reading pair 0's row, and phase 2 swapping
the destination coordinates, both fail.

Wiring: with `TURBOSPARK_TENSOR_OPS=1`, `families/qwen4/moe_batch.rs`
replaces the matrix-unit pair wherever it runs. That includes speculative
verify while `TURBOSPARK_QWEN4_VERIFY_MMA` is on (its default), unlike
phase 1, which never reaches verify. Both lanes print
`[engaged] tensor_ops`, which the tslab knob checks.

Speed, exploratory only: `grouped_arms_gpu_time` in the parity file
(ignored; command in "M5 commands"), GPU time of the three dispatches at
D=2048, F=512, top-8 over 64 experts, synthetic Q4_K/Q5_K, median of 15
interleaved reps after 3 warmups. M4 Max, AC power, a browser and
Spotlight busy, two runs within 5% (2026-12-16):

| tokens | pairs per expert | exact | mma | tensorop |
|-------:|-----------------:|------:|----:|---------:|
| 16 | 2 | 3.0 ms | 0.42 ms | 0.94 ms |
| 64 | 8 | 6.7 ms | 0.72 ms | 1.54 ms |
| 128 | 16 | 13.3 ms | 1.04 ms | 1.56 ms |
| 512 | 64 | 53.2 ms | 3.44 ms | 3.11 ms |

On M4 the tensor-op form pays for a full 32-pair tile whatever the chunk
holds, so it loses at sparse routing and edges ahead only with full chunks.
M4 runs `matmul2d` as shader code, so this says nothing about M5; it is
the baseline an M5 run compares against.

Not measured: any qwen4_exp install run.

## Not measured

- Any M5 number.
- A real-model run with the switch on: no INT4 qwen35, qwen36, LFM3 or
  qwen4_exp install was on this Mac when phases 1 and 2 landed.

## M5 commands

```sh
cargo test -p turbospark-gpu --test dequant_int4_tensorop_parity
cargo test -p turbospark-gpu --test moe_prefill_batch_kquant_parity grouped_tensorop
cargo test -p turbospark-gpu --release --test moe_prefill_batch_kquant_parity \
  grouped_arms_gpu_time -- --ignored --nocapture
tslab kernel --model <install> --bench int4_matmul
```

Then a `tensor_ops` knob A/B on a real install, per the gate above.
