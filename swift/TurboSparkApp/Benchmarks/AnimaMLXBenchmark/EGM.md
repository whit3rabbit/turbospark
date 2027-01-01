# AnimaMLXBenchmark

## Overview
A standalone command-line harness (one `main.swift`) that generates images through `AnimaPipeline` from an mflux Anima Turbo directory and prints stage times, peak memory and a PNG digest. It uses the stage buckets of the sibling [ZImageMLXBenchmark](../ZImageMLXBenchmark/EGM.md) and [QwenImageMLXBenchmark](../QwenImageMLXBenchmark/EGM.md). It is a measurement tool, not part of the shipped app. Follow `docs/BENCHMARKING.md` before quoting a number.

## Interface
- CLI: `AnimaMLXBenchmark <mlx-model-directory> [output.png] [--steps N] [--prompt TEXT] [--seed N] [--width N] [--height N] [--repeat N] [--sampler er_sde|euler] [--lora PATH[:STRENGTH]]`. Defaults: 8 steps, `er_sde`, seed 42, 1024 x 1024, one image.
- Output lines: `RESULT` and `BREAKDOWN` per image, then `STAGE_PEAK` and `PEAK_MEM`.

## Invariants
- Image 1 includes the model load. Later images of `--repeat` are warm.
- `PEAK_MEM` is the kernel lifetime peak of `phys_footprint`, not a sample.
- `png_sha256_64` must not change between runs with the same arguments.

## Side Effects
- Runs the pipeline on the GPU, writes the PNG to the output path, and spawns one polling thread.

## Verification
- Run by hand with the usage line above.
