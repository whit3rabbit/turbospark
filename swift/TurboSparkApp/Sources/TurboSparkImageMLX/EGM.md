# TurboSparkImageMLX

## Overview
The `turbospark-image-mlx` helper: draws one image with a vendored Swift + MLX pipeline for the Rust command `turbospark-image`, whose own runtime cannot run MLX-only families. Ships in `Contents/Helpers`, never on the PATH.

## Interface
- `--family anima-turbo|qwen-image-2.1-turbo|z-image --source DIR --prompt TEXT --width N --height N --steps N --seed N --output PNG`. Every option is required, and `--lora STRENGTH:PATH` may repeat.
- `--self-test`: runs one kernel from the MLX library and prints `ok`, and the GPU on stderr. `scripts/verify-app-bundle.sh` calls it.
- stdout: `progress <stage> <completed> <total>`, stage one of `load`, `text_encoder`, `transformer`, `vae_decoder`, `png_encode`. stderr: errors, with exit status 1.

## Invariants
- The callers are `crates/cli/src/image_mlx.rs` and `swift/TurboSpark/Sources/TurboSpark/MLXImageSession.swift`. Change the options or the lines in all three.
- `mlx.metallib` beside the helper is a link to the app's own MLX kernels. The OpenKind daemon uses another MLX version and keeps its own in `Helpers/openkind`, so the helper must not move there.

## Side Effects
- Loads the model on the GPU and overwrites the `--output` file.
