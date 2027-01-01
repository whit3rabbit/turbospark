# TurboSparkImageMLX

## Overview
The `turbospark-image-mlx` helper: draws one image with a vendored Swift + MLX pipeline for the Rust command `turbospark-image`, whose own runtime cannot run MLX-only families. Ships in `Contents/Helpers`, never on the PATH.

## Interface
- `--family anima-turbo --source DIR --prompt TEXT --width N --height N --steps N --seed N --output PNG`. Every option is required.
- `--self-test`: runs one MLX kernel and prints `ok`. `scripts/verify-app-bundle.sh` calls it.
- stdout: `progress <stage> <completed> <total>`, stage one of `load`, `text_encoder`, `transformer`, `vae_decoder`, `png_encode`. stderr: errors, with exit status 1.

## Invariants
- The caller is `crates/cli/src/image_mlx.rs`. Change the options or the lines in both.
- `mlx.metallib` beside the helper is a link to the app's own MLX kernels. `Contents/MacOS/mlx.metallib` belongs to the OpenKind daemon, which uses another MLX version, so the helper must not move there.

## Side Effects
- Loads the model on the GPU and overwrites the `--output` file.
