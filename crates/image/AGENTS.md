# turbospark-image

Native image generation pipeline with a portable CPU core and a macOS Metal execution boundary.

## Read first

- [Detailed module guide](../../.claude/docs/modules/image.md)
- [Image model guide](../../docs/ZIMAGE_TURBO.md)
- [Image generation design record](../../docs/IMAGE_GENERATION.md)
- [Testing rules](../../docs/TESTING.md)

## Rules

- Keep the CPU core portable and keep Metal-specific code (`metal.rs`,
  `metal_ops.rs`) behind `cfg(target_os = "macos")`.
- Preserve image dimensions, channel order, scheduler math, and RoPE position
  contracts exactly. A visual smoke is not a tensor parity check.
- Real image claims require the pinned resource and quality gates. Synthetic
  fixtures establish structure only.
- Keep image artifacts and large model payloads out of the repository.

## Checks

```sh
cargo test -p turbospark-image
cargo check --target x86_64-unknown-linux-gnu -p turbospark-image
```
