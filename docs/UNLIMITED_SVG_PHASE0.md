# Unlimited-SVG (phase 0)

Image to SVG with baidu's Unlimited-SVG, through the DeepSeek-OCR path the
engine already runs. The app exposes it as Image Generation's SVG mode.

## What the model is

Unlimited-SVG is a DeepSeek-OCR fine-tune (MIT): SAM-ViT-B and CLIP-L in front
of a deepseek2 MoE trunk. It was trained on a single 2048 px view, not the
1024 px base view DeepSeek-OCR ships with. Everything below follows from that.

| Quantity | 1024 view (OCR) | 2048 view (SVG) |
| --- | --- | --- |
| SAM grid | 64 | 128 |
| SAM windows (padded) | 5x5 (70) | 10x10 (140) |
| CLIP grid | 16 | 32 |
| Image positions | 273 | 1057 |

The install is `Xylolabs/Unlimited-SVG-MLX-4bit` at a pinned revision: catalog
rows `unlimited-svg` (trunk) and `unlimited-svg-vision-tower` (tower). No
mlx-vlm port or open PR existed when this was written, so there is no MLX
reference run behind any number here.

The pin moved on 2026-12-30, to `e6b55f74`. The publisher rewrote the
repository's history, so the old commit (`020c7dc4`) no longer resolves, and no
other commit there still holds a weights file. The new file is a conversion of
the weights Baidu updated on 2026-12-14: same size and config, different values.
An existing install keeps the old weights and still works.

## Engine changes

- **Position tables are resampled once per size** (`crates/runtime/src/vision/deepseek_ocr.rs`,
  `SizeTables`). SAM's absolute table 64 to 128 (antialiased bicubic), CLIP's
  16 to 32 keeping the class row, and each global block's relative table 127
  to 255 (linear, half-pixel, `compute::uocr2_tower::rel_pos_resample`). The
  1024 view keeps reading the resident tables, so OCR is unchanged.
- **SAM global attention is chunked** (`vision_sam_attention_chunked_fp16`,
  `SAM_ATTENTION_MAX_SIDE = 128`): 16,384 keys do not fit the one-pass kernel.
- **The view is a property of the tower install.** The publisher's
  `processor_config.json` says 1024 with no `base_size`, so the catalog row
  carries `vision_base_size: 2048` and the install writes `base_size`,
  `image_size` and `cropping: false` into the tower's processor config. Only
  a vision-tower row may set it, and only to 2048.
- **Auto-attach skips a non-default view.** `--vision-sidecar auto` never
  picks a DeepSeek-OCR tower whose `base_size` is not 1024; name it
  explicitly. A 2048 tower on an OCR trunk would read pages at the wrong
  scale and still look fluent.

## The prompt is not a chat turn

Upstream uses the `plain` conversation format and strips it, so the prompt is
exactly `<image> SVG:`: BOS, the 1057-position image run, and two text ids
(1060 tokens). Through the chat template it becomes `<image>\nSVG: ` and the
output collapses into repeated `1024V 1024H` fragments. `ts_vectorize` (and
`TurboSparkSession.vectorize` in Swift) builds that exact prompt inside the
engine and takes only the image, the budget, the temperature and the seed.
EOS is id 1, reported as `endOfTurn`.

Preprocessing matches upstream: pad to 2048 (bicubic, fill 127), scale
`x / 127.5 - 1`. RGBA must be composited on white before it reaches the
engine; the app does that when it flattens the input.

## Output safety

The result carries `svg` (first `<svg` through last `</svg>`) and
`unsafeReasons`: script, foreignObject, embedded HTML, event handlers,
`javascript:`, non-image `data:` URLs, external references, animations that
write a reference or a handler, style sheets split by other markup, DOCTYPE or
ENTITY, and character references. The app renders an SVG only when the list is
empty, and only through `NSImage` (CoreSVG: no script engine, no network).
Anything else is shown as code.

## The canvas is always square

The model draws on a 1024 x 1024 canvas whatever the input's shape, because
the engine pads the input to a centered square and the model redraws the
padding (on a wide screenshot, with stray dotted columns in it). The app
crops the root `viewBox` (and a `width`/`height` equal to the old side) to the
input's centered area before showing or saving the SVG
(`VectorizeController.croppedToInput`). Only a root box of the form `0 0 S S`
is rewritten; `content` keeps the raw output.

## Verified

- Unit tests: resampling (linear-field exactness, half-pixel mutant caught),
  the chunked SAM kernel against a CPU reference (mutant caught), the catalog
  base-size rules, SVG extraction and the unsafe list, the Swift wire types,
  and the app controller (unsafe output is never previewed; mutant caught).
- One real end-to-end run on an M4 Max through `ts_vectorize`
  (`crates/ffi/tests/unlimited_svg_real.rs`) on a synthetic shapes image:
  1060 prompt tokens, a complete SVG with every shape, geometry within about
  2 px of the input at 2x, stop at EOS.
- Three more real runs, greedy, with a tower from a fresh `pull` (whose
  processor config the install wrote at 2048): the app icon (5,541 tokens, a
  close redraw), a 1600 x 851 dashboard screenshot (7,203 tokens, layout and
  most text right, some characters and the ellipsized cells wrong), and a
  photo-like wallpaper (4,161 tokens, the main bands and colors, smooth
  shading flattened). All stopped at EOS with no unsafe reasons.

Those runs used the first weights. On the 2026-12-30 pin, two greedy runs of
`unlimited_svg_real.rs`, trunk and tower both freshly pulled:

- A 512 px shapes image: 201 tokens, square, triangle and bar within 2 px of
  the input at 2x, and the circle again drawn as two arcs of too large a radius
  (144 across a 278 px chord), which renders as a doubled lobe.
- The app icon: 4,628 tokens, a close redraw.

Both stopped at EOS with no unsafe reasons. The screenshot and the wallpaper
were not run again.

## Not verified

- Parity with upstream. The tower runs FP16 where upstream runs FP32, and no
  reference run exists. In the one real run, a circle came back as an arc
  whose radius (182) does not match its 360 px chord, which renders as a
  doubled lobe. Whether that is the model or encoder drift is open.
- Photos, large inputs, and the 30,000-token budget on real content.
- Speed and memory as gated numbers. None are frozen; see
  `docs/BENCHMARKING.md` before quoting one.
