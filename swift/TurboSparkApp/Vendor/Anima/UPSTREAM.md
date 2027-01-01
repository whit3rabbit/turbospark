# Upstream

A Swift + MLX port of the Anima Turbo text-to-image path from
[mflux](https://github.com/filipstrand/mflux), commit
`7008532d04376fa9c071f3faeb6f26f1c4021d2c`, `src/mflux/models/anima`.

Ported: both tokenizer paths and prompt weights, the Qwen3 text encoder, the
text adapter, the transformer, the `er_sde` and `euler` samplers, and the
Qwen-Image VAE decoder. Left out: guidance, image-to-image, saving and
quantizing.

Differences from mflux:

- The VAE decodes one frame as 2D convolutions, using only the last temporal
  tap of each kernel. The other taps see zero padding. It runs in bfloat16 and
  evaluates per block.
- LoRA (`../ImageLoRA`, with the layer names in `AnimaLoRATable.swift`) is not a
  port. It always runs beside the 8-bit
  layer, as mflux does with `bake_lora=False`, and refuses a file with any
  tensor it cannot place, where mflux prints a warning.
- Text encoding stays in float32, as in mflux. Sampling arithmetic does too.

`docs/ANIMA_PHASE0.md` records the parity results.

## Weights

The weights are not part of this package. Anima is under the CircleStone Labs
Non-Commercial License and is built on NVIDIA Cosmos:
<https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md>

## mflux license

MIT License

Copyright (c) 2026 Filip Strand

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
