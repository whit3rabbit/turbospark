#!/usr/bin/env python3
"""Regenerate the ACE Music V1 Flash audio decoder references.

Normative reference: upstream's MLX decoder,
`acemusic/backend/mlx/audio_decoder.py` and `istft.py`, at the code
revision in src/music/ace_flash/pins.json. Needs mlx and numpy.

    python crates/audio/tools/gen_ace_flash_decoder_fixtures.py \
        --upstream <checkout of ACE-Music/ACE-Music-V1-Flash>

writes crates/audio/testdata/ace_flash_decoder/ from seeded tiny weights
(no checkpoint needed, nothing derived from the licensed weights):

- config.json, weights.safetensors: width 2, 8 latent channels, 8-frame
  chunks overlapping by 2, in the checkpoint's own layout
- {one,many}_latent.npy [frames, 8] and {one,many}_pcm.npy
  [samples, 2]: a latent shorter than a chunk, and one that needs
  several chunks with an end-aligned last chunk

With `--real <weights root> --out <dir>` it verifies the pinned decoder
files and writes the same arrays from the real weights, outside the
repository, plus `*_pcm_f16.npy` at upstream's default fp16. `--latent <npy>` decodes a given [frames, 128] latent instead
of seeded noise.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ["MLX_CONV_WINOGRAD"] = "0"  # what upstream's host sets for this worker

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

from ace_flash_reference import CRATE, Writer, upstream, verify  # noqa: E402

OUT = CRATE / "testdata" / "ace_flash_decoder"
TINY = {
    "width": 2,
    "latent_channels": 8,
    "fft_size": 4096,
    "hop_size": 480,
    "samples_per_latent": 1920,
    "chunk_frames": 8,
    "chunk_overlap": 2,
}


def tiny_weights(strides) -> dict:
    """Seeded weights in the checkpoint layout, scaled to keep activations O(1)."""
    rng = np.random.default_rng(20261219)
    width, latent = TINY["width"], TINY["latent_channels"]
    weights = {}

    def linear(name, shape):
        fan_in = int(np.prod(shape[1:]))
        weights[f"{name}.weight"] = rng.standard_normal(shape) / np.sqrt(fan_in)
        weights[f"{name}.bias"] = rng.standard_normal(shape[0]) * 0.05

    def snake(name, size):
        weights[f"{name}.alpha"] = np.exp(rng.standard_normal(size) * 0.5)
        weights[f"{name}.inverse_beta"] = np.exp(rng.standard_normal(size) * 0.3)

    middle = max(latent, 64 * width)
    snake("bottleneck_block.act", latent)
    snake("bottleneck_block.act2", middle)
    linear("bottleneck_block.conv1", (middle, latent))
    linear("bottleneck_block.conv2", (64 * width, middle))
    linear("bottleneck_block.shortcut", (64 * width, latent))

    def block(name, inputs, outputs, stride, bins):
        snake(f"{name}.act", bins)
        linear(f"{name}.conv1", (outputs, 3, 3, inputs))
        taps = [max(3, 2 * s) for s in stride]
        linear(f"{name}.transposed_conv", (outputs, *taps, outputs))
        linear(f"{name}.projection", (outputs, inputs))

    block("pre_split_block", 8 * width, 16 * width, (1, 1), 8)
    # Channel multipliers of upstream's SpecDecoder; bins grow with each stride.
    bins = 8
    channels = ((8, 8), (8, 4), (4, 4), (4, 4), (4, 2), (2, 2), (2, 1))
    for index, ((inputs, outputs), stride) in enumerate(zip(channels, strides, strict=True)):
        block(f"decoder_stream.{index}", inputs * width, outputs * width, stride, bins)
        bins *= stride[1]
    linear("output_conv", (2, 7, 7, width))
    return {name: mx.array(value.astype(np.float32)) for name, value in weights.items()}


def decode(module, assets: Path, latent: np.ndarray, dtype) -> np.ndarray:
    decoder = module.AceMusicFlashAudioDecoder(assets, dtype=dtype)
    return np.asarray(decoder.decode(mx.array(latent)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--real", type=Path, help="weights root holding decoder/")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--latent", type=Path)
    args = parser.parse_args()
    (module,) = upstream(args.upstream, "acemusic.backend.mlx.audio_decoder")
    rng = np.random.default_rng(7)
    if args.real:
        if args.out is None:
            parser.error("--real needs --out outside the repository")
        verify(args.real, "decoder/")
        writer, assets = Writer(args.out), args.real / "decoder"
        if args.latent:
            cases = {"latent": np.load(args.latent).astype(np.float32)}
        else:
            cases = {
                "one": rng.standard_normal((8, 128)).astype(np.float32),
                "many": rng.standard_normal((150, 128)).astype(np.float32),
            }
    else:
        writer = Writer(OUT)
        writer.text("config.json", json.dumps(TINY, indent=1) + "\n")
        mx.save_safetensors(str(OUT / "weights.safetensors"), tiny_weights(module.STRIDES))
        writer.existing("weights.safetensors")
        assets = OUT
        # 5 < 8 frames is one short chunk; 17 needs starts 0, 6 and the end-aligned 9.
        cases = {
            "one": rng.standard_normal((5, 8)).astype(np.float32),
            "many": rng.standard_normal((17, 8)).astype(np.float32),
        }
    for name, latent in cases.items():
        writer.array(f"{name}_latent", latent)
        writer.array(f"{name}_pcm", decode(module, assets, latent, mx.float32))
        if args.real:
            writer.array(f"{name}_pcm_f16", decode(module, assets, latent, mx.float16))
    writer.manifest("gen_ace_flash_decoder_fixtures.py", winograd=False)


if __name__ == "__main__":
    main()
