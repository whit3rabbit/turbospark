#!/usr/bin/env python3
"""Regenerate the ACE-Step 1.5 restyle (cover) input fixtures.

Normative reference: upstream ACE-Step/ACE-Step-1.5 at
ca1e85fe9430179831e6bc6be790c332190a3866, run on CPU float32:

- `core/generation/handler/vae_encode.py` and `vae_encode_chunks.py`
  (`tiled_encode`, the CPU-offload path) over diffusers
  `AutoencoderOobleck`;
- `core/generation/handler/io_audio.py`
  (`_normalize_audio_to_stereo_48k`, which resamples with torchaudio).

Three modes, because upstream's two halves need different environments
(the ACE-Step venv has no torchaudio; any venv with torch and torchaudio
serves `--source`; the committed fixtures used torch 2.15.0 and
torchaudio 2.11.1):

    <ace venv>/bin/python -I crates/audio/tools/gen_ace_step15_cover_fixtures.py \
        --tiled ../ACE-Step-1.5
    <torchaudio venv>/bin/python -I crates/audio/tools/gen_ace_step15_cover_fixtures.py \
        --source ../ACE-Step-1.5
    <ace venv>/bin/python -I crates/audio/tools/gen_ace_step15_cover_fixtures.py \
        --real-tiled ../ACE-Step-1.5 <checkpoint>/vae <pcm16 48 kHz stereo wav> <out dir>

`--tiled` and `--source` write crates/audio/testdata/ace_step15_cover/;
`--tiled` uses the tiny VAE of testdata/ace_step15_vae. `--real-tiled`
runs the real VAE on the first 33 s (plus 1000 samples) of the wav with
upstream's 30 s / 2 s windows and writes outside the repository.

The posterior noise is drawn here and stitched by upstream's own
trimming (each window replays one draw), so the port can replay it.
Deterministic: fixed seeds, no network access.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
import wave
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "testdata" / "ace_step15_cover"
VAE_FIXTURES = HERE.parent / "testdata" / "ace_step15_vae"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def stub(name: str, **attrs) -> None:
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


class _Quiet:
    def __getattr__(self, _name):
        return lambda *a, **k: None


def encoder_mixins(upstream: Path):
    stub("loguru", logger=_Quiet())
    stub("acestep", __path__=[])
    stub("acestep.gpu_config", get_gpu_memory_gb=lambda: 0)
    handler = upstream / "acestep" / "core" / "generation" / "handler"
    encode = load("ace_vae_encode", handler / "vae_encode.py")
    chunks = load("ace_vae_encode_chunks", handler / "vae_encode_chunks.py")

    class Encoder(encode.VaeEncodeMixin, chunks.VaeEncodeChunksMixin):
        device = "cpu"
        use_mlx_vae = False
        mlx_vae = None
        disable_tqdm = True

    return Encoder


def tiled_posterior(encoder_cls, vae, audio: torch.Tensor, chunk: int, overlap: int, seed: int):
    """Upstream's tiled encode of `audio` [C, T]: stitched mean, std, noise
    and sample, each [latent, frames]."""
    gen = torch.Generator().manual_seed(seed)
    records = []

    class Replay:
        dtype = torch.float32
        mode = None
        index = 0

        def encode(self, x):
            if self.mode is None:
                post = vae.encode(x).latent_dist
                noise = torch.randn(post.mean.shape, generator=gen, dtype=torch.float32)
                records.append(dict(mean=post.mean, std=post.std, noise=noise,
                                    sample=post.mean + post.std * noise))
                value = records[-1]["sample"]
            else:
                value = records[self.index][self.mode]
                self.index += 1
            return types.SimpleNamespace(latent_dist=types.SimpleNamespace(sample=lambda: value))

    holder = encoder_cls()
    holder.vae = Replay()
    out = {}
    with torch.inference_mode():
        out["sample"] = holder.tiled_encode(audio, chunk_size=chunk, overlap=overlap)
        for mode in ("mean", "std", "noise"):
            holder.vae.mode, holder.vae.index = mode, 0
            out[mode] = holder.tiled_encode(audio, chunk_size=chunk, overlap=overlap)
    return out, len(records)


def save(out: Path, name: str, arr) -> str:
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    np.save(out / name, np.ascontiguousarray(arr, dtype=np.float32))
    return name


def manifest(out: Path, name: str, files: list[str], **extra) -> None:
    (out / name).write_text(
        json.dumps(
            dict(
                generator="tools/gen_ace_step15_cover_fixtures.py",
                torch_version=torch.__version__,
                **extra,
                files={f: hashlib.sha256((out / f).read_bytes()).hexdigest() for f in files},
            ),
            indent=2,
        )
        + "\n"
    )


def tiny_tiled(upstream: Path) -> None:
    from diffusers import AutoencoderOobleck
    from safetensors.torch import load_file

    config = json.loads((VAE_FIXTURES / "tiny_config.json").read_text())
    vae = AutoencoderOobleck(**config).eval()
    vae.load_state_dict(load_file(str(VAE_FIXTURES / "tiny_weights.safetensors")))
    hop = int(np.prod(config["downsampling_ratios"]))
    chunk, overlap = 10 * hop, 2 * hop
    stride = chunk - 2 * overlap
    rng = np.random.default_rng(97)
    OUT.mkdir(parents=True, exist_ok=True)
    files, cases = [], {}
    # "half_even" and "half_odd" end 0.5 and 1.5 hops past a window core,
    # where Python's ties-to-even rounding decides a trim.
    for tag, n, seed in (
        ("short", 7 * hop + 5, 101),
        ("aligned", 33 * hop, 103),
        ("half_even", 4 * stride + hop // 2, 107),
        ("half_odd", 4 * stride + 3 * hop // 2, 109),
    ):
        audio = (rng.standard_normal((2, n)) * 0.5).astype(np.float32)
        got, windows = tiled_posterior(encoder_mixins(upstream), vae, torch.from_numpy(audio), chunk, overlap, seed)
        files.append(save(OUT, f"{tag}_audio.npy", audio))
        for key, value in got.items():
            files.append(save(OUT, f"{tag}_{key}.npy", value))
        cases[tag] = dict(samples=n, frames=int(got["mean"].shape[-1]), windows=windows)
    manifest(OUT, "tiled_manifest.json", files, chunk=chunk, overlap=overlap, cases=cases,
             diffusers_version=__import__("diffusers").__version__)
    print(cases)


def tiny_source(upstream: Path) -> None:
    import torchaudio

    stub("loguru", logger=_Quiet())
    stub("soundfile")
    io_audio = load("ace_io_audio", upstream / "acestep" / "core" / "generation" / "handler" / "io_audio.py")
    mixin = io_audio.IoAudioMixin()
    rng = np.random.default_rng(113)
    OUT.mkdir(parents=True, exist_ok=True)
    files, cases = [], {}
    # Loud enough that the clamp has work to do.
    for tag, rate, channels, n in (
        ("mono8k", 8000, 1, 400),
        ("three44k", 44100, 3, 1500),
        ("stereo48k", 48000, 2, 256),
        ("stereo96k", 96000, 2, 1001),
    ):
        pcm = (rng.standard_normal((n, channels)) * 0.6).astype(np.float32)
        out = mixin._normalize_audio_to_stereo_48k(torch.from_numpy(pcm.T.copy()), rate)
        files.append(save(OUT, f"{tag}_pcm.npy", pcm))
        files.append(save(OUT, f"{tag}_prepared.npy", out))
        cases[tag] = dict(rate=rate, channels=channels, frames=int(out.shape[-1]))
    manifest(OUT, "source_manifest.json", files, cases=cases, torchaudio_version=torchaudio.__version__)
    print(cases)


def read_pcm16(path: Path, frames: int) -> np.ndarray:
    """First `frames` of a 16-bit wav as [frames, channels] float32."""
    with wave.open(str(path), "rb") as handle:
        assert handle.getsampwidth() == 2 and handle.getframerate() == 48000
        channels = handle.getnchannels()
        raw = np.frombuffer(handle.readframes(frames), dtype="<i2")
    assert raw.size == frames * channels, "wav is shorter than the request"
    return (raw.reshape(frames, channels) / 32768.0).astype(np.float32)


def real_tiled(upstream: Path, vae_dir: Path, source: Path, out: Path) -> None:
    from diffusers import AutoencoderOobleck

    vae = AutoencoderOobleck.from_pretrained(str(vae_dir), torch_dtype=torch.float32).eval()
    audio = read_pcm16(source, 33 * 48000 + 1000).T.copy()
    got, windows = tiled_posterior(
        encoder_mixins(upstream), vae, torch.from_numpy(audio), 30 * 48000, 2 * 48000, 127
    )
    out.mkdir(parents=True, exist_ok=True)
    files = [save(out, "audio.npy", audio)]
    files += [save(out, f"{key}.npy", value) for key, value in got.items()]
    manifest(out, "manifest.json", files, windows=windows, frames=int(got["mean"].shape[-1]))
    print(f"{windows} windows, {got['mean'].shape[-1]} frames -> {out}")


if __name__ == "__main__":
    mode, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if mode == "--tiled" and len(rest) == 1:
        tiny_tiled(Path(rest[0]).resolve())
    elif mode == "--source" and len(rest) == 1:
        tiny_source(Path(rest[0]).resolve())
    elif mode == "--real-tiled" and len(rest) == 4:
        real_tiled(Path(rest[0]).resolve(), Path(rest[1]), Path(rest[2]), Path(rest[3]))
    else:
        sys.exit(__doc__)
