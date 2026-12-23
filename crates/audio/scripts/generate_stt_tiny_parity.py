#!/usr/bin/env python3
"""Print the tiny-model goldens the STT unit tests hold as constants.

Runs the pinned mlx-audio 0.5.7 modules (commit
e1b19b9054bf163f5d812221a54fcc346f1890e9) on the CPU with small geometry and
weights from `ramp`, the same formula as `crates/audio/src/stt/ramp_checkpoint.rs`,
so no checkpoint is needed. Covers the Granite Speech NAR projector, the Granite
Speech projector, the Granite Speech 5 attention, and the MOSS-Music encoder with
its chunking. Paste the output into the tests when the geometry changes.

    ../.venv-mlxaudio/bin/python crates/audio/scripts/generate_stt_tiny_parity.py
"""

import math
import re
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten
from mlx_audio.stt.models.granite_speech.config import ProjectorConfig
from mlx_audio.stt.models.granite_speech.granite_speech import EncoderProjector
from mlx_audio.stt.models.granite_speech5_ctc.config import EncoderConfig
from mlx_audio.stt.models.granite_speech5_ctc.granite_speech5 import EncoderAttention
from mlx_audio.stt.models.granite_speech_nar.projector import GraniteSpeechNarProjector
from mlx_audio.stt.models.moss_music.config import AudioEncoderConfig
from mlx_audio.stt.models.moss_music.moss_music import Model as MossMusicModel
from mlx_audio.stt.models.moss_music.moss_music import MossMusicEncoder

mx.set_default_device(mx.cpu)


def ramp(name: str, shape) -> mx.array:
    phase = sum(name.encode()) % 101
    count = math.prod(shape)
    values = [0.5 * math.sin(phase + 0.37 * index) for index in range(count)]
    return mx.array(np.asarray(values, dtype=np.float32).reshape(shape))


def fill(module, prefix: str, rename=lambda name: name) -> None:
    """Load every parameter from its checkpoint-named ramp."""
    weights = [
        (path, ramp(rename(f"{prefix}.{path}"), value.shape))
        for path, value in tree_flatten(module.parameters())
        if not path.startswith("_")
    ]
    module.update(tree_unflatten(weights))


def show(label: str, values: mx.array, rows) -> None:
    values = np.array(values.astype(mx.float32))
    print(f"{label} shape {values.shape}")
    for row in rows:
        print(f"  {row}: [{', '.join(f'{v:.7g}' for v in values[row])}]")


def granite_speech_nar_projector() -> None:
    config = SimpleNamespace(
        num_layers=2, num_encoder_layers=2, hidden_size=8, num_heads=2, block_size=4,
        downsample_rate=2, encoder_dim=4, llm_dim=3, mlp_ratio=2, mlp_bias=True,
        layernorm_eps=1e-6,
    )
    projector = GraniteSpeechNarProjector(config)
    fill(projector, "projector")
    out = projector(ramp("input", (1, 5, 8)))[0]
    show("granite_speech_nar projector", out, range(out.shape[0]))


def granite_speech_projector() -> None:
    config = SimpleNamespace(
        projector_config=ProjectorConfig(
            hidden_size=4, num_hidden_layers=2, num_attention_heads=2, intermediate_size=6,
            encoder_hidden_size=8,
        ),
        text_config=SimpleNamespace(hidden_size=3),
        downsample_rate=2,
        window_size=4,
    )
    projector = EncoderProjector(config)
    fill(projector, "projector")
    out = projector(ramp("input", (1, 6, 8)))[0]
    show("granite_speech projector", out, range(out.shape[0]))


def granite_speech5_attention() -> None:
    config = EncoderConfig(
        hidden_size=4, num_attention_heads=2, head_dim=2, context_size=4,
        max_position_embeddings=6,
    )
    attention = EncoderAttention(config)
    fill(attention, "attn")
    positions = mx.arange(4)
    dists = mx.clip(positions[:, None] - positions[None, :], -4, 4) + 6
    # Seven rows leave one padded key in the second block.
    out = attention(ramp("input", (1, 7, 4)), dists)[0]
    show("granite_speech5_ctc attention", out, range(7))


def moss_music_encoder() -> None:
    config = AudioEncoderConfig(
        d_model=8, output_dim=8, encoder_layers=3, encoder_attention_heads=2,
        encoder_ffn_dim=12, downsample_hidden_size=2, deepstack_encoder_layer_indexes=[0, 2],
    )
    encoder = MossMusicEncoder(config)
    fill(
        encoder,
        "audio_encoder",
        # The checkpoint has no `.self_attn` segment; the reference adds it.
        lambda name: re.sub(r"\.self_attn\.", ".", name),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(audio_config=config),
        audio_encoder=encoder,
        deepstack_audio_merger_list=[None, None],
    )
    # 430 frames are one full 400-frame chunk and one short, zero-padded one.
    for frames, rows in ((21, (0, 2)), (430, (0, 49, 50, 53))):
        features = ramp("input", (frames, 128)).T
        encoded, deepstack = MossMusicModel._encode_audio_chunks(
            model, [features], mx.array([frames])
        )
        show(f"moss_music encoder, {frames} frames", encoded, rows)
        for index, capture in enumerate(deepstack):
            show(f"moss_music capture {index}, {frames} frames", capture, rows)


if __name__ == "__main__":
    granite_speech_nar_projector()
    granite_speech_projector()
    granite_speech5_attention()
    moss_music_encoder()
