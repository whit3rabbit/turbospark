#!/usr/bin/env python3
"""Confucius4 fixtures in the layout the published checkpoint uses.

`gen_confucius4_fixtures.py` draws every width at 32 with kernel-1
speaker convs, a 4x feed forward and weight-norm vocoder tensors, so it
cannot tell a loader that assumes those from one that reads the file.
This script gives every width its own value and copies the shapes of the
netease-youdao/Confucius4-TTS and mlx-community/Confucius4-TTS-mlx
headers: a kernel-5 and seven kernel-3 speaker convs with a real
dilation, a squeeze-excite bottleneck, one attention row per pooled
channel, a 3x feed forward, a 2-D `conv1`, and folded torch-layout
BigVGAN weights with `[1, 1, 12]` filters.

Normative reference: mlx-audio at commit
e1b19b9054bf163f5d812221a54fcc346f1890e9, mlx 0.32.3. Run from the
mlx-audio checkout root:

    cd ../mlx-audio
    ../.venv-mlxaudio/bin/python \
        ../turbospark/crates/audio/tools/gen_confucius4_published_fixtures.py

Writes testdata/tts_confucius4/published/ and its manifest entries. The
script is deterministic: a fixed seed, no network access.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
import textwrap
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path.cwd()))

import mlx_audio.tts.models.confucius4.s2a as s2a_mod
import mlx_audio.tts.models.confucius4.vocoder as vocoder_mod
from mlx_audio.tts.models.confucius4.prefix import T2SPrefixMLX

OUT = Path(__file__).resolve().parent.parent / "testdata" / "tts_confucius4"
CASE = OUT / "published"

# Speaker encoder widths, all different.
COND, CH, SE, MFA, ATT, HIDDEN = 24, 16, 6, 40, 10, 36
TEXT_VOCAB, TEXT_DIM, TEXT_POSITIONS = 20, 28, 9

HID, HEADS, HEAD_DIM, DEPTH, FF = 16, 2, 8, 5, 48
WAVENET, CODEBOOK, CODE_DIM = 3, 64, 8
SPEAKER, ENCODER, LATENT, MELS = 6, 20, 12, 80
FREQ_ROWS = 32

UP_RATES, UP_KERNELS, UP_CHANNELS = [4, 2], [8, 4], 16
RES_K, RES_D = [3, 7, 11], [1, 3, 5]


def floats(arr) -> list:
    return np.asarray(arr, dtype=np.float32).ravel().tolist()


def main() -> None:
    CASE.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4096)

    def draw(shape, lo=-0.3, hi=0.3):
        return mx.array(rng.uniform(lo, hi, shape).astype(np.float32))

    # --- The speaker encoder and the text projector. -----------------
    w = {}

    def conv(name, out_ch, in_ch, k, lo=0.05):
        # A positive bias keeps the relu after every TDNN from
        # saturating the branch to zero, as in the pipeline fixture.
        w[name + ".weight"] = draw((out_ch, in_ch, k))
        w[name + ".bias"] = draw((out_ch,), lo, lo + 0.2)

    conv("speaker_encoder.blocks.0.conv", CH, COND, 5)
    for i in range(1, 4):
        p = f"speaker_encoder.blocks.{i}."
        conv(p + "tdnn1.conv", CH, CH, 1)
        for b in range(7):
            conv(p + f"res2net_block.blocks.{b}.conv", CH // 8, CH // 8, 3)
        conv(p + "tdnn2.conv", CH, CH, 1)
        conv(p + "se_block.conv1", SE, CH, 1)
        conv(p + "se_block.conv2", CH, SE, 1)
    conv("speaker_encoder.mfa.conv", MFA, 3 * CH, 1)
    conv("speaker_encoder.asp.tdnn.conv", ATT, 3 * MFA, 1)
    conv("speaker_encoder.asp.conv", MFA, ATT, 1)
    conv("speaker_encoder.fc", HIDDEN, 2 * MFA, 1)
    w["text_projector.embed.weight"] = draw((TEXT_VOCAB, TEXT_DIM))
    w["text_projector.text_projection_fc1.weight"] = draw((TEXT_DIM, TEXT_DIM))
    w["text_projector.text_projection_fc1.bias"] = draw((TEXT_DIM,), -0.1, 0.1)
    w["text_projector.text_projection_fc2.weight"] = draw((HIDDEN, TEXT_DIM))
    w["text_projector.text_projection_fc2.bias"] = draw((HIDDEN,), -0.1, 0.1)
    w["text_position_embedding.embedding.weight"] = draw((TEXT_POSITIONS, HIDDEN))
    mx.save_safetensors(str(CASE / "t2s_model.safetensors"), w)

    prefix = T2SPrefixMLX(str(CASE / "t2s_model.safetensors"))
    cond_frames = 11
    cond = rng.normal(0.0, 1.0, (1, cond_frames, COND)).astype(np.float32)
    cond_emb = np.array(prefix.cond_emb(mx.array(cond)))
    text_ids = [int(v) for v in rng.integers(0, TEXT_VOCAB, size=TEXT_POSITIONS)]
    text_emb = np.array(prefix.text_emb(mx.array([text_ids])))
    assert np.abs(cond_emb).max() > 0.1

    # --- The S2A estimator. ------------------------------------------
    s = {}
    est = "decoder.estimator."

    def lin(name, out_dim, in_dim, tail=()):
        s[name + ".weight"] = draw((out_dim, in_dim, *tail))
        s[name + ".bias"] = draw((out_dim,), -0.1, 0.1)

    angles = np.arange(FREQ_ROWS)[:, None] * (
        10000.0 ** (-np.arange(0, HEAD_DIM, 2) / HEAD_DIM)
    )
    s[est + "freqs_cis"] = mx.array(
        np.stack([np.cos(angles), np.sin(angles)], -1).astype(np.float32)
    )
    s["input_embedding.embedding.weight"] = draw((CODEBOOK, CODE_DIM))
    lin("input_embedding.out_project", ENCODER, CODE_DIM, (1,))
    lin("encoder_proj", ENCODER, LATENT + ENCODER)
    lin("length_regulator.content_in_proj", HID, ENCODER)
    for ci, gi in [(0, 1), (3, 4), (6, 7), (9, 10)]:
        lin(f"length_regulator.model.{ci}", HID, HID, (3,))
        s[f"length_regulator.model.{gi}.weight"] = draw((HID,), 0.5, 1.5)
        s[f"length_regulator.model.{gi}.bias"] = draw((HID,), -0.1, 0.1)
    lin("length_regulator.model.12", HID, HID, (1,))
    s["prompt_cond"] = draw((1, 1, HID), -0.5, 0.5)
    for name in ("t_embedder", "t_embedder2"):
        lin(est + name + ".time_mlp.0", HID, 256)
        lin(est + name + ".time_mlp.2", HID, HID)
    lin(est + "input_embed.mu_projection", HID, HID)
    lin(est + "input_embed.proj", HID, 2 * MELS + HID + SPEAKER)
    for i in range(DEPTH):
        p = est + f"transformer_blocks.{i}."
        for norm in ("attention_norm", "ffn_norm"):
            lin(p + norm + ".modulation", 2 * HID, HID)
            s[p + norm + ".norm.weight"] = draw((HID,), 0.5, 1.5)
        s[p + "attention.wqkv.weight"] = draw((3 * HID, HID))
        s[p + "attention.wo.weight"] = draw((HID, HID))
        s[p + "feed_forward.w1.weight"] = draw((FF, HID))
        s[p + "feed_forward.w2.weight"] = draw((HID, FF))
        s[p + "feed_forward.w3.weight"] = draw((FF, HID))
        lin(p + "skip_in_linear", HID, 2 * HID)
    lin(est + "transformer_norm.modulation", 2 * HID, HID)
    s[est + "transformer_norm.norm.weight"] = draw((HID,), 0.5, 1.5)
    lin(est + "skip_linear", HID, HID + MELS)
    lin(est + "conv1", HID, HID)
    lin(est + "wavenet.cond_layer.conv", WAVENET * 2 * HID, HID, (1,))
    for i in range(WAVENET):
        lin(est + f"wavenet.in_layers.{i}.conv", 2 * HID, HID, (5,))
        out_dim = 2 * HID if i < WAVENET - 1 else HID
        lin(est + f"wavenet.res_skip_layers.{i}.conv", out_dim, HID, (1,))
    lin(est + "res_projection", HID, HID)
    lin(est + "final_layer.adaLN_modulation.1", 2 * HID, HID)
    lin(est + "final_layer.linear", HID, HID)
    lin(est + "conv2", MELS, HID, (1,))
    mx.save_safetensors(str(CASE / "s2a_mlx.safetensors"), s)

    s2a_mod.HID, s2a_mod.NH, s2a_mod.HD, s2a_mod.DEPTH = HID, HEADS, HEAD_DIM, DEPTH
    # `_wavenet` and `build_mu` spell the published widths as literals.
    for name, swaps in {
        "_wavenet": [("1024", str(2 * HID)), ("512", str(HID)), ("n = 8", f"n = {WAVENET}")],
        "build_mu": [("512", str(HID))],
    }.items():
        src = textwrap.dedent(inspect.getsource(getattr(s2a_mod.S2AEstimator, name)))
        for old, new in swaps:
            assert old in src, (name, old)
            src = src.replace(old, new)
        scope = dict(vars(s2a_mod))
        exec(src, scope)
        setattr(s2a_mod.S2AEstimator, name, scope[name])
    s2a = s2a_mod.S2AEstimator(str(CASE / "s2a_mlx.safetensors"))
    codes = [int(v) for v in rng.integers(0, CODEBOOK, size=5)]
    latent = rng.normal(0.0, 1.0, (1, len(codes), LATENT)).astype(np.float32)
    t_ref = 3
    mu = np.array(s2a.build_mu(mx.array([codes]), mx.array(latent), t_ref))
    rows = mu.shape[1]
    x = rng.normal(0.0, 1.0, (1, MELS, rows)).astype(np.float32)
    prompt = rng.normal(0.0, 1.0, (1, MELS, rows)).astype(np.float32)
    spks = rng.normal(0.0, 1.0, (1, SPEAKER)).astype(np.float32)
    velocity = np.array(
        s2a.forward(mx.array(x), mx.array(mu), mx.array([0.36]), mx.array(spks), mx.array(prompt))
    )

    # --- BigVGAN: weight norm folded, torch layout. ------------------
    v = {}
    taps = np.sinc(np.arange(-6, 6) / 6.0).astype(np.float32) / 6.0
    # Not symmetric, so a reversed filter is visible.
    taps = taps * np.linspace(0.8, 1.2, 12, dtype=np.float32)

    def activation(name, channels):
        v[name + ".act.alpha"] = draw((channels,), -0.4, 0.4)
        v[name + ".act.beta"] = draw((channels,), -0.4, 0.4)
        v[name + ".upsample.filter"] = mx.array(taps.reshape(1, 1, 12))
        v[name + ".downsample.lowpass.filter"] = mx.array(taps.reshape(1, 1, 12))

    def vconv(name, out_ch, in_ch, k, scale=0.08):
        v[name + ".weight"] = draw((out_ch, in_ch, k), -scale, scale)
        v[name + ".bias"] = draw((out_ch,), -scale, scale)

    vconv("conv_pre", UP_CHANNELS, MELS, 7)
    channels = UP_CHANNELS
    for i, kernel in enumerate(UP_KERNELS):
        # torch ConvTranspose1d stores [in, out, k].
        v[f"ups.{i}.0.weight"] = draw((channels, channels // 2, kernel), -0.2, 0.2)
        v[f"ups.{i}.0.bias"] = draw((channels // 2,), -0.1, 0.1)
        channels //= 2
        for j, k in enumerate(RES_K):
            base = f"resblocks.{i * len(RES_K) + j}"
            for d in range(len(RES_D)):
                vconv(f"{base}.convs1.{d}", channels, channels, k)
                vconv(f"{base}.convs2.{d}", channels, channels, k)
            for a in range(2 * len(RES_D)):
                activation(f"{base}.activations.{a}", channels)
    activation("activation_post", channels)
    v["conv_post.weight"] = draw((1, channels, 7), -0.1, 0.1)
    mx.save_safetensors(str(CASE / "bigvgan_mlx.safetensors"), v)

    call_src = textwrap.dedent(inspect.getsource(vocoder_mod.BigVGANMLX.__call__))
    assert "for i in range(6):" in call_src
    vocoder_mod.UP_RATES, vocoder_mod.UP_KERNELS = UP_RATES, UP_KERNELS
    scope = dict(vars(vocoder_mod))
    exec(call_src.replace("for i in range(6):", f"for i in range({len(UP_RATES)}):"), scope)
    vocoder_mod.BigVGANMLX.__call__ = scope["__call__"]
    voc = vocoder_mod.BigVGANMLX(str(CASE / "bigvgan_mlx.safetensors"))
    mel_frames = 7
    mel = rng.normal(0.0, 1.0, (1, MELS, mel_frames)).astype(np.float32)
    wav = np.array(voc(mx.array(mel))).reshape(-1)
    assert len(wav) == mel_frames * int(np.prod(UP_RATES))
    # The final clip would hide an overdriven stack.
    assert 0.01 < np.abs(wav).max() < 1.0, np.abs(wav).max()

    traces = {
        "cond": floats(cond),
        "cond_frames": cond_frames,
        "cond_emb": floats(cond_emb),
        "text_ids": text_ids,
        "text_emb": floats(text_emb),
        "codes": codes,
        "latent": floats(latent),
        "t_ref": t_ref,
        "rows": rows,
        "mu": floats(mu),
        # [rows, mels], the port's layout.
        "x": floats(x.transpose(0, 2, 1)),
        "prompt": floats(prompt.transpose(0, 2, 1)),
        "spks": floats(spks),
        "t": 0.36,
        "velocity": floats(velocity.transpose(0, 2, 1)),
        "mel": floats(mel),
        "mel_frames": mel_frames,
        "waveform": floats(wav),
    }
    (CASE / "traces.json").write_text(json.dumps(traces) + "\n")

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for path in sorted(CASE.iterdir()):
        manifest["files"][str(path.relative_to(OUT))] = (
            "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("cond_emb", cond_emb.shape, "mu", mu.shape, "wav peak", np.abs(wav).max())


if __name__ == "__main__":
    main()
