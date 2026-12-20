#!/usr/bin/env python3
"""Regenerate the ACE Music V1 Flash diffusion transformer references.

Normative reference: upstream's MLX backend, `acemusic/backend/mlx/dit.py`,
at the code revision in src/music/ace_flash/pins.json. It needs mlx,
mlx-lm, transformers and numpy. `--backend torch` runs upstream's PyTorch
backend on the CPU instead: an independent second implementation that needs
torch, safetensors and transformers with Qwen3.5, but no mlx-lm.

    python crates/audio/tools/gen_ace_flash_dit_fixtures.py \
        --upstream <checkout of ACE-Music/ACE-Music-V1-Flash> \
        --inputs --backend mlx

`--inputs` rewrites the shared tiny inputs in testdata/ace_flash_dit/
(config, seeded weights in the checkpoint's layout, ids, tokens, noise,
overlap); it needs mlx for the safetensors writer. `--backend` writes that
backend's results next to them, as `<name>_<backend>.npy`:

- caption, lyric: text encoder states
- velocity_in, velocity: the second model call of `first`, at t = 0.75
- first: a 12-frame window without overlap, 2 midpoint intervals
- next: a 17-frame window that repeats 9 frames and resamples 4

MLX runs in float32 and PyTorch in float64 (its sampler state stays
float32), so that rounding does not hide a structural error.

With `--real <weights root> --out <dir> --backend mlx` it verifies the
pinned DiT files and records the same stages from the real weights outside
the repository, in float32 and, as `*_shipped.npy`, exactly as upstream
runs them (bf16, text encoders at 4 bits).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from ace_flash_reference import CRATE, Writer, upstream, verify

OUT = CRATE / "testdata" / "ace_flash_dit"
HIDDEN, TEXT, VOCABULARY, TOKENS = 32, 16, 40, 24
REFINED = range(18, 24)


def tower(hidden, inter, layers, heads, kv, linear_heads, linear_dim) -> dict:
    return {
        "hidden_size": hidden,
        "intermediate_size": inter,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": 16,
        "linear_num_value_heads": linear_heads,
        "linear_num_key_heads": linear_heads,
        "linear_key_head_dim": linear_dim,
        "linear_value_head_dim": linear_dim,
        "linear_conv_kernel_dim": 4,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        # 4 of 16 dimensions rotate, so two frequencies are in play.
        "rope_parameters": {"type": "default", "rope_theta": 100.0, "partial_rotary_factor": 0.25},
    }


CONFIG = {
    "patch_size": 1,
    "tower": tower(HIDDEN, 40, 24, 2, 1, 4, 8),
    # Four query heads on two key heads, so the sharing order matters.
    "text_tower": tower(TEXT, 24, 8, 4, 2, 2, 8),
    "sampler": {
        "num_steps": 50,
        "cfg_scale": 1.0,
        "guidance_mode": "apg",
        "shift": 1.0,
        "apg_momentum": -0.75,
        "apg_eta": 0.0,
        "apg_norm_threshold": 2.5,
        "cfg_interval_start": 0.0,
        "cfg_interval_end": 1.0,
    },
}


def tiny_weights(mx) -> dict:
    rng = np.random.default_rng(20261220)
    weights = {}

    def normal(name, shape, scale):
        weights[name] = rng.standard_normal(shape) * scale

    def matrix(name, outputs, inputs, *tail, gain=1.0):
        normal(f"{name}.weight", (outputs, inputs, *tail), gain * inputs**-0.5)

    # Each layer adds a fraction of the residual, as in a trained model. At
    # full size, 24 random layers amplify float32 rounding a thousandfold.
    update = 0.3

    def layers(prefix, c):
        h, dim = c["hidden_size"], c["head_dim"]
        heads, wide = c["linear_num_key_heads"], c["linear_num_key_heads"] * c["linear_key_head_dim"]
        for i in range(c["num_hidden_layers"]):
            p = f"{prefix}.{i}"
            for name in ("input_layernorm", "post_attention_layernorm"):
                normal(f"{p}.{name}.weight", h, 0.2)
            for name in ("gate_proj", "up_proj"):
                matrix(f"{p}.mlp.{name}", c["intermediate_size"], h)
            matrix(f"{p}.mlp.down_proj", h, c["intermediate_size"], gain=update)
            if (i + 1) % 4 == 0:
                q = c["num_attention_heads"] * dim
                kv = c["num_key_value_heads"] * dim
                matrix(f"{p}.self_attn.q_proj", 2 * q, h)
                matrix(f"{p}.self_attn.k_proj", kv, h)
                matrix(f"{p}.self_attn.v_proj", kv, h)
                matrix(f"{p}.self_attn.o_proj", h, q, gain=update)
                for name in ("q_norm", "k_norm"):
                    normal(f"{p}.self_attn.{name}.weight", dim, 0.2)
                continue
            g = f"{p}.linear_attn"
            matrix(f"{g}.in_proj_qkv", 3 * wide, h)
            matrix(f"{g}.in_proj_z", wide, h)
            matrix(f"{g}.in_proj_a", heads, h)
            matrix(f"{g}.in_proj_b", heads, h)
            matrix(f"{g}.out_proj", h, wide, gain=update)
            normal(f"{g}.conv1d.weight", (3 * wide, 1, 4), 0.6)
            # Slow decay, so early rows still matter at the end of the scan.
            weights[f"{g}.A_log"] = np.log(rng.uniform(0.05, 0.6, heads))
            normal(f"{g}.dt_bias", heads, 0.5)
            weights[f"{g}.norm.weight"] = 1 + 0.2 * rng.standard_normal(c["linear_key_head_dim"])

    for root in ("prompt_encoder", "lyrics_encoder"):
        normal(f"{root}.embed_tokens.weight", (VOCABULARY, TEXT), 1.0)
        layers(f"{root}.transformer.layers", CONFIG["text_tower"])
        normal(f"{root}.norm.weight", TEXT, 0.2)
    layers("model.transformer.layers", CONFIG["tower"])
    normal("model.final_norm.weight", HIDDEN, 0.2)
    for i in REFINED:
        for name in ("refiner_key", "refiner_value"):
            normal(f"model.transformer.layers.{i}.{name}", (16, HIDDEN), 1.0)
        weights[f"model.transformer.layers.{i}.refiner_scale"] = np.array(0.3 + 0.1 * (i - 18))
    for name, outputs, inputs in (
        ("target_proj", HIDDEN, 128),
        ("src_proj", HIDDEN, 128),
        ("prompt_proj", HIDDEN, TEXT),
        ("lyric_proj", HIDDEN, TEXT),
        ("t_embed.mlp.0", HIDDEN, 256),
        ("t_embed.mlp.2", HIDDEN, HIDDEN),
        ("flow_head", 128, HIDDEN),
    ):
        matrix(f"model.{name}", outputs, inputs)
        normal(f"model.{name}.bias", outputs, 0.1)
    matrix("model.proj_in", HIDDEN, 4 * HIDDEN, 1)
    matrix("model.proj_out", HIDDEN, HIDDEN, 1)
    for name in ("proj_in", "proj_out"):
        normal(f"model.{name}.bias", HIDDEN, 0.1)
    normal("model.embeddings.ace_music_token_embed.weight", (TOKENS, 8), 1.0)
    matrix("model.embeddings.ace_music_token_proj", HIDDEN, 8)
    normal("model.embeddings.mask_embed.weight", (2, HIDDEN), 1.0)
    # Upstream looks up every mark of a 768-frame window: 0 and 1 to 154.
    normal("model.embeddings.time_embed.weight", (155, HIDDEN), 1.0)
    normal("model.vocal_ref_encoder.null_token", (1, 1, HIDDEN), 1.0)
    normal("prompt_null_emb", (1, TEXT), 1.0)
    normal("lyrics_null_emb", (1, TEXT), 1.0)
    # Shorter than a window, so upstream tiles it.
    normal("silence_latents", (1, 10, 128), 1.0)
    wide = ("silence_latents", "refiner_scale")
    return {
        name: mx.array(np.asarray(value, np.float32)).astype(mx.float32 if name.endswith(wide) else mx.bfloat16)
        for name, value in weights.items()
    }


def write_inputs(writer: Writer) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(11)
    writer.text("config.json", json.dumps(CONFIG, indent=1) + "\n")
    mx.save_safetensors(str(writer.out / "weights.safetensors"), tiny_weights(mx))
    writer.existing("weights.safetensors")
    writer.array("caption_ids", rng.integers(0, VOCABULARY, 7), np.int32)
    writer.array("lyric_ids", rng.integers(0, VOCABULARY, 9), np.int32)
    writer.array("tokens", rng.integers(0, TOKENS, 17), np.int32)
    writer.array("noise", rng.standard_normal((17, 128)))
    writer.array("reference", rng.standard_normal((9, 128)))


class Ids(dict):
    """What both backends read from a tokenizer's result."""

    @property
    def input_ids(self):
        import torch

        return torch.tensor([self["input_ids"]])


def stub_tokenizer(root: Path):
    """Returns the recorded ids: captions open with their instruction."""
    ids = {name: np.load(root / f"{name}_ids.npy").tolist() for name in ("caption", "lyric")}

    def tokenize(text, **_):
        return Ids(input_ids=ids["caption" if text.startswith("# Instruction") else "lyric"])

    return tokenize


def float32_namespace(mx):
    """`mlx.core` with bf16 spelled float32, so upstream's casts do not round."""

    class Wide(types.ModuleType):
        bfloat16 = mx.float32

        def __getattr__(self, name):
            return getattr(mx, name)

        @staticmethod
        def load(path):
            return {name: value.astype(mx.float32) for name, value in mx.load(path).items()}

    return Wide("mlx.core")


def load_mlx(checkout: Path, assets: Path, *, wide: bool, tiny: bool, bits: int):
    import mlx.core as mx

    os.environ["ACEMUSIC_WEIGHT_BITS"] = str(bits)
    (module,) = upstream(checkout, "acemusic.backend.mlx.dit")
    if wide:
        module.mx = float32_namespace(mx)
    if tiny:
        # Upstream accepts the refiner only at the released sizes.
        def constants(weights, config, *, bidirectional):
            found = {}
            for i in REFINED if bidirectional else ():
                key, value, scale = (
                    weights.pop(f"layers.{i}.refiner_{name}") for name in ("key", "value", "scale")
                )
                heads = config["num_attention_heads" if i in (19, 23) else "linear_num_key_heads"]
                split = lambda x: x.reshape(16, heads, -1).transpose(1, 0, 2)  # noqa: B023, E731
                found[i] = split(key), split(value), scale
            return found

        module._refiner_constants = constants
        # mlx-lm's recurrence shader needs heads a multiple of 32 wide. Below
        # that its own `gated_delta_update` takes these plain operations too.
        module.gated_delta.gated_delta_kernel = module.gated_delta.gated_delta_ops
        import transformers

        transformers.AutoTokenizer = types.SimpleNamespace(
            from_pretrained=lambda *_, **__: stub_tokenizer(assets)
        )
    model = module.AceMusicFlashDiT(assets)
    return model, (lambda x: mx.array(x)), (lambda x: np.asarray(x.astype(mx.float32)))


def load_torch(checkout: Path, assets: Path):
    import torch

    os.environ["ACEMUSIC_ENCODER_BITS"] = "0"
    # Upstream's logger configures the service's log files.
    quiet = types.ModuleType("acemusic.host.logging_setup")
    quiet.get_logger = logging.getLogger
    sys.modules[quiet.__name__] = quiet
    module, towers = upstream(
        checkout, "acemusic.backend.pytorch.dit", "acemusic.backend.pytorch.dit_tower"
    )

    def buffers(layers, state, bidirectional):
        for i in REFINED if bidirectional else ():
            for name in ("refiner_key", "refiner_value", "refiner_scale"):
                layers[i].register_buffer(name, state[f"layers.{i}.{name}"])
        return bidirectional

    def positions(self, length, dtype):
        # Upstream passes [1, length], which needs transformers 5.20; the
        # three explicit equal axes it stands for work before that too.
        ids = torch.arange(length).expand(3, 1, length)
        return self.rotary(torch.empty(0, dtype=dtype), ids)

    towers.Tower.positions = positions
    towers._load_refiner_buffers = buffers
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *_, **__: stub_tokenizer(assets))
    model = module.AceMusicFlashDiT(assets, "cpu")
    model.model.double()
    for embedding, encoder in model.encoders.values():
        embedding.double()
        encoder.double()
    return model, torch.tensor, (lambda x: x.double().numpy())


def record(model, to_array, to_numpy, root: Path, request: dict, cases: dict, steps: int) -> dict:
    """Runs upstream's `generate` for every case and captures one model call."""
    inputs = {name: np.load(root / f"{name}.npy") for name in ("tokens", "noise")}
    conditions = getattr(model, "conditions", None) or model._conditions
    # One encoder returns [rows, width], the other [1, rows, width].
    states = [to_numpy(state) for state in conditions(request)[0]]
    out = dict(zip(("caption", "lyric"), (s.reshape(-1, s.shape[-1]) for s in states)))
    forward, calls = model.forward, []

    def spy(*args, **kwargs):
        result = forward(*args, **kwargs)
        if len(calls) < 2:
            calls.append((args[0], float(args[4]), result))
        return result

    model.forward = spy
    for name, (frames, reference, redo) in cases.items():
        latent, metrics = model.generate(
            inputs["tokens"][:frames].tolist(),
            request,
            to_array(reference.astype(np.float32)),
            seed=0,
            redo=redo,
            steps=steps,
            scale=1.0,
            noise=to_array(inputs["noise"][:frames].astype(np.float32)),
        )
        assert metrics["nfe"] == 2 * steps, metrics
        if name == "first":
            state, time, velocity = calls[1]
            assert abs(time - (1 - 0.5 / steps)) < 1e-6, time
            out["velocity_in"] = to_numpy(state)[:frames]
            out["velocity"] = to_numpy(velocity)[:frames]
        out[name] = to_numpy(latent)
    model.forward = forward
    return out


def real(args) -> None:
    """The released weights: one first window and one full continuation."""
    verify(args.real, "dit/")
    writer, assets = Writer(args.out), args.real / "dit"
    request = {
        "caption": "Warm acoustic folk with fingerpicked guitar, soft brushed drums and a calm female voice.",
        "lyrics": "[verse]\nMorning light across the floor\nCoffee steam and an open door\n[chorus]\nStay a while",
        "duration_seconds": 31,
        "bpm": 92,
        "timesignature": "4/4",
        "keyscale": "G major",
        "vocal_language": "en",
    }
    writer.text("request.json", json.dumps(request, indent=1) + "\n")
    rng = np.random.default_rng(5)
    if args.tokens:
        tokens = np.load(args.tokens)
    else:
        tokens = rng.integers(0, 32768, 768)
    writer.array("tokens", tokens, np.int32)
    writer.array("noise", rng.standard_normal((768, 128)))
    reference = rng.standard_normal((256, 128))
    writer.array("reference", reference)
    cases = {"first": (256, np.zeros((0, 128)), 0), "next": (768, reference, 16)}
    for suffix, wide, bits in (("mlx", True, 16), ("shipped", False, 4)):
        model, to_array, to_numpy = load_mlx(args.upstream, assets, wide=wide, tiny=False, bits=bits)
        encode, ids = model.tokenizer, []

        def tokenize(text, **options):
            result = encode(text, **options)
            ids.append(result["input_ids"])
            return result

        model.tokenizer = tokenize
        for name, value in record(model, to_array, to_numpy, args.out, request, cases, 16).items():
            writer.array(f"{name}_{suffix}", value)
        for name, value in zip(("caption", "lyric"), ids, strict=True):
            writer.array(f"{name}_ids", value, np.int32)
        for name in [n for n in sys.modules if n.startswith("acemusic")]:
            del sys.modules[name]
        del model
    writer.manifest("gen_ace_flash_dit_fixtures.py", backend="mlx", real=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--backend", choices=("mlx", "torch"), required=True)
    parser.add_argument("--inputs", action="store_true", help="rewrite the shared tiny inputs")
    parser.add_argument("--real", type=Path, help="weights root holding dit/")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tokens", type=Path, help="768 int32 music tokens for --real")
    args = parser.parse_args()
    if args.real:
        if args.out is None or args.backend != "mlx":
            parser.error("--real needs --backend mlx and --out outside the repository")
        real(args)
        return
    writer = Writer(OUT)
    if args.inputs:
        write_inputs(writer)
        writer.manifest("gen_ace_flash_dit_fixtures.py", name="inputs.json")
        writer.files = {}
    if args.backend == "mlx":
        loaded = load_mlx(args.upstream, OUT, wide=True, tiny=True, bits=16)
    else:
        loaded = load_torch(args.upstream, OUT)
    # Only the stub tokenizer reads the text.
    request = {"caption": "", "lyrics": "", "duration_seconds": 1}
    cases = {
        "first": (12, np.zeros((0, 128)), 0),
        "next": (17, np.load(OUT / "reference.npy"), 4),
    }
    for name, value in record(*loaded, OUT, request, cases, 2).items():
        writer.array(f"{name}_{args.backend}", value)
    writer.manifest("gen_ace_flash_dit_fixtures.py", backend=args.backend, name=f"{args.backend}.json")


if __name__ == "__main__":
    main()
