"""Records what mflux does with each test LoRA, for `ZImageLoRAParityTests` and
`QwenImageLoRAParityTests`.

Run with a Python that has mflux 0.25.0:
    python scripts/image-lora-reference.py z LORA_ROOT Z_IMAGE_Q4_MODEL
    python scripts/image-lora-reference.py q LORA_ROOT

LORA_ROOT holds one folder per LoRA, named `z-...` or `q-...`. Each gets a
`reference.safetensors`. Qwen-Image records layers only, because mflux cannot
load the mixed 4-bit model the app uses."""

import glob
import os
import sys

import mlx.core as mx
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mlx.utils import tree_map

mx.set_cache_limit(1 << 30)
family, root = sys.argv[1:3]
strength = 0.8


def layers(model):
    return {k: m for k, m in model.named_modules() if type(m).__name__ in ("LoRALinear", "FusedLoRALinear")}


def rename(p):
    for a, b in (
        ("adaLN_modulation.0", "adaLN_modulation.1") if "final_layer" in p else ("", ""),
        ("cap_embedder.1", "capEmbedLinear"),
        ("t_embedder.linear1", "t_embedder.mlp.0"),
        ("t_embedder.linear2", "t_embedder.mlp.2"),
        ("modulation.layers.1", "modulation.layers.0"),
        ("timestep_embedder.", ""),
        ("attn.to_out.0", "attn.to_out.layers.0"),
    ):
        if a:
            p = p.replace(a, b)
    return p


def probe(n):
    return mx.random.normal([2, n], key=mx.random.key(n))


def effects(model):
    o = {}
    for k, m in layers(model).items():
        assert type(m).__name__ == "LoRALinear", k
        a, b = m.lora_A.astype(mx.float32), m.lora_B.astype(mx.float32)
        o["in." + str(a.shape[0])] = probe(a.shape[0])
        o["layer." + rename(k)] = m.scale * (probe(a.shape[0]) @ a @ b)
    return o


if family == "z":
    from mflux.models.z_image.variants.z_image import ZImage
    from mflux.models.z_image.weights.z_image_lora_mapping import (
        ZImageLoRAMapping as Map,
    )

    def fresh():
        # In 32-bit: rounding in the base layers would otherwise hide the LoRA's.
        t = ZImage(model_path=sys.argv[3]).transformer
        t.update(
            tree_map(
                lambda a: a.astype(mx.float32) if mx.issubdtype(a.dtype, mx.floating) else a, t.parameters()
            )
        )
        return t

    x = mx.random.normal([16, 1, 64, 48], key=mx.random.key(1))
    cap = mx.random.normal([40, 2560], key=mx.random.key(2)) * 20
    base = {"latents": x, "cap": cap, "timestep": mx.array([0.3])}

    def run(t):
        return t(x, mx.array([0.3]), mx.array([1.0, 0.0]), cap).astype(mx.float32)
else:
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import (
        Qwen21Transformer,
    )
    from mflux.models.qwen21.weights.qwen21_lora_mapping import Qwen21LoRAMapping as Map

    fresh, base, run = Qwen21Transformer, {}, None
plain = None
for f in sorted(glob.glob(f"{root}/{family}-*/*.safetensors")):
    if "reference" in f:
        continue
    t = fresh()
    if run and plain is None:
        plain = run(t)
        mx.eval(plain)
        print("plain", mx.linalg.norm(plain).item())
    try:
        LoRALoader.load_and_apply_lora(Map.get_mapping(), t, [f], [strength], bake_lora=False)
    except Exception as e:
        print("mflux refuses", f, str(e)[:200])
        continue
    o = effects(t) | base | {"strength": mx.array(strength)}
    if run:
        o["plain"] = plain
        o["velocity"] = run(t)
    mx.eval(o)
    mx.save_safetensors(os.path.join(os.path.dirname(f), "reference.safetensors"), o)
    print(
        f,
        "layers",
        sum(k.startswith("layer.") for k in o),
        "effect",
        (mx.linalg.norm(o["velocity"] - plain) / mx.linalg.norm(plain)).item() if run else "",
    )
