"""Reference outputs for the SkyCUA fast route (docs/SKYCUA.md).

Runs upstream's own PyTorch policy (github.com/Accio-org/SkyCUA, Apache-2.0,
commit 41490cd327296e3fdfae4b166487cea679f2cfa6) at tiny dimensions and writes
what it computes to `reference.safetensors`. No weight is stored: every tensor
comes from the seeded generator below, which `skycua/model.rs` repeats, and
`digest.*` proves that the two agree.

    python -I generate.py <upstream checkout> <output file>

Needs torch, transformers 5.27.1, peft and safetensors.
"""
import json
import struct
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

UPSTREAM, OUTPUT = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(UPSTREAM / "src"))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration  # noqa: E402

from skycua.model import ActionAttention, PreparedInputs, _WriterCache  # noqa: E402
from skycua.native_protocol import action_support  # noqa: E402
from skycua.prompt_compiler import NON_PRECISION, CompiledPrompt  # noqa: E402
from skycua.serving.policy import gate_scores  # noqa: E402
from skycua.unified_agent import UnifiedAgent, UnifiedConfig  # noqa: E402

HIDDEN, HEADS, KV, HEAD_DIM, INTER, VOCAB = 128, 6, 2, 256, 192, 512
KH, VH, KD, VD, CONV = 2, 4, 32, 32, 4
KINDS = ["linear_attention", "full_attention", "linear_attention", "full_attention", "linear_attention"]
START, RANK, ALPHA, WIDTH, LATENTS = 2, 16, 32, 64, 8
VISION = 64
IMAGE, VSTART, VEND, NEWLINE = 20, 21, 22, 23
HISTORY, CURRENT = (2, 3), (4, 6)
OPENER, WRITTEN = [31, 77, 140, 9], 6

MASK = (1 << 64) - 1


class Stream:
    """splitmix64 seeded with the FNV-1a hash of the tensor's name."""

    def __init__(self, name):
        h = 0xCBF29CE484222325
        for b in name.encode():
            h = ((h ^ b) * 0x100000001B3) & MASK
        self.seed = h

    def take(self, n):
        with np.errstate(over="ignore"):
            z = np.uint64(self.seed) + np.arange(1, n + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return z ^ (z >> np.uint64(31))


def half_width(cols):
    """The power of two next above 1 / sqrt(cols)."""
    k = 0
    while 4 ** k < cols:
        k += 1
    return 2.0 ** (1 - k)


def uniform(name, shape, center=0.0, half=1.0):
    """FP32 values in [center - half, center + half), 20 bits each."""
    raw = Stream(name).take(int(np.prod(shape))) >> np.uint64(44)
    x = (raw.astype(np.float64) / 2.0 ** 19 - 1.0) * half + center
    return torch.from_numpy(x.astype(np.float32).reshape(shape))


def coarse(name, shape, center=0.0, half=1.0):
    """Like `uniform` with 5 bits each, so BF16 holds the values exactly."""
    raw = Stream(name).take(int(np.prod(shape))) >> np.uint64(59)
    x = (raw.astype(np.float64) / 16.0 - 1.0) * half + center
    return torch.from_numpy(x.astype(np.float32).reshape(shape))


def affine4(name, rows, cols, gain=1.0):
    """The value of an MLX affine INT4 group-64 matrix: scale * (code - 8)."""
    codes = (Stream(name).take(rows * cols) >> np.uint64(60)).astype(np.float64).reshape(rows, cols)
    steps = (Stream(name + "#scale").take(rows * (cols // 64)) >> np.uint64(58)).astype(np.float64)
    scale = (half_width(cols) * gain / 8.0) * (1.0 + steps / 64.0)
    x = (codes - 8.0) * np.repeat(scale.reshape(rows, cols // 64), 64, axis=1)
    return torch.from_numpy(x.astype(np.float32))


def backbone_tensors():
    """In the Hugging Face layout: every norm but the recurrent layers' is `w` of `1 + w`."""
    out = {"lm_head.weight": affine4("lm_head.weight", VOCAB, HIDDEN)}
    t = "model.language_model."
    out[t + "embed_tokens.weight"] = affine4(t + "embed_tokens.weight", VOCAB, HIDDEN, 4.0)
    out[t + "norm.weight"] = coarse(t + "norm.weight", (HIDDEN,), 0.0, 0.25)
    qkv, value = 2 * KH * KD + VH * VD, VH * VD
    for i, kind in enumerate(KINDS):
        p = f"{t}layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm"):
            out[f"{p}{n}.weight"] = coarse(f"{p}{n}.weight", (HIDDEN,), 0.0, 0.25)
        for n, rows, cols in (("gate", INTER, HIDDEN), ("up", INTER, HIDDEN), ("down", HIDDEN, INTER)):
            out[f"{p}mlp.{n}_proj.weight"] = affine4(f"{p}mlp.{n}_proj.weight", rows, cols)
        if kind == "full_attention":
            a = p + "self_attn."
            for n, rows, cols in (("q", HEADS * HEAD_DIM * 2, HIDDEN), ("k", KV * HEAD_DIM, HIDDEN),
                                  ("v", KV * HEAD_DIM, HIDDEN), ("o", HIDDEN, HEADS * HEAD_DIM)):
                out[f"{a}{n}_proj.weight"] = affine4(f"{a}{n}_proj.weight", rows, cols)
            for n in ("q", "k"):
                out[f"{a}{n}_norm.weight"] = coarse(f"{a}{n}_norm.weight", (HEAD_DIM,), 0.0, 0.25)
        else:
            a = p + "linear_attn."
            for n, rows, cols in (("in_proj_qkv", qkv, HIDDEN), ("in_proj_z", value, HIDDEN),
                                  ("out_proj", HIDDEN, value)):
                out[f"{a}{n}.weight"] = affine4(f"{a}{n}.weight", rows, cols)
            for n in ("in_proj_a", "in_proj_b"):
                out[f"{a}{n}.weight"] = affine4(f"{a}{n}.weight", VH, HIDDEN)
            out[a + "conv1d.weight"] = coarse(a + "conv1d.weight", (qkv, 1, CONV), 0.0, 0.5)
            out[a + "A_log"] = coarse(a + "A_log", (VH,), 1.0, 0.5)
            out[a + "dt_bias"] = coarse(a + "dt_bias", (VH,), -2.0, 1.0)
            out[a + "norm.weight"] = coarse(a + "norm.weight", (VD,), 1.0, 0.25)
    return out


def policy_tensors(shapes):
    """One FP32 tensor per policy entry, scaled by its role."""
    out = {}
    for name, shape in shapes.items():
        if name.endswith("_slots.weight"):
            out[name] = uniform(name, shape, 0.0, 0.5)
        elif name in ("heads.pointer_scale", "heads.router.cond_scale"):
            out[name] = uniform(name, shape, 0.5, 0.25)
        elif name == "heads.router.prior":
            out[name] = uniform(name, shape, 0.0, 0.125)
        elif name == "heads.arguments.grounded_head.bias":
            # Lets the free domain ground its `type`. The fixed ones must still refuse.
            out[name] = torch.tensor([-4.0, 4.0])
        elif name == "heads.point_embedding.weight":
            out[name] = uniform(name, shape, 0.0, 0.25)
        elif len(shape) == 2:
            out[name] = uniform(name, shape, 0.0, half_width(shape[1]))
        elif name.endswith(".bias"):
            out[name] = uniform(name, shape, 0.0, 0.25)
        else:
            out[name] = uniform(name, shape, 1.0, 0.25)
    return out


def digest(tensors):
    """Order-free FNV-1a digest of every tensor's FP32 bytes, by name."""
    total = 0
    for name, x in tensors.items():
        h = 0xCBF29CE484222325
        for word in np.frombuffer(x.numpy().astype("<f4").tobytes(), dtype="<u4").tolist():
            h = ((h ^ word) * 0x100000001B3) & MASK
        for b in name.encode():
            h = ((h ^ b) * 0x100000001B3) & MASK
        total ^= h
    return total


def build(dtype):
    config = Qwen3_5Config(
        image_token_id=IMAGE, vision_start_token_id=VSTART, vision_end_token_id=VEND, video_token_id=24,
        tie_word_embeddings=False,
        text_config=dict(
            vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, num_hidden_layers=len(KINDS),
            num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HEAD_DIM, layer_types=KINDS,
            linear_conv_kernel_dim=CONV, linear_key_head_dim=KD, linear_value_head_dim=VD,
            linear_num_key_heads=KH, linear_num_value_heads=VH, tie_word_embeddings=False,
            rope_parameters=dict(mrope_interleaved=True, mrope_section=[11, 11, 10], partial_rotary_factor=0.25,
                                 rope_theta=10000000, rope_type="default")),
        vision_config=dict(depth=1, hidden_size=VISION, intermediate_size=96, num_heads=4, patch_size=4,
                           out_hidden_size=HIDDEN, num_position_embeddings=16))
    config._attn_implementation = "eager"
    base = Qwen3_5ForConditionalGeneration(config).eval()
    weights = backbone_tensors()
    missing, unexpected = base.load_state_dict(weights, strict=False)
    missing = [n for n in missing if not n.startswith("model.visual.")]
    assert not missing and not unexpected, (missing, unexpected)
    base = base.to(dtype)
    agent = UnifiedAgent(base, UnifiedConfig(
        hidden_size=HIDDEN, width=WIDTH, num_latent_slots=LATENTS, lora_rank=RANK, lora_alpha=ALPHA,
        lora_start_layer=START, prefix_bidir=True, lora_all_full_attn=True, layer_types=tuple(KINDS),
        format_version="qwen38_tool_v1", action_version=4, max_images=10, drag_end_condition="start_conditioned",
        variable_browser_scroll=True, fast_state_feedback=True, far_history_max_pixels=131072,
        recent_history_frames=1, fast_keep_last_think=True, slow_plan_handoff=True))
    agent.eval()
    shapes, slots = {}, {}
    for name, p in agent.named_parameters():
        if name.startswith(("heads.", "latent_slots.", "action_slots.")) or ".lora_" in name:
            shapes[name], slots[name] = tuple(p.shape), p
    policy = policy_tensors(shapes)
    with torch.no_grad():
        for name, p in slots.items():
            assert p.dtype == torch.float32, name
            p.copy_(policy[name])
    return agent, weights, policy


def prompt():
    """Text, a history frame, text, the current frame, text, slots, action."""
    words = (Stream("prompt").take(400) % np.uint64(400)).astype(np.int64) + 100
    span = lambda g: [VSTART] + [IMAGE] * (g[0] * g[1]) + [VEND]
    ids = [*words[:61], *span(HISTORY), *words[61:90], *span(CURRENT), *words[90:107]]
    ids += [NEWLINE] * (1 + LATENTS) + [NEWLINE, 25, 26, NEWLINE]
    action = len(ids) - 1
    ids = torch.tensor([[int(i) for i in ids]])
    image = (ids[0] == IMAGE).nonzero().flatten()
    n = CURRENT[0] * CURRENT[1]
    latent = torch.arange(action - 3 - LATENTS, action - 3)
    return CompiledPrompt(
        input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == IMAGE).long(),
        pixel_values=torch.zeros(1), image_grid_thw=torch.tensor([[1, 2 * h, 2 * w] for h, w in (HISTORY, CURRENT)]),
        image_positions=image[-n:], slot_positions=torch.cat((latent, torch.tensor([action]))),
        grid_hw=CURRENT, closing_think_pos=action - 2, action_pos=action, mode="fast", order="image_first"), image


def prepare(agent, compiled, image):
    """`UnifiedAgent.prepare_inputs` with generated rows for the vision tower's."""
    model = agent.base.model
    positions, _ = model.get_rope_index(
        input_ids=compiled.input_ids, mm_token_type_ids=compiled.mm_token_type_ids,
        image_grid_thw=compiled.image_grid_thw, attention_mask=compiled.attention_mask)
    e = model.get_input_embeddings()(compiled.input_ids).clone()
    merged = coarse("vision.merged", (len(image), HIDDEN), 0.0, 0.5).to(e)
    pre = coarse("vision.pre_merger", (len(image), 4, VISION), 0.0, 1.0).to(e)
    e.index_copy_(1, image, merged.unsqueeze(0))
    n = CURRENT[0] * CURRENT[1]
    return PreparedInputs(e, positions, merged[-n:], pre[-n:])


HEAD_CASES = [
    ("desktop", "click"), ("desktop", "drag"), ("desktop", "type"), ("desktop", "scroll"), ("desktop", "key"),
    ("desktop", "hotkey"), ("desktop", "wait"), ("browser", "type"), ("browser", "scroll"), ("browser", "long_press"),
    ("mobile", "scroll"), ("mobile", "key"), ("mobile", "open_app"), ("grounding", "click"),
    ("desktop", None), ("browser", None), ("mobile", None),
]


@torch.no_grad()
def run(dtype):
    agent, weights, policy = build(dtype)
    compiled, image = prompt()
    inputs = prepare(agent, compiled, image)
    out, meta = {}, {}

    with agent._causal_base():
        out["plain.states"] = agent._language_output(compiled, inputs, use_cache=False).last_hidden_state[0]

    tap = ActionAttention(agent.base.model.language_model.layers, compiled)
    with tap.capture():
        result = agent._language_output(compiled, inputs, use_cache=True)
    states = result.last_hidden_state[0]
    maps = tap.logits()
    out["fast.states"], out["fast.maps"] = states, maps
    visual = states.index_select(0, compiled.image_positions)

    for case, (domain, kind) in enumerate(HEAD_CASES):
        seen = []

        class Choose:
            def factor(self, name, scores, index):
                seen.append((name, scores.clone()))
                return int(scores.argmax())

        support = {kind} if kind else action_support(domain, 4, None, None)
        action, op_logits = agent.heads(states[compiled.action_pos], visual, CURRENT, maps, inputs.pre_merger, Choose(),
                                domain=domain, support=support)
        names = []
        for i, (name, scores) in enumerate(seen):
            names.append(name)
            out[f"head.{case}.{i}"] = scores
        # As `HFBackend` scores a prediction: imprecise kinds count no patch map.
        points = 0 if action.kind in NON_PRECISION else len(action.points)
        patches = [s for n, s in seen if n.startswith("patch_")][:points]
        out[f"head.{case}.gate"] = torch.tensor(gate_scores(op_logits, patches))
        meta[f"head.{case}"] = json.dumps(dict(domain=domain, kind=kind, decisions=names, action=action.to_dict()))

    # `_write` without its tokenizer: same cache, positions and causal flag.
    cache, last = result.past_key_values, inputs.positions.max()
    assert isinstance(cache, _WriterCache)
    ids, written = torch.tensor([OPENER]), []
    for step in range(WRITTEN):
        positions = last + 1 + torch.arange(ids.size(1))
        r = agent.base.model(input_ids=ids, past_key_values=cache, use_cache=True, is_causal=True,
                             position_ids=positions.view(1, 1, -1).expand(3, 1, -1), return_dict=True)
        cache, last = r.past_key_values, positions[-1]
        scores = agent.base.lm_head(r.last_hidden_state[0, -1]).float()
        out[f"writer.{step}"] = scores
        written.append(int(scores.argmax()))
        ids = torch.tensor([[written[-1]]])
    meta["writer"] = json.dumps(written)
    out = {k: v.detach().float().contiguous() for k, v in out.items()}
    return out, meta, compiled, inputs, weights, policy


def main():
    torch.manual_seed(0)
    out, meta, compiled, inputs, weights, policy = run(torch.float32)
    low, low_meta, *_ = run(torch.bfloat16)
    print("actions agree in BF16:", all(meta[k] == low_meta[k] for k in meta))
    for name, x in out.items():
        finite = torch.isfinite(x)
        error = (x - low[name])[finite].abs().max().item()
        # What BF16 costs upstream itself. The engine computes in FP16, with 3 more bits.
        meta[f"bf16.{name}"] = repr(error)
        print(f"{name:16} {tuple(x.shape)!s:12} peak {x[finite].abs().max().item():9.4f}  bf16 error {error:.5f}")
    out["ids"] = compiled.input_ids[0].int()
    out["positions"] = inputs.positions[:, 0].int().contiguous()
    meta["digest.backbone"] = f"{digest(weights):016x}"
    meta["digest.policy"] = f"{digest(policy):016x}"
    save_file(out, str(OUTPUT), metadata={k: meta[k] for k in sorted(meta)})
    print(len(policy), "policy tensors;", OUTPUT.stat().st_size, "bytes")
    for k in sorted(meta):
        if not k.startswith("bf16."):
            print(k, meta[k][:300])


main()
