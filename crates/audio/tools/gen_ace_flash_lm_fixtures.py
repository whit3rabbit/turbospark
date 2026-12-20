#!/usr/bin/env python3
"""Regenerate the ACE Music V1 Flash language model references.

Normative reference: upstream's MLX backend (`acemusic/lm/flash_loop.py` on
mlx-lm's qwen3_5) at the code revision in src/music/ace_flash/pins.json. It
needs mlx, mlx-lm and numpy. MLX only: the loop's starting state is a seeded
draw that PyTorch makes differently, and the checkpoint does not ship it.

    python crates/audio/tools/gen_ace_flash_lm_fixtures.py \
        --upstream <checkout of ACE-Music/ACE-Music-V1-Flash>

rewrites crates/runtime/tests/fixtures/ace_flash_lm/: a tiny random 24-layer
model in the checkpoint's own file layout, token ids, every position's logits
at loop depths 1, 2 and 3, and a corner of the starting state. It also writes
testdata/ace_flash_lm/rules.json: cases for the sampling rule, the prompts, the
plan and the guard against a stuck sampler, from upstream's own functions.

With `--real <weights root> --out <dir>` it verifies the pinned language model
files and records the same from the released weights, outside the repository.
The text is one the model writes itself at depth 2 (a plan, then music
tokens), so every depth is scored on the kind of text it will see.

`logits_d<N>` come from the network in float32 with the constants rounded as
shipped (bf16), so that rounding does not hide a structural error.
`logits_d<N>_shipped` are upstream exactly as it runs, in bf16.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
from ace_flash_reference import CRATE, Writer, upstream, verify

OUT = CRATE.parent / "runtime/tests/fixtures/ace_flash_lm"
RULES = CRATE / "testdata/ace_flash_lm"
DEPTHS = (1, 2, 3)
# Set before the port produced a single logit. Change them only with a reason
# written down next to the numbers that forced it.
BOUNDS = {
    "tiny_max_abs_logit": 0.02,
    "real_mean_kl": 1e-3,
    "real_max_kl": 1e-2,
    "real_top1": 0.97,
}
HIDDEN, LAYERS, VOCABULARY = 64, 24, 160
# How much each layer adds to the stream, and the width of the embedding. The
# first fixture used 1 and 1.0, and upstream's own network missed its float32
# logits by 4.5 when run in float16: random layers at full strength amplify
# rounding, so no port could have met the bound and none would have been told
# apart by it. The weights changed for that, the bound did not. `main` refuses
# a fixture whose float16 run uses more than half the bound.
GAIN, EMBEDDING_STD = 1 / 128, 1 / 16


def tiny_config() -> dict:
    text = {
        "model_type": "qwen3_5_text",
        "hidden_size": HIDDEN,
        "intermediate_size": 64,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "rms_norm_eps": 1e-6,
        "vocab_size": VOCABULARY,
        "hidden_act": "silu",
        "attn_output_gate": True,
        "attention_bias": False,
        "mtp_num_hidden_layers": 1,
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 32,
        "linear_value_head_dim": 32,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 4,
        "layer_types": ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(LAYERS)],
        "partial_rotary_factor": 0.25,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10000000,
            "rope_type": "default",
            "mrope_interleaved": True,
            "mrope_section": [4, 2, 2],
        },
        "tie_word_embeddings": True,
    }
    return {
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "text_config": text,
        "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
    }


def tiny_weights(directory: Path) -> None:
    import mlx.core as mx

    rng = np.random.default_rng(20261219)
    draw = lambda *shape, std: rng.normal(0.0, std, shape).astype(np.float32)  # noqa: E731
    weights, base = {}, "language_model.model."

    def linear(name, rows, columns, std):
        packed = mx.quantize(mx.array(draw(rows, columns, std=std)), group_size=64, bits=4)
        weights[name + ".weight"] = packed[0]
        weights[name + ".scales"] = packed[1].astype(mx.bfloat16)
        weights[name + ".biases"] = packed[2].astype(mx.bfloat16)

    def vector(name, value):
        weights[name] = mx.array(np.asarray(value, np.float32)).astype(mx.bfloat16)

    norm = lambda n: 1.0 + draw(n, std=0.1)  # noqa: E731
    linear(base + "embed_tokens", VOCABULARY, HIDDEN, EMBEDDING_STD)
    vector(base + "norm.weight", norm(HIDDEN))
    for i in range(LAYERS):
        p = f"{base}layers.{i}."
        vector(p + "input_layernorm.weight", norm(HIDDEN))
        vector(p + "post_attention_layernorm.weight", norm(HIDDEN))
        for name in ("gate_proj", "up_proj", "down_proj"):
            linear(p + "mlp." + name, 64, HIDDEN, 0.125 * (GAIN if name == "down_proj" else 1))
        if i % 4 == 3:
            a = p + "self_attn."
            linear(a + "q_proj", 256, HIDDEN, 0.125)
            linear(a + "k_proj", 64, HIDDEN, 0.125)
            linear(a + "v_proj", 64, HIDDEN, 0.125)
            linear(a + "o_proj", HIDDEN, 128, 0.125 * GAIN)
            vector(a + "q_norm.weight", norm(64))
            vector(a + "k_norm.weight", norm(64))
        else:
            a = p + "linear_attn."
            linear(a + "in_proj_qkv", 192, HIDDEN, 0.25)
            linear(a + "in_proj_z", 64, HIDDEN, 0.125)
            linear(a + "in_proj_a", 2, HIDDEN, 0.125)
            linear(a + "in_proj_b", 2, HIDDEN, 0.125)
            linear(a + "out_proj", HIDDEN, 64, 0.25 * GAIN)
            vector(a + "conv1d.weight", draw(192, 4, 1, std=0.5))
            vector(a + "norm.weight", norm(32))
            vector(a + "A_log", np.log(rng.uniform(0.05, 1.0, 2)))
            vector(a + "dt_bias", rng.uniform(-3.0, -1.0, 2))
    loop = {
        "projection.weight": np.eye(HIDDEN) + draw(HIDDEN, HIDDEN, std=0.05),
        # The released ranges: scale 0.44 to 1.31, decay 0.19 to 0.37.
        "dt_bias": rng.uniform(-0.6, 1.0, HIDDEN),
        "log_a": rng.uniform(0.1, 1.2, HIDDEN),
    }
    loop = {k: mx.array(np.asarray(v, np.float32)).astype(mx.bfloat16) for k, v in loop.items()}
    (directory / "loop").mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(directory / "model.safetensors"), weights, metadata={"format": "mlx"})
    mx.save_safetensors(str(directory / "loop/weights.safetensors"), loop)
    (directory / "config.json").write_text(json.dumps(tiny_config(), indent=2) + "\n")
    (directory / "loop/config.json").write_text(
        json.dumps({"layout": [8, 8, 8], "depth": 2, "injection": "orthoinj", "ortho_eps": 1e-6}) + "\n"
    )


def load(checkout: Path, directory: Path, depth: int, dtype: str | None):
    """Upstream's looped model, the network recast to `dtype` unless it is None."""
    import mlx.core as mx
    from mlx_lm.utils import load_model

    os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
    model, _ = load_model(
        directory,
        model_config={
            "model_file": str(checkout / "acemusic/lm/flash_loop.py"),
            "checkpoint": str(directory),
        },
        trust_remote_code=True,
    )
    layers = model.language_model.model.layers
    if len(layers) != 16 + 8 * depth:
        raise SystemExit(f"depth {depth} gave {len(layers)} layer visits")
    loop = layers[8]._loop
    if dtype:
        dtype = getattr(mx, dtype)
        model.set_dtype(dtype)
        for name in ("projection", "scale", "decay", "initial"):
            setattr(loop, name, getattr(loop, name).astype(dtype))
    mx.eval(model.parameters())
    return model, loop


def logits(model, ids: list[int], first: int):
    """Scores after every position from `first`, through the caches as decoding runs them."""
    import mlx.core as mx

    cache, rows = model.make_cache(), []
    if first:
        mx.eval(model(mx.array([ids[:first]]), cache=cache))
    for token in ids[first:]:
        row = model(mx.array([[token]]), cache=cache)[0, -1].astype(mx.float32)
        mx.eval(row)
        rows.append(np.array(row))
    return np.stack(rows)


def sampling_module(checkout: Path):
    """Upstream's penalty and truncation, without the mlx-dspark package.

    `truncate` asks mlx-dspark only for a top-k shortcut and sorts the whole
    row when that returns None.
    """
    stub = types.ModuleType("mlx_dspark")
    stub.sampling = types.ModuleType("mlx_dspark.sampling")
    stub.sampling._topk_values = lambda probs, k: None
    sys.modules.setdefault("mlx_dspark", stub)
    sys.modules.setdefault("mlx_dspark.sampling", stub.sampling)
    return upstream(checkout, "acemusic.backend.mlx.sampled_round")[0]


def sampling_cases(checkout: Path) -> list:
    import mlx.core as mx

    round_ = sampling_module(checkout)
    rng = np.random.default_rng(7)
    # Steps of 1/8 give the ties that bf16 logits have near the cut.
    scores = (np.round(rng.normal(0, 2.5, (4, 64)) * 8) / 8).astype(np.float32)
    history = [5, 9, 5, 5, 63, 9, 0, 17, 5, 2]
    # A repeated token has to stay likely, or its count would not show. The
    # same for one that left the window.
    scores[0, 5], scores[0, 9] = 8, 4.5
    scores[1, 5], scores[1, 9] = 7, 5.5
    rules = [(1.2, 50, 1.0, 100, 0.95), (1.2, 4, 1.0, 10, 0.9), (1.005, 100, 0.7, 30, 0.9), (1.0, 1, 1.0, 5, 1.0)]
    cases = []
    for row, rule in zip(scores, rules):
        penalty, window, temperature, top_k, top_p = rule
        out = round_.penalize_rows(mx.array(row)[None], history[-window:], None, penalty, window)[0]
        out = round_.truncate(mx.softmax(out * (1.0 / temperature)), top_p, top_k)
        cases.append(
            dict(rule=rule, history=history, scores=row.tolist(), probabilities=np.array(out).astype(float).tolist())
        )
    return cases


LONG = "A slow, smoky trip-hop groove with dusty vinyl drums: it's \"late night\" music, warm, wide and 100% analog. " * 2


def prompt_cases(contract) -> list:
    requests = [
        ("  Warm folk\n", "[Verse]\r\n  Morning light \r\n\r\n[Chorus]\nStay\n"),
        ("\ufeffAmbient", ""),
        ("Ambient", "[Intro]\n[Verse 1] [soft]\n\u200b\n[00:12] [Outro]"),
        ("Ambient", "[Intro] humming\n[]"),
        ("Choir", "[unclosed\n"),
    ]
    build = lambda c, l: contract.build_chat_prompt(  # noqa: E731
        contract.prepare_user_prompt(c, l, strict=True) + "\n\n# Reference\nnone\nuse_abc: false"
    )
    return [dict(caption=c, lyrics=l, prompt=build(c, l)) for c, l in requests]


def plan_cases(contract, stages) -> list:
    import yaml

    dump = lambda **fields: "<think>\n" + yaml.safe_dump(fields, allow_unicode=True) + "</think>"  # noqa: E731
    full = dict(bpm=92, caption=LONG, duration=33, keyscale="B\u266d major", language="no", timesignature="4")
    odd = 'Tab\there, dash \u2014 and a "quote": \x07' + " with many more words to wrap" * 4
    texts = [
        (dump(**full), {}),
        (dump(**full), {"duration": 45.5, "language": "no"}),
        (dump(**full), {"bpm": 92, "duration": 33}),
        (dump(**{**full, "caption": odd, "duration": 12}), {}),
        (dump(**{**full, "caption": "First part.\n\nSecond part: it's on.", "duration": 900}), {}),
        (dump(**{**full, "caption": "N/A", "bpm": None, "keyscale": "N/A"}), {}),
        (dump(bpm=120, duration=40), {"keyscale": "C major", "timesignature": "3"}),
        (dump(bpm=120, caption="Short", duration="33.25"), {"duration": 33.25}),
        ("<think>\nbpm: 90\ncaption: plain words\n  over two lines\n\n  and a break\nduration: 31\n</think>", {}),
        ("<think>\nbpm: 90\ncaption: a: b\nduration: 31\n</think>", {}),
        ("<think>\nbpm: 90\ncaption: [a\nduration: 31\n</think>", {}),
        ("<think>\nbpm: 90\n</think>", {}),
        ("<think>\nduration: soon\n</think>", {}),
        ("<think>\njust text\n</think>", {}),
        (dump(bpm=120, duration=40), {"language": "no"}),
    ]
    cases = []
    for text, given in texts:
        # The order and the spelling of `LMStages.run_stages`.
        wanted = {}
        for key in ("bpm", "keyscale", "timesignature", "language"):
            if key in given:
                wanted[key] = contract.plan_language_text(given[key]) if key == "language" else str(given[key])
        if "duration" in given:
            wanted["duration"] = format(given["duration"], ".15g")
        case = dict(text=text, given=given, correction=stages.given_plan_prefix(text, wanted), read=None)
        try:
            meta = contract.parse_cot_metadata(text)
            if "duration" in given:
                duration = contract.inferred_duration_seconds(meta, units_per_second=1)
            else:
                _, duration = contract.automatic_code_generation_budget(meta, units_per_second=1)
            duration = min(duration, contract.MAX_DURATION_SECONDS)
            plan = text
            if duration != contract.inferred_duration_seconds(meta, units_per_second=1):
                plan = contract.replace_cot_duration(plan, duration, units_per_second=1)
                meta = contract.parse_cot_metadata(plan)
            fields = {k: str(meta.get(k, "")) for k in ("bpm", "caption", "keyscale", "language", "timesignature")}
            case["read"] = dict(plan=plan, duration=duration, **fields)
        except (ValueError, TypeError):
            pass
        cases.append(case)
    return cases


def guard_cases(stages) -> list:
    runs = [([7] * 15 + [8, 9], 1.2), ([1, 2] + [3] * 16 + [4], 1.2), ([5] * 40 + [6], 1.0)]
    cases = []
    for ids, penalty in runs:
        sent = []
        guard = stages.RepeatGuard(
            types.SimpleNamespace(path=None, exists=lambda: False),
            lambda event, **fields: sent.append(fields["ids"]),
            limit=stages.repeat_limit({"penalty": penalty, "window": 50}),
            first=0,
            last=32767,
            emitted=0,
        )
        taken = 0
        for token in ids:
            guard("delta", stage="music", ids=[token])
            taken += 1
            if guard.tripped:
                break
        stuck = len(guard.held) if guard.tripped else 0
        if not guard.tripped:
            guard.flush("music")
        cases.append(dict(ids=ids, penalty=penalty, taken=taken, stuck=stuck, released=sent))
    return cases


def write_rules(checkout: Path) -> None:
    """Cases for the stage rules, from upstream's own functions."""
    # `stages` logs through the service host, which nothing here needs.
    for name in ("loading", "logging_setup", "triton_debug", "encoding"):
        stub = types.ModuleType(f"acemusic.host.{name}")
        stub.__getattr__ = lambda attribute: lambda *args, **kwargs: None
        sys.modules[stub.__name__] = stub
    contract, stages = upstream(checkout, "acemusic.lm.contract", "acemusic.lm.stages")
    writer = Writer(RULES)
    cases = dict(
        sampling=sampling_cases(checkout),
        prompts=prompt_cases(contract),
        plans=plan_cases(contract, stages),
        guard=guard_cases(stages),
    )
    writer.text("rules.json", json.dumps(cases, indent=1) + "\n")
    writer.manifest(Path(__file__).name)


def write_song(checkout: Path, model, tokenizer, request: dict, music: int):
    """One plan and `music` music tokens, drawn with upstream's rules and prompts."""
    import mlx.core as mx

    round_ = sampling_module(checkout)
    contract, options = upstream(checkout, "acemusic.lm.contract", "acemusic.options")
    first, last = contract.validate_music_tokenizer(tokenizer)
    stops = contract.stop_token_ids(tokenizer)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    user = contract.prepare_user_prompt(request["caption"], request["lyrics"])
    chat = contract.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
    mx.random.seed(request["seed"])

    def stage(name, prefix, limit, ends):
        rule, cache, history, ids = options.SAMPLING_DEFAULTS[name], model.make_cache(), [], prefix
        while len(history) < limit:
            row = model(mx.array([ids]), cache=cache)[0, -1]
            if name == "music" or rule["penalty"] != 1:
                row = round_.penalize_rows(
                    row[None], history[-rule["window"] :], None, rule["penalty"], rule["window"]
                )[0]
            scores = row.astype(mx.float32) * (1.0 / rule["temperature"])
            p = round_.truncate(mx.softmax(scores), rule["top_p"], rule["top_k"])
            token = mx.random.categorical(mx.log(p)).item()
            history.append(token)
            ids = [token]
            if token in ends:
                break
        return history

    model.set_head(block=(first, last))
    think = tokenizer.convert_tokens_to_ids("</think>")
    plan = stage("plan", encode(chat), 1024, {think})
    text, complete = contract.extract_cot(tokenizer.decode(plan, skip_special_tokens=False))
    if not complete:
        raise SystemExit("the plan did not close; pick another seed")
    prefix = encode(chat + text + "\n\n")
    model.set_head(allow=list(range(first, last + 1)) + sorted(stops))
    codes = stage("music", prefix, music, stops)
    model.set_head()
    return chat, text, prefix, codes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--real", type=Path, help="weights root holding lm-mlx-4bit/")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--scored", type=int, default=120, help="positions scored with --real")
    args = parser.parse_args()
    upstream(args.upstream, "acemusic.lm.loop_config")
    writer = Writer(args.out)
    if args.real is None:
        directory = args.out / "lm-mlx-4bit"
        tiny_weights(directory)
        ids = np.random.default_rng(3).integers(0, VOCABULARY, 40).tolist()
        first, meta = 0, {}
        for name in ("config.json", "model.safetensors", "loop/config.json", "loop/weights.safetensors"):
            writer.existing("lm-mlx-4bit/" + name)
        write_rules(args.upstream)
    else:
        if args.out == OUT:
            raise SystemExit("--real needs --out outside the repository")
        verify(args.real, "lm-mlx-4bit/")
        directory = args.real / "lm-mlx-4bit"
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
        request = {
            "caption": "Warm acoustic folk pop with fingerpicked guitar, soft brushed drums and a close female vocal",
            "lyrics": "[Verse]\nMorning light across the floor\nCoffee steam beside the door\n\n"
            "[Chorus]\nStay a little, stay with me\nLike the river finds the sea",
            "seed": 11,
        }
        model, _ = load(args.upstream, directory, 2, None)
        chat, plan, prefix, codes = write_song(args.upstream, model, tokenizer, request, 120)
        del model
        writer.text("prompt.txt", chat)
        writer.text("plan.txt", plan)
        ids = prefix + codes
        first = len(ids) - args.scored
        meta = {"request": request, "prefix_tokens": len(prefix), "music_tokens": len(codes)}
    writer.array("ids", ids, np.int32)
    half = []
    for depth in DEPTHS:
        model, loop = load(args.upstream, directory, depth, "float32")
        rows = logits(model, ids, first)
        writer.array(f"logits_d{depth}", rows)
        print(f"depth {depth}", rows.shape, "abs max", float(np.abs(rows).max()))
        # The released weights are compared with upstream as it ships, the tiny
        # ones with what half precision alone costs.
        model, loop = load(args.upstream, directory, depth, None if args.real else "float16")
        other = logits(model, ids, first)
        if args.real:
            writer.array(f"logits_d{depth}_shipped", other)
        else:
            half.append(float(np.abs(other - rows).max()))
        del model
    if args.real is None:
        print("float16 network", half)
        if max(half) > BOUNDS["tiny_max_abs_logit"] / 2:
            raise SystemExit("this fixture is too sensitive to rounding to gate a port")
        meta["float16_max_abs_logit"] = half
    _, loop = load(args.upstream, directory, 2, None)
    table = np.array(loop.initial.astype(__import__("mlx.core").core.float32))
    if args.real:
        writer.array("initial_state", table)
    else:
        writer.array("initial_state_head", table[:16])
        writer.array("initial_state_tail", table[-2:])
    writer.manifest(Path(__file__).name, scored_from=first, bounds=BOUNDS, **meta)


if __name__ == "__main__":
    main()
