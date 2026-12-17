#!/usr/bin/env python3
"""ACE-Step 1.5 5 Hz LM planner reference (the codes phase).

Runs upstream's own `LLMHandler` at the pinned commit, pure-transformers
("pt") backend on the CPU in float32, the way `inference.py` calls it for a
text2music request with the metadata phase off (`use_cot_metas=False`): the
user's metadata becomes the `<think>` block and the LM writes only audio
codes, with upstream's defaults (CFG 2.0 against "NO USER INPUT",
temperature 0.85, top-p 0.9, no top-k, constrained decoding). The handler's
own methods are wrapped to record, per case:

- `prompt.json`: the conditional and unconditional prompt text and ids
  (each without the batch's left padding), the CoT text, the codes and the
  sampling parameters;
- `cond.npy`, `uncond.npy` `[STEPS, 64001]`: the last-position logits of
  each row for the first STEPS code steps, at the allowed ids in ascending
  id order (EOS `<|im_end|>` first, then `<|audio_code_0|>` through
  `<|audio_code_63999|>`);
- `filtered.npy` `[STEPS, 64001]`: the same columns of the logits the
  sampler receives (CFG, the EOS rule, top-p), before temperature;
- `codes.npy`: every sampled code (FSQ index), EOS excluded.

It also writes `cot_grid.json`: upstream's `_format_metadata_as_cot` over a
grid of metadata (every key the app offers, meters with and without
"/4", leading zeros), for the YAML byte gate. `--grid-only` writes just
that file and loads no model; its output is the committed fixture
`testdata/ace_step15_planner/cot_grid.json`.

loguru is the one upstream import the venv lacks; it is stubbed with the
standard logger.

    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_planner_reference.py \
        ../ACE-Step-1.5 ~/models/ace-step15-lm-0.6b <out dir>
    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_planner_reference.py \
        ../ACE-Step-1.5 --grid-only crates/audio/testdata/ace_step15_planner
"""

import json
import logging
import sys
import types
from pathlib import Path

import numpy as np
import torch

STEPS = 24
SEED = 1234
CASES = {
    "meta": dict(
        caption="Upbeat synth-pop with bright analog pads, punchy drums and a catchy female vocal",
        lyrics="[Verse]\nCity lights are calling me tonight\nEvery corner glowing bright\n\n[Chorus]\nWe run, we run until the morning sun",
        bpm=120,
        keyscale="F# minor",
        timesignature="4",
        duration=12.0,
    ),
    "duration_only": dict(
        caption="Slow acoustic folk ballad with fingerpicked guitar",
        lyrics="[Instrumental]",
        bpm=None,
        keyscale=None,
        timesignature=None,
        duration=10.5,
    ),
}


def stub_loguru() -> None:
    m = types.ModuleType("loguru")
    m.logger = logging.getLogger("acestep")
    sys.modules["loguru"] = m


def user_metadata(c: dict) -> dict:
    """`inference.py`'s user_metadata for these fields."""
    meta = {}
    if c["bpm"] is not None:
        meta["bpm"] = int(float(c["bpm"]))
    if c["keyscale"]:
        meta["keyscale"] = c["keyscale"].strip()
    if c["timesignature"]:
        meta["timesignature"] = c["timesignature"].strip()
    meta["duration"] = int(float(c["duration"]))
    return meta


def cot_grid(handler) -> list:
    notes = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
    grid = [{"duration": 30}, {"duration": 600}, {"bpm": 30, "duration": 10}]
    for i, note in enumerate(notes):
        for mode in ["major", "minor"]:
            grid.append({
                "bpm": 60 + 10 * i,
                "keyscale": f"{note} {mode}",
                "timesignature": ["2", "3", "4", "6"][i % 4],
                "duration": 10 + 7 * i,
            })
    grid.append({"timesignature": "3/4", "duration": 45})
    grid.append({"timesignature": "6/8", "duration": 45})
    grid.append({"timesignature": "12/8", "bpm": 300, "duration": 240})
    grid.append({"timesignature": "04", "duration": 20})
    grid.append({"keyscale": "B minor", "duration": 300})
    grid.append({"keyscale": "Db major", "timesignature": "4/4", "bpm": 95, "duration": 61})
    return [{"metadata": m, "cot": handler._format_metadata_as_cot(m)} for m in grid]


def grid_only(upstream: Path, out: Path) -> None:
    sys.path.insert(0, str(upstream))
    stub_loguru()
    from acestep.llm_inference import LLMHandler

    out.mkdir(parents=True, exist_ok=True)
    (out / "cot_grid.json").write_text(json.dumps(cot_grid(LLMHandler()), indent=1, ensure_ascii=False) + "\n")


def main(upstream: Path, lm_dir: Path, out: Path) -> None:
    sys.path.insert(0, str(upstream))
    stub_loguru()
    from acestep.llm_inference import LLMHandler

    h = LLMHandler()
    status, ok = h.initialize(str(lm_dir.parent), lm_dir.name, backend="pt", device="cpu")
    assert ok, status
    assert h.dtype == torch.float32, h.dtype
    tok = h.llm_tokenizer
    eos = tok.eos_token_id
    code0 = tok.convert_tokens_to_ids("<|audio_code_0|>")
    assert tok.convert_tokens_to_ids("<|audio_code_63999|>") == code0 + 63999
    assert eos < code0
    cols = torch.tensor([eos] + list(range(code0, code0 + 64000)))

    out.mkdir(parents=True, exist_ok=True)
    (out / "cot_grid.json").write_text(json.dumps(cot_grid(h), indent=1, ensure_ascii=False) + "\n")

    for name, c in CASES.items():
        rec = {"prompts": [], "cond": [], "uncond": [], "filtered": [], "batch": None}
        build = h.build_formatted_prompt_with_cot
        forward = h._forward_pass
        sample = h._sample_tokens
        custom = h._generate_with_cfg_custom

        def build_wrap(*a, **k):
            text = build(*a, **k)
            rec["prompts"].append({"negative": bool(k.get("is_negative_prompt", False)), "text": text})
            return text

        def custom_wrap(batch_input_ids, batch_attention_mask, *a, **k):
            rec["batch"] = (batch_input_ids.clone(), None if batch_attention_mask is None else batch_attention_mask.clone())
            return custom(batch_input_ids, batch_attention_mask, *a, **k)

        def forward_wrap(*a, **k):
            outputs = forward(*a, **k)
            if len(rec["cond"]) < STEPS:
                last = outputs.logits[:, -1, :].float()
                rec["cond"].append(last[0, cols].clone())
                rec["uncond"].append(last[1, cols].clone())
            return outputs

        def sample_wrap(logits, temperature):
            if len(rec["filtered"]) < STEPS:
                rec["filtered"].append(logits[0, cols].float().clone())
            return sample(logits, temperature)

        h.build_formatted_prompt_with_cot = build_wrap
        h._generate_with_cfg_custom = custom_wrap
        h._forward_pass = forward_wrap
        h._sample_tokens = sample_wrap
        try:
            torch.manual_seed(SEED)
            result = h.generate_with_stop_condition(
                caption=c["caption"],
                lyrics=c["lyrics"],
                infer_type="llm_dit",
                temperature=0.85,
                cfg_scale=2.0,
                negative_prompt="NO USER INPUT",
                top_k=None,
                top_p=0.9,
                target_duration=c["duration"],
                user_metadata=user_metadata(c),
                use_cot_caption=False,
                use_cot_language=False,
                use_cot_metas=False,
                use_constrained_decoding=True,
            )
        finally:
            h.build_formatted_prompt_with_cot = build
            h._generate_with_cfg_custom = custom
            h._forward_pass = forward
            h._sample_tokens = sample
        assert result.get("success"), result.get("error")
        codes = h._parse_audio_code_string(result["audio_codes"]) if hasattr(h, "_parse_audio_code_string") else [
            int(x) for x in __import__("re").findall(r"<\|audio_code_(\d+)\|>", result["audio_codes"])
        ]
        assert len(codes) == int(c["duration"] * 5), (len(codes), c["duration"])

        ids, mask = rec["batch"]
        assert ids.shape[0] == 2, ids.shape
        rows = []
        for r in range(2):
            keep = mask[r].bool() if mask is not None else torch.ones_like(ids[r], dtype=torch.bool)
            rows.append(ids[r][keep].tolist())
        texts = {("uncond" if p["negative"] else "cond"): p["text"] for p in rec["prompts"]}
        for key, row in zip(["cond", "uncond"], rows):
            assert tok.encode(texts[key], add_special_tokens=False) == row, key

        case = out / name
        case.mkdir(parents=True, exist_ok=True)
        np.save(case / "cond.npy", torch.stack(rec["cond"]).numpy().astype(np.float32))
        np.save(case / "uncond.npy", torch.stack(rec["uncond"]).numpy().astype(np.float32))
        np.save(case / "filtered.npy", torch.stack(rec["filtered"]).numpy().astype(np.float32))
        np.save(case / "codes.npy", np.asarray(codes, dtype=np.int32))
        meta = dict(
            c,
            user_metadata=user_metadata(c),
            cot=h._format_metadata_as_cot(user_metadata(c)),
            cond_text=texts["cond"],
            uncond_text=texts["uncond"],
            cond_ids=rows[0],
            uncond_ids=rows[1],
            eos_id=eos,
            code0_id=code0,
            steps_recorded=len(rec["cond"]),
            temperature=0.85,
            cfg_scale=2.0,
            top_p=0.9,
            seed=SEED,
        )
        (case / "prompt.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
        print(f"{name}: {len(codes)} codes, prompt {len(rows[0])}/{len(rows[1])} ids -> {case}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "--grid-only":
        grid_only(Path(sys.argv[1]).resolve(), Path(sys.argv[3]))
        sys.exit(0)
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).expanduser().resolve(), Path(sys.argv[3]).expanduser())
