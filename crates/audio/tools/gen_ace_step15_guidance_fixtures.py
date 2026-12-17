#!/usr/bin/env python3
"""Regenerate the ACE-Step 1.5 guidance fixtures (SFT and base sampling).

Normative reference: upstream ACE-Step/ACE-Step-1.5 at
ca1e85fe9430179831e6bc6be790c332190a3866:

- acestep/models/common/apg_guidance.py `apg_forward` and `MomentumBuffer`,
  called as `generate_audio` in acestep/models/sft/modeling_acestep_v15_base.py
  calls them (`dims=[1]`, defaults otherwise), on CPU float32;
- the schedule lines of that `generate_audio`, copied verbatim below.

    ../.venv-acestep/bin/python -I crates/audio/tools/gen_ace_step15_guidance_fixtures.py ../ACE-Step-1.5

Writes crates/audio/testdata/ace_step15_guidance/: per APG case and step
`{name}_{k}_cond.npy`, `_uncond.npy`, `_out.npy` ([T, C] time-major), and
cases.json with the schedules as float32 bit patterns.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1] / "testdata" / "ace_step15_guidance"
UPSTREAM_COMMIT = "ca1e85fe9430179831e6bc6be790c332190a3866"

# name, frames, channels, steps, scale, magnitude of cond - uncond
APG_CASES = [
    ("clipped", 24, 8, 4, 7.0, 3.0),
    ("unclipped", 17, 5, 3, 7.0, 0.05),
    ("mixed", 31, 6, 5, 4.5, 0.4),
    ("strong", 12, 4, 3, 15.0, 1.0),
]

# steps, shift
SCHEDULES = [(50, 3.0), (32, 3.0), (8, 1.0), (27, 2.5), (1, 3.0), (200, 1.7)]


def load_apg(upstream: Path):
    path = upstream / "acestep" / "models" / "common" / "apg_guidance.py"
    spec = importlib.util.spec_from_file_location("apg_guidance", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def schedule(infer_steps: int, shift: float) -> torch.Tensor:
    # Verbatim from generate_audio (device/dtype: CPU float32).
    device, dtype = torch.device("cpu"), torch.float32
    t = torch.linspace(1.0, 0.0, infer_steps + 1, device=device, dtype=dtype)
    if shift != 1.0:
        t = shift * t / (1 + (shift - 1) * t)
    return t


def bits(t: torch.Tensor) -> list[int]:
    return [int(v) for v in t.numpy().astype(np.float32).view(np.uint32)]


def main(upstream: Path) -> None:
    apg = load_apg(upstream)
    OUT.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(41)
    files = []
    cases = []
    for name, frames, ch, steps, scale, mag in APG_CASES:
        buffer = apg.MomentumBuffer()
        for k in range(steps):
            cond = torch.randn(1, frames, ch, generator=gen)
            uncond = cond + mag * torch.randn(1, frames, ch, generator=gen)
            out = apg.apg_forward(
                pred_cond=cond,
                pred_uncond=uncond,
                guidance_scale=scale,
                momentum_buffer=buffer,
                dims=[1],
            )
            for tag, arr in (("cond", cond), ("uncond", uncond), ("out", out)):
                fname = f"{name}_{k}_{tag}.npy"
                np.save(OUT / fname, np.ascontiguousarray(arr[0].numpy(), dtype=np.float32))
                files.append(fname)
        cases.append(dict(name=name, frames=frames, channels=ch, steps=steps, scale=scale))
    schedules = [
        dict(steps=n, shift=s, bits=bits(schedule(n, s)[:-1])) for n, s in SCHEDULES
    ]
    doc = {
        "generator": "tools/gen_ace_step15_guidance_fixtures.py",
        "upstream_commit": UPSTREAM_COMMIT,
        "torch": torch.__version__,
        "apg": cases,
        "schedules": schedules,
        "files": {f: hashlib.sha256((OUT / f).read_bytes()).hexdigest() for f in files},
    }
    (OUT / "cases.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {len(cases)} APG cases and {len(schedules)} schedules to {OUT}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: gen_ace_step15_guidance_fixtures.py <ACE-Step-1.5 checkout>")
    main(Path(sys.argv[1]).resolve())
