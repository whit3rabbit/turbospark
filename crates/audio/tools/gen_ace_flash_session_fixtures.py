#!/usr/bin/env python3
"""Regenerate the ACE Music V1 Flash window, prompt and noise references.

Runs upstream's `acemusic/timeline.py` and `acemusic/lm/conditions.py` at
the code revision in src/music/ace_flash/pins.json, and `mx.random.normal`
as its sampler calls it. Needs mlx and numpy.

    python crates/audio/tools/gen_ace_flash_session_fixtures.py \
        --upstream <checkout of ACE-Music/ACE-Music-V1-Flash>

writes crates/audio/testdata/ace_flash_session/: session.json with every
window of three song lengths (the audio is a formula both sides evaluate, so
only sparse samples of the joined result are stored) and the prompt texts,
and noise.npy, rows 0 to 7 and 760 to 767 of the window noise for one seed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from ace_flash_reference import CRATE, Writer, upstream

OUT = CRATE / "testdata" / "ace_flash_session"
SPF, SEED = 1920, 20261219


def audio(window: int, start: int, stop: int) -> np.ndarray:
    """Stereo samples [start, stop) of a window, exact in float32."""
    index = np.arange(start, stop)
    left = (index * 7 + window * 131) % 1021
    right = (index * 11 + window * 257) % 1019
    return (np.stack([left, right], axis=1) / 1024 - 0.5).astype(np.float32)


def song(timeline, arrivals: list, total: int, redo: int) -> dict:
    """Feeds tokens in `arrivals`, rendering every window as soon as it opens."""
    line, windows, pieces = timeline.Timeline(redo), [], []
    for available in arrivals:
        closed = available == total
        while (w := line.next_window(available, closed)) is not None:
            number = len(windows)
            frames = w.end - w.start
            latent = np.full((frames, 128), number + 1, np.float32)
            latent[: w.locked] = line.reference(w)[: w.locked]
            start = line.committed - w.start * SPF
            _, piece = line.accept(
                w, latent, audio(number, start, frames * SPF), pcm_start=start, codec_tail=0
            )
            windows.append([available, w.start, w.end, w.overlap, w.redo, int(w.final), start, len(piece)])
            pieces.append(piece)
    pieces.append(line.finish()[1])
    pcm = np.concatenate(pieces)
    assert len(pcm) == total * SPF
    picks = sorted({*range(0, len(pcm), 49_999), len(pcm) - 1})
    return {
        "redo": redo,
        "arrivals": arrivals,
        "total": total,
        "windows": windows,
        "picks": [[i, *map(float, pcm[i])] for i in picks],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    timeline, conditions = upstream(args.upstream, "acemusic.timeline", "acemusic.lm.conditions")
    songs = [
        song(timeline, [100, 300, 900, 1500], 1500, 16),
        song(timeline, [90], 90, 16),
        song(timeline, [256, 800, 1280], 1280, 32),  # ends exactly on a window
    ]
    requests = [
        dict(caption="Slow blues", lyrics="[verse]\nOh\n", duration_seconds=30.2, bpm=72,
             timesignature="4/4 time signature", keyscale="A minor", vocal_language="en, fr"),
        dict(caption="Ambient\npads", lyrics="[intro] \n[outro]", duration_seconds=61, bpm="-1",
             timesignature=" time signature ", keyscale=None, vocal_language="en"),
        dict(caption="", lyrics="[unclosed", duration_seconds=1, bpm=None, vocal_language="ja"),
        dict(caption="x", lyrics="", duration_seconds=0.5, keyscale=" null "),
    ]
    prompts = [
        {"request": r, "texts": conditions.format_condition(conditions.Condition(**r))} for r in requests
    ]
    writer = Writer(OUT)
    writer.text("session.json", json.dumps({"songs": songs, "prompts": prompts, "seed": SEED}) + "\n")
    noise = np.asarray(mx.random.normal((768, 128), key=mx.random.key(SEED)))
    writer.array("noise", np.concatenate([noise[:8], noise[-8:]]))
    writer.manifest("gen_ace_flash_session_fixtures.py")


if __name__ == "__main__":
    main()
