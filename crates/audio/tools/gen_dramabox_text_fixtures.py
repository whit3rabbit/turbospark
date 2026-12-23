#!/usr/bin/env python3
"""DramaBox fixtures for the text side: a left-padded conditioner run and
the nonverbal duration table.

`gen_dramabox_fixtures.py` records an all-ones attention mask, where the
register reorder is the identity and no register is written. The
reference tokenizer pads left to its maximum length, so this script runs
the same conditioner weights (the committed `generate` case) with a
left-padded mask. It also runs the reference duration estimator over one
sentence per pattern.

Normative reference: mlx-audio at commit
e1b19b9054bf163f5d812221a54fcc346f1890e9, mlx 0.32.3. Run from the
mlx-audio checkout root:

    cd ../mlx-audio
    ../.venv-mlxaudio/bin/python \
        ../turbospark/crates/audio/tools/gen_dramabox_text_fixtures.py

Writes testdata/tts_dramabox/text/ and its manifest entries. No network
access.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

sys.path.insert(0, str(Path.cwd()))

from mlx_audio.tts.models.dramabox.duration import _estimate_nonverbal_duration
from mlx_audio.tts.models.dramabox.text_conditioning import DramaboxTextConditioner

OUT = Path(__file__).resolve().parent.parent / "testdata" / "tts_dramabox"
CASE = OUT / "text"
MASK = [0, 0, 0, 0, 0, 1, 1, 1]

SENTENCES = [
    # One per nonverbal pattern, singular and plural forms mixed.
    "He sighs.",
    "She takes a shaky breath.",
    "He is breathing deeply.",
    "They gasp.",
    "He burps.",
    "She yawns.",
    "The dog pants.",
    "He wheezes.",
    "She coughs.",
    "He sniffles.",
    "She snorts.",
    "He groans.",
    "A long pause.",
    "He pauses briefly.",
    "She pauses.",
    "Then silence.",
    "He lets the silence hang.",
    "Let the last word hang in the air.",
    "She lets that sink in.",
    "Let it all sink in, then let the rest sink in.",
    "The door slams.",
    "She claps.",
    "He draws his sword.",
    "They draw a sword and draw her sword.",
    "She takes a sip.",
    "Take a drag, then take a drink.",
    "He takes a swig.",
    "He whistles.",
    "She hums.",
    "He mutters.",
    "She mumbles.",
    "He whispers.",
    "He clears his throat.",
    "I clear her throat.",
    "She gulps.",
    "He swallows.",
    "Her voice cracks.",
    "His voice breaks, then his voice drops.",
    "Her voice trembles and her voice rises.",
    "He steadies himself.",
    "She steadies herself.",
    "She catches her breath.",
    "He composes himself.",
    "Her demeanor shifts.",
    "He settles in.",
    "She leans in.",
    "He wipes his eyes.",
    # Forms the reference regexes do not match.
    "Steady himself.",
    "Catch his breath.",
    "Let sink in.",
    "He lets the far too long uninterrupted silence hang.",
    "He lets the silence hangover pass.",
    "Take a sipping break.",
    # Laugh verbs, modifiers with and without a following word.
    "She laughs.",
    "She laughs briefly",
    "She laughs briefly and walks off.",
    "She laughs once and walks off.",
    "She giggles quickly at him.",
    "He chuckles shortly before leaving.",
    "She laughs maniacally at him.",
    "He cackles hysterically for a while.",
    "She laughs loudly at him.",
    "She laughs softly briefly then stops.",
    "She laughs softly at him.",
    "He laughs coldly darkly now.",
    "She laughs longingly.",
    "He is laughing between phrases.",
    "He snickered.",
    "A cruel laugh escapes.",
    "A cruel laugh, long and loud.",
    # Forty characters after the verb, counted as characters.
    "She laughs " + "a" * 37 + " \u201cno\u201d and leaves.",
    "Elle laughs \u00e9l\u00e9gamment, d\u00e9j\u00e0 vu, na\u00efvet\u00e9 et caf\u00e9 cr\u00e8me br\u00fbl\u00e9e.",
]


def main() -> None:
    CASE.mkdir(parents=True, exist_ok=True)
    generate = json.loads((OUT / "generate" / "traces.json").read_text())
    config = json.loads((OUT / "generate" / "config.json").read_text())
    transformer = config["transformer"]
    layers, hidden = config["num_gemma_layers"], config["text_encoder_hidden_size"]
    conditioner = DramaboxTextConditioner(
        embedding_dim=hidden,
        audio_inner_dim=transformer["audio_cross_attention_dim"],
        num_gemma_layers=layers,
        connector_layers=transformer["connector_num_layers"],
        connector_heads=transformer["audio_connector_num_attention_heads"],
        connector_head_dim=transformer["audio_connector_attention_head_dim"],
        connector_num_learnable_registers=transformer["connector_num_learnable_registers"],
    )
    weights = mx.load(str(OUT / "generate" / "model.safetensors"))
    conditioner.update(
        tree_unflatten(
            [
                (key[len("text_conditioner."):], value.astype(mx.float32))
                for key, value in weights.items()
                if key.startswith("text_conditioner.")
            ]
        )
    )

    def run(mask):
        tokens = len(mask)
        states = np.array(generate["conditioner_inputs"], dtype=np.float32)
        states = mx.array(states.reshape(1, tokens, hidden, layers))
        context, _ = conditioner(
            [states[..., layer] for layer in range(layers)], mx.array([mask])
        )
        return np.asarray(context, dtype=np.float32).ravel()

    # The all-ones mask must reproduce the committed context, or the
    # weights or the input layout are not the ones the case was built on.
    drift = np.abs(run([1] * len(MASK)) - np.array(generate["context"], dtype=np.float32)).max()
    assert drift < 1e-5, drift

    (CASE / "left_padded.json").write_text(
        json.dumps({"attention_mask": MASK, "context": run(MASK).tolist()}) + "\n"
    )
    rows = [
        {"text": text, "seconds": round(_estimate_nonverbal_duration(text), 6)}
        for text in SENTENCES
    ]
    (CASE / "nonverbal.json").write_text(json.dumps(rows, indent=1) + "\n")

    manifest_path = OUT / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for path in sorted(CASE.iterdir()):
        manifest["files"][str(path.relative_to(OUT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("drift", drift)
    for row in rows:
        print(row["seconds"], row["text"])


if __name__ == "__main__":
    main()
