#!/usr/bin/env python3
"""Corpus word error rate of a transcribe example on a pinned LibriSpeech subset.

Standard library only, except the opt-in whisper and leaderboard scorers;
macOS (`afconvert` decodes the FLAC).

    # 1. Cut the subset: the first N utterances of every speaker, ordered by
    #    (chapter, utterance) number, or every utterance without
    #    --per-speaker. Writes <run>/subset.tsv (id, FLAC path, FLAC sha256,
    #    reference) and one 16-bit WAV per utterance.
    librispeech_wer.py select <LibriSpeech/test-clean> <run> [--per-speaker 5]

    # 2. Transcribe every utterance with a command; `@WAV@` is replaced by the
    #    WAV path and the last `text: ` (or `TEXT: `) stdout line is the
    #    hypothesis. Resumable: utterances already in <run>/hyp-<name>.tsv
    #    are skipped. Stops at the first failing utterance. --stdout keeps
    #    every process's stdout in <run>/stdout-<name>.txt. --batch N passes
    #    up to N WAVs per process in place of a `@WAVS@` argument and reads
    #    `WAV: <path>` / `TEXT: <text>` line pairs back. --shard K/N takes
    #    every Nth utterance from the Kth, so N processes with distinct names
    #    split a run; concatenate their hyp files under one name to score.
    librispeech_wer.py transcribe <run> <name> [--stdout] -- <command ...> @WAV@
    librispeech_wer.py transcribe <run> <name> --batch 50 [--shard 0/4] -- <command ...> @WAVS@

    # 3. Score one or more hypothesis files against the references.
    #    --vocab counts reference words a closed vocabulary cannot emit;
    #    --long splits the WER at an utterance length in seconds;
    #    --normalizer whisper scores with Whisper's English normalizer (needs
    #    transformers importable and --spelling english.json).
    librispeech_wer.py score <run> <name> [<name> ...] [--vocab words.json] [--long 19.5]

    # 4. Word ids in kept eg2_ctc_transcribe stdout: head-block and `<rep>`
    #    emissions, strings emitted under more than one id, and adjacent
    #    equal strings (where collapsing by string would differ from by id).
    librispeech_wer.py ids <run> <name>

    # 5. Open ASR Leaderboard English scoring, for numbers its pipeline
    #    reports: the `normalizer` package of a leaderboard checkout, then
    #    kaldialign with and without merge_compounds (the leaderboard's
    #    setting is with). Needs `regex` and `kaldialign` importable.
    librispeech_wer.py leaderboard <run> <name> [<name> ...] --root <open_asr_leaderboard>

    # Check the normalizer and the alignment (no data needed).
    librispeech_wer.py selftest

The default (plain) normalizer treats both sides the same way: lowercase,
apostrophes deleted (`don't` -> `dont`), every other non-alphanumeric
character a word break. No number, spelling, or contraction normalization
is applied, so a digit hypothesis for a spelled-out reference counts as an
error. `--normalizer whisper` applies Whisper's EnglishTextNormalizer as
copied in transformers (contractions, titles, numbers to digits, British to
American spelling from `english.json`), the classic Open ASR Leaderboard
normalizer, then splits on whitespace.
"""

import argparse
import contextlib
import hashlib
import json
import random
import re
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path

TEXT_LINE = re.compile(r"^(?:text|TEXT): ?(.*)$")
# eg2_ctc_transcribe word line: `[start - end] id text`, times in seconds.
WORD_LINE = re.compile(r"^\[\s*([0-9.]+) -\s*([0-9.]+)\]\s+(\d+) (.*)$")
EG2_FRAME_SECONDS = 0.04
EG2_HEAD_BLOCK = 320
EG2_REP_ID = 229456
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(text):
    text = text.lower().replace("\u2019", "").replace("'", "")
    return "".join(c if c.isalnum() else " " for c in text).split()


def align(ref, hyp):
    """Levenshtein alignment over words: (sub, del, ins, edit pairs)."""
    rows, cols = len(ref) + 1, len(hyp) + 1
    cost = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        cost[i][0] = i
    for j in range(cols):
        cost[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost[i][j] = min(
                cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
                cost[i - 1][j] + 1,
                cost[i][j - 1] + 1,
            )
    # Backtrace; ties prefer a match or substitution, so the S/D/I split is
    # one optimal alignment (the total is exact either way).
    i, j, sub, dele, ins, pairs = len(ref), len(hyp), 0, 0, 0, []
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                sub += 1
                pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            dele += 1
            pairs.append((ref[i - 1], "-"))
            i -= 1
        else:
            ins += 1
            pairs.append(("-", hyp[j - 1]))
            j -= 1
    return sub, dele, ins, pairs


def read_subset(run):
    rows = []
    for line in (run / "subset.tsv").read_text(encoding="utf-8").splitlines():
        utt, flac, digest, reference = line.split("\t")
        rows.append((utt, flac, digest, reference))
    return rows


def read_hyp(path):
    hyp = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            utt, _, text = line.partition("\t")
            hyp[utt] = text
    return hyp


def cmd_select(args):
    root, run = Path(args.root).expanduser(), Path(args.run).expanduser()
    (run / "wav").mkdir(parents=True, exist_ok=True)
    rows = []
    for speaker in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: int(p.name)):
        utterances = []
        for trans in speaker.glob("*/*.trans.txt"):
            for line in trans.read_text(encoding="utf-8").splitlines():
                utt, _, reference = line.partition(" ")
                key = tuple(int(part) for part in utt.split("-"))
                utterances.append((key, utt, trans.parent / f"{utt}.flac", reference))
        utterances.sort()
        # A None bound keeps every utterance.
        for _, utt, flac, reference in utterances[: args.per_speaker]:
            rows.append((utt, flac.relative_to(root).as_posix(), sha256(flac), reference))
            wav = run / "wav" / f"{utt}.wav"
            if not wav.exists():
                subprocess.run(
                    ["afconvert", "-f", "WAVE", "-d", "LEI16", str(flac), str(wav)],
                    check=True,
                )
    subset = run / "subset.tsv"
    subset.write_text("".join("\t".join(row) + "\n" for row in rows), encoding="utf-8")
    seconds = 0.0
    for utt, *_ in rows:
        with wave.open(str(run / "wav" / f"{utt}.wav")) as w:
            seconds += w.getnframes() / w.getframerate()
    words = sum(len(normalize(row[3])) for row in rows)
    speakers = len({row[0].split("-")[0] for row in rows})
    print(f"{len(rows)} utterances, {speakers} speakers, {words} reference words, {seconds:.1f} s")
    print(f"subset.tsv sha256 {sha256(subset)}")


def texts_by_wav(stdout, wavs):
    """The last text line per WAV. Several WAVs need `WAV: <path>` labels;
    a lone WAV needs none."""
    texts, current = {}, wavs[0] if len(wavs) == 1 else None
    for line in stdout.splitlines():
        if line.startswith("WAV: "):
            current = line[len("WAV: ") :]
        elif (m := TEXT_LINE.match(line)) and current in wavs:
            texts[current] = m.group(1)
    return texts


def cmd_transcribe(args):
    run = Path(args.run).expanduser()
    command = args.command
    placeholder = "@WAVS@" if args.batch else "@WAV@"
    if placeholder not in command:
        sys.exit(f"the command needs a {placeholder} placeholder")
    out = run / f"hyp-{args.name}.tsv"
    done = read_hyp(out)
    k, n = args.shard
    pending = [
        utt for i, (utt, *_) in enumerate(read_subset(run)) if i % n == k and utt not in done
    ]
    log = run / f"log-{args.name}.txt"
    stdout = run / f"stdout-{args.name}.txt"
    with (
        open(out, "a", encoding="utf-8") as hyp,
        open(log, "a", encoding="utf-8") as err,
        open(stdout, "a", encoding="utf-8") if args.stdout else contextlib.nullcontext() as kept,
    ):
        step = args.batch or 1
        for start in range(0, len(pending), step):
            chunk = pending[start : start + step]
            wavs = {str(run / "wav" / f"{utt}.wav"): utt for utt in chunk}
            if args.batch:
                argv = [w for part in command for w in (list(wavs) if part == "@WAVS@" else [part])]
            else:
                argv = [part.replace("@WAV@", next(iter(wavs))) for part in command]
            result = subprocess.run(argv, capture_output=True, text=True)
            label = chunk[0] if len(chunk) == 1 else f"{chunk[0]}..{chunk[-1]}"
            err.write(f"== {label} exit {result.returncode}\n{result.stderr}")
            if kept:
                kept.write(f"== {label}\n{result.stdout}")
                kept.flush()
            texts = texts_by_wav(result.stdout, list(wavs))
            # A failing process prints nothing for the WAV it failed on, so
            # keep the transcripts before the first gap, then stop.
            for wav, utt in wavs.items():
                if wav not in texts:
                    sys.exit(f"{utt}: exit {result.returncode}, no text line; see {log}")
                text = texts[wav].replace("\t", " ").strip()
                hyp.write(f"{utt}\t{text}\n")
                hyp.flush()
                print(f"{utt}\t{text}", flush=True)
            if result.returncode != 0:
                sys.exit(f"{label}: exit {result.returncode}; see {log}")


def bootstrap_interval(per_utt):
    """95% interval of corpus WER from (errors, reference words) per
    utterance. The subset is a sample of utterances, so resample them, not
    words."""
    rng = random.Random(BOOTSTRAP_SEED)
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        draw = [per_utt[rng.randrange(len(per_utt))] for _ in per_utt]
        samples.append(sum(e for e, _ in draw) / sum(n for _, n in draw))
    samples.sort()
    return samples[int(0.025 * BOOTSTRAP_SAMPLES)], samples[int(0.975 * BOOTSTRAP_SAMPLES) - 1]


def whisper_normalizer(spelling):
    # Imported here so the plain path stays standard library only.
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    english = EnglishTextNormalizer(json.loads(Path(spelling).read_text(encoding="utf-8")))
    return lambda text: english(text).split()


def cmd_score(args):
    run = Path(args.run).expanduser()
    subset = read_subset(run)
    if args.normalizer == "whisper":
        if not args.spelling or args.vocab:
            sys.exit("--normalizer whisper needs --spelling and does not take --vocab")
        norm = whisper_normalizer(args.spelling)
    else:
        norm = normalize
    for name in args.names:
        hyp = read_hyp(run / f"hyp-{name}.tsv")
        missing = [utt for utt, *_ in subset if utt not in hyp]
        if missing:
            sys.exit(f"{name}: {len(missing)} utterances have no hypothesis (first {missing[0]})")
        per_utt, pairs, speakers = [], Counter(), {}
        for utt, _, _, reference in subset:
            ref, out = norm(reference), norm(hyp[utt])
            sub, dele, ins, edits = align(ref, out)
            per_utt.append((utt, len(ref), sub, dele, ins, len(out)))
            pairs.update(edits)
            spk = speakers.setdefault(utt.split("-")[0], [0, 0])
            spk[0] += sub + dele + ins
            spk[1] += len(ref)
        words = sum(u[1] for u in per_utt)
        sub, dele, ins = (sum(u[k] for u in per_utt) for k in (2, 3, 4))
        errors = sub + dele + ins
        low, high = bootstrap_interval([(u[2] + u[3] + u[4], u[1]) for u in per_utt])
        speaker_wer = sorted(e / n for e, n in speakers.values())
        digits = sum(any(c.isdigit() for c in w) for u in subset for w in norm(hyp[u[0]]))
        print(f"== {name} ({args.normalizer} normalizer)")
        print(
            f"WER {100 * errors / words:.2f}% ({errors}/{words}: S {sub}, D {dele}, I {ins}); "
            f"95% bootstrap CI {100 * low:.2f}..{100 * high:.2f}%"
        )
        print(
            f"utterances with an error {sum(u[2] + u[3] + u[4] > 0 for u in per_utt)}/{len(per_utt)}; "
            f"per-speaker WER {100 * speaker_wer[0]:.1f}..{100 * speaker_wer[-1]:.1f}% "
            f"(median {100 * speaker_wer[len(speaker_wer) // 2]:.1f}%); "
            f"hypothesis words with a digit {digits}"
        )
        if args.vocab:
            # A closed-vocabulary recognizer cannot emit these words, so
            # every one of them is an error floor, not a decoding mistake.
            vocab = {"".join(normalize(w)) for w in json.loads(Path(args.vocab).read_text())}
            refs = [w for u in subset for w in normalize(u[3])]
            oov = [w for w in refs if w not in vocab]
            missed = sum(n for (r, _), n in pairs.items() if r != "-" and r not in vocab)
            print(
                f"reference words outside the vocabulary {len(oov)}/{len(refs)} "
                f"({100 * len(oov) / len(refs):.2f}%, {len(set(oov))} distinct); "
                f"substitutions and deletions of them {missed}"
            )
        if args.long:
            seconds = {}
            for utt, *_ in subset:
                with wave.open(str(run / "wav" / f"{utt}.wav")) as w:
                    seconds[utt] = w.getnframes() / w.getframerate()
            for label, keep in (("over", True), ("up to", False)):
                part = [u for u in per_utt if (seconds[u[0]] > args.long) == keep]
                n = sum(u[1] for u in part)
                e = sum(u[2] + u[3] + u[4] for u in part)
                print(f"utterances {label} {args.long} s: {len(part)}, WER {100 * e / max(n, 1):.2f}% ({e}/{n})")
        print("most frequent edits (ref -> hyp):")
        for (r, h), count in pairs.most_common(args.top):
            print(f"  {count:3d}  {r} -> {h}")
        print("worst utterances:")
        worst = sorted(per_utt, key=lambda u: (-(u[2] + u[3] + u[4]), u[0]))[: args.top]
        for utt, n, s, d, i, _ in worst:
            print(f"  {utt}: {s + d + i}/{n} (S {s}, D {d}, I {i})")


def cmd_leaderboard(args):
    # Imported here so the default paths stay standard library only. The
    # leaderboard's `normalizer` package needs `regex`; its English scoring
    # (eval_utils.score_results) sums kaldialign edit distances.
    from kaldialign import edit_distance

    sys.path.insert(0, str(Path(args.root).expanduser()))
    from normalizer import EnglishTextNormalizer

    english = EnglishTextNormalizer()
    run = Path(args.run).expanduser()
    subset = read_subset(run)
    refs = [english(reference).split() for *_, reference in subset]
    for name in args.names:
        hyp = read_hyp(run / f"hyp-{name}.tsv")
        missing = [utt for utt, *_ in subset if utt not in hyp]
        if missing:
            sys.exit(f"{name}: {len(missing)} utterances have no hypothesis (first {missing[0]})")
        outs = [english(hyp[utt]).split() for utt, *_ in subset]
        # merge_compounds lets adjacent words on either side match one word
        # on the other at zero cost (`any one` = `anyone`); the leaderboard
        # scores with it on.
        for merge in (False, True):
            counts = [edit_distance(r, o, merge_compounds=merge) for r, o in zip(refs, outs)]
            words = sum(len(r) for r in refs)
            sub, dele, ins = (sum(c[k] for c in counts) for k in ("sub", "del", "ins"))
            low, high = bootstrap_interval([(c["total"], len(r)) for c, r in zip(counts, refs)])
            print(
                f"== {name} (leaderboard normalizer, merge_compounds={merge}) "
                f"WER {100 * (sub + dele + ins) / words:.2f}% "
                f"({sub + dele + ins}/{words}: S {sub}, D {dele}, I {ins}); "
                f"95% bootstrap CI {100 * low:.2f}..{100 * high:.2f}%"
            )


def parse_kept_words(text):
    """Kept per-file eg2_ctc_transcribe stdout: per utterance, (first frame,
    last frame, id, text) for each collapsed word. A rerun block replaces an
    earlier one."""
    utts, current = {}, None
    for line in text.splitlines():
        if line.startswith("== "):
            current = utts[line[3:]] = []
        elif current is not None and (m := WORD_LINE.match(line)):
            first, end = (round(float(t) / EG2_FRAME_SECONDS) for t in m.group(1, 2))
            current.append((first, end - 1, int(m.group(3)), m.group(4)))
    return utts


def adjacent_equal_strings(utts):
    """Consecutive words with one string, as (kind, utt, word, next word).

    Collapse by id merges consecutive frames of one id. Collapse by string
    would also merge two different ids of one string on touching frames, so
    only that kind separates the two rules."""
    found = []
    for utt, ws in utts.items():
        for a, b in zip(ws, ws[1:]):
            if a[3] != b[3]:
                continue
            # `<rep>` resolves to its neighbor's text, but its own string
            # never equals a word, so neither rule merges it.
            if EG2_REP_ID in (a[2], b[2]):
                kind = "<rep> next to the word it repeats"
            elif a[2] == b[2]:
                kind = "same id, blank between"
            elif b[0] == a[1] + 1:
                kind = "different ids, touching frames (by string would merge)"
            else:
                kind = "different ids, blank between"
            found.append((kind, utt, a, b))
    return found


def cmd_ids(args):
    run = Path(args.run).expanduser()
    utts = parse_kept_words((run / f"stdout-{args.name}.txt").read_text(encoding="utf-8"))
    words = [w for ws in utts.values() for w in ws]
    ids_by_text = {}
    for *_, word_id, text in words:
        if word_id != EG2_REP_ID:
            ids_by_text.setdefault(text, Counter())[word_id] += 1
    shared = {t: c for t, c in ids_by_text.items() if len(c) > 1}
    print(
        f"{len(utts)} utterances, {len(words)} words; "
        f"head-block ids (< {EG2_HEAD_BLOCK}) {sum(w[2] < EG2_HEAD_BLOCK for w in words)}; "
        f"<rep> {sum(w[2] == EG2_REP_ID for w in words)}"
    )
    print(f"strings emitted under more than one id: {len(shared)}")
    for text, counts in sorted(shared.items()):
        print(f"  {text}: " + ", ".join(f"id {i} x{n}" for i, n in counts.most_common()))
    found = adjacent_equal_strings(utts)
    print(f"adjacent equal strings: {len(found)}")
    for kind, count in Counter(f[0] for f in found).most_common():
        print(f"  {count:4d}  {kind}")
        for _, utt, a, b in [f for f in found if f[0] == kind][: args.top]:
            print(
                f"        {utt} {a[3]!r}: ids {a[2]}/{b[2]}, "
                f"frames {a[0]}-{a[1]} then {b[0]}-{b[1]}"
            )


def cmd_selftest(_args):
    """Checks normalize and align; align against an independent edit distance."""
    assert normalize("He hoped, there'd be STEW -- fat-mutton.") == [
        "he", "hoped", "thered", "be", "stew", "fat", "mutton"
    ]
    assert normalize("DON\u2019T 1920s") == ["dont", "1920s"]
    assert align("a b c d".split(), "a x c".split())[:3] == (1, 1, 0)
    assert align("a b".split(), "a b c".split())[:3] == (0, 0, 1)
    assert align("a b".split(), [])[:3] == (0, 2, 0)

    def distance(a, b):
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a):
            cur = [i + 1] + [0] * len(b)
            for j, y in enumerate(b):
                cur[j + 1] = min(prev[j] + (x != y), prev[j + 1] + 1, cur[j] + 1)
            prev = cur
        return prev[-1]

    rng = random.Random(1)
    for _ in range(5000):
        a = [rng.choice("abcd") for _ in range(rng.randrange(8))]
        b = [rng.choice("abcd") for _ in range(rng.randrange(8))]
        sub, dele, ins, pairs = align(a, b)
        assert sub + dele + ins == distance(a, b) == len(pairs), (a, b)
        assert len(a) - dele + ins == len(b), (a, b)

    assert shard("1/4") == (1, 4)
    for bad in ("4/4", "-1/4"):
        try:
            shard(bad)
            raise AssertionError(bad)
        except argparse.ArgumentTypeError:
            pass

    # Batch output pairs labels with texts; a lone WAV takes the last text.
    assert texts_by_wav("WAV: a\nTEXT: x\nWAV: b\nTEXT: y\n", ["a", "b"]) == {"a": "x", "b": "y"}
    assert texts_by_wav("WAV: a\nTEXT: x\nWAV: b\n", ["a", "b"]) == {"a": "x"}
    assert texts_by_wav("TEXT: x\nWAV: b\nTEXT: y\n", ["a", "b"]) == {"b": "y"}
    assert texts_by_wav("text: x\ntext: y\n", ["a"]) == {"a": "y"}

    kept = "\n".join(
        [
            "== u1",
            "[   0.40 -    0.44]    100 and",
            "[   0.44 -    0.52]    101 and",
            "[   0.60 -    0.64]    101 and",
            "[   0.80 -    0.84] 229456 and",
            "[   1.00 -    1.04]      7 and",
            "[   1.20 -    1.24]    100 and",
            "text: and and and and and and",
            "== u2",
            "[   0.00 -    0.04]      1 stale",
            "== u2",
            "[   1.16 -    1.20]      2 a",
        ]
    )
    utts = parse_kept_words(kept)
    assert utts["u1"][1] == (11, 12, 101, "and") and utts["u2"] == [(29, 29, 2, "a")]
    assert [f[0] for f in adjacent_equal_strings(utts)] == [
        "different ids, touching frames (by string would merge)",
        "same id, blank between",
        "<rep> next to the word it repeats",
        "<rep> next to the word it repeats",
        "different ids, blank between",
    ]
    print("selftest ok")


def shard(text):
    k, _, n = text.partition("/")
    k, n = int(k), int(n)
    if not 0 <= k < n:
        raise argparse.ArgumentTypeError(f"shard {text}: needs K/N with 0 <= K < N")
    return k, n


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("root")
    p.add_argument("run")
    p.add_argument("--per-speaker", type=int, help="utterances per speaker (default: all)")
    p.set_defaults(func=cmd_select)
    p = sub.add_parser("transcribe")
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--stdout", action="store_true", help="keep stdout in stdout-<name>.txt")
    p.add_argument("--batch", type=int, help="WAVs per process, in place of @WAVS@")
    p.add_argument("--shard", type=shard, default=(0, 1), help="K/N: every Nth utterance from K")
    p.set_defaults(func=cmd_transcribe)
    p = sub.add_parser("score")
    p.add_argument("run")
    p.add_argument("names", nargs="+")
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--vocab", help="JSON word list: report reference words outside it")
    p.add_argument("--long", type=float, help="also split WER at this utterance length (s)")
    p.add_argument("--normalizer", choices=("plain", "whisper"), default="plain")
    p.add_argument("--spelling", help="Whisper english.json, for --normalizer whisper")
    p.set_defaults(func=cmd_score)
    p = sub.add_parser("ids")
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--top", type=int, default=10)
    p.set_defaults(func=cmd_ids)
    p = sub.add_parser("leaderboard")
    p.add_argument("run")
    p.add_argument("names", nargs="+")
    p.add_argument("--root", required=True, help="open_asr_leaderboard checkout (holds normalizer/)")
    p.set_defaults(func=cmd_leaderboard)
    sub.add_parser("selftest").set_defaults(func=cmd_selftest)
    # Split at `--` by hand: a REMAINDER positional would also swallow the
    # options before it.
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1 :]
    args.func(args)


if __name__ == "__main__":
    main()
