# EmbeddingGemma 2 word CTC (experiment)

Status: experiment, in the main tree (built on branch
`experiment/embeddinggemma2-ctc`). The portable
half of the pipeline is implemented and tested here; a macOS Core ML backend
for the encoder, reader, and scorer lives in `turbospark-runtime`
(`coreml::embeddinggemma2_ctc`). Real-audio transcripts have been checked on
four short English clips (one checked-in, three macOS `say`) and scored on
all of LibriSpeech test-clean (5.17% WER) and test-other (11.65%), against
2.57% and 5.06% for a Parakeet Redux CPU baseline, plain normalizer (see
Evidence). No WER claim beyond those two splits, and no throughput, latency,
or memory claim, is made here.

The full writeup, covering how the reference works, what was verified in its
programs and binary, and what this port measured, is
[docs/EMBEDDINGGEMMA2_WORD_CTC.md](../../../../../docs/EMBEDDINGGEMMA2_WORD_CTC.md).

## Overview

Haku's "Embedding Gemma Transcribe" (`ai.haku.eg2demo`) recognizes speech
without an autoregressive decoder:

1. Gemma4 log-mel frontend: 20 s windows, `[2000, 128]`.
2. `eg2_audio_l11`: the EmbeddingGemma 2 audio tower, all 12 conformer
   blocks. `l11` is the zero-indexed last block's normalized output,
   `[500, 1024]` (40 ms frames).
3. `reader_P6`: a trained reader (86.45 M parameters per its sidecar) that
   outputs a unit vector `vec [500, 768]` in the EmbeddingGemma 2 text
   embedding space and a `blank [500, 1]` logit.
4. Vocabulary search: a 128-d block shortlist (16 blocks of 4 words) and
   exact 768-d reranking of the 64 candidates against 229457 FP16 word
   rows.
5. Greedy word CTC: emit the best word when
   `39.8566 * cos - 0.4626 > blank`, collapse adjacent equal ids, drop
   blanks.
6. Punctuation and casing (`punct_headonly`, `punct_case.json`).

This crate implements steps 1, 4, and 5 plus the window schedule and
stitching, and defines the `AcousticBackend` boundary for steps 2 and 3.
`crates/runtime/src/coreml/embeddinggemma2_ctc.rs` implements that boundary
and a `BlockShortlister` over the three compiled programs (macOS 15 or
newer). Step 6 is not ported.

| Module | Contents |
|---|---|
| `frontend.rs` | Gemma4 log-mel contract, shipped-table loader |
| `windows.rs` | 20 s window / 18 s step schedule, `[25, 475)` keep range, stitching |
| `vocabulary.rs` | `reader_words.json`, `word_unit_f16.bin` (kept as FP16 bits) |
| `scorer.rs` | CPU reference of the compiled block scorer, MIL blob parser, exact rerank, exhaustive search |
| `ctc.rs` | Calibration, blank decision, collapse, `<rep>` expansion, timestamps |
| `pipeline.rs` | `AcousticBackend` trait, the end-to-end `Transcriber`, the 0.5 s tail padding |
| `runtime: coreml/embeddinggemma2_ctc.rs` | Core ML encoder/reader backend and scorer, program-description checks, per-program compute units |
| `runtime: examples/eg2_ctc_transcribe.rs` | WAV to transcript with timings; `--cpu-scorer`, `--recall` |

## Sources and pins

| Source | Pin |
|---|---|
| Reference app and asset manifest | `https://haku-models.tslfiles.org/eg2demo/v5/manifest.json` (version 5, created 2026-10-12, 714975724 bytes) |
| Frontend reference | transformers `Gemma4AudioFeatureExtractor` @ `28034545c35acac05793695bd5c878f66e6b544e` |
| Frontend configuration | `google/embeddinggemma-2` `preprocessor_config.json` (frame 320, hop 160, FFT 512, 128 mels, 0..8000 Hz, mel floor 1e-3, no preemphasis) |
| Audio tower configuration | `google/embeddinggemma-2` `config.json` audio section: `gemma4_audio`, 12 layers, hidden 1024 |

`EG2DEMO_V5` in `mod.rs` records the size and sha256 of every file the
portable path reads. The compiled programs carry these manifest hashes:

| File | Size | sha256 |
|---|---|---|
| `eg2_audio_l11.mlmodelc/weights/weight.bin` | 227280704 | `1781b3491deef798302ff0594cf89af84512dca0baaee093f71dada0985f0aab` |
| `reader_P6.mlmodelc/weights/weight.bin` | 65689984 | `b0697e6d084048918dc2ddde822da156e1b2400ff585bc63d4929d8e9721adbf` |
| `scorer_blk_d128_k16_b4_t500.mlmodelc/model.mil` | 3583 | `3992faf39a83111a1664a8cbe35bee0a1427b79eadc33d85f83b49e888a59790` |
| `punct_headonly.mlmodelc/weights/weight.bin` | 6772352 | `c84e2dc00eb63ad6c800c1f25fb2250a8929553d10565725fb5eb67cf20fbfcc` |

The assets are not committed. The app's NOTICE states they are modified
derivatives of EmbeddingGemma 2 (Apache-2.0) and asks deployments to follow
the Gemma Prohibited Use Policy. Confirm redistribution terms before any
catalog or download integration.

## Evidence

Checked against the pinned files:

| Finding | Evidence |
|---|---|
| The frontend is the Gemma4 extractor | Shipped `hann_320.f32` equals a periodic Hann (max diff 2.9e-8); shipped `mel_filters_257x128.f32` equals the f64 HTK, unnormalized, 0..8000 Hz bank in `[bin][mel]` layout (max diff 3.0e-8; the `[mel][bin]` reading differs by 0.99). The ignored asset test reproduces both within 1e-6. |
| Rust frontend matches the reference | `testdata/embeddinggemma2_features.json` from the pinned transformers extractor: frame count and mask exact, mel energy within 3e-6 absolute plus 1e-6 relative, log-mel within 5e-4 (f32 FFT round-off magnified near the floor). |
| Scorer vocabulary is the word table in identity order | For the first and last 2000 words (numpy check) the word row times the `[768,128]` projection matches the scorer's `[128,229460]` column (cosine >= 0.9999994, max abs 4.8e-4, FP16 rounding). So block `b` holds word ids `4b..4b+3`. The ignored Rust asset test repeats the check on every 997th word within 2e-3. |
| The 768 to 128 projection has orthonormal columns | `P^T P` off-diagonal max 4.4e-5, diagonal 1 +- 6e-5. This is consistent with a PCA basis but does not prove how it was built. |
| Scorer padding is not zero | Columns 229457..229459 are three copies of one vector (norm 0.436). Reranking skips ids past the table, so a padding column can only cost a shortlist slot. |
| Word table layout | `word_unit_f16.bin` is exactly `229457 * 768 * 2` bytes, headerless; sampled rows have unit norm within 2e-3. |
| Vocabulary contents | 229457 entries, 229304 distinct strings (153 strings appear twice under different ids), last entry `<rep>`. Layout: a 320-entry head block (ids 0..319, plain and apostrophe-prefixed common and programming words), an alphabetically sorted main list (ids 320..229425, ending at `zzzz`), 30 appended custom words (ids 229426..229455: `haku`, `coreml`, `mlx`, `parakeet`, ...), then `<rep>` (id 229456). |
| The word table is the stock text model, no prompt | Every word embedded with `google/embeddinggemma-2` @ `914f7f89142e33e77833254d9c9b90c3cef7303b` in float32, no task prefix, mean pooling, L2 norm (`scripts/probe_embeddinggemma2_word_table.py`): median cosine to its row 0.99999, 99% of rows >= 0.99996, 229014 of 229456 rows >= 0.999. On a 64-word sample every task prefix scores worse (best: `task: search result \| query: `, mean 0.90). The 30 appended custom words match at >= 0.99997, so Haku added words by embedding the raw string. |
| Some rows were changed | 442 rows are below 0.999: 142 in the head block (cosine 0.88 to 0.97, the first id of most duplicate pairs, whose second id is the stock row) and 300 frequent function words in the main list (`and`, `the`, `can`, ...; 0.980 to 0.995). `<rep>` is not an embedding of its string (cosine 0.02). These rows look trained, but how is not known. |
| Calibration | `reader_P6.json` (`reader_G795_L11_big.json` upstream): scale 39.85666275024414, bias -0.4626207649707794, `arm.layers = ["L11"]`, d 768, 12 layers, 12 heads, lr 3e-4. It names no loss. |
| Encoder and reader interfaces | `metadata.json`: encoder `input_features [1,2000,128]` f32 and `feature_mask [1,2000]` to `l11 [1,500,1024]` f16; reader `l11 [1,500,1024]` and `mask [1,500]` to `vec [1,500,768]` and `blank [1,500,1]` f16. The reader op histogram (1 reduceSum, pow, sqrt, realDiv) is consistent with an in-graph L2 normalization of `vec`. |
| The scorer's top-k returns sorted descending uint16 block ids | `model.mil`: `topk(k=16, ascending=false, sort=true, output_indices_dtype="uint16")`, cast to int32. |
| The encoder holds all 12 blocks | `model.mil` names `layers_0` to `layers_11` (q/k/v, light conv with depthwise kernel 5, two feed-forward modules each) and ends at `layers_11_norm_out`. "L11" is the zero-indexed last block, not a cut before it. About 290.7 M weights. |
| The reader is a 12-layer transformer | `model.mil`: input LayerNorm (1024), linear to 768, `x + DepthwiseConv1d(x)` (kernel 15) for position, 12 pre-LN layers (fused QKV, 12 heads of 64, scale 0.125, FFN 3072, exact GELU), key-padding mask of -10000, final LayerNorm, word head with in-graph L2 norm, linear blank head. Weight shapes sum to 86,448,897, the sidecar's 86.45 M. No in-layer convolution, so not a Conformer. |
| The decision rule is in the app binary | `EG2Transcribe` (app 1.6, sha256 `7bcdc008...`), `EG2Transcriber.back` at 0x1000757d0: `fmul`, `fadd`, `fcmp` with the blank logit, `csinv ... hi`. |
| The projection is not Matryoshka truncation | Its first 128 input rows hold 32.2 of its 128 units of energy. Truncation would hold all 128. |
| The app has a GPU path | `Front(folder:units:readerUnits:...)` takes compute units from callers, one `EG2Transcriber` site passes `cpuAndGPU`, and `transcribeShared(_:gpu:...)` takes a GPU front. Run-time choices were not traced. |

Checked on macOS 26.6.2, Apple M4 Max, with the Core ML backend and every
program on `ComputeUnits::All` (`eg2_ctc_transcribe`, release build):

| Finding | Evidence |
|---|---|
| End-to-end transcripts | `testdata/qwen3_forced_aligner_reference.wav` (2.79 s): `the quick brown fox jumps over the lazy dog`, exact (ignored runtime test). Three macOS `say -v Samantha` clips rendered at 16 kHz f32: 6.0 s, 0 of 24 words wrong; 47.0 s over 3 windows, 2 of 133 (`and` read as `an`, `counts` as `count`), no word lost or doubled at a seam; 7.5 s of back-to-back repeats, 0 of 29. Total 2 of 195. One synthetic voice, clean audio: not a WER claim. |
| Shortlist recall | Over 1527 kept frames of three clips (the 6 s and 47 s clips before tail padding was added, the repeats clip with it), the 64 shortlisted candidates held the exhaustive best word in 1442 frames (94.4%) and in 189 of 189 frames whose exhaustive winner beats blank. The Core ML (FP16) and CPU (f32) scorers made the same decision on every frame, and no decision differed from the exhaustive search. |
| `<rep>` is the immediate-repeat marker | On the repeats clip the reader emitted id 229456 exactly where a word repeats with no other word between (`no <rep> <rep>`, `very <rep>`, `that <rep>`, the last two on adjacent frames with no blank), and the plain id for `walked and walked`. This supports rendering `<rep>` as the preceding word. |
| Duplicate ids | Across the four transcripts no head-block id (0..319) was emitted; duplicated strings (`a`, `with`, `for`, ...) always came from their main-list id, and no adjacent pair alternated between two ids of one string. |
| Word spikes trail the word | Every word is a one- or two-frame spike. Against the forced-aligner spans of the reference clip, spikes land 0.04 to 0.32 s after the word ends, so `start_seconds` is a spike time, not a word onset. |
| The last word needs trailing audio | Without padding, the repeats clip lost its last word (`night`, spike at 7.52 s, audio ends at 7.498 s). Appending 0.25 s or 0.5 s of zeros recovered it on all three `say` clips with no other change; 1 s also flipped an earlier frame (`that that` read as `think think`). The encoder sees the whole window, so trailing context moves earlier outputs too. |
| Planned placement (`MLComputePlan`, `coreml_plan --units all`) | Encoder: 994 ops on the Neural Engine (61% of estimated cost), 701 on the GPU (28%). Reader: 292 Neural Engine ops (87%), 4 GPU. Scorer: both matmuls on the Neural Engine (26%); reshape, reduce_max, topk, and cast on the GPU (73%). reshape, topk, and cast list no Neural Engine support; reduce_max does but prefers the GPU. A plan, not an execution trace. |
| Speed, indicative only | One warm run each: 47.0 s in 0.38 to 0.46 s (RTFx 103 to 123), 6.0 s in 0.10 s. The first run after load includes Core ML specialization (cold: 0.7 s for 47 s). Opening the encoder and reader took 11.7 s the first time. Not a benchmark-protocol measurement. |

Scored on a pinned LibriSpeech test-clean subset, same host and settings,
release builds of `d45dd522`, with `crates/audio/scripts/librispeech_wer.py`
(commands under Verification):

| Finding | Evidence |
|---|---|
| Subset | `https://www.openslr.org/resources/12/test-clean.tar.gz`: 346663984 bytes, md5 `32fa31d27d2e1cad72775fee3f4849a9` (matches OpenSLR's `md5sum.txt`), sha256 `39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23`. The first 5 utterances of each of the 40 speakers, ordered by (chapter, utterance) number, `61-70968-0000` through `8555-284447-0004`: 200 utterances, 4676 reference words, 1812.7 s (1.95 to 32.88 s, median 7.91 s). `subset.tsv` (id, FLAC path, FLAC sha256, reference) sha256 `6d64689ab32fe7d52a6a3d7adbdd7d298e857b8418f529ecc37ef38d7f9a5be6`. FLAC decoded to 16-bit WAV by `afconvert` (PCM identical to `flac -d` on a checked file). |
| Scoring | Reference and hypothesis lowercased, apostrophes deleted, every other non-alphanumeric character a word break. Corpus WER is (S + D + I) over reference words. The 95% interval is from 2000 utterance-level bootstrap resamples (seed 0). No number, spelling, abbreviation, or compound normalization. |
| EG2 word CTC | 5.07% (237 of 4676: 173 S, 52 D, 12 I), 95% interval 4.31 to 5.88%. 119 of 200 utterances hold an error, and per-speaker WER runs 1.2 to 16.7% (median 4.8%). |
| Baseline: Parakeet Redux on CPU | `moondream/parakeet-redux` @ `2bf128600aac4b16946f7ed8372e56117fe5e23b` (every local file matches that revision) through `turbospark-audio`'s `parakeet_transcribe`: 2.69% (126 of 4676: 106 S, 11 D, 9 I), 95% interval 2.19 to 3.25%. 79 of 200 utterances hold an error. Its model card reports 1.96% on all of test-clean with the Open ASR Leaderboard normalizer. The plain normalizer here counts `color`/`colour` (3), `missus`/`Mrs` (2), and `everyone`/`every one` (2 occurrences) against it. |
| EG2 trails the baseline on this subset | The intervals do not overlap. EG2 makes 1.9 times the baseline's errors on the same audio, and deletes more words (52 against 11). |
| What EG2 gets wrong | Mostly rare words and names (`merganser` and `la pegre` dropped, `crasweller` read as `creswell`) and near-homophones (`in` read as `and` 5 times, `read`/`red`, `chaise`/`chase`). Only 15 reference tokens (0.32%, 12 distinct) are outside the 229457-word vocabulary, so the closed vocabulary accounts for 15 of the 237 errors. |
| Reference quirks count against both | Dialect spellings (`o`, `consid'ble`, `mornin`, `breakfas`, `cap'n`), `mainhall` for `main hall`, `neo platonists`, `hollan`. The worst EG2 utterance, 8555-284447-0002 (9 of 23), is mostly these. |
| Two-window utterances | The 12 utterances over 19.5 s (two windows after the 0.5 s tail padding) scored 3.47% (22 of 634), the other 188 scored 5.32%. No seam loss shows, but 12 utterances cannot bound a seam effect. |
| Doubled words | One adjacent repeated word that the reference lacks (`and and` in 8555-284447-0002). The full test-clean run below kept ids: it is one id emitted twice with blanks between, not an id alternation. |
| Core ML FP16 and CPU f32 scorers | `--cpu-scorer` produced a byte-identical transcript file over all 200 utterances (sha256 `0f9fa7dd007fdd465e0f7ceca89920c74d657672c8b10a5b102baefd4dfff390` for both), so on this subset the FP16 shortlist costs no word, and a second process reproduced the run exactly. |
| Limits | 200 of 2620 test-clean utterances: clean, read audiobook speech, one host, one build. This table does not cover the rest of test-clean or test-other (see the next table), or noisy, accented, spontaneous, or far-field speech. The baseline is the ternary Redux checkpoint on CPU, not the Core ML Parakeet export (absent on this host), and not leaderboard-normalized. No timing was taken: each utterance ran in its own process, and the recognizers ran concurrently on a shared host. |

Scored on all of LibriSpeech test-clean and test-other, same host and
settings, with the same script (commands under Verification):

| Finding | Evidence |
|---|---|
| Splits | Every utterance, no selection. test-clean: the tarball above, 2620 utterances, 40 speakers, 52576 reference words, 19452.5 s, `subset.tsv` sha256 `08f1f03a1330d52be8e52ad95172127244afe0b80d1c22dd4dd48f0ca59e3842`. test-other: `https://www.openslr.org/resources/12/test-other.tar.gz`, 328757843 bytes, md5 `fb5a50374b501bb3bac4815ee91d3135` (matches OpenSLR's `md5sum.txt`), sha256 `d09c181bba5cf717b3dee7d4d592af11a3ee3a09e08ae025c5506f6ebe961c29`, 2939 utterances, 33 speakers, 52343 reference words, 19229.6 s, `subset.tsv` sha256 `91f1bd55c37d1d662a8c1389cc4d2cbaf7d2b91b3689dae8e5839567e6f34e20`. |
| Binaries | EG2: the subset run's `eg2_ctc_transcribe` file (sha256 `20774fbf7511219bd4ed1954cc5d3a828f2bdf43ef1c2aa27bcdd9dc69f28b43`), one process per utterance, stdout kept for the id report. Parakeet: `parakeet_transcribe` with its batch mode (one model load per 50 WAVs, decode unchanged), release build of `d6c5b9b0` plus that example change, sha256 `59f4b9aa2f8a0019a9fdd940d4cb8a01a451cdaeb274e0c5b4006caf1a26a5cd`, two processes per split (`--shard`). |
| Batch mode changes no transcript | On the 200-utterance subset the batch binary wrote a hypothesis file byte-identical to the per-file run (sha256 `1333e316db366d57c2aeb7225a588d8b81ec28041a9557a405e2baf3beac203b` for both). In the full runs every subset utterance matched the subset run for both recognizers, although Parakeet decoded them inside different batches. |
| Normalizers | Plain: as above. Whisper: `EnglishTextNormalizer` from transformers 5.17.0 (`models/whisper/english_normalizer.py`) with `english.json` from `openai/whisper` @ `ea1c266709125f68a89acdc0c6ddbde6773eb0ed` (56128 bytes, sha256 `6607f948be9824d2e1b2fa2223cd94c06c45afa4e05ea0e3d5e1f2bdffde2465`). It expands contractions, spells out titles, turns number words into digits, and folds British spellings. That is the classic Open ASR Leaderboard normalizer. Leaderboard: the `normalizer` package of `huggingface/open_asr_leaderboard` @ `7ce09ca6c5fb4aac32b4a528d906356a21ad5399` (25 September 2026, the state the Redux card names), which adds acronym, name, spelling, and compound tables to Whisper's rules, then its English scoring: kaldialign 0.12.0 `edit_distance` with `merge_compounds=True`, where adjacent words on either side match one word on the other at zero cost. Files used: `normalizer.py` (git blob `c6f4fa0e`), `english_abbreviations.py` (`1ef84b93`), `__init__.py`, `model_ids.py`, as fetched at that commit. |
| Hypothesis files | sha256: test-clean EG2 `2ae9f46a1ebfa6b2affe3b188fd5593f0c7bbdd516cc9c16b74386f93869dbd3`, test-other EG2 `d1390e263004eacaa9de2e5b3a24c9681fe5fbda52e5d629bed999c3eeb086d1`. Parakeet, shard 0 then shard 1 concatenated: test-clean `c6e4070cf0d876ec7ffd27dd287cbf001f3bc667cd3adca047510285709d3722`, test-other `1aa638eac69c758aa86f229cf331cb15017c92f9373014cfc7a64de87f00822d`. |

| Split | Recognizer | Plain WER | S / D / I | 95% interval | Whisper-normalized WER | 95% interval | Leaderboard pipeline | 95% interval |
|---|---|---|---|---|---|---|---|---|
| test-clean | EG2 word CTC | 5.17% (2720 of 52576) | 1949 / 531 / 240 | 4.94 to 5.42% | 5.23% (2772 of 53027) | 4.98 to 5.48% | 4.74% (2510 of 53000) | 4.51 to 4.97% |
| test-clean | Parakeet Redux CPU | 2.57% (1351 of 52576) | 1134 / 107 / 110 | 2.40 to 2.75% | 2.39% (1269 of 53027) | 2.22 to 2.58% | 1.95% (1036 of 53000) | 1.80 to 2.12% |
| test-other | EG2 word CTC | 11.65% (6098 of 52343) | 4287 / 1366 / 445 | 11.24 to 12.05% | 11.60% (6136 of 52882) | 11.20 to 12.01% | 11.12% (5874 of 52841) | 10.73 to 11.52% |
| test-other | Parakeet Redux CPU | 5.06% (2646 of 52343) | 2201 / 178 / 267 | 4.79 to 5.31% | 4.81% (2546 of 52882) | 4.55 to 5.08% | 4.34% (2293 of 52841) | 4.09 to 4.58% |

| Finding | Evidence |
|---|---|
| EG2 trails the baseline on both splits | No interval overlaps. EG2 makes 2.0 times the baseline's errors on test-clean and 2.3 times on test-other, and deletes far more words (531 against 107, then 1366 against 178). Utterances holding an error: 1374 against 812 of 2620, then 2094 against 1340 of 2939. Per-speaker WER: test-clean 2.3 to 10.3% (median 5.1%) against 0.9 to 5.5% (2.4%), test-other 5.5 to 31.2% (10.9%) against 2.0 to 13.4% (4.5%). |
| The subset estimate held on the whole split | 5.07% on the subset, 5.17% on the whole split, inside the subset's interval. The baseline moved from 2.69% to 2.57%. |
| What EG2 gets wrong | The most frequent edits are function words: `and`/`in` confusions (71 on test-clean, 93 on test-other), and dropped or swapped `a`, `the`, `to`, `of`, `it`. Then names (`anders` read as `andrews` 10 times, `uncas` as `uncus` 8, `annie` as `any` 16 on test-other) and near-homophones (`fir`/`fur`). Out-of-vocabulary reference tokens: 119 on test-clean (0.23%, 92 distinct) and 189 on test-other (0.36%, 142 distinct), every one an error, so the closed vocabulary sets a floor of 0.23 and 0.36 points. |
| Baseline against its model card | The card (`README.md` @ `2bf12860`) scores with "the Open ASR Leaderboard's own pipeline as of September 2026", running Redux in Photon on a GPU: 1.96% on test-clean, 4.34% on test-other. The same pipeline over this port's CPU transcripts gives 1.95% and 4.34%, so the decode reproduces the card and the earlier gap was scoring. The leaderboard normalizer alone moves little (2.38% against 2.39% Whisper-normalized). Compound merging in the alignment does the rest: it removes 223 errors on test-clean and 253 on test-other. A difflib pass finds 107 merged regions on test-clean, mostly spelling joins (`anyone`/`any one` 6, `today`/`to day` 3, `everyone`/`every one` 3), with 15 possessive-against-plural pairs (`robin's` normalizes to `robin s`, which merges with `robins`). Matching aggregates do not prove identical transcripts. |
| Two-window utterances | test-clean, over 19.5 s: 104 utterances, EG2 5.61% (340 of 6066) against 5.12% for the rest, the baseline 2.70% against 2.55%. test-other: 51 utterances, EG2 11.32% against 11.67%, the baseline 4.98% against 5.06%. No seam effect shows beyond what the baseline also shows. |
| Collapse by id or by string | Same answer on both splits: 103707 emitted words, no head-block id (0..319), no string emitted under two ids, and no adjacent pair of different ids for one string. Collapsing by string would change no transcript. |
| Doubled words | 85 adjacent same-id repeats with blanks between (25 on test-clean, 60 on test-other). 32 of them sit in utterances whose reference doubles that word, the rest look like a word emitted twice. `and and` in 8555-284447-0002 is id 6628 at frames 152 and 163. Neither collapse rule merges a blank-separated repeat. `<rep>` was emitted 23 times, never first in an utterance, and 22 of them sit in utterances whose reference repeats that word back to back. |
| Limits | Two splits of clean, read audiobook speech (test-other is harder audio, still read speech), one host, one build. Nothing here covers noisy, accented, spontaneous, or far-field speech. The Core ML and CPU scorers were compared on the subset only. The baseline is the ternary Redux checkpoint on CPU, not the Core ML Parakeet export. No timing was taken: the runs shared a loaded host and each other. |

Corrections to the earlier analysis this evidence forces:

- The audio encoder may not be frozen. The app NOTICE says EmbeddingGemma
  2's audio encoder was fine-tuned, while the project site says it "stays
  exactly as it is". Until the program weights are compared with the stock
  tower, a controlled "frozen encoder" comparison cannot reuse
  `eg2_audio_l11` as its frozen baseline.
- The encoder is not truncated before its last layer (see Evidence).
- The vocabulary is not a plain word list: `<rep>` and the 153 duplicate
  strings change how collapse and rendering must work (below).
- A 20 s window yields 1999 valid mel frames under the reference contract,
  not 2000; the 2000th encoder input frame is masked padding here.

Reported elsewhere and not reproduced here:

- 288x real time is the developer's number.
- About 5% WER is also the developer's, with no test set named. This port
  measured 5.17% on all of test-clean and 11.65% on test-other with the
  plain normalizer, and 4.74% and 11.12% with the leaderboard pipeline. The
  test-clean numbers are close to 5% and the test-other ones are not.
  Without a named test set, neither confirms nor refutes the figure.
- The earlier report that reduce_max is not Neural Engine supported does not
  hold on the host above (it is supported there, but the plan prefers the
  GPU).

## Open questions and this port's choices

| Question | Current choice |
|---|---|
| What `<rep>` means | Rendered as a repeat of the preceding word and dropped at the start. The repeats clip supports this reading (see Evidence); the reference binary was not inspected for it. Because it repeats whatever precedes it, a lost word before `<rep>` repeats the wrong one. |
| Collapse by id or by string | By id (the reference stores indices). The duplicates are deliberate (an adjusted head row and a stock main row for the same word), so adjacent frames that alternate between the two ids would render the word twice. Answered on real audio: over all of test-clean and test-other (103707 emitted words) no head-block id was emitted, no string came from two ids, and no adjacent pair alternated, so by id and by string give identical transcripts there. Kept by id. Unmeasured audio could still alternate. |
| Adding words | Embed the raw lowercase string with the stock text model (no prompt, unit norm, FP16), as Haku did for its 30 custom words. The compiled scorer has a fixed `[128, 229460]` shape, so new words need a separate CPU shortlist path or a rebuilt scorer program. Core ML text conversions (FluidInference, OpenInfinity int8, FilBona int8) could do this on device after their fp16/int8 drift is measured against these rows, and without their default task prefixes. |
| First and last window edges | The first window keeps from frame 0 and the last keeps through its last valid frame. Interior windows keep `[25, 475)`. `Transcriber` appends `TAIL_PADDING_SAMPLES` (0.5 s) of zeros to non-empty input first, so a final spike that trails the audio is kept (the `tail_padding` field, 0 disables it). The edge rule matches the app binary (`transcribeShared` and `Stream.advance(final:)`: keep start is 0 for the first window, keep end is the frame count for the last). The reference's trailing-audio handling is unknown. |
| Encoder mask subsampling | `ceil(valid_mel / 4)` valid encoder frames (the Gemma audio every-4th-frame convention). The transcripts above are consistent with it; the compiled encoder was not inspected for it. |
| Rerank similarity | Plain dot product with the unit rows; equals the cosine up to FP16 rounding because `vec` is normalized in-graph. |
| Shortlist precision | The CPU scorer runs in f32; Core ML runs FP16, so near-tied blocks may order differently. On the measured clips both kept every emitted word's block and made identical decisions, and on the 200-utterance LibriSpeech subset both gave identical transcripts. The full-split runs used the Core ML scorer only. `eg2_ctc_transcribe --recall` repeats the frame-level measurement on any WAV. |

## Verification

```sh
cargo test -p turbospark-audio --lib embeddinggemma2
cargo fmt -p turbospark-audio --check
cargo clippy -p turbospark-audio --tests

# Asset checks (manifest layout, downloaded separately, not by tests):
TURBOSPARK_EG2_ASSET_DIR=/path/to/eg2demo \
  cargo test -p turbospark-audio --lib embeddinggemma2::asset_tests -- --ignored

# Core ML backend (macOS 15+): unit tests, then the reference-clip
# transcript with both scorers.
cargo test -p turbospark-runtime --lib embeddinggemma2_ctc
TURBOSPARK_EG2_ASSET_DIR=/path/to/eg2demo cargo test --release \
  -p turbospark-runtime --lib embeddinggemma2_ctc -- --ignored

# Any WAV; placement per program through
# TURBOSPARK_EG2_CTC_{ENCODER,READER,SCORER}_UNITS (cpu, cpu_gpu, cpu_ane, all).
cargo run --release -p turbospark-runtime --example eg2_ctc_transcribe -- \
  /path/to/eg2demo clip.wav [--cpu-scorer] [--recall]

# WER on the pinned LibriSpeech subset (macOS). Fetch test-clean.tar.gz from
# the URL under Evidence, check its md5, extract it, then cut the subset
# (prints the subset.tsv sha256 to compare with Evidence).
S=crates/audio/scripts/librispeech_wer.py
python3 -I $S selftest
python3 -I $S select /path/to/LibriSpeech/test-clean /path/to/run --per-speaker 5
cargo build --release -p turbospark-runtime --example eg2_ctc_transcribe
cargo build --release -p turbospark-audio --example parakeet_transcribe
python3 -I $S transcribe /path/to/run eg2 -- \
  target/release/examples/eg2_ctc_transcribe /path/to/eg2demo @WAV@
python3 -I $S transcribe /path/to/run parakeet-redux-cpu -- \
  target/release/examples/parakeet_transcribe /path/to/parakeet-redux @WAV@
python3 -I $S score /path/to/run eg2 parakeet-redux-cpu \
  --vocab /path/to/eg2demo/reader_words.json --long 19.5

# Full splits: cut every utterance (no --per-speaker), keep EG2's word
# lines for the id report, and run Parakeet in batches of 50 WAVs per
# process, split over N processes with distinct names.
python3 -I $S select /path/to/LibriSpeech/test-other /path/to/full
python3 -I $S transcribe /path/to/full eg2 --stdout -- \
  target/release/examples/eg2_ctc_transcribe /path/to/eg2demo @WAV@
python3 -I $S transcribe /path/to/full pk-s0of2 --batch 50 --shard 0/2 -- \
  target/release/examples/parakeet_transcribe /path/to/parakeet-redux @WAVS@
python3 -I $S transcribe /path/to/full pk-s1of2 --batch 50 --shard 1/2 -- \
  target/release/examples/parakeet_transcribe /path/to/parakeet-redux @WAVS@
cat /path/to/full/hyp-pk-s0of2.tsv /path/to/full/hyp-pk-s1of2.tsv \
  > /path/to/full/hyp-parakeet-redux-cpu.tsv
python3 -I $S score /path/to/full eg2 parakeet-redux-cpu \
  --vocab /path/to/eg2demo/reader_words.json --long 19.5
python3 -I $S ids /path/to/full eg2

# Whisper-normalized scores need transformers importable (any Python with
# it installed) and Whisper's english.json, fetched by commit.
curl -fLO https://raw.githubusercontent.com/openai/whisper/ea1c266709125f68a89acdc0c6ddbde6773eb0ed/whisper/normalizers/english.json
python3 -I $S score /path/to/full eg2 parakeet-redux-cpu \
  --normalizer whisper --spelling english.json

# Leaderboard pipeline: needs the leaderboard's normalizer/ package at the
# pinned commit (fetch normalizer.py, english_abbreviations.py, __init__.py,
# and model_ids.py into /path/to/lb/normalizer/) and a Python with regex
# and kaldialign 0.12.0 installed.
python3 -I $S leaderboard /path/to/full eg2 parakeet-redux-cpu --root /path/to/lb
```

`selftest` checks the normalizer and checks the alignment against an
independent edit distance on 5000 random word pairs. Mutating the deletion
cost, the substitution count, or either apostrophe rule makes it fail. It
also checks the batch output pairing, the shard bounds, the word-line
parser (including the 2-decimal time to frame rounding), and the adjacent
pair classes the id report counts. Each of those guards was mutated, and
the selftest failed every time.

The asset directory is the manifest layout: every file listed in
`v5/manifest.json`, at its `path`, verified against its `sha256`. The host
refuses Python's default urllib user agent (HTTP 403); `curl` works.

Regenerate the frontend fixture with
`crates/audio/scripts/generate_embeddinggemma2_features_fixture.py` (install
command in its header).

Gates:

| Gate | Status |
|---|---|
| Frontend fixture parity | Passed (Linux, CPU; macOS) |
| Shipped tables, word table, scorer layout, calibration | Passed against the pinned files (Linux, CPU; macOS 26.6.2) |
| Window stitching, tail padding, and CTC logic | Synthetic tests, including mutation checks |
| Encoder/reader/scorer Core ML backend | Implemented in `turbospark-runtime`; program descriptions checked at open |
| End-to-end transcript on real audio | Reference clip exact (ignored runtime test); three `say` clips, 2 of 195 words wrong overall (M4 Max) |
| Word-table provenance | Passed: full-table comparison with the stock text model (Linux, CPU, float32) |
| Shortlist recall | Measured on three clips: every emitted word's block kept, Core ML and CPU decisions identical. Identical Core ML and CPU transcripts on the 200-utterance LibriSpeech subset |
| Planned placement | `MLComputePlan` read on one host (above); no execution trace |
| WER on real recordings | All of LibriSpeech test-clean and test-other (M4 Max), plain normalizer: 5.17% (95% interval 4.94 to 5.42%) and 11.65% (11.24 to 12.05%), against 2.57% and 5.06% for Parakeet Redux on CPU. Whisper-normalized: 5.23% and 11.60%, against 2.39% and 4.81%. Leaderboard pipeline: 4.74% and 11.12%, against 1.95% and 4.34% (the baseline's card: 1.96% and 4.34%). Noisy, accented, and spontaneous speech not run |
| Latency protocol, memory | Not run |
| Catalog, CLI, server, FFI, Swift | Not started |

## Next steps

1. WER beyond LibriSpeech: noisy, accented, and spontaneous speech, with
   the same baseline and the leaderboard pipeline alongside the plain
   normalizer.
2. Latency and memory under the benchmark protocol, per program and per
   compute-unit choice, including the first-load cost.
3. Map the word table instead of reading it (352 MB resident as FP16 bits;
   the CPU scorer adds 117 MB of f32 columns).
4. Port punctuation and casing only after the recognizer is measured.
5. Confirm redistribution terms before any catalog or download integration.
