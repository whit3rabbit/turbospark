# ACE Music v1 Flash: what it took, and its license

Status: shipped as the catalog model `ace-music-v1-flash-4bit`, in the app's
Music page, `turbospark-music` and music sessions
([surfaces](music.md#ace-music-v1-flash-ace_flash)). The language model, the DiT
and the audio decoder match upstream's MLX code on the released weights
([port and parity](../../crates/audio/src/music/ace_flash/README.md)). There is
no drafter, and a song plays only once it is finished.
This page records what the port took and what the weights license asks. Sources: the code repository
[ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
at `5ea44b70` (Apache 2.0), its `docs/HOW_IT_WORKS.md`, and the weights
license at `hf://models/ACE-Music/ACE-Music-V1-Flash/LICENSE` as read on
2026-12-15. The port is pinned to `7b525551`, which does not change the MLX
DiT, decoder or sampler. Numbers below are upstream's, not measured here.

## What upstream ships

The upstream Rust (`src/crates/acemusic`, `src/desktop/src-tauri`) is a host
only: HTTP, queue, song library and the Tauri shell. Inference runs in a
Python executor (MLX or PyTorch) or a C++ ggml port. None of the Rust is an
engine we could reuse; the model has to be ported.

Three models run in sequence:

1. **Language model.** Qwen3.5-2B-Base (gated-delta and attention hybrid)
   turned into a looped transformer: 8 prelude layers, 8 recurrent-block
   layers run 1 to 3 times (24, 32 or 40 layer evaluations per token, each
   pass with its own attention and recurrent state, shared weights plus
   added loop weights), and 8 coda layers. The vocabulary is extended with
   music tokens. It writes a plan, an optional ABC score, then music tokens
   at 25 per second.
2. **DiT.** A 2B flow-matching diffusion transformer turns the tokens, the
   description and the lyrics into a 128-channel latent at 25 frames per
   second: 16 midpoint intervals, so 32 model evaluations per window
   (upstream's own docs say 16).
3. **Decoder.** A convolutional decoder predicts a spectrum, and an inverse
   STFT makes 48 kHz stereo.

Streaming: the first window renders once 256 token frames exist (10.24 s).
Later windows add 512 frames and repeat up to 256, for at most 768 (30.72 s). A small
drafter, DSpark, proposes several music tokens from the LM's hidden state
and the LM verifies them in one pass (upstream reports 81 to 166 tokens/s
on an M5 Max, C++ backend).

## What the port could reuse

Written before the port, and kept as its record.

| Need | Existing piece | Gap |
|---|---|---|
| GDN and attention layers | `ModelFamily::QwenGdnDense`, `crates/gpu/src/gdn.rs` | The loop: re-entering 8 layers with separate state per pass |
| Hidden-state capture for a drafter | `crates/runtime/src/hidden_trunk.rs` | A sampled block drafter (ours verify greedy or KL-bounded drafts) |
| Draft verification | `dflash_tree.rs`, `draft_lattice.rs` | Sampled rejection that keeps the LM's distribution exactly |
| Device ops for a music DiT | Music 3 device ops (`crates/audio/src/music/minimax_music3`) | Masked non-causal attention, the two text towers, the refiner |
| iSTFT | `crates/audio/src/stft.rs` | The Snake-conv spectrum decoder |

New work, in risk order: the loop family (its own `ArchConfig.family` and
persisted string, never inferred from tensor names, traced through
model-io, runtime, FFI, Swift, catalog, CLI and server per the root
safety rules), the ranged music-token head, the repetition penalty applied
as `penalty^count`, the DiT and decoder, then the drafter.

## Phases

Phases 0 to 2, the language model of phase 3 and phase 5 are done. Streaming
windows while the language model still writes is not, nor is phase 4.

0. Pins: weights revision, per-file SHA-256, license decision recorded.
1. PyTorch CPU oracles writing `.npy` goldens: LM logits for N steps at
   each loop depth, one DiT window, decoder output.
2. Decoder, then DiT, on whole songs from replayed tokens, with parity.
3. LM without a drafter, then streaming windows with the 256-frame
   recompute.
4. DSpark. It has no CPU oracle upstream, so its gate is distributional
   (token histograms against plain sampling), not bitwise.
5. App: the Music page model choice, memory admission rows (estimates until
   measured), and the attribution the license requires.

## Risks

- Upstream backends disagree on the loop's initial recurrent state; the
  oracle must name which backend it follows.
- A wrong family yields fluent, wrong music. Family dispatch is the main
  correctness hazard, as for text models.

## License obligations (weights)

The code is Apache 2.0. The weights are under the "ACE Music v1 Flash
Community License Agreement" (TimeDomain, Inc.). What it requires of
TurboSpark, and where that is met:

- **Section 3, attribution link.** Any product that uses the weights and is
  offered to others must show the text "ACE Music" linked to
  https://acemusic.ai on the screen where users create or play music (or a
  header, footer or sidebar that stays visible there), on the about or
  credits page, in CLI help or version output and docs, and on the main
  download page or README. It must be legible and not hover-only. Met by
  `ACEMusicAttribution` (Music page, take details, About panel),
  `turbospark-music --help`, these docs and the repository README. Removing one
  of them while Flash is offered breaks the license.
- **Section 3, distribution.** Ship the Agreement, mark modified files, and
  include a NOTICE file with the text Section 3.3 gives. TurboSpark does not
  distribute the weights: each user downloads them from Hugging Face. The
  install still keeps `LICENSE` and writes that `NOTICE`
  (`crates/catalog/src/ace_flash_install.rs`).
- **Section 4.2, revenue.** Above USD 500,000 annual revenue (with
  affiliates) a separate written license is needed after 90 days.
- **Section 4.3, music generation services.** An API, SDK, hosting service,
  "or a website or application built mainly for music generation" needs a
  separate written license at any revenue. Exempt: music generated as part
  of a product whose main purpose is something else. TurboSpark's Music page
  sits inside a general local-model app, and its server exposes
  `/v1/audio/generate`; whether either counts as a music generation service
  is a legal question. The maintainer accepted the terms on the reading that
  it is not one; no lawyer has reviewed that.
- **Section 5.2.** Users must be bound to terms at least as protective as
  Section 5 and the Acceptable Use Policy (Exhibit A), which bans imitating
  a real singer's voice without consent, among others. The catalog row carries
  these as terms (`ace_music_flash_community_license`) that the app and
  `pull-audio` require before any download.
- **Section 5.3.** No training or distilling other models on the weights or
  their outputs.
- **Section 10 and Exhibit B.** The LM derives from Qwen3.5-2B-Base (Apache
  2.0); its notices travel with the files.

The maintainer chose to accept these terms and ship Flash behind them.
