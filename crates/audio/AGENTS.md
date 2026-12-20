# turbospark-audio

Unified portable audio crate: DSP primitives (waveform, WAV I/O, resampling, FFT, STFT, mel frontends), neural tensor ops, and audio models organized by role (`music/`, `stt/`, `tts/`, `vad/`, `sts/`, `codec/`, `lid/`).

## Read first

- [Detailed module guide](../../.claude/docs/modules/audio.md)
- [Audio layer scope and provenance](../../docs/AUDIO.md)
- [Audio family inventory and model catalog](MODELS.md)
- [Root audio documentation](../../docs/audio/README.md)
- [Testing rules](../../docs/TESTING.md)

## Audio layer ownership

| Layer | Owns |
|---|---|
| `crates/audio` | Portable PCM, containers, DSP frontends, neural tensor ops, and model implementations organized by role (`music`, `stt`, `tts`, `vad`, `sts`, `codec`, `lid`) |
| [Runtime](../runtime/AGENTS.md) | Sessions, state, device execution, Metal offload, and family integration |
| [Catalog](../catalog/AGENTS.md) | Pinned profile metadata, probes, and local installation validation |
| [FFI](../ffi/AGENTS.md) and [Swift](../../swift/AGENTS.md) | Qualified C ABI capabilities and native wrappers |

## Organization by Role

All models and model families reside under their respective role directories:
- `src/music/<family>/`: Music generation (e.g. `ace_flash`, `ace_step15`, `minimax_music3`)
- `src/stt/<family>/`: Speech-to-text (e.g. `canary`, `fireredasr2`, `fun_asr_nano`, `glmasr`, `embeddinggemma2` (experiment), `granite_speech`, `granite_speech5_ctc`, `higgs_audio_3`, `mega_asr`, `mms`, `moonshine`, `moss_transcribe_diarize`, `multitalker_asr`, `nemotron_asr`, `parakeet`, `phonon`, `qwen3_asr`, `qwen3_forced_aligner`, `sensevoice`, `whisper`)
- `src/tts/<family>/`: Text-to-speech (e.g. `arktts`, `bailingmm`, `bark`, `breeze_tts`, `chatterbox`, `chatterbox_turbo`, `confucius4`, `dia`, `dramabox`, `echo_tts`, `fish_drama3`, `fish_qwen3_omni`, `higgs_audio`, `higgs_audio_v3`, `indextts`, `irodori_tts`, `kitten_tts`, `kokoro`, `kugelaudio`, `llama`, `longcat_audiodit`, `megatts3`, `melotts`, `moss_tts`, `moss_tts_nano`, `omnivoice`, `outetts`, `pocket_tts`, `qwen3`, `rumik_oss`, `sesame`, `soprano`, `spark`, `tada`, `underdog_woof`, `vibevoice`, `voxcpm`, `voxcpm2`, `voxtral_tts`, `zonos2`)
- `src/vad/<family>/`: Voice activity detection and diarization (e.g. `silero_vad`, `sortformer`, `nemotron_diarization`)
- `src/sts/<family>/`: Speech-to-speech and enhancement (e.g. `deepfilternet`, `dialogue_sidon`, `mel_roformer`, `mossformer2_se`, `sam_audio`, `voice_isolator`)
- `src/codec/<family>/`: Neural audio codecs and vocoders (e.g. `bigvgan`, `dacvae`, `descript`, `ecapa_tdnn`, `encodec`, `fish_s1_dac`, `higgs_audio`, `mimi`, `mimo_audio_tokenizer`, `moss_audio_tokenizer`, `nemotron_voicechat`, `s3`, `snac`, `spark_bicodec`, `stepaudio2`, `vocos`, `wavvae`)
- `src/lid/`: Spoken language identification (target families `ecapa_tdnn`, `wav2vec2_lid` are planned; no family directories yet, see `lid/README.md`)

Every model family directory contains its implementation code, configuration, weight loader, and a comprehensive markdown document (`README.md`) detailing:
1. Overview & model description
2. URLs (HuggingFace checkpoints, upstream papers, reference code)
3. Benchmarks, quality metrics, latency, and verified stages
4. Model architecture specifications (parameters, sample rate, filter dimensions, quantization support)

## Model implementation and porting rules

- The normative reference is mlx-audio 0.5.7 at
  [`e1b19b9054bf163f5d812221a54fcc346f1890e9`](https://github.com/Blaizzy/mlx-audio/tree/e1b19b9054bf163f5d812221a54fcc346f1890e9/mlx_audio).
  Compare against this snapshot, not a floating branch. Fix disagreements
  or document the reason for a divergence in the family README.
- Verify the local clone at `../mlx-audio` matches the reference commit.
  Each model header names its reference file and commit.
- Keep this crate buildable off macOS. Plain f32 arithmetic, no Metal, no
  macOS APIs. Metal offload is a later runtime optimization.
- All tensors are row-major f32 slices. Linear weights load in the HF
  `[out, in]` layout; helpers convert the exceptions at load time, not in
  the kernels.
- MLX-quantized checkpoints are the norm. `quant.rs` dequantizes groupwise
  affine tensors (2/3/4/5/6/8-bit) and rowwise-symmetric int8 rows (the
  OmniVoice conversion). A model module must refuse a quant scheme
  it has not verified rather than silently mis-decode.
- Every model module ships op-level parity tests against golden tensors
  produced by the pinned Python reference, plus an end-to-end run for
  checkpoints small enough to install locally.
- Record regeneration commands, digests, and evidence locations per family.
  Keep regeneration separate from tests. Tests must not download assets.
- `stt/embeddinggemma2` is not an mlx-audio family. It is pinned to Haku's
  eg2demo v5 assets instead, and its encoder, reader, and scorer are Core ML
  programs run by `turbospark-runtime` (`coreml::embeddinggemma2_ctc`). This
  crate keeps only the portable half behind `AcousticBackend` and
  `BlockShortlister`. Read [the writeup](../../docs/EMBEDDINGGEMMA2_WORD_CTC.md)
  before changing it. The assets are not cleared for redistribution: never
  commit them, and point tests at them with `TURBOSPARK_EG2_ASSET_DIR`.
- Record implementation, fixture parity, checkpoint parity, task quality,
  runtime, catalog, FFI, and Swift gates separately. Preserve historical
  reports and their limitations in the task list and public inventory.
  Compilation and parity alone do not establish quality or device performance.
- `sts/voice_isolator` is not an mlx-audio family: its normative reference
  is the pinned inworld-ai/voice-isolator checkout named in its README.
  Device offload goes through optional `ComputeBackend` hooks
  (`selective_scan` defaults to unsupported), so the host path stays the
  portable reference and a device failure falls back to it. Its Core ML
  streaming step is a runtime concern (`StreamStep`, `COREML.md`).
- Text frontends (G2P, phonemizers) are part of the model module that needs
  them. They follow the reference implementation's behavior, including its
  fallbacks, and pin their behavior with tests.
- Composite TTS architectures compose shared neural codecs instead of private
  copies, e.g. `confucius4` over `bigvgan`, `dia` over `descript` DAC,
  `echo_tts` and `fish_drama3` over `fish_s1_dac`, `omnivoice` over
  `higgs_audio`, `megatts3` over `wavvae`, `chatterbox` over `s3`, and
  `bark` over `encodec`.
- OmniVoice voice cloning takes the reference transcript as an optional
  input and has no ASR fallback for the reference (the port follows
  mlx-audio; upstream transcribes the reference itself when none is given):
  `combine_text` prepends the transcript to the script, and `None` leaves
  the reference audio with no words. A transcript that no longer matches
  the reference audio is spoken in place of the script, so a stale
  transcript is far worse than none. The `omnivoice_reference_transcript`
  A/B gate in the runtime crate measures the difference; the family README
  records it.
- Zero-shot voice cloning (MegaTTS3): caller must acknowledge consent up
  front (`consent = true`) due to unverified community WavVAE encoder
  provenance. Diffusion steps default to 16 (Balanced; Fast=8, Best=32). Metal
  runs by default on macOS, with portable CPU fallback only under explicit
  opt-in.

## Numeric contracts and signal processing rules

- Keep audio CPU implementations independent of Metal, MLX, and macOS APIs. Verify portable target compilation (`cargo check --target x86_64-unknown-linux-gnu -p turbospark-audio`).
- Waveforms are interleaved f32 (`samples[frame * channels + channel]`). Planar forms exist only inside `conversion`.
- Preserve FFT unscaled forward and 1/(n/2) inverse conventions.
- Slaney area normalization uses `2 / (upper_hz - lower_hz)`, never a mel-coordinate width.
- Whisper drops the final centered STFT frame before computing global log-mel peak and clamp.
- NeMo mel frontends maintain separate contracts: Parakeet uses constant signal padding and feature normalization; Nemotron uses reflect padding with no normalization.
- Numeric contracts (eps values, clamps, normalization order) are load-bearing. Change them only with new evidence from the reference.
- Unsupported geometry or corrupt checkpoints return descriptive `AudioError` or `SpeechError` variants.

## Verification

```sh
cargo test -p turbospark-audio
cargo check --target x86_64-unknown-linux-gnu -p turbospark-audio
cargo fmt -p turbospark-audio --check
cargo clippy -p turbospark-audio --tests
```
