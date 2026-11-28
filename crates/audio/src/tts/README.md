# Text-to-Speech (TTS) Models

This directory contains Text-to-Speech (TTS) synthesis model implementations organized by model family.

The [central inventory](../../MODELS.md#tts) tracks upstream source families, checkpoint profiles, and verification status.

## Model Families

- **[ArkTTS](arktts/README.md)**: Audio8 TTS preview, a DualAR transformer (slow semantic stack, fast residual-codebook stack) with a bundled 44.1 kHz codec.
- **[BailingMM](bailingmm/README.md)**: Ant Group multimodal speech language model for streaming speech synthesis.
- **[Bark](bark/README.md)**: Three-stage GPT (semantic, coarse, fine) decoded through EnCodec.
- **[Breeze-TTS](breeze_tts/README.md)**: MediaTek Research Mandarin and English autoregressive speech synthesis model.
- **[Chatterbox](chatterbox/README.md)**: Voice-clone TTS with a T3 llama token generator and an S3Gen flow-matching decoder with an NSF-iSTFT vocoder.
- **[Chatterbox Turbo](chatterbox_turbo/README.md)**: Distilled Chatterbox with a GPT-2 T3 (no classifier-free guidance) and a two-step meanflow S3Gen.
- **[Confucius4](confucius4/README.md)**: Multilingual zero-shot voice cloning over a w2v-BERT semantic encoder, GPT-2 text-to-semantic decoder, DiT flow-matching estimator, and BigVGAN vocoder.
- **[Dia](dia/README.md)**: Nari Labs 1.6B two-stack sequence-to-sequence dialogue TTS.
- **[DramaBox](dramabox/README.md)**: LTX-2.3 audio-only DiT with flow matching over patchified mel latents.
- **[Echo-TTS](echo_tts/README.md)**: Flow-matching diffusion transformer over Fish S1 DAC latents with independent text and speaker guidance.
- **[Fish Drama 3](fish_drama3/README.md)**: Fish Audio Drama 3, a 35B Qwen3.5-MoE text backbone paired with a Fish S1 DAC audio tower.
- **[Fish Qwen3 Omni](fish_qwen3_omni/README.md)**: Fish Speech DualAR transformer over the Fish S1 DAC codec.
- **[Higgs Audio](higgs_audio/README.md)**: Discrete audio tokenizer acoustic generator with streaming RVQ heads.
- **[Higgs Audio v3](higgs_audio_v3/README.md)**: Next-generation Higgs Audio architecture with improved prosody modeling.
- **[Index-TTS](indextts/README.md)**: Bilibili zero-shot voice cloning autoregressive text-to-speech model.
- **[Irodori TTS](irodori_tts/README.md)**: Japanese rectified-flow DiT over continuous DACVAE latents at 48 kHz.
- **[KittenTTS](kitten_tts/README.md)**: Lightweight StyleTTS 2 architecture with an ALBERT text encoder and iSTFTNet vocoder.
- **[Kokoro (82M)](kokoro/README.md)**: 82-million parameter StyleTTS 2 architecture with PLBert text encoder, AdaLayerNorm duration/prosody predictors, and high-fidelity 24 kHz iSTFTNet vocoder.
- **[KugelAudio](kugelaudio/README.md)**: Hybrid autoregressive Qwen2.5 backbone with VibeVoice diffusion head under SDE-DPM-Solver++.
- **[Llama-TTS](llama/README.md)**: Llama-based autoregressive acoustic model paired with SNAC neural codec.
- **[LongCat-AudioDiT](longcat_audiodit/README.md)**: Conditional flow matching in a 24 kHz latent space with a frozen UMT5 text encoder.
- **[MegaTTS3](megatts3/README.md)**: ByteDance zero-shot voice-cloning TTS (latent diffusion transformer over WavVAE latents); staged port, the whole pipeline is ported (`MegaTts3`) and gated against the reference on real weights.
- **[MeloTTS](melotts/README.md)**: VITS2 transformer flow with BERT prosody features and a HiFi-GAN vocoder.
- **[MOSS-TTS](moss_tts/README.md)**: OpenLMLab dual-stream speech synthesis model with delay-pattern AR backbone over MOSS audio tokens.
- **[MOSS-TTS Nano](moss_tts_nano/README.md)**: Compact low-latency MOSS-TTS variant optimized for on-device inference.
- **[OmniVoice](omnivoice/README.md)**: Zero-shot multilingual TTS over a bidirectional Qwen3 backbone with iterative masked-diffusion decoding of HiggsAudioV2 codebooks.
- **[OuteTTS](outetts/README.md)**: Autoregressive transformer modeling audio tokens with WavTokenizer and prompt conditioning.
- **[Pocket TTS](pocket_tts/README.md)**: Kyutai flow language model over continuous Mimi latents.
- **[Qwen3-TTS](qwen3/README.md)**: Alibaba Qwen3 speech synthesis model integrating 12 Hz discrete audio tokens.
- **[Rumik-OSS](rumik_oss/README.md)**: Open-source speech synthesis model utilizing causal masked prediction.
- **[Sesame (CSM / MisoTTS)](sesame/README.md)**: Continuous speech model with Multi-codebook interleaved streaming architecture.
- **[Soprano](soprano/README.md)**: Fast multi-speaker acoustic model with explicit pitch and energy predictors.
- **[Spark-TTS](spark/README.md)**: Unified voice cloning and generation architecture with single-codebook BiCodec tokens.
- **[TADA](tada/README.md)**: Text-Audio Dual Alignment TTS driven by a Llama backbone over summed token and acoustic embeddings.
- **[Underdog Woof](underdog_woof/README.md)**: Small English TTS with two fixed voices.
- **[VibeVoice](vibevoice/README.md)**: Streaming TTS over a split Qwen2 decoder with a diffusion head.
- **[VoxCPM](voxcpm/README.md)**: Tokenizer-free TTS over four MiniCPM backbones (1.5 release).
- **[VoxCPM2](voxcpm2/README.md)**: The 2B, 48 kHz VoxCPM successor sharing its MiniCPM backbone and flow solver.
- **[Voxtral TTS](voxtral_tts/README.md)**: Mistral-geometry LM backbone over the shared lm engine.
- **[Zonos-v0.2](zonos2/README.md)**: Zyphra autoregressive acoustic model operating over 9-codebook DAC neural codec tokens.

## Scope

Each model family owns its directory containing:
- Text normalization and phoneme intake interfaces
- Acoustic, prosody, and duration models
- Neural vocoder synthesis pipelines
- Family `README.md` documenting upstream references, URLs, benchmarks, and model parameters
