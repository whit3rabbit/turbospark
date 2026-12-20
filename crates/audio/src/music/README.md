# Music Generation Models

This directory contains neural music and audio generation model families.

The [central inventory](../../MODELS.md#music) tracks upstream source families, checkpoint profiles, and verification status.

## Model Families

- **[ACE-Step 1.5 (`ace_step15`)](ace_step15/README.md)**: Flow-matching DiT over 25 Hz Oobleck VAE latents, 48 kHz stereo, with a Qwen3 text encoder.
- **[ACE Music V1 Flash (`ace_flash`)](ace_flash/README.md)**: Language model rules, diffusion transformer and audio decoder. By [ACE Music](https://acemusic.ai).
- **[MiniMax Music 3 (`minimax_music3`)](minimax_music3/README.md)**: Hierarchical autoregressive music generation with a flow-matching Diffusion Transformer (DiT) latent decoder and a 44.1 kHz stereo vocoder.

## Scope

Each model family owns its directory containing:
- Model architecture and sampling routines
- Configuration and weight loaders
- Family `README.md` documenting upstream references, URLs, benchmarks, and model parameters
- Parity tests against golden reference tensors
