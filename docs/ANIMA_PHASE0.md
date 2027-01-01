# Anima Turbo: evidence before and during the port

What was measured to decide whether to add
[Anima](https://huggingface.co/circlestone-labs/Anima) to the app, and how the
Swift port was checked against its reference. The shipped behavior and timings
are in [ANIMA.md](ANIMA.md).

Reference: mflux 0.25.0 with mlx 0.32.5 in a scratch environment, weights
`mflux-community/anima-turbo-mflux-q8` at
`02978337f7bd0b32d5e0ce6c189b79300fe81ff2` (Turbo v1.1). Machine: M4 Max,
36 GB.

## Why no conversion was needed

- MLX exports already exist at q4, q8 and bf16. mflux is MIT licensed.
- Anima Base needs about 30 steps with guidance, so 60 transformer passes.
  The official Turbo checkpoint needs 8 to 12 passes without guidance. That is
  the main speedup, and no kernel work comes close to it.

## Steps and samplers

Six prompts (portrait, two people, action pose, scenery, written text,
painting) at two seeds, 1024 x 1024, with `euler` at 8, 10 and 12 steps and
`er_sde` at 8 and 10. One person compared contact sheets by eye. This is a
screening check, not a quality benchmark.

- 8 steps was not clearly worse than 10 or 12 for either sampler in any pair.
  Hands, faces, the written "HELLO" and layout held up. Small details such as
  clothing and hair change with the step count.
- `euler` drew a fake signature in the lower left corner in 3 of 12 images
  at 8 steps, `er_sde` in none. The sample is too small for a rate.
- Following the prompt was mixed. `er_sde` left the shop owner out of one
  painting and put the glasses on the wrong person in one cafe scene, at 8 and
  10 steps. `euler` handled both, but showed the owner from behind, without reading
  to the cats, in the other painting.
- Both samplers cost one pass per step.

Decision: 8 steps. The sampler is `er_sde` because it is the model card's
default, not because it won this comparison. `euler` stays in the package, and
`AnimaMLXBenchmark --sampler euler` selects it.

## Parity of the Swift port

Run on the real weights with
`swift/TurboSparkApp/Vendor/Anima/Tests/AnimaTests/AnimaParityTests.swift`.
Errors are relative L2.

| Stage | Result |
| --- | --- |
| Token ids, both tokenizers, 4 prompts | identical |
| Prompt weights | identical |
| Text encoder output | 1e-6 to 2e-6 |
| Adapter context | 9e-5 |
| Starting noise | identical |
| One transformer pass, float32, 640 x 512 and 1024 x 1024 | 6.7e-6, 3.2e-6 |
| 8 `euler` steps, float32 | 8.6e-4 |
| 8 `er_sde` steps, float32 | 6.3e-4 |
| VAE decode, float32 | 116.5 dB PSNR |
| VAE decode, bfloat16 (shipped) | 46.4 dB PSNR |

### bfloat16 is not a parity target

The first version of the gate compared bfloat16 output with bfloat16 output and
failed (1.7 and 4.5 percent on one pass, 17 and 39 percent on the final
latent). The cause is rounding, not the port:

- mflux's own bfloat16 pass differs from its float32 pass by 3.0 percent at
  640 x 512 and 1.9 percent at 1024 x 1024.
- mflux moves by 1.2 to 1.7 percent between compiled and uncompiled runs of the
  same bfloat16 math.
- Over 8 steps its bfloat16 latent ends 35 percent (`euler`) or 44 percent
  (`er_sde`) away from its float32 latent.

So the gate compares float32 with float32, and separately requires the port's
bfloat16 drift to stay within 1.5 times the reference's. It measures 4.3 and
2.5 percent. A same-seed image therefore matches mflux in style and layout,
not pixel for pixel.

### Recreating the references

`ANIMA_TEST_REFERENCE` names a safetensors file, and
`reference_f32_v2.safetensors` must sit beside it. Neither is in the
repository. They hold, from fixed seed 42:

- `{tags,weighted,natural,empty}.{qwen_ids,t5_ids,hidden,context}` and
  `weighted.t5_weights` for the prompts in the test file
- `{small,full}.{noise,velocity}` with velocity at sigma 0.75, plus
  `small.euler.latent`, `small.pixels` and `sigmas.8`
- in the float32 file, `{small,full}.velocity_f32` and
  `small.{euler,er_sde}.latent_f32`

`small` is 640 x 512 and `full` is 1024 x 1024.

## The 2D decoder

A single image reaches only the last temporal tap of each causal 3D kernel. The
other taps see zero padding. Using that one tap as a 2D kernel is exact, checked
against a real `conv3d` in `AnimaUnitTests` and by the 116.5 dB decode above.

At 640 x 512, measured once in Python on a busy machine: peak memory fell from
11.3 GiB (reference) to 7.3 GiB in float32 and 5.5 GiB in bfloat16.
