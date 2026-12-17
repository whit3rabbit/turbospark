# Deviations from the reference

Each entry is a place where the port does not reproduce the reference
bit for bit, and why that is accepted.

## VAE

- Weight-norm fold: the port folds `g * v / ||v||` once at load
  (`WnFold::Div`, as the DAC family does). PyTorch computes
  `v * (g / ||v||)` on every call. The two differ by rounding only;
  measured parity is in `README.md`.
- Snake: `exp(alpha)` and `1 / (exp(beta) + 1e-9)` are precomputed at
  load instead of per call. Same f32 operations, same order.
- Posterior sampling takes caller-supplied standard-normal noise.
  Upstream draws it with torch `randn` inside `latent_dist.sample()`.
  Tests replay recorded noise; the runtime will own its RNG.
- Decode tiling follows upstream's overlap-discard rule; the window is a
  caller choice (upstream picks it per device). At 512 / 64 it is
  bit-identical to untiled on the real checkpoint. The restyle encode
  uses upstream's windows, fixed at 30 s with 2 s overlap (upstream drops
  to 15 s on GPUs of 8 GB or less, and its MLX path chunks differently).
- Device path: transposed convs run as `stride` kernel-2 phase convs.
  Same products as the direct form, different summation order.

## Condition encoder and DiT

- One request, no padding. The reference sorts packed sequences by mask
  and builds padding masks; with every mask set that is a plain concat
  `[lyric, timbre, text]`, which is what the port does. Padded or
  batched inputs are not supported.
- One reference clip, so one timbre token. Upstream's multi-reference
  unpack (one-hot matmul) is not ported.
- RoPE tables follow HF default (`1 / theta^(2i/d)` in f32), not the
  crate's `ops::rope_tables` (`theta^(-2i/d)`); the two differ by
  rounding only, and HF's form is the reference.
- Window masks use `f32::MIN`, as the reference's `finfo.min`; a window
  that covers the whole sequence builds no mask (identical result).
- `proj_in` / `proj_out` (kernel = stride = patch) run as linears over
  reordered weights. Same products, different summation order.
- The condition embedder runs once per request instead of per step
  (same values; upstream also caches cross-attention K/V per step).
- `time_embed_r` gets the literal `0.0`: the sampler always passes
  `timestep_r = t`, and `t - t` is `+0.0` for finite `t`.

## Text encoder and prompts

- `TextEncoder` refuses over-length ids; `PromptTokenizer` truncates as
  upstream does (and reports it), so the pipeline never hits the refusal.
- `extract_caption` hand-ports upstream's caption regex (no regex crate).

## Pipeline

- Initial noise: SplitMix64 plus Box-Muller, not torch's generator.
  Parity gates replay the reference draw.
- DCW ports the Haar basis only (upstream's default); other PyWavelets
  bases are not supported. The transform is written per pair instead of
  as a filter bank (same products, rounding-level differences).
- One request, no batching, no LM planner, no reference audio yet.
- Restyle: the VAE posterior draw comes from the request seed through our
  generator (upstream draws it from torch's global generator, unseeded by
  the request).
- Restyle sources under 128 latent frames (5.12 s) are refused; upstream
  pads them with silence, so its output is longer than the source.
- Source resampling agrees with torchaudio's `Resample` within 1.1e-5
  (it rounds kernel phase offsets through f32; the shared resampler does
  not).
- `cover_strength` defaults to 0.5; upstream's API default is 1.0.
- Variation (upstream `retake_variance`): the second draw comes from our
  generator, and the variation seed is required. Upstream draws a random
  one when `retake_seed` is empty; the app draws it instead and saves it
  with the take, so Run again repeats the variation.
- Repaint: only upstream's "balanced" strength mode; "aggressive" (no
  waveform splice) is not exposed. A start before 0 (a left extend) and a
  start past the source end are refused; upstream left-pads and
  right-pads for them. A repaint takes no cover strengths. Its VAE
  posterior draw comes from the request seed, as for a restyle.

## Guidance (SFT and base DiTs)

- Only upstream's default guided path is ported: APG with the Euler ODE.
  ADG, Heun, the SDE sampler, velocity norm clamping and velocity EMA are
  not, and a request cannot select them.
- The null-condition forward runs as a second call, not a batch of two,
  and is skipped at steps outside the guidance interval (upstream runs the
  batch every step and drops the null row). The guided velocity is the
  same; skipped steps leave the momentum untouched, as upstream does.
- APG norms accumulate in f64 and are cast to f32 before the clip factor;
  the projection runs in f64 as upstream's does. Worst difference on the
  fixtures 1.7e-7.
- Unset steps default to 32 for both DiTs; upstream's UI presets use 50 for
  SFT and 32 for base. The app sends its own per-model default.
- The base DiT's extract, lego and complete tasks and the flow-edit
  sampler are not ported.

## Planner (5 Hz LM)

- Only the codes phase is ported. Upstream's metadata phase (the LM
  filling in bpm, key, meter, duration and language under a constrained
  decoder) is not: a request's unset values stay out of the think block,
  so they are left to the DiT rather than written by the LM.
- Draws come from the repository's SplitMix64 generator seeded by the
  request's seed, not torch's generator, so a seed does not reproduce an
  upstream take. The gates compare logits teacher-forced on upstream's own
  codes and then feed those codes to the DiT.
- The conditional and unconditional rows keep separate KV caches instead
  of upstream's left-padded batch of two. Each row sees the same tokens at
  the same positions, so the logits are the same (2e-6 on the gate).
- The top-p cut accumulates sorted softmax in f64 while torch uses f32.
  Near the 0.9 crossing the two can keep a different token or two; the
  probability mass of those edge tokens was at most 4.5e-5 over 48 steps.
- The planner runs on the host in f32, not on Metal and not in BF16.
- Upstream's repetition penalty and top-k are off in its UI defaults and
  are not ported; a request cannot set the planner's temperature, CFG or
  top-p (fixed at upstream's 0.85, 2.0 and 0.9).

## LoRA

- Upstream takes a PEFT folder or a LoKr adapter; only plain PEFT LoRA is
  ported. Upstream also accepts PEFT features this port refuses (DoRA,
  rank and alpha patterns, extra trained modules); PEFT would run them,
  this port refuses them rather than running something different.
- Upstream does not check which DiT an adapter was trained on; this port
  refuses an adapter whose `base_model_name_or_path` names a turbo DiT on
  SFT or base, or the other way round (as ACE-Music's `lora.py` does).
- The factors run in f32. Upstream casts the PEFT-wrapped decoder to the
  model dtype (bf16 on its GPU paths), so its LoRA branch rounds to bf16;
  ours does not.
- One adapter per session. Upstream can hold several named adapters and
  switch between them; here a new adapter reopens the session.

## XL DiTs

- The XL checkpoints store every tensor in f32 (19.95 GB). This port rounds
  each one to bf16 at load (round to nearest even, NaN kept, overflow to
  infinity, as torch's `.to(torch.bfloat16)` does) and keeps the rounded
  values in f32 on the CPU path. Upstream runs them as stored on CPU and in
  the dtype its handler picks on a GPU. The references round the model's
  parameters the same way, so the gates measure the port, not the rounding.
- The reference modeling code is the checkpoint's own file at the pinned
  revision (`modeling_acestep_v15_xl_turbo.py` or `..._xl_base.py`, as its
  `auto_map` names), plus upstream's `acestep/models/xl_turbo` copy for the
  DCW sampler. The git copy adds DCW, retake, flow-edit and an
  `infer_steps` schedule (at most 20 steps); the references use none of
  these but DCW, and only in the DCW reference.
- `auto_map` and `encoder_hidden_size` must agree (an `_xl_` module exactly
  when the key is present), and a tensor name found in two shards is
  refused; upstream's loader would take either.
- An adapter whose base model names an XL DiT is refused on the 2B DiT and
  the other way round; upstream does not check.

## Tokenizer and cover

- Single-quantizer FSQ only (`fsq_input_num_quantizers = 1`, the shipped
  config); other counts are refused at load. The residual loop's divide
  by `L^0 = 1.0` is skipped (exact).
- The 5-frame pad comes from the head of the silence latent, as the
  reference does; its attention mask is computed upstream but never
  reaches the tokenizer, so it is not ported.
- Cover sampling switches condition at `int(steps * strength)`; with
  strength 1.0 the fallback is never built, matching the reference.
