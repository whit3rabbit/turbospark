# Gemma 4 31B Persona-Voice: integration note

Phase 0 fact-finding for `ego-ai/Gemma-4-31B-Persona-Voice`, read off the
published headers and configs on 2026-12-11. **No weights were downloaded and
nothing was run.** Every number below is from a header read or a published
file; every turbospark claim is from a file in this repository, cited by
`path:line`.

This is a **new checkpoint of the existing `gemma4` family**, not a new
family. It is a fine-tune of `google/gemma-4-31B-it` for short spoken phone-call
replies, published by the same authors as
[open-cascade](https://github.com/egotv/open-cascade), the engine that wraps
it in LiveKit + Parakeet + Breeze TTS 2.

**Status update (2026-12-12): the `rope_freqs.weight` blocker below is
fixed.** Gemma 4's `rope_freqs.weight` now maps to `ZeroTailRopeFreqs` and is
checked by value in `crates/repack/src/gguf_checkpoint/rope_freqs.rs`
(optional for Gemma 4, required for LFM3). The ignored network test
`real_gemma4_rope_freqs_are_the_zero_tail_encoding`
(`crates/repack/tests/gguf_checkpoint_network.rs`) reads the real vector off
the 26B-A4B Q8_0 and this 31B Q4_K_M file and both pass. The full 26B
network install was NOT re-run, and the other items under
[What still has to be true](#what-still-has-to-be-true-before-this-checkpoint-runs)
(dense 31B baseline, mixed per-layer quant types, memory) are still open.
The sections below are the Phase 0 record as written.

## The short version

- **The GGUF install is refused today, for a reason that has nothing to do
  with this checkpoint's shape.** The file ships `rope_freqs.weight`, and the
  GGUF name table refuses that name for every family except Llama and LFM3
  (`crates/repack/src/gguf_names/mod.rs:296-300`). **The shipped `gemma4-gguf`
  and `gemma4-iq3` rows hit the same refusal**: their 26B file carries the
  same tensor, and that install last succeeded on 2026-08-08, two days before
  the refusal landed on 2026-08-10 (`d715cf0e`). This is a **live regression
  in the Gemma 4 GGUF path**, and fixing it is a prerequisite for this
  checkpoint, not a piece of this checkpoint's work.
- **The refusal is wrong for Gemma 4.** The tensor's bytes are **64 x exactly
  1.0 then 192 x 1.0000000150474662e+30** - llama.cpp's zero-tail
  partial-rotary encoding, not learned per-dimension scaling. That is exactly
  the pattern `crates/repack/src/gguf_checkpoint/rope_freqs.rs:143` already
  verifies for LFM3, and the 26B file has the identical 64/192 pattern.
- The model is **DENSE Gemma 4**, not MoE. `enable_moe_block: false`,
  `num_experts: null`. This is the shape turbospark has never run: the only
  dense Gemma 4 row is `humanizer-12b`, and it arrived by **MLX**, not GGUF.
- The GGUF is otherwise **structurally close to the `gemma4-gguf` row
  turbospark already ships** (26B-A4B, Q8_0), but wider and taller: 60
  layers against 30, hidden 5376 against 2816, 32 heads against 16.
- **The per-layer missing `v_proj` is NOT a problem.** `attention_k_eq_v` is
  `true`, and this GGUF omits `attn_v` on exactly the 10 full-attention
  layers, which is what the reference does
  (`modeling_gemma4.py:1172`). turbospark's Gemma 4 flow already binds K as V
  on full layers (`crates/runtime/src/families/gemma4/attn.rs:104`) and reads
  the real `v_proj` on sliding layers, so the shape is already handled. See
  [The v_proj question](#the-v_proj-question-not-a-blocker) below.
- The **voice half of the stack already exists in turbospark** and is better
  than open-cascade's: Parakeet Unified (streaming STT) and Breeze TTS 2 are
  both there. open-cascade's contribution is the **prompting and turn-taking
  discipline**, not the models. See [The voice half](#the-voice-half) below.

## Witnesses

| what | where | how it was read |
| --- | --- | --- |
| GGUF | `ego-ai/Gemma-4-31B-Persona-Voice-GGUF` @ `9791d4282fa7ccd5ef5b24818fbcf7b20f8c50e2` | header + tensor info, 16 MB range read |
| BF16 safetensors | `ego-ai/Gemma-4-31B-Persona-Voice` | `config.json`, `generation_config.json`, `tokenizer.json`, shard headers |
| Engine | `github.com/egotv/open-cascade` @ `main` | `README.md`, `agent.py`, `kit/helpers.py`, `kit/speech.md`, `.env.example` |
| Reference impl | `huggingface/transformers` `models/gemma4/modeling_gemma4.py` | read, not executed |
| llama.cpp | `ggml-org/llama.cpp` @ `305f2a1` | `src/models/gemma4.cpp`, read not built |

GGUF checksums are published at
`https://huggingface.co/ego-ai/Gemma-4-31B-Persona-Voice-GGUF/raw/main/SHA256SUMS`.
The `Q4_K_M` file is `ecc91950beaff35d7b3057dfe2b5e5d6a5e0f66bf69228b179b08bd3054619f7`,
18.7 GB.

## What the checkpoint is

### Architecture, read off the GGUF header

| key | value |
| --- | --- |
| `general.architecture` | `gemma4` |
| `gemma4.block_count` | 60 |
| `gemma4.embedding_length` | 5376 |
| `gemma4.feed_forward_length` | 21504 (the **dense** FFN width; there is no expert width) |
| `gemma4.attention.head_count` | 32 |
| `gemma4.attention.head_count_kv` | per-layer array: 16 on sliding layers, **4 on full layers** |
| `gemma4.attention.key_length` / `value_length` | 512 / 512 (full layers) |
| `gemma4.attention.key_length_swa` / `value_length_swa` | 256 / 256 (sliding layers) |
| `gemma4.attention.sliding_window` | 1024 |
| `gemma4.attention.sliding_window_pattern` | per-layer bool array, **50 true / 10 false** |
| `gemma4.rope.freq_base` / `freq_base_swa` | 1000000 / 10000 |
| `gemma4.rope.dimension_count` / `_swa` | 512 / 256 |
| `gemma4.final_logit_softcapping` | 30.0 |
| `gemma4.embedding_length_per_layer_input` | 0 |
| `tokenizer.ggml.model` | `gemma4` |

The sliding/full schedule is **5 sliding : 1 full**, the same shape as the 26B
row's 5:1, and the full layers are indices 5, 11, 17, ... 59.

### The config's fields the GGUF does not carry

From `config.json` `text_config`:

| field | value | why it matters |
| --- | --- | --- |
| `attention_k_eq_v` | `true` | **the blocker.** See below |
| `enable_moe_block` | `false` | dense; `num_experts` and `top_k_experts` are `null` |
| `final_logit_softcap` | 30.0 | matches the GGUF key |
| `tie_word_embeddings` | `true` | no `output.weight` in the GGUF either |
| `partial_rotary_factor` | 0.25, `rope_type: proportional` on full attention | the GGUF's `rope.dimension_count` is 512, the full head width, so the port must derive the **partial** width itself |
| `rms_norm_eps` | 1e-6 | matches `attention.layer_norm_rms_epsilon` |
| `hidden_activation` | `gelu_pytorch_tanh` | |
| `sliding_window` | 1024 | matches |
| `max_position_embeddings` | 262144 | matches `context_length` |
| `eos_token_id` | `[1, 106]` | `<eos>` and `<turn|>` |
| `layer_types` | 5:1 sliding/full | matches the GGUF bool array |

`generation_config.json` adds a third EOS, `50` (`<|tool_response|>`), and
sets `temperature 1.0`, `top_k 64`, `top_p 0.95`. The **model card and
open-cascade both say to use temperature 0.9 and nothing else**, and to keep
thinking **off**.

### The tensor inventory, and the three surprises

833 tensors: 60 layers of 14 (sliding) or 13 (full) suffixes, plus
`token_embd`, `output_norm`, `rope_freqs`.

```
sliding layer (e.g. blk.0)   full layer (e.g. blk.5)
  attn_q      [5376, 8192]     attn_q      [5376, 16384]
  attn_k      [5376, 4096]     attn_k      [5376, 2048]
  attn_v      [5376, 4096]     (no attn_v)
  attn_output [8192, 5376]     attn_output [16384, 5376]
  attn_q_norm [256]            attn_q_norm [512]
  attn_k_norm [256]            attn_k_norm [512]
  attn_norm, ffn_norm, post_attention_norm, post_ffw_norm  (F32 [5376] each)
  ffn_gate    [5376, 21504]    ffn_up      [5376, 21504]
  ffn_up      [5376, 21504]    ffn_down    [21504, 5376]
  ffn_down    [21504, 5376]
  layer_output_scale [1]
```

**Surprise 1: the missing `attn_v`.** `attn_v.weight` is present on the 50
sliding layers and **absent on the 10 full layers**. This is not a conversion
bug; it is the model's own structure. The reference builds `v_proj` only when
`not use_alternative_attention`, and `use_alternative_attention` is
`attention_k_eq_v and not is_sliding` (`modeling_gemma4.py:1148`, `:1172`), so
the full layers take V from K. llama.cpp agrees and makes `v_proj` optional:
`layer.wv = create_tensor(..., TENSOR_NOT_REQUIRED)` with the comment "if
v_proj is not present, use k_proj" (`src/models/gemma4.cpp:91`, and
`Vcur = model.layers[il].wv ? build_lora_mm(wv, cur) : Kcur` at `:323`).

The safetensors side confirms it from the other direction: layers 5, 11, 17,
23, 29, 35, 41, 47, 53, 59 have **no `v_proj` tensor at all**, and the other
50 have one whose bytes differ from `k_proj` (checked at layer 0: 3760937 of
4194304 bytes differ, correlation -0.01). So on sliding layers V is a real
different matrix, and on full layers V is K.

**Surprise 2: mixed quantization on one suffix.** `attn_v.weight` is **Q6_K on
25 sliding layers and Q4_K on the other 25**. `ffn_down.weight` is Q6_K on 30
and Q4_K on 30. Everything else is uniform: `attn_q`/`attn_k`/`attn_output`/
`ffn_gate`/`ffn_up` are all Q4_K, `token_embd` is Q6_K, and the 422 norms and
scales are F32.

```
F32 422   Q4_K 355   Q6_K 56
```

That mixture is why the publisher's own table reports Q4_K_M at "98.9% top-1
same as BF16, KL 0.012": the sensitive tensors were promoted.

**Surprise 3: the top-level `rope_freqs.weight`.** A F32 `[256]` vector that
is not part of the layer set, and the tensor the install is refused on. It is
discussed under [The blocker](#the-blocker-rope_freqsweight-is-refused-and-it-is-a-live-regression)
below, because its contents decide whether the refusal is correct.

## The blocker: `rope_freqs.weight` is refused, and it is a live regression

**This is the thing that stops the install, and it is not specific to this
checkpoint.** The file ships a top-level `rope_freqs.weight` (F32, `[256]`).
The GGUF name table refuses that name for every family except Llama and LFM3:

```rust
// crates/repack/src/gguf_names/mod.rs:289-300
if family == ModelFamily::Llama && name == "rope_freqs.weight" {
    return Ok(GgufMapping::LlamaRopeFreqFactors);
}
// Refused for every other family, before the table, so no family can
// grow a row for it by accident. See `UnsupportedRopeScaling`: this used
// to be an `Ignored` row, which is the one disposition that produces a
// wrong model rather than an error.
if name == "rope_freqs.weight" {
    return Err(GgufNameError::UnsupportedRopeScaling { name: name.to_string() });
}
```

The refusal is **right for most families and wrong for Gemma 4.** The name is
ambiguous: in Llama 3.1 it carries a LEARNED per-dimension frequency scaling
that this port's scalar-theta rope kernels cannot express, and dropping it
yields a model that is wrong only at long context. In Gemma 4 it carries
llama.cpp's encoding of HF's zero-tail partial rotation.

### The bytes, read off the file

`rope_freqs.weight` in the 31B file, at the tensor's absolute offset
(header end 15833191, aligned to 15833216, tensor offset 21504):

```
256 f32 values:
  indices 0..63    1.0                       (64 of them)
  indices 64..255  1.0000000150474662e+30    (192 of them)
```

That is exactly the zero-tail pattern: `1.0` over the rotated pairs and a
huge sentinel over the rest, a divisor that drives those pairs' angle to zero
so they pass through unrotated. **The 26B-A4B file has the identical 64/192
pattern.** And `partial_rotary_factor` is already 0.25 in the family baseline
(`crates/model-io/src/arch_baselines/gemma.rs:43`) and in this checkpoint's
`config.json` (`rope_parameters.full_attention.partial_rotary_factor`), so the
tensor is **derivable**, exactly as LFM3's is.

The existing verifier already implements this check:
`crates/repack/src/gguf_checkpoint/rope_freqs.rs:143`, `zero_tail_pattern`,
which requires the first `partial_rotary_factor * pairs` values to be exactly
1.0 and the rest to be at or above `UNROTATED_FACTOR_FLOOR` (1e29). The 31B
file passes that check as read above; so does the 26B file.

### It is a regression, and it predates this work

The `gguf_install_network` test for the 26B file
(`crates/repack/tests/gguf_install_network.rs:63`, `#[ignore]`d because it
streams 26.9 GB) **last succeeded on 2026-08-08** (`f9e91133`). At that
commit, `rope_freqs.weight` was an **`Ignored` row**:

```rust
// crates/repack/src/gguf_names.rs at f9e91133:96
"rope_freqs.weight" => GgufMapping::Ignored { ... },
```

Two days later, on **2026-08-10**, `d715cf0e` ("bring up the llama family's
DENSE half") converted that `Ignored` row into the refusal, on the reasoning
that `Ignored` is "the one disposition that produces a wrong model rather than
an error". **That reasoning is right about Llama and wrong about Gemma 4**,
because Gemma 4's tensor is not learned scaling.

So: **the shipped `gemma4-gguf` and `gemma4-iq3` catalog rows cannot be
re-installed today.** Their 26B file carries the same `rope_freqs.weight` with
the same bytes. The rows are marked `runs` and `verified`, and the network
install test is `#[ignore]`d, so nothing in CI catches it.

### The minimal fix

Route Gemma 4's `rope_freqs.weight` to `GgufMapping::ZeroTailRopeFreqs` (the
variant LFM3 uses, `crates/repack/src/gguf_names/mod.rs:168`) and extend
`rope_freqs::verify_plan` (`:34-66`) to cover `Gemma4` as well as `Lfm3`, so
the bytes are **checked by value** before the tensor is dropped.

**Do not re-add an `Ignored` row.** That is the disposition the refusal was
introduced to replace, and it is the one that silently produces a wrong model:
the tensor would be dropped with no check that it was the zero-tail encoding
rather than genuine learned scaling.

### What this means for the rest of the plan

The refusal is a **prerequisite**, and it is worth fixing on its own merits:
it unblocks the two existing Gemma 4 GGUF rows as well.

## The v_proj question (not a blocker)

turbospark's Gemma 4 attention path is:

```rust
// crates/runtime/src/families/gemma4/attn.rs:104
let v_name = if is_full && arch.attention_k_eq_v {
    k_name.clone()
} else {
    layer_tensor(layer, "self_attn.v_proj.weight")
};
```

**This is already correct for this checkpoint, and no change is needed.** The
full layers have no `v_proj`, so binding K as V is what the reference does,
and the GGUF name table (`crates/repack/src/gguf_names/gemma4.rs:13`) maps
`attn_v.weight` to `self_attn.v_proj.weight` for the 50 layers that have one.
The sliding layers read their own V, and the 50 `attn_v` tensors are real and
different from K (checked at layer 0: 3760937 of 4194304 bytes differ,
correlation -0.01).

The flow reads `self_attn.v_proj.weight` only on sliding layers and
`self_attn.k_proj.weight` on full ones, so a layer without `v_proj` is never
asked for one. The suffix-driven mapping table simply does not map a tensor
that is not in the file.

**The mixed quant types on `attn_v` and `ffn_down` are still worth a check,
but they are not a shape problem:** `EXECUTABLE_GGUF_TYPES`
(`crates/model-io/src/manifest/quant.rs:79`) lists both `q4_k` and `q6_k`, the
resident dispatch is per-tensor, and both kernels exist
(`crates/gpu/src/dequant_q4_k_gemv.rs`,
`crates/gpu/src/dequant_q6_k_gemv.rs`). What has not been exercised is a file
that mixes two types on the same suffix across layers.

## What still has to be true before this checkpoint runs

Two of the three things below are the same work the 26B row would need, and
one is this checkpoint's own.

1. **A dense Gemma 4 baseline.** `gemma4_26b_a4b()` is MoE: `num_experts 128`,
   `top_k_experts 8`, `moe_intermediate_size 704`, `num_layers 30`,
   `hidden_size 2816`, `num_heads 16`, `num_kv_heads 8`, `num_full_kv_heads 2`.
   This checkpoint is dense with `num_experts 0`, `num_layers 60`,
   `hidden_size 5376`, `num_heads 32`, `num_kv_heads 16`, `num_full_kv_heads 4`,
   `moe_intermediate_size 0`. `gemma4_12b_dense()` exists
   (`crates/model-io/src/arch_baselines/gemma.rs:92`) and is the precedent for
   a dense Gemma 4 shape, but it is 48 layers of 3840 with 1 full KV head, and
   its own doc says it is "NOT the `known_architecture(Gemma4)` default". A
   `gemma4_31b_dense()` baseline is needed, with
   `num_full_kv_heads: 4` and a 60-entry mask (full at 5, 11, ... 59).
2. **The `rope_freqs` route above**, so the install is not refused.
3. **Mixed per-layer quant types**, as described above.

Also note the **partial rotary** on full layers. The GGUF publishes
`rope.dimension_count 512`, which is the full 512-wide head, but the config
says `partial_rotary_factor: 0.25`. turbospark's Gemma 4 flow computes
`rotated_pairs` from `full_head_dim * partial_rotary_factor / 2`
(`crates/runtime/src/families/gemma4/attn.rs:205`), so the baseline's
`partial_rotary_factor: 0.25` is what has to survive into this install's
manifest. The GGUF derivation path for `Gemma4` does not currently read
`partial_rotary_factor` (it reads `rope.dimension_count` only for the
Spark25 cross-check at `crates/repack/src/gguf_config/mod.rs:686`), so the
value must come from the family baseline, which is exactly why the new
baseline matters.

## The rest of the intake checklist

Everything else is closer than the blocker. From `docs/NEW_MODEL.md`, this is a
**source-axis** change (GGUF), not a family-axis change, so the applicable
phases are Phase 1 (repack), Phase 2 (kernels) and Phase 7 (reachability).

**Phase 1 - repack.**
- `SUPPORTED_GGUF` already has `("gemma4", ModelFamily::Gemma4)`
  (`crates/repack/src/arch_registry.rs:64`), so `gguf_arch_support("gemma4")`
  resolves and the probe needs no new arm.
- The layer mask comes from `gemma4_layer_mask`
  (`crates/repack/src/gguf_config/masks.rs:45`), which reads the bool array and
  **inverts** it (true = slides = mask 0). This file's array is
  50 true / 10 false, so the mask is right. Note the inversion is the whole
  content of that function and the doc says getting it backwards "would
  silently swap every layer's attention kind and its rope base".
- Per-layer KV heads come from `kv_heads`
  (`crates/repack/src/gguf_config/attention.rs:11`), which reads the
  `head_count_kv` **array** and returns `(sliding, full)` = `(16, 4)`. Good.
- `head_dim` and `full_head_dim` come from `attention.key_length_swa` (256)
  and `attention.key_length` (512) (`crates/repack/src/gguf_config/mod.rs:470-523`).
- `num_experts` and `top_k_experts` default to 0 when the keys are absent
  (`crates/repack/src/gguf_config/mod.rs:268`), which is the dense answer.
  The manifest's router/shared/routed slots then fall back to the attention
  type (`crates/repack/src/gguf_checkpoint/manifest.rs:107`), which is the
  established dense precedent.
- The dense FFN width is `feed_forward_length` = 21504
  (`crates/repack/src/gguf_config/mod.rs:370`).

**Phase 2 - kernels.** No new kernel is implied. The decode flow is dense
(`crates/runtime/src/families/gemma4/mod.rs:139` takes the dense arm when
`arch.num_experts == 0`), the same arm `humanizer-12b` uses. Q4_K and Q6_K
resident GEMVs exist. What is **not** covered by any existing parity test is
the mixed-type `attn_v` and the 60-layer / 5376-hidden shape.

**Phase 7 - reachability.** A catalog row would need:
- `source`: `{"kind": "gguf", "repo": "ego-ai/Gemma-4-31B-Persona-Voice-GGUF",
  "revision": "main", "file": "Gemma-4-31B-Persona-Voice-Q4_K_M.gguf"}`
- `sidecars`: the GGUF carries its tokenizer as llama.cpp metadata, but this
  port loads an HF `tokenizer.json`, so the row needs
  `sidecars.repo = "ego-ai/Gemma-4-31B-Persona-Voice"` with
  `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`,
  `generation_config.json`. **Read that repo's own file list rather than
  copying a sibling's**; it does ship all four.
- `download_bytes`: the network guard's figure, not the card's "18.7 GB".
  The guard's tolerance is 2% and a re-quantization would slip past a
  rounded number.
- `status`: `runs` at best until the quality gate and memory oracle land.
  **Not** `verified`, and no `featured_rank` (only a `verified` row may carry
  one).
- The row only exists after the exact repository and revision were streamed
  and run here. A model you expect to work is not a row.

### The tokenizer, checked

The GGUF's `tokenizer.ggml.model` is `gemma4`, vocab 262144. The safetensors
repo's `tokenizer.json` has every token turbospark's Gemma 4 dialect resolver
requires (`crates/tokenizer/src/dialect/resolvers.rs:23`, `resolve_gemma`):
`<bos>`=2, `<eos>`=1, `<pad>`=0, `<turn|>`=106, `<|tool_response>`=50,
`<tool_response|>`=51, `<|tool_call>`=48, `<tool_call|>`=49, `<|channel>`=100,
`<channel|>`=101. Its stop set is `[eos, eot, tool_response]`, which is exactly
`generation_config.json`'s `[1, 106, 50]`.

The chat template is the Gemma 4 canonical one, embedded in the GGUF and
shipped as `chat_template.jinja`. It uses `raise_exception` and a conditional
kwarg, both of which turbospark's minijinja shim already handles
(`crates/tokenizer/src/jinja_chat_template.rs:335` and
`crates/tokenizer/src/jinja_compat.rs:44`). Thinking is **off** by default in
the template (`enable_thinking | default(false)`), which is what this
checkpoint was tuned for.

One caveat: this checkpoint's tokenizer carries **audio and image tokens**
(`<|audio|>`=258881, `<|image|>`=258880, `<|video|>`=258884) and its
`config.json` has `audio_token_id`, `boa_token_id`, `eoa_token_id`, and a
27-block `vision_tower`. The **GGUF has no vision tensors at all** (the
inventory above has none) and no audio tower, so the GGUF is a text-only
install. The safetensors repo has the full multimodal tower. Decide which one
the product wants before the row is written.

## The voice half

open-cascade's engine is:

```
browser (mic, speaker)
   |  WebRTC
room server (LiveKit: local or LiveKit Cloud)
   |
agent.py:  VAD -> turn detector -> speech to text -> the model (/v1/chat/completions) -> text to speech
```

**turbospark already has every model in that chain**, and has them better:

| open-cascade part | turbospark equivalent | status |
| --- | --- | --- |
| LiveKit room | none. Local mic capture, local chat session | **absent** and not needed for a desktop app |
| NVIDIA Parakeet TDT 0.6B v3 (STT) | Parakeet TDT (batch, Core ML) and **Parakeet Unified** (streaming, Core ML) | real, qualified. WER 0.0226 / 0.0275 (`docs/SPEECH_TO_TEXT.md`) |
| Breeze TTS 2 (voice) | Breeze TTS 2 via native **Swift MLX** | real. Rust port stops at the codebook frames (`crates/audio/src/tts/breeze_tts/README.md`); the Swift side completes it |
| Silero VAD | `crates/audio/src/vad/silero_vad` | **real but not reachable from the app**: `can_run: false`, not exposed via FFI |
| LiveKit turn detector | `VoiceCallSpeechDetector` energy detector, `VoiceCallTuning` | real, with Silero streaming named as a later swap |
| `agent.py` orchestration | `VoiceCallController` + `VoiceCallSeams` | real |
| TTS playback | `VoiceCallSpeaker` = `AVSpeechSynthesizer` | real, but the **system voice**, not a model |

Two caveats on that table, both verified against
`crates/catalog/src/audio_families.json` (the authoritative real-vs-source
discriminator, alongside `docs/AUDIO_WORKSPACE_CAPABILITIES.md`):

- **Only 3 of the 40 TTS families in `crates/audio/src/tts/` are runnable**:
  `megatts3`, `fish_drama3` and `omnivoice`. The rest, including
  `breeze_tts` and `qwen3`, are source ports with no runtime, catalog, FFI or
  Swift adapter. `crates/audio/MODELS.md:5` says it directly: "A source
  directory, table row, or scaffold does not establish Rust support."
  (`kokoro` is registered but `can_run: false`:
  "Portable synthesis is callable only with explicit diagnostic opt-in; Metal
  synthesis is not implemented" - `crates/catalog/src/audio_families.json:446`.)
- **The Rust Silero VAD is a library-only capability.** It has a streaming
  `feed` primitive and parity evidence, but `can_run: false`, no FFI and no
  adapter, so the app's voice call uses its own energy detector instead. The
  streaming Silero swap behind `VoiceCallSpeechDetecting` is named as the
  intended future work in `VoiceCallSpeechDetector.swift:10-15`, and the Rust
  side already provides the primitive.
- **MegaTTS3 is too slow for a call.** Its own README records a 3 s sentence
  on Metal taking 12.7 s at 8 diffusion steps, 15.5 s at 16 and 24.6 s at 32
  (`crates/audio/src/tts/megatts3/README.md:197`). Those are the repo's own
  numbers, and the README marks them "indicative" (measured on battery with
  other sessions active, not AC, not quiet). Sentence-at-a-time synthesis by
  Breeze or Qwen3-TTS is the viable granularity, and `VoiceCallSpeaking` is
  already sentence-at-a-time.

The app-side voice call is a complete loop already:
`VoiceCallController` opens a per-turn recognizer, feeds 16 kHz mono, gets
text, runs a chat turn, and speaks the reply sentence by sentence
(`swift/TurboSparkApp/Sources/TurboSparkApp/Audio/VoiceCallController.swift`,
`VoiceCallAdapters.swift:18`). It is deliberately **draft-first**: the final
utterance lands in the composer and the user presses Send, because a misheard
sentence must not reach an agent that can run tools
(`VoiceCallSeams.swift:103-125`). open-cascade has no such guard, because its
agent has no tools.

**So the integration work is smaller than it looks, and it is not in the
models.** It is in three places:

1. **The speaker.** `VoiceCallSpeaker` is `AVSpeechSynthesizer`. Swapping in
   Breeze TTS 2 or a Qwen3-TTS preset voice is the "persona voice" swap point.
   Breeze and Qwen3-TTS are Swift-MLX and run in-process with no Rust FFI, so
   this is a Swift-side change behind the existing `VoiceCallSpeaking`
   protocol. The Rust+FFI TTS families (`megatts3`, `omnivoice`) are the
   alternative, reached through `ts_audio_job_run` with a PCM callback.
   **Licence:** Breeze TTS 2 is the BreezeBlue Research and Non-Commercial
   License, and turbospark's catalog already records that
   (`crates/catalog/src/audio_catalog.rs:4164`, alias
   `breeze-tts-2-mxfp4`). The Qwen3-TTS preset voices are Apache-2.0.
2. **The prompt.** open-cascade's `kit/` is the actual contribution and it is
   **not** in the model: a character prompt from the page, a per-turn
   "size note" system message inserted right after the caller's line
   (`kit/helpers.py`, `turn_note`), a "how you sound" section
   (`kit/speech.md`), and a silence ladder (NEXT_WORD, CHECK_IN, GIVE_UP) for
   a caller who stops talking. A persona voice is **mostly prompt**.
   turbospark's `VoiceCallChatPort` has no general `send`, so inserting a
   per-turn system note needs a deliberate seam, not a text field.
3. **Turn taking.** open-cascade uses LiveKit's `v1-mini` end-of-turn model
   and VAD-mode interruption. turbospark's call uses a 0.7 s silence window
   and a 0.12 s onset floor (`VoiceCallTuning`). For a *phone-call*
   experience the difference is the gap between "caller stopped talking" and
   "caller finished the sentence", and open-cascade's numbers (1.79-2.02 s
   median reply) are the bar.

## Open questions, in the order they should be answered

1. **Fix the `rope_freqs.weight` refusal for Gemma 4 and re-run the 26B
   network install.** This is the prerequisite, and it unblocks the two
   shipped Gemma 4 GGUF rows as well as this checkpoint. The bytes are
   already read and already match the existing `zero_tail_pattern` check.
2. **Does the mixed-type `attn_v` (Q6_K on 25 layers, Q4_K on 25) and the
   25/30 `ffn_down` split survive the resident dispatch?** This is a header
   fact and a kernel question, and it is answerable without weights.
3. **What is the `partial_rotary_factor` for this install, and does it
   survive?** The GGUF says `rope.dimension_count 512` (the whole head); the
   config says 0.25. The baseline's value has to reach the manifest, because
   `attn.rs:205` computes the rotated width from it.
4. **New baseline `gemma4_31b_dense()`**: 60 layers, hidden 5376, 32 heads,
   16/4 KV heads, head_dim 256 / full_head_dim 512, intermediate 21504,
   `num_experts 0`, `num_full_kv_heads 4`, mask with full at 5, 11, ... 59,
   `attention_k_eq_v: true`, `partial_rotary_factor: 0.25`.
5. **Which artifact does the product want**: the GGUF (text only) or the
   safetensors (with the vision tower and the audio tokens)? The GGUF is the
   one open-cascade actually serves on a Mac.
6. **Memory.** This is a 31B **dense** model on a 36 GB Mac. The published
   Q4_K_M is 18.7 GB, and the upstream MLX 4-bit build is 17.3 GB with the
   fully local stack peaking at 29.72 GB, which upstream says needs 48 GB+.
   turbospark's own `gemma4-gguf` row runs the 26B at 26.9 GB installed.
   **A dense 31B resident install plus KV cache will not fit in 36 GB.** This
   is the reason upstream's Mac path is 48 GB+ and it applies here too.
7. **Does the phone-call prompt transfer?** `kit/speech.md` and
   `kit/helpers.py` are tuned for a specific fine-tune. They should be tried
   against this checkpoint before either is adopted.

## What was deliberately NOT done

- **No weights were downloaded and nothing was run.** Every claim about the
  checkpoint is a header or config read. Every claim about turbospark is a
  source read. No decode, no quality gate, no memory oracle, no latency
  measurement.
- **The `rope_freqs` refusal was not reproduced by running the installer.**
  The refusal is read off the source
  (`crates/repack/src/gguf_names/mod.rs:296-300`) and the tensor's bytes were
  read off the file. The install itself was not attempted, because it streams
  18.7 GB. **What is verified is the refusal's reach and the tensor's
  contents; what is inferred is that the install therefore stops there.**
- **No cross-engine KL.** The natural check for this checkpoint is a logit
  dump against llama.cpp on the identical bytes, the way the `gemma4-gguf`
  row was validated (`scripts/kld_llamacpp.py`). Not run.
- **No catalog row was added.** Per `docs/NEW_MODEL.md` Phase 7, a row exists
  only after that exact repository and revision were streamed and run here.
- **No code was changed.** This is a Phase 0 record.
- **The open-cascade comparison is structural, not measured.** The upstream
  reply-time numbers (1.79 s for GPT-Live, 1.83 s on A100, 2.02 s on a local
  Mac) are the publisher's. Nothing here reproduces them, and the STT, the
  TTS and the room server in the chain are different implementations.
