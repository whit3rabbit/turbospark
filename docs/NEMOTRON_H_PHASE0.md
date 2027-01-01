# Nemotron-H: what the checkpoint and the reference say

The facts the `nemotron_h` port was built from, and the reference it is held
to. Model: Nemotron Labs Cascade 3 30B-A3B
(`mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit` @
`4c140920741482913ea9cc9071387fba1395e226`, license OpenMDW-1.1).

## Sources

- Weights: 4 safetensors shards, 17,775,339,392 bytes. MLX affine INT4 at
  group 64 for every matrix (164 `.scales`), BF16 companions, norms and convs.
- Reference forward: mlx-lm at commit
  `bd0c171d51c5791b9640688ae23b915cf3fdf4b5` with mlx 0.33.0. Released mlx-lm
  versions may not have the `nemotron_h` model.
- GGUF reference: llama.cpp, architecture `nemotron_h_moe`.

## Graph

52 layers, each `x = x + mixer(rms_norm(x))`, then a final norm and an untied
head. No embedding scale, no logit cap. Hidden 2,688, norm epsilon 1e-5.

| Kind | Layers | Math |
| --- | --- | --- |
| Mamba-2 (mask 8) | 23 | `in_proj` gives a 4,096 gate, a 6,144 conv input and 64 dt values. Causal depthwise conv, 4 taps, with bias, then SiLU, split into X (4,096), B and C (8 groups x 128). 64 heads x 64 x 128 states. `y = state @ C + x * D`, then `rms_group(y * silu(gate), 8 groups) * w`, then `out_proj` |
| Attention (mask 1) | 6 (5, 12, 19, 26, 33, 42) | 32 query and 2 key/value heads of 128. No positional encoding, no biases, no query or key norm |
| MoE (mask 9) | 23 | Sigmoid router. Top 6 of 128 by score plus bias, weighted by the unbiased score, renormalized, times 2.5. Experts are `down(relu(up x)^2)` with no gate, plus one shared expert of the same form |

Things that fail silently if they are wrong:

- `rope_theta` (MLX) and `rope.dimension_count` (GGUF) are present and unused.
- The gate multiplies before the group norm, not after.
- The selection bias picks experts and never weights them.
- The state update runs in FP32, from `dt = softplus(dt + dt_bias)` and
  `exp(-exp(A_log) * dt)`.

## Measured ranges

Peaks over five prompts (chat, 2,086 tokens of code, 1,671 of prose, a mixed
script one, math), each with 48 greedy tokens, on the reference:

| Value | Peak | What it decided |
| --- | --- | --- |
| Shared expert, input to the squared ReLU | 26.25 | squares in FP16 after a 2^-2 prescale, good to 1,024 |
| Routed expert, input to the squared ReLU | 18.38 | squared unscaled in FP32 |
| Mamba-2 read-out `y` | 20,608 | stored times 2^-4: FP16 ends at 65,504 |
| Mamba-2 state | 5,445 | stays FP32 |
| Residual stream | 896 | FP16 |
| One layer's contribution | 584 | FP16 |

The group norm after the read-out is scale-free once its epsilon carries the
scale squared, so `y`'s scale needs no undoing.

## Install format

The checkpoint's names map to the canonical ones (`mamba.*`, `self_attn.*`,
`mlp.switch_mlp.*`, `mlp.shared_expert.*`). The router matrix, the selection
bias, `A_log`, `D` and `dt_bias` are stored as FP32 (the router widened from
BF16, which loses nothing). Expert blobs hold `up` and `down` with their
companions, 5.4 MiB each.

A GGUF (`nemotron_h_moe`) gives the same install under the same names:

- Layer kinds come from the per-layer `feed_forward_length` and
  `attention.head_count_kv` arrays.
- `ssm_a` is `-exp(A_log)` and is converted back.
- 2,688 and 1,856 are not multiples of 256, so K-quant recipes fall back to
  32-element blocks on most tensors, and `down` differs between layers. Kernels
  and offsets are chosen per layer.
- Resident Q4_0, Q5_0 and IQ4_NL matrices are stored as Q8_0, which has the
  multi-row kernel chunked prefill needs. The scale is copied and the integers
  widened, so no value changes. The embedding keeps its type.
- Any other type is refused from the header, before the download.

## Real-model gates, MLX 4-bit

Apple M4 Max, AC power, 16 expert slots unless a row says otherwise.

| Gate | Result |
| --- | --- |
| KL against mlx-lm, 574-row corpus | mean 0.01017, top-1 95.6%. mlx-lm against itself, cached and batched: 0.01207, 94.8% |
| KL, 2,086-token code prompt and 48 greedy tokens | mean 0.0631 against a floor of 0.0648. Greedy choices agree 48 of 48 |
| Chunked prefill against the token walk | bit-identical at 575 and 2,086 tokens, chunks of 1,024 and 333, 8 and 16 slots |
| Memory oracle, 8,192 context | 2,344.8 MiB peak, replay +0.02 MiB, all three cases reach the end of turn |
| Quality gate, two processes | perplexity 6.9195, identical digests, 8 slots equal 16 |
| Server | one tool call and its result turn, `reasoning_effort` splits the reasoning |

## Refused by name

Latent MoE, dense (`-`) layers, more than one router group, biases, a custom
`time_step_limit`, per-layer expert shapes, resident or mapped experts,
speculation and the MTP head, `--kv-bits`, steering, and rewinding a prompt
(the recurrent state has no snapshot).

Two things the gates do not cover:

- **Chunked prefill memory.** The oracle reads its prompts as a walk. Through
  the CLI at 16 slots and a 16,384 window, a 680-token prompt peaked at 2,523
  MiB and a 12,575-token one at 2,577. Automatic settings take more: the app
  opened a window of 1,009,664 tokens, because this family's KV is small, and
  reached 14 GB with its automatic slots.
- **Tool calls with thinking off.** Two requests against 1, 13 and 37 tools (394
  to 6,428 tokens), greedy, each with thinking off and on. With it on, all six
  called the right tool. With it off, both one-tool requests answered in text and
  invented the result; the other four called it, so prompt length is not the
  cause. In the app, in a project that offers `Bash`, one request with thinking
  off also answered in text.

## Real-model gates, GGUF Q4_K_M

`bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF` @
`c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5`, against llama.cpp build 13368 on the
same file and token ids, Metal. The install came through `turbospark-model
pull`.

| Gate | Result |
| --- | --- |
| KL, 574-row corpus | mean 0.00130, top-1 99.1%. llama.cpp against itself, cached and batched: 0.00281, 97.4% |
| KL, 2,086-token code prompt and 48 tokens | mean 0.0181, top-1 96.8%. Floor: 0.0210, 96.3% |
| Chunked prefill against the token walk | bit-identical at 575 tokens, chunks of 1,024 and 333, 8 and 16 slots |
| Quality gate, two processes | perplexity 6.6347, identical digests, 8 slots equal 16 |
| Chats and server | a greedy and a sampled chat read well; one tool call and its result turn |

No real file with Q4_0, Q4_1, Q5_1 or IQ4_NL experts has been run. Those have
kernel parity tests only.
