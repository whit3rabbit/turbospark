# SkyCUA-27B (computer use): how it runs here and where it can go wrong

SkyCUA-27B takes a task and a screenshot and answers with one GUI action: a
click, a drag, text to type and so on. TurboSpark returns the action. It never
carries one out, on any surface. This page is for the next person touching the
path. Read the code it names before trusting a claim here.

## What it is

An unmodified Qwen3.8-27B (family `qwen35`, `QwenGdnDense`) plus a policy of
about 1.4 GB: one LoRA over the trunk and a set of small heads. There are two
routes.

| | Fast route | Reasoning route |
| --- | --- | --- |
| How the action is made | read from the hidden states of one prefix | written as a tool call, then parsed |
| LoRA | on | off |
| Attention | bidirectional over the prefix | causal |
| Needs the policy | yes | no, it is plain Qwen3.8 |
| Text for `type` and `open_app` | a short causal continuation, at most 96 tokens | part of the tool call |

Because the prefix is bidirectional, a new screenshot changes every row. The
cache of one step is never reused by the next.

Upstream: `Accio-Lab/SkyCUA-27B`, code at
`41490cd327296e3fdfae4b166487cea679f2cfa6` (Apache-2.0). Installed checkpoint:
`vanch007/SkyCUA-27B-mlx-4bit` at the revision in `models.json`. That bundle
ships weights and no inference code, so everything below was ported from the
upstream PyTorch source.

## Install and use

```sh
turbospark pull skycua-27b
turbospark cua --model skycua-27b --task "Open Settings" --image shot.png
turbospark-server --model skycua-27b --cua on
```

The trunk comes from the repository's `backbone/` folder and the policy from
`policy/`. Both are pinned. The policy files are checked by SHA-256 and land in
the install's own `policy/` folder with a record beside them. An open that is
not for computer use never reads that folder, and the install then behaves as a
plain Qwen3.8-27B with vision.

`turbospark cua` prints the whole result as JSON and exits 1 when `status` is
not `ok`. Flags: `turbospark cua --help`.

### Server

`--cua on` needs exactly one `--model`, and cannot be combined with
`--pool-size` or `--embedding-model`. The routes sit behind the server's usual
key check and body limit:

| Route | Answer |
| --- | --- |
| `GET /v1/cua/info` | model, policy, modes, limits |
| `POST /v1/cua/act` | one step: 200 with the result, 409 while another step runs, 422 for a bad request, 500 when the engine fails |
| `GET /readyz` | readiness, as upstream's client asks for it |

These are opt-in, so they are not in the OpenAPI document. The body is
upstream's JSON form, so upstream's own `HttpPolicy(transport="json")` client
can point here. Its multipart form is not served.

A result with `status: "error"` is a 200. The step ran and the model gave
nothing usable. A caller must check `status` before acting.

### Modes

| `mode` | Meaning |
| --- | --- |
| `skycua_fast` | the fast route only. The default here (upstream defaults to `skycua_dual`) |
| `skycua_dual` | the fast route, and the reasoning route when the policy is unsure or asks for it |
| `native_think`, `native_no_think` | the reasoning route only |

## Deliberate differences from upstream

- The default mode is the fast one, because the reasoning route can take
  minutes here.
- Upstream's desktop prompt tells the model the sudo password is `password`.
  Here it says none is available unless the caller sets one in the request. It
  is never logged, and the command line has no flag for it because a flag would
  show in `ps`.
- Image count and body size follow this server's limits, which are lower.

## Results

2027-01-01, Apple M4 Max with 36 GB. Timings and what the host was doing:
"SkyCUA-27B" in `docs/BENCHMARKS.md`.

| Check | Result |
| --- | --- |
| 16 drawn buttons at 1024 x 1024 | 16 of 16, and the reasoning route answers the same before and after |
| 12 tasks on screenshots of this app and a web dashboard, sent by upstream's unmodified client | 11 right, 1 wrong: a drag |
| Type "hello world": a click, then the text, with history | right, text exact |
| A second request during a step | 409 |
| 12 drags between labeled tiles, fast route | 4 right, 8 ended at their start |
| The same 12 on `native_no_think` | 12 right |

**Do not trust a fast drag.** The start point was right every time. In 8 of 12
the end point was put back at the start. This is not a port error as far as it
can be checked: upstream's own PyTorch heads, given the states saved from this
engine for one that failed, return the same drag to every decimal. They put 57%
on the start tile and 40% on the correct one. The 4-bit trunk is not the cause
either (next section). The uncertainty score was low (0.21 to 0.27 on the ones
that failed), so `skycua_dual` does not catch it. Use `native_no_think` for a
step that has to be a drag.

## The 8-bit build

`vanch007/SkyCUA-27B-mlx-8bit` @ `176ff893` was tried on the same Mac on
2027-01-01 and is not in the catalog. Its policy file is the same.

- **It does not fix drags.** The same 12 on the fast route: 4 right, 8 ended at
  their start. It got A1 to D4 right and C4 to A1 wrong, the reverse of 4-bit.
- **It is about three times slower**, 34 to 57 s a step.
- **It does not open on a 36 GB Mac as the engine stands.** Its trunk is one
  28.7 GB mapping and Metal refuses a buffer over 22.6 GB there. The trial split
  the mapping into 1 GB buffers. 4-bit output was identical with and without the
  split.
- **The split was not kept.** The fast route runs one layer at a time and was
  safe. The reasoning route binds every layer in one pass, and took the machine
  to 7% free memory and 8 GB more swap in 19 s before a guard stopped it.
  Splitting would turn a clean refusal into that for any model of this size.

## Traps

- **Span mode is part of the kernel.** The fast prefix uses a uniform span over
  the whole prefix (`encode_attention_decode_gqa_rows_uniform`). It is a
  function constant, so it is in the pipeline cache key. The chunked prefill
  driver is causal and must not be used for this prefix.
- **Two orders in one layer.** Gated-delta layers run their slices in order.
  Full-attention layers write every slice's keys and values before any slice
  attends (`crates/runtime/src/skycua/engine.rs`).
- **The pointer reads keys back from the KV cache**, as FP16. A quantized cache
  would hand it noise, so the open refuses one (`--kv-bits off`).
- **The LoRA cannot be merged.** The trunk is 4-bit. It is added beside each
  matrix (`crates/gpu/src/lora.rs`) and is off for the reasoning route.
- **Tall screenshots resize vertically first.** Upstream pins Pillow 13, which
  runs the vertical pass first when it shrinks a picture much more in height
  than in width. Older Pillow and `turbospark-vision-io` always run the
  horizontal pass first. Only `skycua/prompt.rs` handles this. The shared
  resizer is unchanged.
- **The chat template is pinned by digest.** The prompt compiler writes the
  template's output itself, so an install with another template is refused
  rather than prompted wrongly.
- **Context.** The command line opens 16,384 tokens, which fits the first step
  of the reasoning route. A step that does not fit is refused with the size it
  needs.

## How it is tested

| What | Where | Needs the model |
| --- | --- | --- |
| Heads, prefix, LoRA and writer against upstream's PyTorch on a tiny random model | `crates/runtime/src/skycua/tests.rs` | no |
| Prompts, parsing and routing against upstream's Python | `crates/runtime/src/skycua/protocol_tests.rs` | no |
| LoRA kernel and the uniform span | `crates/gpu/tests/lora_parity.rs`, `attention_decode_gqa_rows_parity.rs` | no |
| HTTP statuses, auth, cancellation | `crates/server/tests/cua.rs` | no |
| 16 buttons, memory from step to step, and an untouched reasoning route | `crates/bench/tests/skycua_gate.rs` | yes |

The fixtures are regenerated by `generate.py` and `generate_protocol.py` in
`crates/runtime/tests/skycua/`. Both name the upstream revision and package
versions they need.

The drawn-button screen is plainer than most real ones. Passing it
shows the port works, not how well the model does real tasks.

No full-precision reference has been run: the original 27B does not fit on the
development machine. The FP32 tensors in the published trunk (`A_log` and the
gated-delta norms, 8,448 values) are all exact in BF16, so the intake's
narrowing loses nothing.
