# Lumine2 (Qwen3.5-9B game agent): support state and traps

Lumine2 is a Qwen3.5-9B vision fine-tune that plays games: each step it reads
one screenshot (plus a short history of frames and its own past actions) and
replies with a mouse delta, a wheel delta, and key chunks. Upstream targets
about 5 steps per second. This page records what TurboSpark serves, how, and
what is measured. It is for the next person or agent touching this path. Read
the code it names before trusting a claim here; dates mark when each was true.

## Current state (2026-12-11)

| Piece | State | Where |
| --- | --- | --- |
| Checkpoint `VisualInference/Lumine2-MLX-6bit` | installs and runs as `qwen3_5` dense (`QwenGdnDense`) | `crates/repack/src/gemma4_checkpoint/config.rs` (`parse_qwen_gdn_dense_quantization`) |
| 6-bit MLX weights | rewritten losslessly to INT8 group 64 at intake (manifest says `weightBits: 8`) | `reexpressed_affine_bits` |
| Vision tower | packed in the install (`packed_vision/`), no sidecar | manifest `vision*` fields |
| Action/thought markers | kept as text on decode | `crates/tokenizer/src/dialect/mod.rs` (`VISIBLE_PROTOCOL_TOKENS`) |
| Upstream agent API | opt-in `--lumine-window N` on `turbospark-server`, instant mode only; driven end to end by the unmodified upstream client | `crates/server/src/lumine.rs` |
| Batched chunked prefill (INT8 + image prompts) | default on, about 5.8x the per-token arm | `docs/BATCHED_PREFILL.md`, "INT8 installs and image prompts" |
| Reasoning mode (thought history) | not implemented | `lumine.rs` module doc |
| Speculative decoding | refused for vision runners | `speculation_policy` |
| Frozen benchmark row, memory oracle | none | |

Local install used for every measurement here:
`~/.turbospark/models/text/lumine2-6bit.gturbo` (9.6 GB weights plus 0.82 GB
vision tower).

## Model facts

From the install's `manifest.json`; re-read it rather than copy these.

- Family `qwen35` (dense Qwen GDN). 32 layers, every 4th full attention,
  the rest Gated DeltaNet linear attention.
- Hidden 4096, FFN 12288, vocab 248320, trained context 262144.
- Full attention: 16 heads, 4 KV heads, head_dim 256, partial rotary 0.25
  (64 dims), theta 1e7.
- GDN: 16 key heads and 32 value heads of 128, conv kernel 4.
- Vision: 27-layer tower, hidden 1152, patch 16, spatial merge 2, interleaved
  mRoPE section `[11, 11, 10]`, no deepstack.
- Special ids: vision start 248053, image pad 248056, vision end 248054,
  video 248057. Resolve ids from the loaded tokenizer in code, never copy
  these numbers into tests.
- Publisher quantized every matrix (embedding and head included) at 6-bit
  because 4-bit recipes shifted the agent toward idle actions. Do not offer
  or test an INT4 requantization as equivalent.

## Install

```sh
turbospark-model pull --repo VisualInference/Lumine2-MLX-6bit --alias lumine2-6bit
```

Pin a revision (`--repo "...@<sha>"`) for anything you will quote. The
intake admits only MLX affine shapes that have a lossless INT4/INT8 group-64
form (6-bit group 64 does; 7- and 9-bit, or group 32, are refused).

## Running it

Chat checkpoint: judge it only through its template (`--messages-file` or
`--chat`), never `--prompt`. The greedy reference check used for every change
on this path is the corridor frame: the reply must decode to the publisher's
action `0 0 0` + ` W` (no mouse motion, hold W).

Reply format the server validates (bounds from upstream's
`action_validation.py`):

```text
<|action_start|>dx dy wheel<|action_sep|>keys<|action_sep|>...<|action_end|>
```

Up to 6 key chunks, mouse delta at most 10000, wheel at most 120, key names
from upstream's `FORMAT_MAPPING`. In instant mode a reply that opens
`<|thought_start|>` is invalid.

### Agent API

```sh
turbospark-server --model lumine2-6bit --lumine-window 7
# upstream client:
MODEL_API_URL=http://127.0.0.1:8080/lumine/v1/chat/completions
```

- Routes: `GET /lumine/health`, `POST /lumine/reset`,
  `POST /lumine/v1/chat/completions`. The client derives the first two by
  stripping `/v1/chat/completions`, which is why everything sits under
  `/lumine` and the server's own `/health` is untouched.
- The server owns the history. Each request carries the system prompt and one
  user turn (the current frame). A step's prompt is the system prompt, up to
  `window` stored frame/action pairs, and the new frame. A frame sent to an
  install without its vision tower is refused with 400: the action would be
  chosen without seeing it.
- One step at a time: a concurrent request gets 409. A changed system prompt,
  `POST /lumine/reset`, 10 s idle, or an invalid action reply starts a new
  session.
- `--lumine-window` is 0-7. The cap is `MAX_IMAGES_PER_REQUEST - 1`, a
  per-request security bound; do not widen it to get a longer window.

## Performance

Measured 2026-12-11, M4 Max, paired and interleaved, host with 12-16 GB swap
held by other sessions, so not a frozen row. CLI `run`, greedy, prefill time
as the CLI footer reports it (`prefill=Ntok/Ts`). Decode is separate: the
corridor action is 15 tokens in about 0.45 s (33 tok/s) on both arms.

| prompt | prefill, per-token arm (`TURBOSPARK_BATCHED_GEMV=0`) | prefill, batched (default) |
| --- | ---: | ---: |
| corridor frame, 1,830 tokens (350 image rows) | about 52 s | about 9 s |
| text, 4,411 tokens | about 125 s | about 21.5 s |

Output was byte-identical across arms. Drift of the batched arm against the
per-token arm, from `crates/bench/tests/qwen_gdn_dense_prefill_arm_probe.rs`:
mean KL 2.2e-5 nats on text and 2.5e-5 on images, top-1 equal on every
prompt (bound 1e-3). Full tables are in `docs/BATCHED_PREFILL.md`.

### Server steps through the upstream client

Measured 2026-12-11 on main at merge `210fc7de` (batched prefill plus the
Lumine server), release `turbospark-server --model lumine2-6bit
--max-context 32768 --lumine-window 2`, driven by the unmodified upstream
`ModelClient` (`client/lumine2_client/model/client.py`: `check_server_config`,
`reset`, then `complete` with `action_only`). 800x448 PNG frames, wall clock
per `complete()` call, one run, load average about 5 at start. Unfrozen:

| step | frame | stored frames | wall clock |
| --- | --- | ---: | ---: |
| 0 | corridor | 0 | 12.9 s |
| 1 | room | 1 | 11.8 s |
| 2 | corridor | 2 | 13.8 s |

Replies were identical, step for step, to a run before the batched-prefill
merge: step 0 is `<|action_start|>0 0 0`, five empty key slices, then ` W`
in the sixth and `<|action_end|>`; steps 1 and 2 hold W on all six slices. A concurrent
request got 409, and `/lumine/health` reported `history_frames` 2.

The pre-merge run of the same three steps read 118.6 / 145.3 / 201.7 s, but
at load average about 60 from other sessions, so that pair is not an A/B.
Do not quote it as a speedup ratio; the paired prefill A/B above is the
evidence for the speedup.

What this means for 5 Hz play: a step is nowhere near 200 ms today. Where
the time goes and what would cut it:

1. **No prefix reuse for image prompts.** `try_reuse_prefix` refuses any
   prompt with an image (placeholder ids do not identify pixels), so every
   step re-encodes and re-prefills the system prompt and every stored frame.
   The corridor prompt is about 1,480 tokens of system prompt plus about 350
   image rows. Reusing the text prefix before the first image would leave
   about 370 tokens per frame. An append-only vision session in the runtime
   would also remove the re-prefill of stored frames.
2. **INT8 GEMM has no Steel or matrix-unit kernel.** INT8 runs the 64-row
   micro-batch as four 16-row scalar GEMM slices, about 3.3 TFLOPS at best.
   INT4 installs get Steel; Lumine2 cannot be INT4 (see Model facts).
3. **Decode** of a short action is small next to prefill; speculation is
   refused for vision runners regardless.

## Traps

- `runner.reset()` keeps the prompt's image injection map on purpose (a
  generation loop resets between turns of one prompt). Code that runs
  unrelated prompts on one runner must call `clear_prompt_vision()`, or a text
  prompt gets blitted with the previous image's rows. It shows as huge KL
  that falls with prompt length.
- `best_row_block_int8` is this INT8 kernel's own sweep. Borrowing the INT4
  table (R = 4) made the batched arm only 1.4-1.7x faster. R does not change
  a bit, only speed; re-measure with `crates/gpu/tests/int8_prefill_gemm_probe.rs`
  before changing it.
- The batched arm's attention block takes `rope: Option<&[RopePosition]>`.
  The MTP head and verify pass `None` on purpose (they are vision-blind).
  Passing `None` for an image prompt rotates every image row at the raw
  position: fluent but wrong output.
- Decoding with the default `skip_special_tokens` would strip the action
  markers and leave `0 0 0 W` with nothing to parse. The tokenizer keeps the
  five protocol tokens only for vocabularies that define them.
- The ANE prefill split declines image prompts; it does not help here.
- The Qwen MoE batched arm (`moe_prefill_batched.rs`) still refuses image
  prompts and non-INT4 installs. Irrelevant to Lumine2 (dense), relevant if
  a MoE agent checkpoint appears. No Qwen MoE vision install is local to
  gate that change.

## Verifying a change on this path

1. Unit and synthetic: `cargo test -p turbospark-runtime --test real_forward_qwen35_chunked`
   and `--test vision_chunked_synthetic` (byte-identical to sequential),
   `cargo test -p turbospark-gpu --test rope_mrope_parity --test dequant_int8_gemm_parity`.
2. Real install drift (ignored, needs the install and one or more frames):

   ```sh
   TURBOSPARK_QWEN_GDN_DENSE_INSTALL_DIR=~/.turbospark/models/text/lumine2-6bit.gturbo \
   TURBOSPARK_QWEN_GDN_DENSE_IMAGES=corridor.png:room.png \
     cargo test -p turbospark-bench --test qwen_gdn_dense_prefill_arm_probe --release \
     -- --ignored --nocapture
   ```

3. Greedy corridor action still `0 0 0` + ` W` through the chat template.
4. Timing: interleave `TURBOSPARK_BATCHED_GEMV=0` against the default on a
   quiet host, discard the first warmup, per `docs/BENCHMARKING.md`. Freeze a
   row only through `docs/BENCHMARKS.md`.

## Open work

- Text-prefix reuse before the first image, then an append-only vision
  session (server and runtime).
- Reasoning mode (episodic thought history, forced thinking every 120 frames).
- INT8 Steel or matrix-unit GEMM.
- A frozen benchmark row and a memory oracle on a quiet host.
