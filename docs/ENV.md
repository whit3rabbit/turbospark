# Environment variables in TurboSpark

This page lists the environment variables recognized by the CLI tools, HTTP
server, macOS app, Swift bindings, and Rust runtime. All TurboSpark variables
use the `TURBOSPARK_*` prefix. Prefer command-line flags when a flag exists;
use environment variables for test fixtures, diagnostics, and process-wide
defaults.

All TurboSpark-specific environment variables use the `TURBOSPARK_*` prefix.

Keep all docs and configuration ASCII (no emojis, no em dashes).

---

## 1. Core and Model Storage

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_HOME` | CLI, server, Swift app, catalog | Base directory for downloaded models, catalog entries, and repack staging. Models are stored in `$TURBOSPARK_HOME/models`. | `~/.turbospark` |
| `TURBOSPARK_LAB_DIR` | `tslab` (`crates/lab`) | Directory for tslab ledgers, run records, frozen specs, trusted evaluator installs (`bin/`) and the machine lock (`.machine.lock`). | `$TURBOSPARK_HOME/lab`, else `~/.turbospark/lab` |
| `HF_TOKEN` | `turbospark-model` | Bearer token for accessing gated Hugging Face repositories during probing or pulling. | unset |
| `HUGGING_FACE_HUB_TOKEN` | `turbospark-model` | Alias for `HF_TOKEN`. Checked if `HF_TOKEN` is unset. | unset |

---

## 2. Server Configuration

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_API_KEY` | `turbospark-server` | Optional API key required for incoming HTTP requests (`Authorization: Bearer <key>`). If unset, requests are unauthenticated unless specified by `--api-key`. | unset |

---

## 3. Swift Desktop Application (`TurboSparkApp`)

| Variable | Scope | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_HOME` | App model store | Override directory for installed models inspected or loaded by `TurboSparkApp`. | `~/.turbospark` |
| `TURBOSPARK_IMAGE_MLX_BIN` | `turbospark-image` (`cli`), `TurboSparkMLXImageSession` (Swift) | Path of the `turbospark-image-mlx` helper to run for models only MLX can draw, in place of the one in the macOS app. For development. | unset (the app this command belongs to, then `/Applications/TurboSpark.app`) |
| `TURBOSPARK_STATE_DIR` | App data store | Custom directory override for application state (chat history, projects, settings). Used by tests to sandbox state storage without affecting user data. | `~/Library/Application Support/TurboSparkApp` (app), temporary directory (tests) |
| `TURBOSPARK_HOOK_EVENT` | Subprocess hooks | Exported to hook scripts indicating the lifecycle event being triggered (e.g. `tool_call_start`). | set by app runner |
| `TURBOSPARK_SESSION_ID` | Subprocess hooks | Exported to hook scripts containing the UUID of the active conversation session. | set by app runner |
| `TURBOSPARK_TOOL_NAME` | Subprocess hooks | Exported to hook scripts containing the name of the tool executed (if applicable). | set by app runner |
| `TURBOSPARK_PROJECT_DIR` | Subprocess hooks | Exported to hook scripts containing the working directory of the current project. Also mirrored to `CLAUDE_PROJECT_DIR` for tool compatibility. | set by app runner |
| `TURBOSPARK_OPTION_<KEY>` | Subprocess hooks | Exported to hook scripts containing plugin/hook options with uppercase snake_case keys. Non-sensitive options only. Also mirrored to `CLAUDE_PLUGIN_OPTION_<KEY>`. | set by app runner |

### Swift Integration Tests
The following variables point Swift test targets at local artifacts:

| Variable | Scope | Description |
| --- | --- | --- |
| `TURBOSPARK_TEST_MODEL` | `swift test` (`RealModelTests`) | Absolute path to a `.gturbo` model directory used for real inference verification. |
| `TURBOSPARK_TEST_MODEL_NO_SPECULATION` | `swift test` (`RealModelTests`) | Absolute path to a model without speculative drafting (e.g. MoE or non-MTP) to verify drafter refusal paths. |
| `TURBOSPARK_TEST_IMAGE` | `swift test` (`RealModelTests`) | Absolute path to an image file (PNG/JPEG) used for end-to-end vision inference tests. |
| `TURBOSPARK_SKILL_STATE_SERVER` | `swift test` (`AppSkillStateRealModelTests`) | URL to a running server instance used for bounded-state agent skill tests. |

---

## 4. CLI and Generation Runtime Controls

These variables configure runtime diagnostics, kernel execution seams, and profiling.

| Variable | Affected Binaries / Crates | Purpose | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_GGUF_KERNEL` | `turbospark-gpu` (every GGUF install) | `current` or `wide`: which GGUF Q4_K and Q8_0 decode GEMV and speculative-verify GEMM pair runs, read once per process. Both kernels of a pair switch together, so verify stays bit-exact against decode. Unset gives each format its default, wide for both. `current` restores the previous Q4_K and Q8_0 kernels (KERN-04, `docs/designs/speedup-kern.md`). | unset (wide) |
| `TURBOSPARK_PHASES` | `turbospark-check` | Set to `1` to print forward-pass phase timing breakdowns (GPU wait, router sync, expert pread, bind, logits wait) on stderr. | unset |
| `TURBOSPARK_DISPATCH_PROFILE` | `turbospark-check`, `turbospark-server`, `turbospark-bench` | Set to `1` to collect per-dispatch GPU kernel timing and ranking inside command buffers. | unset |
| `TURBOSPARK_LAUNCH_COUNT` | `gpu` / `runtime` (`launch_count::take`) | Set to `1` to count submitted compute dispatches, command buffers and the distinct `function#constants-hash` pipelines. It adds a lock per dispatch, so a counted run's counts are the result and its timing is never quoted. | unset |
| `TURBOSPARK_DISPATCH_PROBE` | Runtime (qwen and llama dense decode) | Set to N to encode N in-place multiplies by 1.0 on each dense FFN activation, on the chain to the down projection. Bit-exact. `tslab profile --dispatch-probe 0,4,8` fits the price of one chained dispatch from it. Measurement only, never quotable. | unset |
| `TURBOSPARK_STANDIN` | Runtime (qwen and llama decode trunks) | A comma list of `attn`, `mlp`, `gdn`: skip those blocks and their residual adds, leaving the stream unchanged. Output is wrong by design; `tslab profile --standin` prices each block in place from it. Never quotable. | unset |
| `TURBOSPARK_ENGAGEMENT` | Runtime, gpu | Set to `1` to print `[engaged] NAME` to stderr the first time each opt-in lane runs (MMA8 tile, Steel prefill, rows attention, decode attention kernels, fused FFN, lazy GDN tape, probe, stand-ins). `tslab` sets it for every run and refuses an arm whose log contradicts its switches. Prints only. | unset |
| `TURBOSPARK_PREFIX_REUSE` | `turbospark-check --chat` | Set to `quiet` to silence the `[prefix-reuse] N/M` cache reuse line on stderr. | unset |
| `TURBOSPARK_GDN_TURN_SNAPSHOT` | Runtime (dense qwen only, prefix reuse on) | Set to `1` to keep the recurrent state 8 tokens before each prompt's end, so a next turn whose history re-renders the reply (reasoning dropped) rewinds there instead of prefilling the whole conversation. Holds one GDN mirror (about 147 MiB on Qwen3.8-27B) between turns. See `crates/runtime/src/turn_snapshot.rs`. | unset (off) |
| `TURBOSPARK_PREFILL_CHUNK` | `turbospark-check`, `turbospark-server` | Override prompt-processing chunk size (e.g. `128`, `256`, `512`). Takes precedence over `--prefill-chunk`. | unset |
| `TURBOSPARK_CHAT_DATE` | All (chat template rendering) | Override current date/time (`YYYY-MM-DD` or `YYYY-MM-DDTHH:MM:SS`) in templates calling `strftime_now`. Used to freeze prompts in deterministic benchmarks. | system UTC time |
| `TURBOSPARK_READ_QOS` | Streaming I/O pool | Set to `utility` to drop background routed-expert streaming read QoS on macOS from user-initiated to utility (E-cores). | unset |
| `TURBOSPARK_EXPERT_DISK_IO` | Streaming I/O | Set to `1` to measure physical disk read syscall bytes and amplification vs requested expert bytes. | unset |
| `TURBOSPARK_QWEN4_PREFILL` | Flash Next prefill | Experimental `wide` processes up to 128 rows per batch. `bank` also reads each selected expert once per batch and layer into a temporary bank shared across layers. Both require streamed text prefill using the per-token kernels. If admission fails, the existing path runs. `off` selects the existing 16-row path. | unset |
| `TURBOSPARK_EXPERT_NOCACHE` | Streaming I/O | Set to `1` to bypass OS page cache on expert chunk reads (`F_NOCACHE`). | unset |
| `TURBOSPARK_EXPERT_CACHE_DECAY` | Streaming slot cache | A positive integer `N` switches the routed slot cache from cumulative LFU to LFU with every count halved each `N` plans (one plan per layer per forward pass). Output is unchanged; only which experts stay resident moves. Read once at open; a non-integer or `0` refuses the open. The CLI startup line names the active policy. See [cache policy](EXPERT_ROUTING.md#cache-policy-cumulative-lfu-forgets-nothing). | unset (cumulative LFU) |
| `TURBOSPARK_SHARED_CB` | Gemma 4 forward pass (`runtime`) | Set to `0` to disable overlapping shared expert command buffer with host expert pread. | `1` (enabled) |
| `TURBOSPARK_QWEN_PREFETCH` | Qwen GDN MoE (`runtime`) | An integer guess width: prefetch the router's top-k guess for the next layer's experts while the current layer runs (0 or unset: off). A non-integer value panics at open so a typo cannot measure the off arm. Captured at open; `tslab knobs` lists it as `qwen_prefetch`. | unset (off) |
| `TURBOSPARK_QWEN_SHARED_READ_OVERLAP` | Qwen GDN MoE (`runtime`) | Set to `1` to submit the unchanged shared expert on its own command buffer before blocking streamed expert reads. Experimental and captured at open; mapped residency keeps the inline shared branch. See [experiments](MOE_STARTUP.md#expert-scheduling-experiments). | unset (off) |
| `TURBOSPARK_QWEN_MOE_CHUNKED` | Qwen GDN MoE (`runtime`) | Set to `0` to turn off the MoE chunked prefill driver (`families/qwen/moe_prefill.rs`), so `turbospark-check` and `turbospark-server` prefill sequentially. Captured at open. Both arms produce byte-identical output, so it serves as the kill switch and the A/B reference. See [MINICPM.md](MINICPM.md). | unset (on) |
| `TURBOSPARK_MAPPED_DEMAND_PREP` | Qwen GDN MoE (`runtime`) | `off`, `advice`, or `touch`: prepare actual selected mapped expert pages before GPU use, with a 16 MiB page-span budget per layer. Advice failures are counted and tolerated. Experimental and captured at open; streamed residency does not prepare pages. | unset (`off`) |
| `TURBOSPARK_INT4_MMA8` | INT4 GEMV and batched GEMM dispatch (`runtime`) | Read once. Unset means `dflash`; `0` turns the tile off everywhere, and DFlash2 `auto` then drafts 3 tokens a round. `1` (shared arithmetic): every INT4 projection of at least 4096 output rows, in decode (one row) and speculative verify (up to 16 rows, in tiles of 8), runs the small-M matrix-unit GEMM. Decode and verify stay bit-exact against each other, but decode numerics change, so frozen digests do not hold. `dflash` does the same only while a DFlash2 speculative run on a dense trunk drafts 3 tokens a round or more, so plain decode keeps the GEMV, and `auto` then drafts 7 ([SPLASH_KERNELS.md](SPLASH_KERNELS.md)). `verify` (drift-bound): only batched calls (verify, small prefill batches) take the GEMM, one-row decode keeps the GEMV, so verify differs from decode in the last bits. In every mode a fused FFN or GDN in-proj steps aside only when one of its matrices is served. Only qwen35 dense was gated. `TURBOSPARK_INT4_MMA8_MIN_ROWS` overrides the 4096-row threshold for tests. See [INT4_SMALL_M_MMA.md](INT4_SMALL_M_MMA.md). | unset (off) |
| `TURBOSPARK_INT4_STRIPS` | Dense Qwen with a DFlash2 drafter (`runtime`) | Read at every open, and wins over the app setting and the `int4Strips` option. `1` rearranges the INT4 matrices the tile serves into 64-row strips, in memory, if the Mac could hold them at all. `0` never does. `auto` does it when the output is greedy and the weights plus 5 GiB fit beside what other programs hold. The install is not changed. It applies only when the DFlash2 runs of that open take the tile, and is ignored with `TURBOSPARK_PREFILL_STEEL=0`, `TURBOSPARK_TENSOR_OPS` or `TURBOSPARK_ANE_PREFILL_DFLASH=1`. The weights become ordinary process memory (about 16 GiB on the 27B) and the open takes several seconds longer. Outputs differ from `0` in the last bits. See [designs/int4-strips.md](designs/int4-strips.md). | unset (`auto` in the app, CLI and server; off elsewhere) |
| `TURBOSPARK_ANE_PREFILL` | Dense Qwen prefill (`runtime`, `ane-prefill` cargo feature) | Opt-in ANE+Steel prefill split, captured at open. `1`, `on` or `split` runs each dense projection class split by output rows between a Core ML program on the Neural Engine and Steel inside chunked prefill; `auto` does that only on Apple Silicon M4+ / A18+ and keeps Steel otherwise; `break` keeps every command-buffer break and host handoff but Steel takes every row (a diagnostic for the handoff cost alone); anything else, including unset, is off. Needs the programs from `TURBOSPARK_ANE_PREFILL_DIR`; missing, failing, or shape-mismatched programs turn the split off for the runner with one warning and prefill runs on Steel. A failed prediction or a non-finite ANE row redoes the micro-batch on Steel. Steps aside while an MTP head is open, and while a DFlash2 drafter is open unless `TURBOSPARK_ANE_PREFILL_DFLASH=1`. Under `TURBOSPARK_ENGAGEMENT=1` a completed split micro-batch prints `[engaged] ane_prefill` (`ane_prefill_break` for `break`). See [SPEEDUP_PLAYBOOK.md](SPEEDUP_PLAYBOOK.md). | unset (off) |
| `TURBOSPARK_ANE_PREFILL_DFLASH` | Dense Qwen prefill with a DFlash2 drafter (`runtime`, `ane-prefill` cargo feature) | Set to `1` to let the ANE+Steel split run with a DFlash2 drafter open. Each split micro-batch then copies the drafter's aux taps into its capture, which widens from 64 to 2048 rows the first time (about 100 MiB at Qwen3.8-27B's shape, computed), and the speculative loop primes the drafter in 2048-token spans instead of 128 so the split's 512-row minimum is reachable. A Steel redo recaptures. Read once. Unset keeps the split off while the drafter is open. See [DFLASH2.md](DFLASH2.md). | unset (off) |
| `TURBOSPARK_ANE_PREFILL_DIR` | Dense Qwen prefill (`runtime`) | Directory of ANE prefill programs (`manifest.json` plus Core ML packages) written by `crates/coreml/tools/gen_ane_prefill_programs.py`, read when the split is on. Unset (or a directory with no `manifest.json`) falls back to the first of `~/.turbospark/models/ane-prefill/qwen38`, `~/.turbospark/ane-prefill/qwen38` and `~/models/ane-prefill/qwen38` that holds one. | unset |
| `TURBOSPARK_ANE_PREFILL_STATS` | Dense Qwen prefill (`runtime`) | Set to `1` to print one counter line per split micro-batch on stderr. | unset |
| `TURBOSPARK_ANE_PREFILL_FAULT` | Dense Qwen prefill (`runtime`) | Diagnostic. The prediction at split point `P` of the first split micro-batch that reaches it fails, once per process, so the Steel redo path can be checked end to end. | unset |
| `TURBOSPARK_ROUTED_PIPELINE` | MoE dispatch (`runtime`) | Set to `0` to disable one-layer-pipelined routed command buffer execution. | `1` (enabled) |
| `TURBOSPARK_ROUTED_BATCH` | MoE prefill (`runtime`) | Set to `1` to run each layer's routed experts as one batched dispatch pair per union-bounded sub-batch during chunked prefill (Gemma 4, gpt-oss, qwen4_exp, and the Qwen MoE batched arm). On Qwen MoE it needs the batched arm and refuses steering and the residual capture by name. On qwen4_exp unset is on by default (2026-12-06) wherever it qualifies and falls back to the per-token arm elsewhere (mapped residency, pilot probe, a bank or wide experiment); `=0` opts out. See `docs/BATCHED_PREFILL.md` and `docs/QWEN4_EXP.md`. | `0` (off); qwen4_exp: unset (auto, on) |
| `TURBOSPARK_QWEN4_GROUPED_MOE` | qwen4_exp prefill (`runtime`) | Set to `1`, beside the routed batch (refused with `TURBOSPARK_ROUTED_BATCH=0`), to run a K-quant install's routed experts as an expert-grouped pair: each sub-batch's routes are grouped by slot and each expert's rows are decoded once per 8-pair chunk, over a 512-wide binding table instead of the 32-expert one. Bit-identical to the sequential walk (`crates/bench/tests/qwen4exp_grouped_prefill_gate.rs`). Refuses non-K-quant routed layers. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_grouped_moe`; the lab counts `grouped_sub_batches`. Unset is on by default (2026-12-06) wherever the routed batch runs and every routed layer is K-quant, off elsewhere; `=0` opts out. See `docs/BATCHED_PREFILL.md`. | unset (auto, on for all-K-quant installs) |
| `TURBOSPARK_QWEN4_PREFILL_MMA` | qwen4_exp prefill (`runtime`) | Set to `1`, beside the grouped pair (refused with `TURBOSPARK_QWEN4_GROUPED_MOE=0`), to run the expert-grouped pair on matrix units: up to 32 pairs per expert chunk, FP32 `simdgroup_matrix`, K-quant weights decoded once per 64-wide block. KL-bounded, not bit-identical; chunking-independent bit for bit. Gate: `crates/bench/tests/qwen4exp_prefill_mma_kl_gate.rs`. Unset is on by default wherever the grouped pair runs (2026-12-06, user decision); `=0` restores the bit-exact grouped pair. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_prefill_mma`. | unset (auto, on with the grouped pair) |
| `TURBOSPARK_QWEN4_PREFILL_Q8_MMA` | qwen4_exp prefill (`runtime`) | Set to `1`, beside `TURBOSPARK_BATCHED_GEMV=1` (refused without it), to run the chunked driver's Q8_0 M-row GEMMs (the batched layer projections, both hyper-connections and the shared expert) on matrix units (`dequant_q8_0_gemm_mma`: 8 weight rows x 8 tokens per FP32 `simdgroup_matrix` tile, scaled per 32-wide block). KL-bounded, not bit-identical; a token's bits do not depend on the batch width, so the result is chunking-independent. Gates: `crates/gpu/tests/dequant_q8_0_gemm_mma_parity.rs`, `crates/bench/tests/qwen4exp_prefill_mma_kl_gate.rs`. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_prefill_q8_mma`. | unset (off) |
| `TURBOSPARK_QWEN4_PREFILL_ROWS` | qwen4_exp prefill (`runtime`) | Diagnostic: rows per chunked prefill micro-batch, `1` to `16`, so an N-row speculative verify can be priced. Out-of-range or unparsable values keep 16. Unquotable, not a default candidate. See `docs/QWEN4_EXP.md`. | unset (16) |
| `TURBOSPARK_QWEN4_VERIFY_MMA` | qwen4_exp MTP verify (`runtime`) | On unless `0`: a speculative verify takes the matrix-unit grouped pair when the prefill does (`TURBOSPARK_QWEN4_PREFILL_MMA`), the default by user decision since 2026-12-09 (`docs/QWEN4_EXP.md`). Speculative greedy then matches plain greedy only within the prefill KL bound (`crates/bench/tests/qwen4exp_verify_mma_kl_gate.rs`, `qwen4exp_mtp_mma_quality_gate.rs`). Set to `0` for the exact arms, where speculative greedy equals plain greedy bit for bit. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_verify_mma`. tslab knob `qwen4_verify_mma` (tslab pins unset to `0`, the exact verify, so its ledgers keep their meaning). | unset (on) |
| `TURBOSPARK_QWEN4_MTP_DEFER` | qwen4_exp adaptive MTP (`runtime`) | Set to `0` to have an adaptive run's plain round (depth 0) prime the MTP head row it owes in its own step, before the trunk's decode, instead of copying the trunk residual to the host and priming the pending rows in one batched pass before the next drafting round (or at 16 pending, or at the run's end). Bit-exact either way (`a_forced_depth_schedule_keeps_the_head_on_the_walk` in `crates/bench/tests/qwen4exp_mtp_gate.rs`); only the plain round's cost moves. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` the deferral prints `[engaged] qwen4_mtp_deferred_prime`. tslab knob `qwen4_mtp_defer`. | unset (deferred) |
| `TURBOSPARK_QWEN4_MTP_FOLLOW` | qwen4_exp MTP head (`runtime`) | Set to `0` to stop an open MTP head following turns the speculative loop does not run (a rate-controlled turn, a plain decode on a session with the head open). On (the default) and with prefix reuse on (the C ABI's default), `produce` takes the head row it owes the way an adaptive plain round does (`TURBOSPARK_QWEN4_MTP_DEFER`), a sequential chunked prefill primes the head per micro-batch, and the next turn's prefix reuse writes the pending rows, so it reuses the conversation instead of re-prefilling it. Off, such a turn leaves the head behind and the next turn re-prefills (the behavior before 2026-12-09). The head never changes the trunk's output; what moves is whether the next turn reuses the prefix or re-prefills it (bit-identical on the exact prefill arms, within the prefill KL bound on the default matrix-unit arm). Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_mtp_follow`. See `docs/QWEN4_EXP.md`. | unset (on) |
| `TURBOSPARK_QWEN4_DEPTH_COSTS` | qwen4_exp adaptive MTP (`runtime`) | `C1,C2,...`: the cost of a drafting round at depth 1, 2, ... in plain decode steps, replacing the built-in table (exact verify `2.1,2.3,3.2`, matrix-unit verify `1.6,1.8,2.3`, both unmeasured per round, `docs/QWEN4_EXP.md`). The adaptive cap is clamped to the entries given. Read once per process; an unparseable value warns and keeps the default. Changes only the depth each round proposes, so output is identical. Prints `[engaged] qwen4_depth_costs_tuned`. tslab knob `qwen4_depth_costs`. | unset (built-in table) |
| `TURBOSPARK_QWEN4_RETAINING_ROLLBACK` | qwen4_exp MTP verify (`runtime`) | `0` restores the restore-and-re-verify rollback on a partially accepted round. Unset keeps the verify's accepted rows by re-running them with no output head. Both bit-exact. A/B switch only. | unset (on) |
| `TURBOSPARK_QWEN4_ROW_STATE` | qwen4_exp MTP verify (`runtime`) | `0` makes a partially accepted round replay its kept rows through the trunk (the retaining rollback before per-row state). Unset, the verify copies the recurrent state (GDN state and conv tails, PLE conv tail and n-gram context) after each of its first rows, up to 4 rows (61.5 MiB each on the 35B-A3B, allocated on first use), and a round that keeps at most that many restores the state after its last kept row directly. Bit-exact either way. Has no effect under `TURBOSPARK_QWEN4_RETAINING_ROLLBACK=0`. Read at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_row_state`. A/B switch only. | unset (on) |
| `TURBOSPARK_QWEN4_VERIFY_BATCHED_HEAD` | qwen4_exp MTP verify (`runtime`) | `0` runs a verify's lm_head one GEMV per row instead of one GEMM per up to 16 rows (K-quant and BF16 heads; other dtypes always run per row). Bit-exact either way. A/B switch only. | unset (on) |
| `TURBOSPARK_ROUTED_BATCH_OVERLAP` | Qwen MoE prefill (`runtime`) | Set to `1`, beside `TURBOSPARK_ROUTED_BATCH=1`, to read ahead: each sub-batch's experts are planned around the slots the in-flight sub-batch reads and streamed while it runs on the GPU, bound into a second argument buffer. Byte-identical to the routed batch without it (slot choice only). Pays only where the cache holds two 32-expert unions (64 slots and up); where the misses do not fit it falls back to wait-then-plan. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` a sub-batch that read ahead prints `[engaged] routed_batch_overlap`, and the lab's phase records count them (`routed_read_aheads`). See `docs/BATCHED_PREFILL.md`. | unset (off) |
| `TURBOSPARK_METAL_KERNEL_WARMUP` | Qwen affine-MoE text (`runtime`) | Set to `1` to prepare selected Metal pipelines during open. Experimental; unsupported configurations are refused. Applies to Rust/Metal text, not Swift MLX images. See [scope and results](MOE_STARTUP.md#compile-only-kernel-preparation). | unset (off) |
| `TURBOSPARK_BATCHED_GEMV` | Qwen GDN / MoE prefill (`runtime`) | Controls batched resident weight reads (M-row GEMMs on Steel at 64-row micro-batch). Unset is auto (default on for INT4 installs like Qwen 3.6, Ornith 35B, and on dense Qwen GDN for INT8 installs and image prompts too since 2026-12-11); `=1` forces with by-name refusals; `=0` opts out to the byte-identical per-token arm. BF16 installs (MiniCPM-V 4.7) keep the per-token arm. On Muse Glimmer unset takes the batched arm for text prompts (16-row micro-batches, bit-identical); image prompts and a TurboQuant KV cache keep the per-token loop, `=0` always does, and `=1` refuses by name where the arm cannot serve. On qwen4_exp unset is on (2026-12-06) for every text prompt outside a bank or wide experiment; an image prompt keeps the per-token cb1. See [BATCHED_PREFILL.md](BATCHED_PREFILL.md). | unset (auto, on for INT4 and qwen4_exp) |
| `TURBOSPARK_FLINT_CHUNKED_PREFILL` | Flint prefill (`runtime`) | The layer-batched chunk driver is the default: one command buffer per layer carries all M tokens' attention (still per token: sinks, ring, NoPE), the dense lead's FFN and the INT8 router GEMV, and the routed half then runs per token, pipelined across two banks so the expert pread for token t+1 overlaps the GPU running token t. Read once. Set to `0` to restore the sequential token-by-token walk. The two arms are byte-identical (a runtime test per arm and the lab's bit-exact quality gate pin it); the default flipped on the lab's clean paired win, +38.2% prefill tok/s (95% CI [+33.6%, +41.8%], bit-exact, ledger `flint-sweep-20261028`, finding `flint.chunked-prefill-clean-2026-10-28`). Refuses `TURBOSPARK_BATCHED_GEMV` and `TURBOSPARK_ROUTED_BATCH` by name on a Flint prefill chunk. See [FLINT.md](FLINT.md). | on (`0` restores the walk) |
| `TURBOSPARK_MISTRAL5_CHUNKED_PREFILL` | Mistral 5 prefill (`runtime`) | The chunk driver is the default: each layer takes the whole chunk and reads each routed expert once. Set to `0` to walk the same chunk token by token. Byte-identical either way. It also sets the default chunk: 1,024 tokens with the driver on, the usual 128 with it off, and `--prefill-chunk 128` cannot be told from the default and also gives 1,024, so use `TURBOSPARK_PREFILL_CHUNK=128` for a real 128. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] mistral5_chunked_prefill`. tslab knob `mistral5_chunked_prefill`. See [BATCHED_PREFILL.md](BATCHED_PREFILL.md). | on (`0` restores the walk) |
| `TURBOSPARK_MISTRAL5_DECODE_OVERLAP` | Mistral 5 decode (`runtime`) | The default: a decode step picks each layer's experts before its mixer and reads them while the mixer runs. Set to `0` to run the mixer first and read on an idle GPU. Byte-identical either way. Does not affect the chunk driver, which always routes first. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] mistral5_decode_overlap`. tslab knob `mistral5_decode_overlap`. See [SPEEDUP_PLAYBOOK.md](SPEEDUP_PLAYBOOK.md). | on (`0` restores the mixer-first order) |
| `TURBOSPARK_LFM3_CHUNKED_PREFILL` | LFM3 prefill (`runtime`) | Set to `0` to run LFM3's prefill chunks through the per-token loop instead of the M-row driver (`families/lfm3/prefill.rs`). Read once. Default on for INT4-affine installs; the GGUF Q8_0 install has no batched GEMM and stays sequential either way. With `TURBOSPARK_PREFILL_STEEL=0` and `TURBOSPARK_PREFILL_ROWS_ATTN=0` the driver is bit-exact against sequential prefill; the default arm is KL-bounded. See [LFM3_PHASE0.md](LFM3_PHASE0.md). | unset (on) |
| `TURBOSPARK_LFM3_FUSED_FFN` | LFM3 decode (`runtime`) | Set to `0` to run LFM3 decode's FFN gate, up and silu as three dispatches instead of the fused INT4 GEMV (`gpu::encode_gate_up_act_gemv`). Read once. Bit-exact either way; INT4 installs only, so the GGUF Q8_0 install keeps the chain. See [LFM3_PHASE0.md](LFM3_PHASE0.md). | unset (on) |
| `TURBOSPARK_FLINT_DEBUG` | Flint forward pass (`runtime`) | Set to `1` to report, at each MoE layer's mid-layer sync, any residual or router value that is non-finite or past 2000 (FP16 overflows at 65504, so 2000 leaves room to see a value approaching it). Exists because FP16 range is Flint's open risk. Adds a readback per layer, so it perturbs timing. | unset |
| `TURBOSPARK_FLINT_ROUTER_DUMP` | Flint forward pass (`runtime`) | File path. Appends one record per MoE layer per token: `position` (u32), `layer` (u32), the post-attention-norm MoE input as little-endian f16, then the INT8 router's logits as little-endian f32. Exists to measure the INT8 router against the checkpoint's BF16 original on real hidden states. Diagnostic only. | unset |
| `TURBOSPARK_EXPERT_RESIDENCY` | MoE runtime (`runtime`) | Set to `mapped` to read routed experts in place from mmap rather than pinned slot cache. Since the `--expert-residency` flag this is the `auto` arm's fallback: honored when the request left the mode at `auto`, ignored under an explicit `streamed`/`mapped` (`runtime::resolve_expert_residency` is the one resolver). `resident` asks for resident experts the same way (`runtime::resident_experts_decision`), refused by name on a family without the flow; `TURBOSPARK_INKLING2_RESIDENT_EXPERTS=1` is the older spelling of that request. | unset |
| `TURBOSPARK_INKLING2_KEEPWARM_MS` | Inkling 2 resident installs (`runtime`) | An interval of 50 to 5000 ms turns on the bounded keep-warm: a thread names every resident expert buffer and the trunk once per interval while the runner is idle, so macOS keeps them mapped and the first pass after 1 to 2 s idle skips a 150 to 260 ms remap (KERN-05, `docs/designs/speedup-kern.md`). It stops `TURBOSPARK_INKLING2_KEEPWARM_WINDOW_S` (1 to 3600, default 120) after the last pass and skips ticks under memory pressure. A bad value, or the knob on a streamed install, fails the open. | unset (off) |
| `TURBOSPARK_EXPERT_SLOTS_WIRED` | MoE runtime (`runtime`) | Overrides the `expertSlotsWiring` request (`auto`). Unset follows the request: `auto` wires (`mlock`) the streamed expert slot cache on qwen4_exp at twice the auto slot budget (`WIRED_HEADROOM_FRACTION`), checks the OS wire limit first, and falls back to an unwired cache at the usual budget when the limit or the lock refuses; other families stay unwired. `1` wires any streamed family and refuses the open if the lock fails (`ulimit -l`, `vm.user_wire_limit`). `0` never wires. Wired pages are taken from the rest of the system for the process lifetime. Byte-identical output. Under `TURBOSPARK_ENGAGEMENT=1` a wired open prints `[engaged] expert_slots_wired`. See `docs/QWEN4_EXP.md`. | unset (auto) |
| `TURBOSPARK_QWEN4_SHARED_CB` | qwen4_exp decode (`runtime`) | The shared expert is encoded on its own command buffer, committed after the router pass and before the blocking routed-expert read, so it runs under the read instead of after it. Same kernels and inputs, so byte-identical. Sequential decode only; prefill keeps the shared expert in the routed pass. Default on since 2026-12-04 by user decision on noise-level evidence; set to `0` to restore the inline shared expert. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` the on path prints `[engaged] qwen4_shared_cb`. Not the same switch as `TURBOSPARK_SHARED_CB`, which qwen4_exp does not read. See `docs/QWEN4_EXP.md`. | on (`0` disables) |
| `TURBOSPARK_QWEN4_PLE_PREFETCH` | qwen4_exp decode (`runtime`) | Set to `1` to read and dequantize the PLE n-gram rows on a host thread started at the top of the token and joined at the PLE layer, instead of inline at that layer. Byte-identical. Sequential decode only. Captured at open. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qwen4_ple_prefetch`. No real-model verdict yet; see `docs/QWEN4_EXP.md`. | unset (off) |
| `TURBOSPARK_KV_BITS` | `tslab-worker` / `runtime` (`kv_quant_from_env`) | TurboQuant KV-cache quantization width (`off\|2\|3\|3.5\|4\|6`), read at open by `tslab-worker` so `tslab ab`/`tslab sweep` can compare quantized KV against FP16. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] kv_bits_<width>` (`kv_bits_2`, `kv_bits_3`, `kv_bits_3_5`, `kv_bits_4`, `kv_bits_6`). See [TRUBOQUANT.md](TRUBOQUANT.md). | unset (`off`) |
| `TURBOSPARK_QSA_INDEX_POOL` | qwen4_exp QSA (`runtime`) | Set to `1` to enable pool-then-discard raw-key ring buffering for the QSA block indexer (`qsa_index_pool`, `0` or unset keeps full raw history). Captured at open; `=1` currently refuses at open until the raw-key ring experiment lands. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qsa_index_pool`. | unset (`0`) |
| `TURBOSPARK_QSA_LOOKAHEAD_DIAG` | qwen4_exp QSA (`runtime`) | Diagnostic. Set to `1` to log per-step temporal and cross-layer Jaccard overlap of selected QSA blocks to stderr (`[qsa-lookahead]`). Adds GPU-to-host readback inside the decode loop, so runs with it set are unquotable. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] qsa_lookahead_diag`. | unset (`0`) |
| `TURBOSPARK_QWEN4_TAP_FILE` | qwen4_exp runtime (`runtime`) | Path. Appends, per produced position, the mean of the hyper-connection streams after the layers in `TURBOSPARK_QWEN4_TAP_LAYERS` (default `5,15,25,35,45`), the DFlash2 drafter's context features. Forces token-by-token prefill so every prompt position is captured. Diagnostic, never a timing arm. See `docs/QWEN4_EXP.md`. | unset |
| `TURBOSPARK_QWEN4_TAP_LAYERS` | qwen4_exp runtime (`runtime`) | Comma-separated zero-based layers for `TURBOSPARK_QWEN4_TAP_FILE`. | `5,15,25,35,45` |
| `TURBOSPARK_VISION_RESIDENCY` | Vision tower (`runtime`) | Set to `mapped` to read vision tower blocks out of mapped memory rather than pinned slots. | unset |
| `TURBOSPARK_SPEC_STATS` | Speculative decoding (`runtime`) | Set to `1` to log speculative acceptance rate per block position and rollback counts to stderr. | unset |
| `TURBOSPARK_ADAPTIVE_DEPTH` | Speculative decoding (`runtime`) | Tuning for `--speculative adaptive`: `LOW,MID,HIGH,DROP`, the clean rounds needed to climb from depth 2-3, 4 and 5+, and the missed proposals that drop one step. Read once per process. For A/B and replay (`tslab depth-replay`); an unparseable value warns and keeps the default. Not read on qwen4_exp, whose adaptive run is priced instead (`TURBOSPARK_QWEN4_DEPTH_COSTS`). | `8,6,4,2` |
| `TURBOSPARK_MTP_DRAFT` | MTP drafter (`runtime`) | Draft block depth (positive integer) or policy (`0` to disable, unset for `auto`). On qwen4_exp `auto` builds a present head at depth 2 (by user decision since 2026-12-09) and opens plain with the reason when the open cannot serve it (vision, non-streamed residency, no room beside the window); an explicit depth needs a grafted head (`turbospark-model graft-mtp`) and streamed expert residency, or fails the open. On mistral_large5 `auto` leaves the head closed; a depth of 1 to 15 opens it (`docs/MTP.md`). | unset (`auto`) |
| `TURBOSPARK_MTP_DUMP` | MTP drafter (`runtime`) | Directory path to dump MTP intermediate hidden states for validation scripts. | unset |
| `TURBOSPARK_DFLASH_DRAFT` | DFlash2 drafter (`runtime`) | DFlash2 draft block depth (positive integer) or policy (`0` to disable, unset for `auto`). | unset (`auto`) |
| `TURBOSPARK_DFLASH_TREE` | DFlash2 drafter (`runtime`) | Set to `0` to verify the selector's chain per greedy DFlash2 round. On (the default), a round verifies a best-first tree of `block` nodes instead, at the same row count (anchor plus block). Accepted nodes are compacted back to consecutive rows before the round-end commit. Needs the lazy GDN tape, the GQA-shared decode attention and a GDN key dim baked at 128; anything else, adaptive depth, and budget-shortened rounds keep the chain. Read once. Lossless (every committed token is the target's greedy pick). See [KAPITSA_KERNELS.md](KAPITSA_KERNELS.md), lever 4. | unset (on) |
| `TURBOSPARK_DFLASH_CHUNKED_PREFILL` | DFlash2 drafter, and Inkling 2 DSpark (`runtime`) | Set to `0` to prefill a DFlash2 run (or an Inkling 2 DSpark run) token by token. On (the default), the dense qwen chunked prefill driver takes the prompt and encodes the drafter's per-layer aux captures beside the trunk, then context-writes each micro-batch into the drafter's KV in 16-row slices, leaving the last prompt row for the first round exactly as the token walk does. Read once. The per-token and scalar batched arms are bit-exact against the walk; the Steel arm (the default) moves the prompt's numerics within the chunked MTP prefill's bound. See [DFLASH2.md](DFLASH2.md). Resident Inkling 2 primes DSpark or DFlash2 from its own chunked panels instead; see [INKLING2_PHASE0.md](INKLING2_PHASE0.md), "Block drafter prefill". | unset (on) |
| `TURBOSPARK_ROUTER_HIST` | MoE runtime (`runtime`) | File path to dump per-layer expert selection frequency histogram (JSON) at exit. | unset |
| `TURBOSPARK_ROUTER_TRACE` | MoE runtime (`runtime`) | Set to collect sequential top-k expert selection trace into histogram output. | unset |
| `TURBOSPARK_ROUTER_TRACE_TOPM` | MoE diagnostics (`runtime`) | With `TURBOSPARK_ROUTER_TRACE`, record each routed pass's M highest router logits and ids plus the full row's log-sum-exp and minimum (`topm_*` fields), for `scripts/expert_policy_replay.py --substitute`. Clamped to [top_k, experts]. Only families that read the router row on the host record it (`qwen`, `qwen4`); other groups are padded with null scores. | unset |
| `TURBOSPARK_ROUTER_BATCHES` | MoE runtime (`runtime`) | Set to `1` to add per-batch rows (reset epoch, phase, layer, token range, ordered routes, streaming-cache counters) to the `TURBOSPARK_ROUTER_HIST` output. Read with `scripts/moe_route_replay.py`. | unset |
| `TURBOSPARK_ROUTER_BATCH_LIMIT` | MoE runtime (`runtime`) | Maximum stored selections for `TURBOSPARK_ROUTER_BATCHES`. Past it the output is marked `truncated`. | `1000000` |
| `TURBOSPARK_PILOT_PROBE` | MoE runtime (`runtime`) | Set to `1` to probe one-layer-ahead router prediction; set to `self` to validate probe self-recall. | unset |
| `TURBOSPARK_FFN_HIST` | Dense FFN (`runtime`) | File path to dump dense FFN neuron activation frequency histogram (JSON) at exit (museGlimmer). | unset |
| `TURBOSPARK_VISION_OVERFLOW` | Vision tower (`runtime`) | File path to dump vision attention overflow and peak activation tensors. | unset |
| `TURBOSPARK_RESID_CAPTURE` | Forward pass (`runtime`) | File path to dump residual stream activations (JSON) at prefill-to-decode transition. | unset |
| `TURBOSPARK_GDN_LAZY_TAPE` | Speculative verify and rollback (`runtime`) | Set to `0` to disable lazy tape optimization during speculative verification and revert to eager checkpoint copy. Default `1` records rank-1 conv and delta updates during verify and folds only accepted updates back into recurrent state at round end. See [SPEEDUP_PLAYBOOK.md](SPEEDUP_PLAYBOOK.md). | `1` (enabled) |
| `TURBOSPARK_GDN_DK128` | GDN delta kernels (`gpu`) | Set to `0` to keep every gated-DeltaNet delta kernel (decode, eager and lazy prefill, state fold) on the runtime key-dim loop instead of the build with `Dk = 128` baked in. Default on; the baked build is bit-identical and only applies when the key head dim is 128. Read once per process, so an A/B needs a fresh process per arm. Prints `[engaged] gdn_dk128` when the baked build runs. See [KAPITSA_KERNELS.md](KAPITSA_KERNELS.md) and [KERNEL_MODES.md](KERNEL_MODES.md). | `1` (enabled) |
| `TURBOSPARK_QWEN_FUSED_FFN` | Qwen dense / MoE (`runtime`) | Set to `0` to disable fused INT4 FFN dispatches (gate+up+act in one kernel pass) in Qwen dense tails and shared experts. Default `1` (enabled). | `1` (enabled) |
| `TURBOSPARK_QWEN_BATCHED_ROW_OPS` | Qwen batched prefill / verify (`runtime`) | Set to `0` to restore the per-row form of small ops (RMSNorm, RoPE, gate/act, residual adds). Default `1` encodes them into a single multi-row dispatch. | `1` (enabled) |
| `TURBOSPARK_PREFILL_STEEL` | Dense Qwen, LFM3 and Muse Glimmer text prefill (`runtime`) | Set to `0` to opt out of the Steel matrix-multiplication prefill path on INT4 dense models and fall back to the scalar kernel. Default `1` (on for INT4). | `1` (on for INT4) |
| `TURBOSPARK_PREFILL_SMALL_N` | Dense Qwen and LFM3 prefill (`runtime`) | Set to `0` to run INT4 projections too narrow for a whole Steel tile (Qwen3.8's 48-row GDN `in_proj_a`/`in_proj_b`) on the scalar GEMM's 16-row slices again. Default `1`: up to 96 rows of batch they run the 8-row matrix-unit tile, wider batches the Steel edge tile. Only on the chunked-prefill scratch that already accepted Steel's rounding, so decode and speculative verify are unchanged. Read once per process. Prints `[engaged] prefill_small_n`. | `1` (on with Steel) |
| `TURBOSPARK_TENSOR_OPS` | Dense Qwen and LFM3 prefill, qwen4_exp routed experts (`runtime`) | Experimental, read once. `1` runs Metal 4 tensor-op (`matmul2d`) kernels, the path M5-class GPUs run on their per-core matrix units. Dense: the INT4 GEMMs that would take Steel (same operands, different reduction order, only on the scratch that already accepted Steel's rounding). qwen4_exp: the matrix-unit grouped MoE pair (`TURBOSPARK_QWEN4_PREFILL_MMA`) is replaced by an FP16-operand tensor-op form with the same chunks, which also reaches speculative verify while `TURBOSPARK_QWEN4_VERIFY_MMA` is on. Needs macOS 26; where a kernel does not compile it says so once on stderr and the current one runs. Correct on M4 Max, unmeasured on any M5, so off everywhere. Prints `[engaged] tensor_ops`, plus `prefill_tensorop` or `qwen4_prefill_tensorop`. See [tensor ops](designs/tensor-ops.md). | unset (off) |
| `TURBOSPARK_PREFILL_ROWS_ATTN` | Dense Qwen and LFM3 prefill (`runtime`) | Set to `0` to disable rows-batched prefill attention and restore per-token attention. Default `1` (enabled). | `1` (enabled) |
| `TURBOSPARK_GPU_FAMILY` | Every Metal context (`gpu`) | A number that lowers the Apple GPU family the runner believes it is on (`7` is M1, `8` is M2, `9` is M3 and M4). It cannot raise it. Below 9, dense prefill splits a chunk over several command buffers, RoPE uses `precise::` trig, and multi-row prefill attention is compiled and checked against its thread limit before it is chosen. For running that path on a newer Mac. It has not run on an M1 or M2. Read when a context opens. See [SPLASH_KERNELS.md](SPLASH_KERNELS.md). | unset (the device's family) |
| `TURBOSPARK_PREFILL_LAYERS_PER_BUFFER` | Dense prefill (`runtime`) | Layers a dense prefill chunk encodes before it commits a command buffer and opens the next. `0` keeps the whole chunk in one. Output is bit-identical at any value. The default is one buffer, and 4 layers on GPUs older than Apple9, where macOS can abort a buffer that runs for seconds. Read when a context opens. Under `TURBOSPARK_ENGAGEMENT=1` prints `[engaged] prefill_layer_split`. See [SPLASH_KERNELS.md](SPLASH_KERNELS.md). | unset (`0`; `4` below Apple9) |
| `TURBOSPARK_MTP_BATCHED_PRIME` | Qwen MTP priming (`runtime`) | Set to `0` to prime MTP drafter states per row rather than in a batched multi-row dispatch. Default `1` (enabled). | `1` (enabled) |
| `TURBOSPARK_ATTN_DECODE_KERNEL` | Attention decode (`gpu`) | Attention decode kernel selection override (`gqa` for the GQA-shared decode partial, `barrier` for single-threadgroup barrier decode). Unset is automatic: the GQA-shared kernel is the default for the dense Qwen GDN family and, since the 2026-10-29 lab flip (mistral7b +5.7%, qwen2 +3.9%, qwen3-8b +5.4%, qwen3vl +19.8%, spark25 +3.9% decode at a ~450-token prompt; both arms decoded identical 64-token greedy output, no KL gate run; `crates/lab/families/*.json`), dense Llama (not Mixtral), Qwen2, Qwen3, Qwen3-VL and Spark 2.5. Muse Glimmer takes it since 2026-12-21, on a KL gate and a paired timing run on 1.5. Qwen3-MoE (its gqa arm decoded different tokens with no moe_kl gate) keeps barrier with every other family until their own A/B and quality gate land, and the encoder falls back to barrier for any shape `attention_decode_gqa_one_row_supported` rejects (head_dim 64, or a group over 8 that does not split evenly into sub-groups of 8 or fewer). | unset (auto: gqa where measured) |
| `TURBOSPARK_METAL_PIPELINE_CACHE` | Metal pipeline compilation (`gpu`) | Set to `1` to enable persistent Metal binary archive pipeline caching to disk. | unset (off) |
| `TURBOSPARK_METAL_CACHE_DIR` | Metal pipeline compilation (`gpu`) | Directory for persistent Metal pipeline cache files. | unset (`~/.turbospark/cache`) |
| `TURBOSPARK_METAL_PRECOMPILED` | Metal pipeline loading (`gpu`) | Set to `1` to load precompiled metallib binary shaders instead of compiling shader source at runtime. | unset (off) |
| `TURBOSPARK_METAL_PRECISE_MATH` | Metal pipeline compilation (`gpu`) | Set to `1` to compile Metal shaders with precise floating-point math (`-fno-fast-math`). | unset (off) |
| `TURBOSPARK_ROUTER_LOGITS_LAYER` | MoE diagnostics (`runtime`) | Zero-based layer index specifying which layer to record router logits from when `TURBOSPARK_ROUTER_HIST` is set. | unset |
| `TURBOSPARK_ROUTER_LOGITS_PASS` | MoE diagnostics (`runtime`) | Zero-based pass index specifying which forward pass to record router logits from when `TURBOSPARK_ROUTER_HIST` is set. | unset |
| `TURBOSPARK_ROUTER_EVENT` | MoE dispatch (`runtime`) | Set to `0` to disable Metal shared event synchronization between router GEMV and expert dispatch, falling back to command-buffer boundaries. | `1` (enabled) |
| `TURBOSPARK_MOONSHINE_DEVICE` | Moonshine speech path (`runtime`) | Backend device for Moonshine ASR model execution: `cpu` or `metal`. | unset (`cpu`) |
| `TURBOSPARK_WHISPER_DEVICE` | Whisper speech path (`runtime`) | Set to `cpu` to force the CPU reference execution path. On any other value (or unset) the runner builds the Metal engine when a device initializes and falls back to CPU on any engine error. See [WHISPER](WHISPER.md). | unset (Metal when available) |
| `TURBOSPARK_WHISPER_PROFILE` | Whisper speech path (`runtime`) | Set to `1` to print per-window phase timings (mel, encode, cross caches, decode) and per-step pass wall/GPU-busy lines to stderr. With `TURBOSPARK_DISPATCH_PROFILE=1` also prints the per-kernel ranking at the end of the run. Attribution only, never a benchmark row. | unset |
| `TS_STT_TEST_MODEL` | Whisper tests (`runtime`, `ffi`) | Names an installed speech model directory for the real-model, cross-device, and FFI surface tests. Unset skips those tests. | unset |
| `TURBOSPARK_INKLING2_DSPARK` | Inkling 2 (`runtime`) | Directory holding the DSpark drafter (`mtp.safetensors`, `config.json`); overrides `<install>/dspark/`. | unset (install's `dspark/`) |
| `TURBOSPARK_INKLING2_DFLASH2` | Inkling 2 (`runtime`) | Directory holding the DFlash2 block drafter (`model.safetensors`, `config.json`); overrides `<install>/dflash2/`. See [`docs/DFLASH2.md`](DFLASH2.md). | unset (install's `dflash2/`) |
| `TURBOSPARK_INKLING2_VERIFY_CUT` | Inkling 2 DSpark (`runtime`, `gpu`) | Probability threshold (for example `0.6`): verify only the leading draft proposals whose running probability product stays at or above it. Lossless, the round is only shorter. Read once. A value outside the open interval (0, 1) or not a number warns and leaves the cut off; DSpark only (DFlash2 has no cut). | unset (off) |
| `TURBOSPARK_INKLING2_CHUNKED_PREFILL` | Inkling 2 (`runtime`) | `0` restores the per-token prefill loop instead of chunked prefill (resident native-expert installs). | unset (chunked) |
| `TURBOSPARK_INKLING2_PREFILL_MMA` | Inkling 2 (`runtime`, `gpu`) | `0` selects the bit-exact scalar expert pair in chunked prefill instead of the matrix-unit form. | unset (matrix units) |
| `TURBOSPARK_INKLING2_FUSED` | Inkling 2 (`runtime`) | `0` restores the separate (unfused) decode kernels. | unset (fused) |
| `TURBOSPARK_INKLING2_PREWARM` | Inkling 2 (`runtime`) | `0` skips the open-time GPU touch of the resident buffers. | unset (on) |
| `TURBOSPARK_INKLING2_TRACE` | Inkling 2 (`runtime`) | `1` prints one per-token timing split line to stderr. | unset |
| `TURBOSPARK_SPEC_PROMPT_COPY` | speculative decoding (`runtime`) | `0` turns off greedy prompt-copy drafting rounds. | unset (on) |
| `TURBOSPARK_MTP_CHUNKED_PREFILL` | dense qwen MTP (`runtime`) | `0` primes the MTP head with the per-token walk instead of chunked prefill. | unset (chunked) |
| `TURBOSPARK_VOICE_ISOLATOR_DEVICE` | voice isolator (`runtime`, `turbospark-enhance`) | `cpu` keeps the voice isolator on the CPU. | unset (Metal) |

---

## 5. Model Catalog and Hardware Detection

| Variable | Affected Binaries | Purpose | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_TEST_CHIP` | `turbospark-model recommend` | Override probed Apple Silicon chip model string (e.g. `Apple M3 Max`) for recommendation tests. | probed hardware chip |
| `TURBOSPARK_PROBE_SLOTS` | `turbospark-model probe` | Override expert cache slot count used in probe arithmetic. | calculated / default |

---

## 6. Integration Test Oracles and Benchmark Installations

The integration tests and benchmark oracle suites (`turbospark-bench`, `turbospark-repack`, `turbospark-server`) and the runtime's opt-in audio model tests use dedicated variables pointing to installed `.gturbo` model directories or fixture artifacts:

### Model Installation Directories
- `TURBOSPARK_GEMMA4_INSTALL_DIR`: Local Gemma 4 install directory.
- `TURBOSPARK_GEMMA4_GGUF_INSTALL_DIR`: Local Gemma 4 GGUF repack directory.
- `TURBOSPARK_GEMMA4_IQ_INSTALL_DIR`: Local Gemma 4 IQ-quantized install directory.
- `TURBOSPARK_QWEN2_INSTALL_DIR`: Local Qwen2/Qwen2.5 install directory (repack streaming test).
- `TURBOSPARK_QWEN2_DENSE_INSTALL_DIR`: Local Qwen2/Qwen2.5 install directory (bench oracles and logit dump).
- `TURBOSPARK_QWEN2_GGUF_Q3KM_INSTALL_DIR`: Local Qwen2.5 GGUF Q3_K_M install directory.
- `TURBOSPARK_QWEN2_GGUF_Q4KM_INSTALL_DIR`: Local Qwen2.5 GGUF Q4_K_M install directory.
- `TURBOSPARK_QWEN3_DENSE_INSTALL_DIR`: Local dense Qwen3 (0.6B regression) install directory.
- `TURBOSPARK_QWEN35_INSTALL_DIR`: Local Qwen 3.5 install directory.
- `TURBOSPARK_QWEN36_INSTALL_DIR`: Local Qwen 3.6 install directory.
- `TURBOSPARK_QWEN36_GGUF_INSTALL_DIR`: Local Qwen 3.6 GGUF repack directory.
- `TURBOSPARK_QWEN38_INSTALL_DIR`: Local Qwen 3.8 install directory.
- `TURBOSPARK_QWEN38_MTP_INSTALL_DIR`: Local Qwen 3.8 MTP install directory.
- `TURBOSPARK_QWEN38_DFLASH2_INSTALL_DIR`: Local Qwen 3.8 DFlash2 install directory.
- `TURBOSPARK_QWEN38_VISION_INSTALL_DIR`: Local Qwen 3.8 Vision install directory.
- `TURBOSPARK_QWEN38_TRUNK_INSTALL_DIR`: Local text-trunk install directory paired with a standalone vision tower sidecar.
- `TURBOSPARK_QWEN3MOE_INSTALL_DIR`: Local Qwen MoE install directory.
- `TURBOSPARK_QWEN3VL_INSTALL_DIR`: Local Qwen3-VL text-trunk install directory.
- `TURBOSPARK_QWEN3VL_VISION_INSTALL_DIR`: Local Qwen3-VL combined deepstack vision install directory.
- `TURBOSPARK_QWEN4EXP_INSTALL_DIR`: Local Qwen3.8-Flash-Next REAP-288 install directory.
- `TURBOSPARK_MISTRAL_INSTALL_DIR`: Local Mistral install directory.
- `TURBOSPARK_MIXTRAL_INSTALL_DIR`: Local Mixtral install directory.
- `TURBOSPARK_DENSE_LLAMA_INSTALL_DIR`: Local Dense Llama install directory.
- `TURBOSPARK_GPTOSS_INSTALL_DIR`: Local GPT-OSS install directory.
- `TURBOSPARK_MUSEGLIMMER_INSTALL_DIR`: Local MuseGlimmer install directory.
- `TURBOSPARK_DSV2_INSTALL_DIR`: Local DeepSeek-V2-Lite install directory.
- `TURBOSPARK_MINIMAX_INSTALL_DIR`: Local MiniMax-M2 install directory.
- `TURBOSPARK_SPARK_INSTALL_DIR`: Local Spark-X2.5-4B install directory.
- `TURBOSPARK_BONSAI2_INSTALL_DIR`: Local Bonsai-2 (Hadamard-folded ternary) install directory.
- `TURBOSPARK_TERNARY_INSTALL_DIR`: Local ternary quantized model install directory.
- `TURBOSPARK_MTP_INSTALL_DIR`: General MTP test install directory.
- `TURBOSPARK_DFLASH2_INSTALL_DIR`: General DFlash2 test install directory.
- `TURBOSPARK_ORNITH35B_INSTALL_DIR`: Local Ornith 35B install directory.
- `TURBOSPARK_ORNITH35B_GGUF_INSTALL_DIR`: Local Ornith 35B GGUF install directory.
- `TURBOSPARK_ORNITH9B_INSTALL_DIR`: Local Ornith 9B install directory.
- `TURBOSPARK_KV_QUANT_INSTALL_DIR`: Local install directory for the KV quantization probe.

### Logit Dump, Parity, and Vision Fixtures
- `TURBOSPARK_LOGIT_DUMP_DIR`: Directory containing baseline logit dumps for cross-engine KL divergence verification.
- `TURBOSPARK_LOGIT_DUMP_COLD`: Set to evaluate cold start logit consistency.
- `TURBOSPARK_IMAGE_INSTALL_DIR`: Local image-generation install directory (Z-Image fixtures).
- `TURBOSPARK_ZIMAGE_MLX_INSTALL_DIR`: Local MLX Z-Image-Turbo install directory (parity fixtures).
- `TURBOSPARK_VISION_PAGE`: Path to single image file for vision backend test runs.
- `TURBOSPARK_VISION_DUMP_DIR`: Output directory for dumped vision embeddings.
- `TURBOSPARK_VISION_KLD_DIR`: Directory containing reference vision logits for KL divergence tests.
- `TURBOSPARK_VISION_ORACLE_PAGES_DIR`: Directory of test images for vision oracle suites.
- `TURBOSPARK_VISION_REPLAY_ROWS`: Number of rows to replay during vision tests.
- `TURBOSPARK_VISION_TOKENIZER_DIR`: Path to external vision tokenizer directory if separated from model weights.

### Steering and Directional Vectors
- `TURBOSPARK_PROBE_INSTALL_DIR`: Model directory used for steering probe runs.
- `TURBOSPARK_STEERING_VECTOR`: Path to raw `.f32` steering direction vector.
- `TURBOSPARK_STEERING_ALPHAS`: Comma-separated list of alpha scaling multipliers for steering sweep.
- `TURBOSPARK_STEERING_BANDS`: Layer band specification for steering application (e.g. `10-20`).
- `TURBOSPARK_STEERING_MODE`: Directional steering mode (`add`, `project`, etc.).
- `TURBOSPARK_STEERING_SCALE`: Global scaling multiplier for steering interventions.
- `TURBOSPARK_STEERING_PROMPT`: Text prompt used during steering evaluations.
- `TURBOSPARK_CONTROL_VECTOR`: Path to primary control vector file.
- `TURBOSPARK_FOREIGN_CONTROL_VECTOR`: Path to control vector from a foreign architecture to test refusal.

### Audio and Embedding Fixtures
Variables for the runtime's opt-in (`#[ignore]`d) audio and embedding tests; every test skips when its variable is unset. Embedding tests that use the shared `model_dir` helper fall back to `~/models/embeddings/<name>` first and skip only when that directory is also missing.

- `TURBOSPARK_TEST_OMNIVOICE`: Local OmniVoice install directory (`mlx-community/OmniVoice-8bit`). Gates the OmniVoice encode-parity test and the reference-transcript A/B.
- `TURBOSPARK_TEST_OMNIVOICE_REF`: Directory holding `reference_24k.npy` and `reference_codes.npy` from the tools run against the Python reference tokenizer, for the cross-engine encode parity test.
- `TURBOSPARK_TEST_OMNIVOICE_AB_OUT`: Optional output directory for the reference-transcript A/B's 24 kHz clips.
- `TURBOSPARK_TEST_LIBRISPEECH_WAV`: 16 kHz mono WAVs of LibriSpeech test-clean named `<utterance id>.wav` (default `~/models/librispeech/LibriSpeech/wav16k`), the reference pool for the A/B.
- `TURBOSPARK_PARAKEET_REDUX_MODEL`: Local Parakeet Redux install directory (default `~/models/parakeet-redux`). The CPU transcription oracle for the A/B, and the install the Core ML Parakeet tests compare against.
- `TURBOSPARK_FISH_DRAMA3_INSTALL_DIR`: Local Fish-Drama3 audio model directory.
- `TURBOSPARK_HUMANIZER_INSTALL_DIR`: Local Humanizer model directory.
- `TURBOSPARK_GLMASR_DIR`: Pinned GLM-ASR model directory for speech tests.
- `TURBOSPARK_QWEN3_ASR_DIR`: Pinned Qwen3-ASR model directory.
- `TURBOSPARK_QWEN3_ASR_WAV`: Reference WAV file for Qwen3-ASR tests.
- `TURBOSPARK_EMBEDDINGGEMMA2_COREML_MODEL`: Local Core ML EmbeddingGemma2 model directory.
- `TURBOSPARK_UNLIMITED_OCR_COREML_MODEL`: Local Core ML Unlimited OCR model directory.
- `TURBOSPARK_AUDIO_REAL_INSTALL`: Set to `1` with explicit `TURBOSPARK_HOME` to run live audio download and verification tests.

### Repack and Upstream Comparison
- `TURBOSPARK_LLAMACPP_DIR`: Path to local `llama.cpp` build directory for cross-engine parity tests.
- `TURBOSPARK_LLAMACPP_NGL`: Number of GPU layers offloaded in `llama.cpp` comparisons.
- `TURBOSPARK_LLAMA_ROPE_PATCH`: Set to test Llama RoPE frequency patching.
- `TURBOSPARK_QWEN_PATCH`: Set to test Qwen weight repacking adjustments.

---

## 7. Additional Variables (Test, Bench, Lab, Diagnostics)

These variables were missing from the sections above. Most are read only by
tests, benches, examples, tools or scripts, and each row says so. Variables
that only exist as a prefix, or that nothing reads, are not listed.

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_ACE_FLASH` | `audio`, `runtime` tests (ACE Music V1 Flash) | Test only. The weights root holding `lm-mlx-4bit/`, `dit/` and `decoder/`. | unset (test panics) |
| `TURBOSPARK_ACE_FLASH_DEVICE` | `runtime` tests (ACE Music V1 Flash) | Test only. `cpu` runs the released-weights transformer and decoder gate on the host. | unset (Metal) |
| `TURBOSPARK_ACE_FLASH_LM_ONLY` | `runtime` tests (ACE Music V1 Flash) | Test only. Set to stop the song test once the music tokens are written. | unset |
| `TURBOSPARK_ACE_FLASH_OUT` | `runtime` tests (ACE Music V1 Flash) | Test only. Folder outside the repository for the rendered song, its plan and its tokens. | unset (test panics) |
| `TURBOSPARK_ACE_FLASH_REF` | `audio`, `runtime` tests (ACE Music V1 Flash) | Test only. References written by `gen_ace_flash_{decoder,dit,lm}_fixtures.py --real`. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_APP_E2E` | `TurboSparkApp` tests (ACE-Step 1.5) | Test only. `1` runs the app's generate and restyle tests on the real checkpoint; also needs a `TURBOSPARK_HOME` with `ace-step15-turbo` installed. | unset (test skips) |
| `TURBOSPARK_ACE_STEP15_COVER_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Reference directory from `gen_ace_step15_e2e_reference.py --cover` for the real restyle tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_COVER_TILED_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Reference directory from `gen_ace_step15_cover_fixtures.py --real-tiled` for the tiled source encode tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_DIT` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Path to the `acestep-v15-turbo` DiT checkpoint directory read by the ignored real-checkpoint DiT, silence-latent and Metal tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_DIT_DIR` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. An SFT or base DiT folder the end-to-end, restyle, repaint and session tests load in place of the checkpoint's turbo DiT; its references must come from the generator's `--dit` with the same folder. | unset (turbo DiT) |
| `TURBOSPARK_ACE_STEP15_DIT_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Directory of reference DiT tensors the real-checkpoint DiT tests compare against. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_E2E_DCW_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Reference output for the end-to-end text2music test run with DCW enabled. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_E2E_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Reference output for the end-to-end text2music test without DCW. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_GUIDED_REF` | `runtime` tests (ACE-Step 1.5) | Test only. Reference output from `gen_ace_step15_e2e_reference.py --dit` for the guided (SFT or base) text2music test; needs `TURBOSPARK_ACE_STEP15_DIT_DIR`. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_LM` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. The 5 Hz LM planner folder (`ace-step15-lm-06b`) the planner parity and planner session tests load. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_PLANNED_REF` | `audio` tests (ACE-Step 1.5) | Test only. Parent of the `meta` and `duration_only` directories from `gen_ace_step15_e2e_reference.py --codes` for the planned-codes text2music test. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_PLANNER_REF` | `audio` tests (ACE-Step 1.5) | Test only. Output directory of `gen_ace_step15_planner_reference.py` for the planner logits parity test. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_REPAINT_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Reference directory from `gen_ace_step15_e2e_reference.py --repaint` for the real repaint tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_ROOT` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Root of a full ACE-Step 1.5 checkpoint used by the end-to-end, Metal and session tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_TEXT` | `audio` tests (ACE-Step 1.5) | Test only. Text-encoder checkpoint directory for the prompt and text tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_TEXT_REF` | `audio` tests (ACE-Step 1.5) | Test only. Reference tensors the text-encoder test compares against. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_VAE` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. VAE checkpoint directory for the real-checkpoint VAE parity and timing tests. | unset (test panics) |
| `TURBOSPARK_ACE_STEP15_VAE_DIR` | `runtime` tests (ACE-Step 1.5) | Test only. A VAE folder (ScragVAE) the Metal end-to-end, restyle and repaint tests load in place of the checkpoint's `vae/`; its references must come from the generator's `--vae` with the same folder. | unset (checkpoint VAE) |
| `TURBOSPARK_ACE_STEP15_VAE_REF` | `audio`, `runtime` tests (ACE-Step 1.5) | Test only. Reference VAE fixtures (see `crates/audio/tools/gen_ace_step15_vae_fixtures.py`). | unset (test panics) |
| `TURBOSPARK_ACP_SMOKE_MODEL` | `cli` tests (ACP agent) | Test only. Installed chat model name used by the ignored ACP smoke tests that need a Metal device. | unset (test panics) |
| `TURBOSPARK_ALIGNER_GOLDEN` | `audio` tests (MegaTTS3) | Test only. Golden file for the MegaTTS3 aligner test. Both this and `TURBOSPARK_ALIGNER_MODEL` must be set or the test skips. | unset (test skips) |
| `TURBOSPARK_ALIGNER_MODEL` | `audio` tests (MegaTTS3) | Test only. Aligner model directory for the MegaTTS3 aligner golden test. | unset (test skips) |
| `TURBOSPARK_ARCTIC_L_DIR` | `embeddings` tests | Test only. Local `snowflake-arctic-embed-l` checkpoint directory for the real-model BERT tests. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ARCTIC_L_V2_DIR` | `embeddings` tests | Test only. Local checkpoint directory for the Arctic Embed L v2 real-model test. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ARCTIC_M_DIR` | `embeddings` tests | Test only. Local `snowflake-arctic-embed-m` checkpoint directory for the real-model BERT tests. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ARCTIC_M_V15_DIR` | `embeddings` tests | Test only. Local checkpoint directory for the Arctic Embed M v1.5 real-model test. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ARCTIC_S_DIR` | `embeddings` tests | Test only. Local `snowflake-arctic-embed-s` checkpoint directory for the real-model BERT tests. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ARCTIC_XS_DIR` | `embeddings` tests | Test only. Local checkpoint directory for the Arctic Embed XS real-model test. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ATTENTION_BENCH_ARM` | `gpu` bench (`attention_chunk_bench`), `scripts/attention_batch_pairs.py` | Bench only. Selects the attention arm to time: exactly `batched` or `serial`. Any other value is an error. The pairing script sets it per child run. | unset (bench refuses to run) |
| `TURBOSPARK_ATTENTION_BENCH_M` | `gpu` bench (`attention_chunk_bench`), `scripts/attention_batch_pairs.py` | Bench only. Number of live query rows in the attention chunk bench. | 16 |
| `TURBOSPARK_ATTENTION_BENCH_REPETITIONS` | `gpu` bench (`attention_chunk_bench`), `scripts/attention_batch_pairs.py` | Bench only. Timed repetitions per run; values above 100 are rejected. | 7 |
| `TURBOSPARK_AUDIO_CHECKPOINTS` | `catalog` tests | Test only. Path to a JSON map of exact cache directories for the ignored real-checkpoint audio catalog test. | unset (test panics) |
| `TURBOSPARK_AUDIO_KOKORO_DIR` | `runtime` tests (native audio) | Test only. Kokoro checkpoint directory for the ignored native TTS test. | unset (test panics) |
| `TURBOSPARK_AUDIO_QWEN_DIR` | `runtime` tests (native audio) | Test only. Qwen audio checkpoint directory for the ignored native transcription test (also needs `TURBOSPARK_AUDIO_WAV`). | unset (test panics) |
| `TURBOSPARK_AUDIO_WAV` | `runtime` tests (native audio) | Test only. Input WAV file for the ignored Whisper and Qwen native transcription tests. | unset (test panics) |
| `TURBOSPARK_AUDIO_WHISPER_DIR` | `runtime` tests (native audio) | Test only. Whisper checkpoint directory for the ignored native transcription test (also needs `TURBOSPARK_AUDIO_WAV`). | unset (test panics) |
| `TURBOSPARK_BENCH_Q4K_MANIFEST` | `gpu` bench tests (GGUF pricing) | Bench only. Path to a Q4_K tensor manifest read by the GGUF real-bytes and stage-B pricing tests. | unset |
| `TURBOSPARK_BENCH_Q8_MANIFEST` | `gpu` bench tests (GGUF pricing) | Bench only. Path to a Q8_0 tensor manifest read by the GGUF Q8 wide and real-bytes pricing tests. | unset |
| `TURBOSPARK_BIGVGAN_MODEL` | `audio` tests (BigVGAN codec) | Test only. BigVGAN checkpoint directory for the real-model test. | unset (test skips) |
| `TURBOSPARK_CANARY_MODEL_DIR` | `audio` tests (Canary STT) | Test only. Pinned local Canary checkpoint snapshot for the ignored real-checkpoint test. | unset (test panics) |
| `TURBOSPARK_CB1_TRACE` | `runtime` (qwen4exp), `tslab` knob `cb1_trace` | Diagnostic. Path of a file to which the Qwen4 expert-streaming decode writes per-layer `cb1` timing rows (commit, wait, GPU busy, idle, expert IO, PLE encode, in ns). Read when the session opens. | unset (no trace) |
| `TURBOSPARK_CHATTERBOX_MODEL_DIR` | `audio` tests (Chatterbox TTS) | Test only. Chatterbox checkpoint directory for the ignored real-checkpoint test. | unset (test skips) |
| `TURBOSPARK_CLAP_DIR` | `embeddings` tests (CLAP) | Test only. Local `clap-htsat-unfused` checkpoint directory for the real-model test. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_COREML_ALLOW_QUANTIZED_GPU` | `runtime` Core ML (Parakeet, Parakeet unified, diarization) | Set to `1` to let a subprocess probe place an unverified quantized encoder or the diarization embedding program on the GPU. Otherwise such a placement is refused at open, because a bad GPU placement aborts the process. | unset (refused) |
| `TURBOSPARK_DACVAE_MODEL` | `audio` tests (DAC-VAE codec) | Test only. DAC-VAE checkpoint directory for the real-model test. | unset (test skips) |
| `TURBOSPARK_DAC_MODEL` | `audio` tests (Descript DAC codec) | Test only. Descript DAC checkpoint directory for the real-model test. | unset (test skips) |
| `TURBOSPARK_DEBUG_CONV` | `audio` (Chatterbox S3Gen) | Debug. When set to any value, each 1-D convolution forward in the Chatterbox S3Gen vocoder prints its channel, kernel, stride, padding and input length to stderr. | unset (silent) |
| `TURBOSPARK_DEBUG_PROMPT_IDS` | `turbospark` CLI generate path | Debug. When set to any value, prints the prompt token count and ids to stderr just before generation. Used to confirm the chat template was applied. | unset |
| `TURBOSPARK_DFLASH_INSTALL_DIR` | `bench` tests (DFlash2 generation gate) | Test only. Real DFlash2 install directory for the ignored generation gate. | unset (test skips or panics) |
| `TURBOSPARK_DIARIZATION_COREML_EMBEDDING_UNITS` | `runtime` Core ML diarization | Compute units for the diarization embedding program: `cpu`, `cpu_gpu`, `cpu_ane` or `all`. An unknown value is an error, and a GPU choice is refused unless `TURBOSPARK_COREML_ALLOW_QUANTIZED_GPU=1`. | `cpu_ane` (CPU and Neural Engine) |
| `TURBOSPARK_DIARIZATION_COREML_MODEL` | `runtime` tests, Swift app tests (`AudioSpeakerLabelsTests`) | Test only. Directory of the speaker-diarization Core ML model. The runtime test falls back to `~/models/coreml/speaker-diarization-coreml`; the Swift tests skip when unset. | `~/models/coreml/speaker-diarization-coreml` (runtime test), else unset |
| `TURBOSPARK_DISABLE_DOWNLOAD_CACHE` | `catalog` streaming download | Set to exactly `1` to turn off the immutable download cache for model file downloads. Any other value leaves it on. | unset (cache on) |
| `TURBOSPARK_DIT_GOLDEN` | `audio` tests (MegaTTS3 DiT) | Test only. Golden file for the MegaTTS3 DiT test. Needs `TURBOSPARK_DIT_MODEL` too. | unset (test skips) |
| `TURBOSPARK_DIT_MODEL` | `audio` tests (MegaTTS3 DiT) | Test only. MegaTTS3 DiT model directory for the golden test. | unset (test skips) |
| `TURBOSPARK_DIT_TOL` | `audio` tests (MegaTTS3 DiT) | Test only. Maximum allowed deviation from the DiT golden file. | `2e-4` |
| `TURBOSPARK_DRAMA3_GATE_GUARD` | `bench` tests (Drama 3 pause-trap gate) | Test only. `on` or `off` selects whether the guard is enabled in the pause-trap gate; any other value panics. | `on` |
| `TURBOSPARK_DRAMA3_GATE_RECIPE` | `bench` tests (Drama 3 pause-trap gate) | Test only. Sampling recipe for the gate: `fish` or `reference`; any other value panics. | `fish` |
| `TURBOSPARK_DRAMA3_SERIAL` | `runtime` example `fish_drama3_say` | Example only. Set to `1` to run the backbone step after the whole tower frame instead of beside its tail, for A/B timing. | unset (overlapped) |
| `TURBOSPARK_DSOCR_INSTALL_DIR` | `runtime` tests (DeepSeek-OCR tower) | Test only. Install directory for the real DeepSeek-OCR tower test. | unset (test panics) |
| `TURBOSPARK_DSOCR_REF_DIR` | `runtime` tests (DeepSeek-OCR tower) | Test only. Reference tensor directory the tower test compares against. | unset (test panics) |
| `TURBOSPARK_DSOCR_SIDECAR_DIR` | `runtime` tests (DeepSeek-OCR tower) | Test only. Vision sidecar directory for the tower test. | unset (test panics) |
| `TURBOSPARK_DSVL2_IDS` | `runtime` tests (DeepSeek-VL2 trunk) | Test only. File of prompt token ids read by the real trunk test. | unset (test panics) |
| `TURBOSPARK_DSVL2_IMAGE` | `runtime` tests (DeepSeek-VL2 tower) | Test only. Input image decoded by the real tower test. | unset (test panics) |
| `TURBOSPARK_DSVL2_INSTALL_DIR` | `runtime` tests (DeepSeek-VL2) | Test only. Install directory for the real tower and trunk tests. | unset (test panics) |
| `TURBOSPARK_DSVL2_NO_CROP` | `runtime` tests (DeepSeek-VL2 tower) | Test only. When set to any value, disables image cropping in the tower test. | unset (crop on) |
| `TURBOSPARK_DSVL2_OUT` | `runtime` tests (DeepSeek-VL2) | Test only. Output path the tower and trunk tests write results to. | unset (test panics) |
| `TURBOSPARK_DSVL2_SIDECAR_DIR` | `runtime` tests (DeepSeek-VL2 tower) | Test only. Vision sidecar directory for the tower test. | unset (test panics) |
| `TURBOSPARK_DSVL2_TOKENIZER_DIR` | `tokenizer` tests (DeepSeek-VL2 image render) | Test only. DeepSeek-VL2 tokenizer directory for the ignored image-render tests. | unset (test skips) |
| `TURBOSPARK_DUR_GOLDEN` | `audio` tests (MegaTTS3 duration LM) | Test only. Golden file for the duration LM test. Needs `TURBOSPARK_DUR_MODEL` too. | unset (test skips) |
| `TURBOSPARK_DUR_MODEL` | `audio` tests (MegaTTS3 duration LM) | Test only. Duration LM model directory for the golden test. | unset (test skips) |
| `TURBOSPARK_DUR_TOL` | `audio` tests (MegaTTS3 duration LM) | Test only. Maximum allowed deviation from the duration golden file. | `3e-4` |
| `TURBOSPARK_EG2_ASSET_DIR` | `audio`, `runtime` tests (EmbeddingGemma2 CTC) | Test only. Directory of the pinned eg2demo v5 assets for the ignored real-asset tests. | unset (test panics) |
| `TURBOSPARK_EG2_CTC_ENCODER_UNITS` | `runtime` Core ML EmbeddingGemma2 CTC | Compute units for the encoder program: `cpu`, `cpu_gpu`, `cpu_ane` or `all`. An unknown value is an error. | `all` |
| `TURBOSPARK_EG2_CTC_READER_UNITS` | `runtime` Core ML EmbeddingGemma2 CTC | Compute units for the reader program: `cpu`, `cpu_gpu`, `cpu_ane` or `all`. An unknown value is an error. | `all` |
| `TURBOSPARK_EG2_CTC_SCORER_UNITS` | `runtime` Core ML EmbeddingGemma2 CTC | Compute units for the scorer program: `cpu`, `cpu_gpu`, `cpu_ane` or `all`. An unknown value is an error. | `all` |
| `TURBOSPARK_EMBEDDINGGEMMA2_COREML_INT8_MODEL` | `runtime` tests (Core ML EmbeddingGemma2) | Test only. Path of the int8 Core ML model used by the int8 comparison test. | unset (test skips) |
| `TURBOSPARK_EMBEDDINGGEMMA2_COREML_UNITS` | `runtime` Core ML EmbeddingGemma2 | Compute units for the text functions: `cpu`, `cpu_gpu`, `cpu_ane` or `all`. Audio and vision towers keep their own placement (CPU and GPU). | `cpu_ane` (CPU and Neural Engine) |
| `TURBOSPARK_EMBEDDINGGEMMA_DIR` | `embeddings` tests | Test only. Local `embeddinggemma-300m` checkpoint directory for the real-model tests. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_EMBEDDINGGEMMA_MLX_4BIT_DIR` | `embeddings` tests | Test only. Local EmbeddingGemma MLX 4-bit checkpoint directory. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_EMBEDDINGGEMMA_MLX_8BIT_DIR` | `embeddings` tests | Test only. Local EmbeddingGemma MLX 8-bit checkpoint directory. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_EMBEDDINGGEMMA_MLX_BF16_DIR` | `embeddings` tests | Test only. Local EmbeddingGemma MLX bf16 checkpoint directory. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_EMBEDDINGGEMMA_QAT_Q4_DIR` | `embeddings` tests | Test only. Local EmbeddingGemma QAT Q4 checkpoint directory. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_EMBEDDINGGEMMA_QAT_Q8_DIR` | `embeddings` tests | Test only. Local EmbeddingGemma QAT Q8 checkpoint directory. | `~/models/embeddings/` (test skips if absent) |
| `TURBOSPARK_ENCODEC_MODEL` | `audio` tests (EnCodec codec) | Test only. EnCodec checkpoint directory for the real-model test. | unset (test skips) |

### Runtime and CLI (read by non-test code)

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_HIDE_RESOLVED_REQUEST` | CLI (`turbospark`, `turbospark-check`) | When set to `1`, `turbospark-check` skips printing the resolved request settings. The front door sets it on every `turbospark-check` it launches so `run` shows only the answer. | unset (resolved request printed) |
| `TURBOSPARK_INKLING2_BATCHED_AFFINE` | `turbospark-runtime` (Inkling 2 multi-row verify) | Set to `0` to turn off the batched affine path in the multi-row pass. Any other value keeps it on. | on |
| `TURBOSPARK_INKLING2_GEMV2` | `turbospark-runtime` (Inkling 2) | Set to `0` to turn off the GEMV2 kernel path. Any other value keeps it on. | on |
| `TURBOSPARK_INKLING2_GGUF_NATIVE_NVFP4` | `turbospark-runtime` (Inkling 2 GGUF installs) | Set to `0` to stop opening NVFP4 GGUF tensors as the native kind. Any other value keeps the native kind. | on |
| `TURBOSPARK_INKLING2_GROUPED_MIN_ROWS` | `turbospark-runtime` (Inkling 2 multi-row verify) | Minimum rows from which an exact multi-row pass uses the expert-grouped kernel pair instead of the per-pair one. Both give the same bits, so only time changes. Parsed as an integer and clamped to 2..=128. | `2` |
| `TURBOSPARK_INKLING2_GROUPED_MOE` | `turbospark-runtime` (Inkling 2 prefill panels) | Set to `0` to turn off the expert-grouped MoE path. Any other value keeps it on. | on |
| `TURBOSPARK_INKLING2_PREFILL_ATTN` | `turbospark-runtime` (Inkling 2 prefill) | Set to `0` to turn off the matrix-unit prefill attention arm. Any other value keeps it on. | on |
| `TURBOSPARK_INKLING2_PANEL_ROWS` | `turbospark-runtime` (Inkling 2 chunked prefill) | Rows per prefill pass, clamped to 1..=`PANEL_MAX_ROWS`. A throughput choice only; results do not depend on it. An unparsable value falls back to the maximum. | `PANEL_MAX_ROWS` |
| `TURBOSPARK_INKLING2_TAPS` | `turbospark-runtime` (Inkling 2 state) | When exactly `1` at open, allocates the tap buffer used by the DSpark acceptance example for capturing intermediate activations. | unset (no tap buffer) |
| `TURBOSPARK_INKLING2_LOOPCD` | `turbospark-runtime` (Inkling 2 looped core) | Experimental LoopCD mode, `hidden` or `adaptive`, read at open. Single-token decode only; multi-row forwards are refused while it is on. An invalid value is refused, not ignored. | unset (off) |
| `TURBOSPARK_INKLING2_LOOPCD_OMEGA` | `turbospark-runtime` (Inkling 2 LoopCD) | The weight `w` that scales the difference between the final and reference core-pass state. Only read when `TURBOSPARK_INKLING2_LOOPCD` is set. | see `loopcd.rs` (no default documented in code comments) |
| `TURBOSPARK_INKLING2_LOOPCD_PASS` | `turbospark-runtime` (Inkling 2 LoopCD) | 1-based core pass whose state is the reference. Setting it to the last pass makes LoopCD a no-op, which is the plumbing gate. Only read when `TURBOSPARK_INKLING2_LOOPCD` is set. | `1` |

### Lab (tslab) probes

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_LAB_IDLE_PRESTEP` | `tslab` (`crates/lab` idle-gap probe) | Action run between each idle sleep and the timed first decode step: `none`, `wake`, `touch`, `prewarm` or `touch-all`. Any other value is an error. `prewarm` applies to Inkling 2 resident installs only. | `none` |
| `TURBOSPARK_LAB_IDLE_KEEPWARM` | `tslab` (idle-gap probe) | Keep-warm action repeated during each idle gap: `wake`, `touch`, `prewarm` or `touch-all`. Must be set together with `TURBOSPARK_LAB_IDLE_KEEPWARM_MS`, or neither. | unset (no keep-warm) |
| `TURBOSPARK_LAB_IDLE_KEEPWARM_MS` | `tslab` (idle-gap probe) | Keep-warm period in milliseconds, accepted range 50..=5000. Must be set together with `TURBOSPARK_LAB_IDLE_KEEPWARM`, or neither. | unset (no keep-warm) |

### Test, bench and diagnostic inputs

These are read only by `#[ignore]`d or env-gated tests, examples, scripts or `tslab` helpers. Tests that read them skip (or panic with a "set ..." message) when the variable is unset.

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_ENCODER_TEST_MODEL` | `turbospark-ffi` test `c_surface`, Swift `MemoryFeatureTests` | Path to a local encoder model directory used by the embedding encoder cache measurement tests. | unset (test returns or skips) |
| `TURBOSPARK_FAKE_TPS` | `tslab` test `sweep_orchestration` | Tokens per second the fake worker script reports. Test-only. | `100` |
| `TURBOSPARK_FAKE_ENGAGED` | `tslab` test `sweep_orchestration` | Comma-separated engaged-feature names the fake worker prints to stderr. Test-only. | unset |
| `TURBOSPARK_FAKE_REFUSE` | `tslab` test `sweep_orchestration` | When set, the fake worker writes a `refused` status with this text as the refusal. Test-only. | unset |
| `TURBOSPARK_FIREREDASR2_DIR` | `turbospark-audio` FireRedASR2 tests, `generate_fireredasr2_fixture.py` | Directory of the pinned FireRedASR2 snapshot for the real-checkpoint test and the fixture generator. | unset (ignored test panics, script KeyErrors) |
| `TURBOSPARK_FISH_DRAMA3_MODEL` | `turbospark-audio` prompt tests, `turbospark-runtime` test `fish_drama3_codec` | Path to a Fish Drama 3 install for real-model tests. | unset (tests skip) |
| `TURBOSPARK_FISH_S1_DAC_MODEL` | `turbospark-audio` Fish S1 DAC tests | Checkpoint directory for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_FLINT_INSTALL_DIR` | `turbospark-bench` test `logit_dump`, `tslab xengine-kl`, `scripts/kld_flint_mlx_vlm.py` | Flint install the logit dump reads. `tslab xengine-kl` picks this variable for Flint installs. | unset |
| `TURBOSPARK_FLUID_SPEECH_COREML_MODEL` | `turbospark-runtime` test `coreml_fluid_speech` | Directory of the Fluid Speech Pro Core ML export. | `~/models/fluid-speech-pro-coreml` |
| `TURBOSPARK_FORCE_PARAVIRTUAL` | `turbospark-runtime` test `vision_inject_synthetic` | When set (any value), treats the Metal device as paravirtual so the test applies its paravirtual-device handling. | unset |
| `TURBOSPARK_FUN_ASR_NANO_DIR` | `turbospark-audio` Fun-ASR-Nano tests | Directory of the pinned Fun-ASR-Nano snapshot for the ignored real-checkpoint test. | unset (test panics) |
| `TURBOSPARK_G2P_DIR` | `turbospark-audio` MegaTTS3 `tests_g2p` | Directory of the converted `g2p/` checkpoint. Must be set together with `TURBOSPARK_G2P_GOLDEN`. | unset (test skips) |
| `TURBOSPARK_G2P_GOLDEN` | `turbospark-audio` MegaTTS3 `tests_g2p` | Path to the `g2p_real.json` golden file. Must be set together with `TURBOSPARK_G2P_DIR`. | unset (test skips) |
| `TURBOSPARK_GEMMA2_INSTALL_DIR` | `turbospark-bench` tests `gemma2_memory_oracle`, `logit_dump` | Gemma 2 install used by the memory oracle and the logit dump. | unset (tests skip) |
| `TURBOSPARK_GEMMA4_SOURCE_DIR` | `turbospark-repack` test `gemma4_checkpoint_network` | Local download of the pinned Gemma 4 source checkpoint. | unset (test panics) |
| `TURBOSPARK_GEMMA4_TRUNK_DUMP` | `turbospark-runtime` test `gemma4_vision_real_trunk` | Directory holding the reference trunk dump. | unset (test fails) |
| `TURBOSPARK_GEMMA4_VISION_DUMP` | `turbospark-runtime` Gemma 4 vision test, `scripts/gemma4_vision_real_dump.py` | Output directory of the real vision dump script and input of the ignored vision test. | unset (test panics) |
| `TURBOSPARK_GEMMA4_VISION_INSTALL_DIR` | `turbospark-ffi` test `gemma4_vision_real`, `turbospark-repack` test `gemma4_checkpoint_network`, `turbospark-runtime` test `gemma4_vision_real_trunk` | Gemma 4 vision install used by the real-install tests (and the repack test's output directory). | unset (tests skip or panic) |
| `TURBOSPARK_GEMMA4_VISION_PAGE` | `turbospark-ffi` test `gemma4_vision_real`, `turbospark-server` test `real_backend` | Path to the page image fed to the Gemma 4 vision real-install tests. | unset (tests skip) |
| `TURBOSPARK_GGUF_TOK_DIR` | `turbospark-tokenizer` test `gguf_tokenizer_encode_equality` | Directory holding the GGUF-derived tokenizer files. Pair with `TURBOSPARK_HF_TOK_DIR`. | unset (test skips) |
| `TURBOSPARK_HF_TOK_DIR` | `turbospark-tokenizer` test `gguf_tokenizer_encode_equality` | Directory holding the Hugging Face `tokenizer.json` and `tokenizer_config.json` to compare against. | unset (test skips) |
| `TURBOSPARK_GRANITE_SPEECH_MODEL_DIR` | `turbospark-audio` Granite Speech tests | Pinned Granite Speech checkpoint directory. | unset (ignored test panics) |
| `TURBOSPARK_GRANITE_SPEECH_NAR_MODEL_DIR` | `turbospark-audio` Granite Speech NAR tests | Pinned Granite Speech NAR checkpoint directory. | unset (test skips) |
| `TURBOSPARK_GTE_DIR` | `turbospark-embeddings` GTE tests | Directory of the GTE (snowflake-arctic-embed-m-v2.0) model for real-model tests. | `~/models/embeddings/snowflake-arctic-embed-m-v2.0` |
| `TURBOSPARK_HIGGS_AUDIO_3_MODEL_DIR` | `turbospark-audio` Higgs Audio 3 STT tests | Pinned Higgs Audio v3 checkpoint directory. | unset (ignored test panics) |
| `TURBOSPARK_HIGGS_AUDIO_MODEL` | `turbospark-audio` Higgs Audio codec tests | Checkpoint directory for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_IMAGE_RESIDENCY` | `turbospark-image` Metal component (`#[cfg(test)]` only) | Set to `streamed` (case-insensitive) to open the test component with streamed weights. | resident |
| `TURBOSPARK_IMAGE_STREAM_PROGRESS` | `turbospark-image` Metal streaming, test `metal_parity` | When set (any value), prints one stderr line per streamed block. | unset |
| `TURBOSPARK_IMAGE_TRACE_DIR` | `turbospark-image` test `metal_parity` | Directory of reference trace files for the parity test. | unset |
| `TURBOSPARK_IMAGE_REFERENCE_INTRA_TRACE` | `turbospark-image` test `metal_parity` | Path to an intra-step reference trace to compare against. | unset |
| `TURBOSPARK_IMAGE_MAX_ALLOCATIONS` | `turbospark-image` test `metal_parity` | Upper bound on Metal allocation count asserted by the resource test. | unset (no check) |
| `TURBOSPARK_IMAGE_MAX_PHYS_FOOTPRINT` | `turbospark-image` test `metal_parity` | Upper bound on physical memory footprint asserted by the resource test. | unset (no check) |
| `TURBOSPARK_IMAGE_MAX_PNG_REL_L2` | `turbospark-image` test `metal_parity` | Upper bound on the relative L2 difference of the output PNG against the reference. | unset (no check) |
| `TURBOSPARK_IMAGE_MAX_REPEAT_IDLE_GROWTH` | `turbospark-image` test `metal_parity` | Maximum allowed idle memory growth across repeated runs, in bytes. | `268435456` (256 MiB) |
| `TURBOSPARK_IMAGE_RESOURCE_REPEATS` | `turbospark-image` test `metal_parity` | Number of repeated runs in the resource test. | see test (unset uses the built-in count) |
| `TURBOSPARK_IMAGE_RESOURCE_DENOISE_REPEATS` | `turbospark-image` test `metal_parity` | Number of repeated denoise runs in the resource test. | see test (unset uses the built-in count) |
| `TURBOSPARK_IMAGE_RESOURCE_WARM_ONLY` | `turbospark-image` test `metal_parity` | When set (any value), the resource test runs only the warm arm. | unset (all arms) |
| `TURBOSPARK_INKLING2_GGUF_INSTALL_DIR` | `turbospark-bench` test `inkling2_gguf_memory_oracle` | Inkling 2 GGUF `.gturbo` install for the memory oracle. | unset (test skips) |
| `TURBOSPARK_INKLING2_INSTALL_DIR` | `turbospark-bench` tests `inkling2_memory_oracle`, `inkling2_prefill_quality`, `logit_dump` | Inkling 2 `.gturbo` install for oracle, quality and logit-dump tests. `tslab xengine-kl` uses it for the Inkling 2 loop family. | unset (tests skip) |
| `TURBOSPARK_INKLING2_LAMQ54_INSTALL_DIR` | `turbospark-bench` Inkling 2 LAMQ54 oracle and quality gate | Inkling 2 mini LAMQ54 install. | unset (tests skip) |
| `TURBOSPARK_INKLING2_MLX4_INSTALL_DIR` | `turbospark-bench` Inkling 2 MLX4 oracle and quality gate | Inkling 2 mini MLX 4-bit install. | unset (tests skip) |
| `TURBOSPARK_INKLING2_UD_Q4KXL_INSTALL_DIR` | `turbospark-bench` Inkling 2 UD Q4_K_XL oracle and quality gate | Inkling 2 mini UD Q4_K_XL install. | unset (tests skip) |
| `TURBOSPARK_INKLING2_IMAGE` | `turbospark-runtime` Inkling 2 vision test | Path to the raw RGB reference page image. | unset (test fails) |
| `TURBOSPARK_INKLING2_IMAGE_HW` | `turbospark-runtime` Inkling 2 vision test | Image height and width as `"H W"`, for example `"83 121"`. | unset (test fails) |
| `TURBOSPARK_INKLING2_SCRATCH` | `turbospark-runtime` Inkling 2 vision test | Scratch directory for the test run. | unset (test fails) |
| `TURBOSPARK_INKLING2_SIDECAR_DIR` | `turbospark-runtime` Inkling 2 vision test | Path to the Inkling 2 vision sidecar. | unset (test fails) |
| `TURBOSPARK_INKLING2_VISION_SAFETENSORS` | `turbospark-repack` test `inkling2_vision_reader`, Inkling 2 vision test | Path to the fetched `vision.safetensors` (about 636 MB). | unset (ignored test panics) |
| `TURBOSPARK_KOKORO_DIR` | `turbospark-runtime` test `kokoro_metal` | Exact pinned Kokoro checkpoint directory. | unset (test panics) |
| `TURBOSPARK_KOKORO_REFERENCE` | `turbospark-runtime` test `kokoro_metal` | Reference JSON the Metal output is compared against. | unset (test fails) |
| `TURBOSPARK_KOKORO_OUTPUT` | `turbospark-runtime` test `kokoro_metal` | When set, writes the first synthesized PCM to this path as a WAV. | unset |
| `TURBOSPARK_KOKORO_REPLAY` | `turbospark-runtime` test `kokoro_metal` | When set, writes vocoder replay diagnostics as JSON to this path. | unset |
| `TURBOSPARK_KOKORO_TRACE` | `turbospark-runtime` test `kokoro_metal` | When set, writes the stage trace and PCM as JSON to this path. | unset |
| `TURBOSPARK_LASR_CTC_MODEL_DIR` | `turbospark-audio` LASR CTC (MedASR) tests | Pinned MedASR MLX fp32 checkpoint directory. | unset (tests skip) |
| `TURBOSPARK_LFM3_INSTALL_DIR` | `turbospark-bench` LFM3 tests (`lfm3_common`, memory oracle, prefill arm probe) | Pinned LFM3-1.7B MLX 4-bit install. | unset (tests skip) |
| `TURBOSPARK_LFM3_Q8_INSTALL_DIR` | `turbospark-bench` LFM3 Q8 tests | Pinned LFM3-1.7B GGUF Q8_0 install. | unset (tests skip) |
| `TURBOSPARK_LFM3_VL_DUMP_DIR` | `turbospark-runtime` test `lfm3_vl_vision_real` | Directory of the LFM3-VL vision reference dump. | unset (test fails) |


Most of these are test, bench or lab only. Rows marked "test-only" are read in `#[test]`/`#[ignore]` code, `tests/`, `examples/` or `scripts/`.

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_LFM3_VL_INSTALL_DIR` | `turbospark-runtime` (`tests/lfm3_vl_vision_real.rs`, test-only) | Path to the LFM3-VL `.gturbo` install used by the ignored real-vision test. | unset (test panics) |
| `TURBOSPARK_LFM3_VL_PAGE` | `turbospark-runtime` (`tests/lfm3_vl_vision_real.rs`, test-only) | Path to the page image fed to the LFM3-VL real-vision test. | unset (test panics) |
| `TURBOSPARK_LINUX_IO` | `turbospark-streaming` (`linux_uring.rs`) | Selects the Linux streamer read source: `auto`, `pread` (both mean `pread`) or `uring`. An unknown value is an error. Parsed by `Mode::from_env`, but no production code calls it today, so setting it changes nothing. | `auto` |
| `TURBOSPARK_LLAMACPP_PREFIX` | `scripts/kld_llamacpp.py`, `tslab` (`crates/lab/src/xengine.rs` sets it) | Path to a cmake-built llama.cpp source checkout (`include/`, `ggml/include/`, `build/bin/libllama.dylib`) that the cross-engine KL harness links instead of Homebrew's libllama. Needed for models the Homebrew bottle predates. | unset (links Homebrew `libllama`) |
| `TURBOSPARK_LLAMA_FLOW_INSTALL_DIR` | `turbospark-runtime` (`tests/real_forward_qwen2.rs`, test-only) | Path to the Qwen2.5 `.gturbo` install used by the ignored real-forward test. | unset (test panics) |
| `TURBOSPARK_LLAVA_DUMP_DIR` | `turbospark-runtime` (`tests/clip_vision_parity.rs`, test-only) | Directory of reference dumps compared by the LLaVA CLIP vision parity test. | unset (test skips) |
| `TURBOSPARK_LLAVA_SIDECAR_DIR` | `turbospark-runtime` (`tests/clip_vision_parity.rs`, test-only) | Path to the `llava15-vision-tower.gturbo-vision` sidecar for the CLIP parity test. | unset (test skips) |
| `TURBOSPARK_LLAVA_TRUNK_INSTALL_DIR` | `turbospark-runtime` (`tests/clip_vision_parity.rs`, test-only) | Path to the `llava15-7b.gturbo` trunk install for the CLIP parity test. | unset (test skips) |
| `TURBOSPARK_LOCALIZE_RUST_SYMBOLS` | `scripts/swift-lib.sh` (set to `1` by `make swift-lib` and `scripts/make-app-bundle.sh`) | When `1`, hides `_rust_eh_personality` in the built `libturbospark_ffi.a` so the app can link Syntext's second Rust archive. Leave unset for the Swift binding package, which links only this archive. | `0` |
| `TURBOSPARK_LOGIT_DUMP_IDS` | `turbospark-bench` (`tests/logit_dump.rs`, bench-only) | Path to a JSON file `{"prompt_ids": [...], "ids": [...]}` that replaces the quality corpus, so logits are dumped along another engine's token trajectory. | unset (built-in corpus) |
| `TURBOSPARK_MEGATTS3_DIR` | `turbospark-runtime`, `turbospark-audio` (MegaTTS3 ignored tests, test-only) | Converted MegaTTS3 model directory (`aligner_lm/`, `diffusion_transformer/`, and so on) for the real-checkpoint tests. | unset (tests skip or panic) |
| `TURBOSPARK_MEGATTS3_E2E_GOLDEN` | `turbospark-audio` (`tts/megatts3/tests_facade.rs`, test-only) | Path to the end-to-end golden output the MegaTTS3 facade test compares against. | unset (test skips) |
| `TURBOSPARK_MEGATTS3_FRAMES` | `turbospark-runtime` (`megatts3.rs` ignored test, test-only) | Latent frame count for the Metal-versus-CPU diffusion transformer comparison. | `250` |
| `TURBOSPARK_MEGATTS3_METAL_WAV` | `turbospark-runtime` (`megatts3.rs` ignored test, test-only) | If set, the Metal pipeline test writes its 24 kHz output WAV to this path. | unset (no file written) |
| `TURBOSPARK_MEGATTS3_REFERENCE` | `turbospark-runtime` (`megatts3.rs`, `native_audio.rs` ignored tests, test-only) | Path to the reference WAV used as the voice prompt in the MegaTTS3 tests. | unset (test panics) |
| `TURBOSPARK_MEGATTS3_STEPS` | `turbospark-runtime` (`megatts3.rs` ignored test, test-only) | Diffusion step count for the MegaTTS3 CPU-versus-Metal pipeline test. Not a runtime switch. | `8` |
| `TURBOSPARK_MEGATTS3_TOL` | `turbospark-audio` (`tts/megatts3/tests_facade.rs`, test-only) | Numeric tolerance for the facade golden comparison. | `1e-3` |
| `TURBOSPARK_MEGA_ASR_MODEL_DIR` | `turbospark-audio` (`stt/mega_asr`, test-only) | Pinned Mega-ASR checkpoint directory for the ignored real-model test. | unset (test panics) |
| `TURBOSPARK_MEL_ROFORMER_MODEL` | `turbospark-audio` (`sts/mel_roformer/tests.rs`, test-only) | Directory of the Mel-Roformer checkpoint for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_METAL_PRECOMPILE_STRICT` | `turbospark-gpu` (`build.rs`) | Build-time switch: when `1`, a missing Metal compiler toolchain fails the build instead of warning and falling back to runtime source compilation. Changing it re-runs the build script. | unset (warn and fall back) |
| `TURBOSPARK_MIMI_MODEL` | `turbospark-audio` (`codec/mimi/tests.rs`, test-only) | Path to the Mimi checkpoint for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_MIMO_AUDIO_TOKENIZER_MODEL` | `turbospark-audio` (`codec/mimo_audio_tokenizer/tests.rs`, test-only) | Directory of the MiMo audio tokenizer checkpoint for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_MINICPM_IMAGE` | `turbospark-runtime` (`vision/minicpm.rs` ignored test, test-only) | Image fed to the MiniCPM vision tower against the numpy reference. | unset (test panics) |
| `TURBOSPARK_MINICPM_INSTALL_DIR` | `turbospark-runtime` (`vision/minicpm.rs` ignored test, test-only) | MiniCPM combined `.gturbo` install for the tower-versus-numpy test. | unset (test panics) |
| `TURBOSPARK_MINICPM_MODEL_DIR` | `turbospark-runtime` (`vision/minicpm.rs` ignored test, test-only) | Hugging Face snapshot directory holding the MiniCPM shards used by the numpy reference. | unset (test panics) |
| `TURBOSPARK_MINICPM_SCRATCH` | `turbospark-runtime` (`vision/minicpm.rs` ignored test, test-only) | Scratch directory for the test's reference dumps. | unset (test panics) |
| `TURBOSPARK_MINICPM_V47_INSTALL_DIR` | `turbospark-bench` (`tests/minicpm_v47_memory_oracle.rs`, `minicpm_v47_quality_gate.rs`, bench-only) | MiniCPM-V 4.7 mxfp4 `.gturbo` install (about 21 GB) for the memory oracle and quality gate. | unset (tests skip) |
| `TURBOSPARK_MINIMAX_CEILING_MIB` | `turbospark-bench` (`tests/minimax_memory_oracle.rs`, bench-only) | Explicit provisional memory ceiling in MiB for the MiniMax-M2 memory oracle. Required; the test panics without it. | unset (test panics) |
| `TURBOSPARK_MISTRAL5_INSTALL_DIR` | `turbospark-bench` (`tests/mistral5_memory_oracle.rs`, `mistral5_verify_price.rs`, bench-only) | `mistral_large5` `.gturbo` install (about 51 GiB) for the memory oracle and the verify-price probe. | unset (tests skip) |
| `TURBOSPARK_MMS_DIR` | `turbospark-audio` (`stt/mms/mod.rs`, test-only) | Directory inside the pinned MMS Hugging Face snapshot for the ignored real-model test. | unset (test panics) |
| `TURBOSPARK_MOONSHINE_PROFILE` | `turbospark-runtime` (`moonshine.rs`), `tslab` knob `moonshine_profile` | When `1`, the Moonshine encoder runs frontend, transformer and cross-cache build as three separately committed GPU passes so each can be timed. Output is bit-exact with the single-pass path. | unset (one fused pass) |
| `TURBOSPARK_MOONSHINE_TEST_MODEL` | `turbospark-runtime` (`moonshine.rs` ignored test, test-only) | Pinned Moonshine Tiny checkpoint directory for the CPU/Metal parity test. | unset (test panics) |
| `TURBOSPARK_MOONSHINE_TEST_WAV` | `turbospark-runtime` (`moonshine.rs` ignored test, test-only) | Known 16 kHz WAV for the same parity test. | unset (test panics) |
| `TURBOSPARK_MOSSFORMER2_SE_MODEL` | `turbospark-audio` (`sts/mossformer2_se/tests.rs`, test-only) | MossFormer2 speech-enhancement checkpoint directory for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_MOSS_AUDIO_TOKENIZER_MODEL` | `turbospark-audio` (`codec/moss_audio_tokenizer/tests.rs`, test-only) | MOSS audio tokenizer checkpoint directory for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_MOSS_MUSIC_MODEL_DIR` | `turbospark-audio` (`stt/moss_music/mod.rs`, test-only) | Pinned MOSS Music checkpoint for the ignored test, which needs more than 36 GiB resident. | unset (test skips) |
| `TURBOSPARK_MOSS_TRANSCRIBE_MODEL_DIR` | `turbospark-audio` (`stt/moss_transcribe_diarize/mod.rs`, test-only) | Pinned MOSS transcribe-and-diarize checkpoint for the ignored real-model test. | unset (test panics) |
| `TURBOSPARK_MUSE_IMAGE` | `turbospark-runtime` (`vision/muse.rs` ignored test, test-only) | Image fed to the Muse-Glimmer vision tower reference test. | unset (test panics) |
| `TURBOSPARK_MUSE_INSTALL_DIR` | `turbospark-tokenizer` (`tests/vision_markers_muse.rs`, test-only) | Muse-Glimmer vision `.gturbo` install for the tokenizer marker test. | unset (test panics) |
| `TURBOSPARK_MUSE_MODEL_DIR` | `turbospark-runtime` (`vision/muse.rs` ignored test, test-only) | Hugging Face snapshot of the Muse-Glimmer model for the reference test. | unset (test panics) |
| `TURBOSPARK_MUSE_SCRATCH` | `turbospark-runtime` (`vision/muse.rs` ignored test, test-only) | Scratch directory for the reference dumps. | unset (test panics) |
| `TURBOSPARK_MUSE_SIDECAR_DIR` | `turbospark-runtime` (`vision/muse.rs` ignored test, test-only) | Path to the `muse-glimmer.gturbo-vision` sidecar. | unset (test panics) |
| `TURBOSPARK_MUSIC3_AR_ONLY` | `turbospark-runtime` (`examples/music3_backend_probe.rs`, lab-only) | If set to any value, the Music 3 probe stops after the autoregressive stage and prints frame count, precision and elapsed time. | unset (full pipeline) |
| `TURBOSPARK_MUSIC3_BENCH_TREES` | `turbospark-audio` (`music/minimax_music3/timing.rs`, bench-only) | Parent directory of the generated reduced-size Music 3 bench trees for the ignored timing reports. | unset (tests skip) |
| `TURBOSPARK_MUSIC3_INSTALL_DIR` | `turbospark-runtime` (`tests/music3_metal.rs`, `scripts/verify-music3.sh`, test-only) | Pinned Music 3 checkpoint directory for the Metal-versus-reference tests. | unset (test panics) |
| `TURBOSPARK_MUSIC3_MLX_DIR` | `scripts/verify-music3.sh` | Working directory for the MLX reference environment and dumps. | `$HOME/.cache/turbospark/music3-mlx` |
| `TURBOSPARK_MUSIC3_ORACLE_ANY_DEVICE` | `turbospark-gpu`, `turbospark-runtime` (Music 3 oracle tests, test-only) | If set to any value, the device-specific affine-grid and sequence goldens are compared on any GPU instead of only the device that produced them. | unset (compare only on `Apple M4 Max`) |
| `TURBOSPARK_MUSIC3_ORACLE_DEVICE` | `turbospark-gpu` (`tests/music3_oracle.rs`, test-only) | Overrides the device name used to decide whether the affine golden applies. | the Metal device's own name |
| `TURBOSPARK_MUSIC3_REFERENCE_DIR` | `turbospark-runtime` (`tests/music3_metal.rs`, `scripts/verify-music3.sh`, test-only) | Directory of MLX reference dumps the Metal tests compare against. | unset (test panics) |
| `TURBOSPARK_MUSIC3_TRACE` | `turbospark-runtime` (`examples/music3_backend_probe.rs`, lab-only) | If set to any value, the probe writes every stage's tensor as `.f32` plus `.json` metadata under `<output>/stages`. | unset (no trace) |
| `TURBOSPARK_MUSIC3_TRACE_MAX_CALLS` | `turbospark-runtime` (`examples/music3_backend_probe.rs`, lab-only) | Per-stage cap on traced calls when tracing is on; `0` means no cap. | `0` |
| `TURBOSPARK_MUSIC3_TURBO_DIR` | `turbospark-runtime` (`native_audio.rs` ignored test, test-only) | Music 3 `.gturbo` install for the native-audio test. | unset (test panics) |
| `TURBOSPARK_MUSIC3_TURBO_INSTALL_DIR` | `turbospark-runtime` (`tests/music3_metal.rs`, test-only) | Merged Music 3 `.gturbo` checkpoint for the Metal tests. | unset (test panics) |
| `TURBOSPARK_NEMOTRON_H_GGUF_INSTALL_DIR` | `turbospark-bench` (`tests/nemotron_h_gguf_memory_oracle.rs`, `nemotron_h_gguf_quality_gate.rs`, bench-only) | `nemotron_h` install made from the pinned Q4_K_M GGUF (about 23 GiB) for its memory and quality gates. | unset (tests skip) |
| `TURBOSPARK_NEMOTRON_H_INSTALL_DIR` | `turbospark-bench` (`tests/nemotron_h_memory_oracle.rs`, `nemotron_h_quality_gate.rs`, `nemotron_h_prefill_gate.rs`, bench-only) | `nemotron_h` `.gturbo` install (about 17 GiB) for the memory, quality and prefill gates. | unset (tests skip) |
| `TURBOSPARK_NEMOTRON_VOICECHAT_MODEL` | `turbospark-audio` (`codec/nemotron_voicechat/tests.rs`, test-only) | Nemotron VoiceChat codec checkpoint directory for the real-checkpoint gate. | unset (test skips) |
| `TURBOSPARK_NOMIC_BERT_DIR` | `turbospark-embeddings` (`nomic_bert/tests.rs`, test-only) | Directory of the `snowflake-arctic-embed-m-long` checkpoint for the real-model tests. | `$HOME/models/embeddings/snowflake-arctic-embed-m-long` |
| `TURBOSPARK_OV_DUMP_DIR` | `turbospark-runtime` (`tests/onevision_vision_parity.rs`, test-only) | Reference dump directory for the LLaVA-OneVision vision parity test. | unset (test skips) |
| `TURBOSPARK_OV_IMAGE` | `turbospark-runtime` (`tests/onevision_vision_parity.rs`, test-only) | Image used by the same parity test. | unset (test skips) |
| `TURBOSPARK_OV_SIDECAR_DIR` | `turbospark-runtime` (`tests/onevision_vision_parity.rs`, test-only) | Vision sidecar directory for the same test. | unset (test skips) |
| `TURBOSPARK_OV_TRUNK_INSTALL_DIR` | `turbospark-runtime` (`tests/onevision_vision_parity.rs`, test-only) | `llavaov-7b.gturbo` trunk install for the same test. | unset (test skips) |
| `TURBOSPARK_PARAKEET_COREML_ENCODER_UNITS` | `turbospark-runtime` (`coreml/parakeet.rs`, `examples/parakeet_coreml_transcribe.rs`) | Overrides Core ML compute units for the Parakeet encoder: `cpu`, `cpu_gpu`, `cpu_ane` or `all`. An unknown value is an error, and a GPU choice for an unverified weight format is refused at open. | unset (chosen from the export's declared encoder weight format; Neural Engine unless the format is GPU-verified) |
| `TURBOSPARK_PARAKEET_COREML_MODEL` | `turbospark-runtime` (`tests/coreml_parakeet*.rs`, test-only) | Parakeet Core ML export directory for the real-model gates. | `~/models/coreml/parakeet-redux-coreml` (batch gate); `~/models/coreml/parakeet-ultra-coreml` (unified gate comparison) |
| `TURBOSPARK_PARAKEET_UNIFIED_ENCODER_UNITS` | `turbospark-runtime` (`coreml/parakeet_unified.rs`) | Overrides Core ML compute units for the Parakeet Unified streaming encoder (`cpu`, `cpu_gpu`, `cpu_ane`, `all`). A GPU choice for the int8 encoder is refused unless the probe flag allows it. | unset (`cpu_ane`) |
| `TURBOSPARK_PARAKEET_UNIFIED_MODEL` | `turbospark-runtime` (`tests/coreml_parakeet_unified.rs`, test-only) | Parakeet Unified EN Core ML export directory for the live-transcription gates. | `~/models/coreml/parakeet-unified-en-coreml` |
| `TURBOSPARK_PHI3_INSTALL_DIR` | `turbospark-bench` (`tests/logit_dump.rs`, `phi3_memory_oracle.rs`, bench-only) | Phi-3.5 `.gturbo` install for the logit dump and memory oracle. | unset (tests skip) |
| `TURBOSPARK_PHONON_MODEL_DIR` | `turbospark-audio` (`stt/phonon/mod.rs`, test-only) | Materialized Phonon-1 checkpoint directory for the ignored real-model test. | unset (test panics) |
| `TURBOSPARK_PINNED_RETRY_TEST_ENDPOINT` | `turbospark-catalog` (`tests/hub_transfer.rs`, test-only) | Hub endpoint URL the pinned-download restart worker subprocess uses. Set by the parent test, not by hand. | unset (worker panics) |
| `TURBOSPARK_PINNED_RETRY_TEST_PHASE` | `turbospark-catalog` (`tests/hub_transfer.rs`, test-only) | `interrupt` for the first worker process, anything else for the resumed one. Set by the parent test. | unset (worker panics) |
| `TURBOSPARK_PINNED_RETRY_TEST_ROOT` | `turbospark-catalog` (`tests/hub_transfer.rs`, test-only) | Root directory for the restart worker; when unset the worker test returns immediately. Set by the parent test. | unset (worker is a no-op) |
| `TURBOSPARK_PIXTRAL_IMAGE` | `turbospark-runtime` (`vision/pixtral.rs` ignored test, test-only) | Image for the Pixtral vision tower reference test. | unset (test panics) |
| `TURBOSPARK_PIXTRAL_MODEL_DIR` | `turbospark-runtime` (`vision/pixtral.rs` ignored test, test-only) | Hugging Face snapshot of Pixtral 12B for the reference test. | unset (test panics) |
| `TURBOSPARK_PIXTRAL_SCRATCH` | `turbospark-runtime` (`vision/pixtral.rs` ignored test, test-only) | Scratch directory for the reference dumps. | unset (test panics) |
| `TURBOSPARK_PIXTRAL_SIDECAR_DIR` | `turbospark-runtime` (`vision/pixtral.rs` ignored test, test-only) | Path to the `pixtral12b.gturbo-vision` sidecar. | unset (test panics) |


Nearly every row is test, bench or lab only. Only `TURBOSPARK_QSA_FORCE_DENSE`, the `TURBOSPARK_QWEN4_*_CAPTURE*` diagnostics, `TURBOSPARK_QWEN3_ASR_PROFILE`, `TURBOSPARK_VOICE_ISOLATOR_DEVICE_MIN_MACS`, `TURBOSPARK_VISION_MMA`, `TURBOSPARK_VISION_ATTN_MMA`, `TURBOSPARK_UPDATE_FEED_URL` and `TURBOSPARK_UPDATE_SILENT` are read by non-test code.

### Runtime, GPU, audio and app switches

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_QSA_FORCE_DENSE` | `turbospark-runtime` (Qwen4Exp family), `tslab` knob | Diagnostic: set to `1` at open to attend densely above the sparse indexer's block budget as if the indexer selected everything. Used to measure KL between the sparse and dense arms. | unset (sparse selection) |
| `TURBOSPARK_QWEN4_GDN_NORM_CAPTURE` | `turbospark-runtime` (Qwen4Exp family) | Diagnostic: path of a JSON file that receives the Q/K/V tensors before and after the first GDN layer's normalization at one position. Capture is off when unset. | unset |
| `TURBOSPARK_QWEN4_GDN_NORM_CAPTURE_POSITION` | `turbospark-runtime` (Qwen4Exp family) | Token position to capture for `TURBOSPARK_QWEN4_GDN_NORM_CAPTURE`. An unparsable value disables the capture with a stderr message. | unset (runner chooses the position) |
| `TURBOSPARK_QWEN4_LAYER_CAPTURE` | `turbospark-runtime` (Qwen4Exp family) | Diagnostic: path of a JSON file that receives layer-boundary activations for the first layers at one position. Capture is off when unset. | unset |
| `TURBOSPARK_QWEN4_LAYER_CAPTURE_LAYERS` | `turbospark-runtime` (Qwen4Exp family) | Number of leading layers to capture for `TURBOSPARK_QWEN4_LAYER_CAPTURE`. Must be in `1..=num_layers`, otherwise the capture is disabled with a stderr message. | `2` (or the layer count if smaller) |
| `TURBOSPARK_QWEN4_LAYER_CAPTURE_POSITION` | `turbospark-runtime` (Qwen4Exp family) | Token position to capture for `TURBOSPARK_QWEN4_LAYER_CAPTURE`. An unparsable value disables the capture. | unset (runner chooses the position) |
| `TURBOSPARK_QWEN4_ATTENTION_CAPTURE` | `turbospark-runtime` (Qwen4Exp family) | Diagnostic: path of a file that receives attention-stage tensors for one layer at one position. Capture is off when unset. | unset |
| `TURBOSPARK_QWEN4_ATTENTION_CAPTURE_LAYER` | `turbospark-runtime` (Qwen4Exp family) | Zero-based layer to capture for `TURBOSPARK_QWEN4_ATTENTION_CAPTURE`. A value at or above the layer count, or unparsable, disables the capture. | `0` |
| `TURBOSPARK_QWEN4_ATTENTION_CAPTURE_POSITION` | `turbospark-runtime` (Qwen4Exp family) | Token position to capture for `TURBOSPARK_QWEN4_ATTENTION_CAPTURE`. An unparsable value disables the capture. | unset (runner chooses the position) |
| `TURBOSPARK_QWEN3_ASR_PROFILE` | `turbospark-audio` (Qwen3-ASR) | Set to `1` to print per-phase wall times (features, encoder, decode) to stderr during transcription. | unset (off) |
| `TURBOSPARK_VOICE_ISOLATOR_DEVICE_MIN_MACS` | `turbospark-audio` (voice isolator) | Smallest projection, in multiply-adds, that is sent to the device. Smaller projections run on the host. Read once per process, for measurement. | `16777216` (`1 << 24`) |
| `TURBOSPARK_VISION_MMA` | `turbospark-gpu` (vision tower) | Set to `0` to use the scalar vision projection kernel instead of the 64x64 `simdgroup_matrix` FP16 GEMM. Read once per process, for A/B runs and parity checks. | unset (matrix-unit GEMM) |
| `TURBOSPARK_VISION_ATTN_MMA` | `turbospark-gpu` (vision tower) | Set to `0` to use the scalar vision attention kernel instead of the matrix-unit one. Read once per process, for A/B runs and parity checks. | unset (matrix-unit attention) |
| `TURBOSPARK_UPDATE_FEED_URL` | macOS app (Sparkle updater) | Overrides the Sparkle appcast feed URL (`SUFeedURL`), for the local two-version update smoke against a localhost server. EdDSA still enforces feed trust. | unset (bundled feed URL) |
| `TURBOSPARK_UPDATE_SILENT` | macOS app (Sparkle updater) | Set to `1`, together with `TURBOSPARK_UPDATE_FEED_URL`, to run the updater unattended (download, verify, install, relaunch) for the update smoke. Ignored without the feed override. | unset (standard update dialogs) |

### Test, bench and lab inputs

These are read only by `#[ignore]`d or env-gated tests, benches, probes, scripts or Swift tests. Most skip when unset.

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_PRINT_FROZEN` | `turbospark-runtime` test `real_forward_qwen_mxfp4` | When set to any value, the MXFP4 frozen-arithmetic test prints the greedy tokens, head hash and logits so a row can be re-frozen. | unset |
| `TURBOSPARK_PROBE_ARM` | `turbospark-bench` test `qwen2_prefill_arm_probe` | Selects the Qwen2 prefill arm to measure: `per-token`, `exact` or `matrix`. One arm per process. | required (test panics if unset) |
| `TURBOSPARK_PROBE_MAP_EXPERTS` | `turbospark-bench` test `mapped_residency_cycle_probe` | Maps only each layer's first `k` experts, so the same layer count is walked with fewer bytes. | unset (all experts) |
| `TURBOSPARK_PROBE_PRESSURE_GIB` | `turbospark-bench` test `mapped_residency_cycle_probe` | Holds this many GiB of dirty anonymous memory for the whole walk, to simulate page-cache pressure from other processes. | `0` |
| `TURBOSPARK_PROBE_WITH_RESIDENT` | `turbospark-bench` test `mapped_residency_cycle_probe` | Set to `1` to also map the install's `model_weights.bin` as one no-copy buffer and read from it in every submission. | unset (off) |
| `TURBOSPARK_QWEN25VL_SIDECAR_DIR` | `turbospark-runtime` test (Qwen2.5-VL vision) | Path to the Qwen2.5-VL vision sidecar for the real-checkpoint gate. | required for the gate |
| `TURBOSPARK_QWEN25VL_MODEL_DIR` | `turbospark-runtime` test (Qwen2.5-VL vision) | Path to the Qwen2.5-VL source model directory for the gate. | required for the gate |
| `TURBOSPARK_QWEN25VL_IMAGE` | `turbospark-runtime` test (Qwen2.5-VL vision) | Path to the input image for the gate. | required for the gate |
| `TURBOSPARK_QWEN25VL_SCRATCH` | `turbospark-runtime` test (Qwen2.5-VL vision) | Scratch directory with reference dumps and outputs for the gate. | required for the gate |
| `TURBOSPARK_QWEN2_AUDIO_MODEL_DIR` | `turbospark-audio` test (Qwen2-Audio) | Pinned Qwen2-Audio checkpoint directory for the ignored checkpoint test. | unset (test skips) |
| `TURBOSPARK_QWEN3NEXT_INSTALL_DIR` | `turbospark-bench` test `qwen3next_memory_oracle` | Qwen3-Next `.gturbo` install directory for the memory oracle. | unset (test skips) |
| `TURBOSPARK_QWEN3VL_VISION_PAGE` | `turbospark-runtime` test `qwen3vl_vision` | Path to the deterministic page image for the Qwen3-VL vision test. A leading `~/` is expanded. | unset (test refuses with a message) |
| `TURBOSPARK_QWEN3_DENSE_CEILING_MIB` | `turbospark-bench` test `qwen3_dense_memory_oracle` | Provisional memory ceiling in MiB for the Qwen3 dense oracle. | required (test panics if unset) |
| `TURBOSPARK_QWEN3_FORCED_ALIGNER_DIR` | `turbospark-audio` fixture script and ignored test (Qwen3 forced aligner) | Pinned forced-aligner model directory. The fixture script uses it as the default for its model-dir argument. | unset (script requires the argument) |
| `TURBOSPARK_QWEN4EXP_DISABLE_SOURCE_CACHE` | `turbospark-repack` test `qwen4exp_gguf_install_network` | Set to `1` to skip keeping the downloaded GGUF source cache, for disk-constrained hosts. | unset (cache kept beside the install) |
| `TURBOSPARK_QWEN4EXP_GGUF_INSTALL_DIR` | `turbospark-repack` tests (Qwen4Exp GGUF install and PLE fidelity) | Output directory for the Q2_0 GGUF install, or the install to check for PLE fidelity. | required for the tests |
| `TURBOSPARK_QWEN4EXP_IQ2_XS_INSTALL_DIR` | `turbospark-repack` and `turbospark-bench` tests (Qwen4Exp IQ2_XS) | Output or existing directory of the IQ2_XS install used by the install, QSA probe and quality gates. | required for the tests |
| `TURBOSPARK_QWEN4EXP_IQ2_XS_SHARD_DIR` | `turbospark-repack` test `qwen4exp_gguf_install_network` | Directory holding the already assembled pinned IQ2_XS GGUF shards for the local-shard install test. | required for that test |
| `TURBOSPARK_QWEN4EXP_SOURCE_CACHE_DIR` | `turbospark-repack` tests (Qwen4Exp GGUF) | Directory of the cached GGUF source used by the tokenizer-sidecar and PLE fidelity tests. | required for the tests |
| `TURBOSPARK_RESIDENCY_INSTALL` | `turbospark-ffi` test `models::capabilities` | MoE install directory for the ignored real-resolver residency test. | required for the test |
| `TURBOSPARK_S3_MODEL_DIR` | `turbospark-audio` tests (S3 tokenizer, Chatterbox) | Real S3 tokenizer checkpoint directory. The Chatterbox test loads it only when set. | unset (test skips) |
| `TURBOSPARK_SENSEVOICE_MODEL_DIR` | `turbospark-audio` test (SenseVoice) | Pinned SenseVoiceSmall snapshot for the ignored checkpoint test. | required for the test |
| `TURBOSPARK_SIGLIP2_DIR` | `turbospark-embeddings` tests (SigLIP2) | SigLIP2 checkpoint directory. | `~/models/embeddings/siglip2-base-patch16-naflex` (skips if missing) |
| `TURBOSPARK_SNAC_MODEL` | `turbospark-audio` test (SNAC codec) | SNAC checkpoint directory. | newest `mlx-community--snac_24khz` snapshot in the Hugging Face cache |
| `TURBOSPARK_SOUND_RECALL_CLIPS` | `turbospark-runtime` test `coreml_sound_recall` and `fetch_sound_recall_clips.py` | Directory of sound-recall clips (with `converted.json`) read by the test and written by the fetch script. | `~/models/sound-recall-clips` |
| `TURBOSPARK_SOUND_RECALL_TASK` | `turbospark-runtime` test `coreml_sound_recall` | Swaps the audio query task prefix to compare prompts (`none` for no prefix). | `search_query` |
| `TURBOSPARK_STEPAUDIO2_MODEL` | `turbospark-audio` test (Step-Audio 2 codec) | Step-Audio-2 token2wav checkpoint directory for the smoke gate. | unset (test skips) |
| `TURBOSPARK_TEST_FREE_BYTES` | `turbospark` CLI (`model_cmd` transfer), debug builds only | Stands in for `df` free-space measurement in tests. Ignored by release builds. An empty value counts as unset. | unset (measures real free space) |
| `TURBOSPARK_TEST_HOME_DEVICE` | `turbospark-catalog` library mount table, debug builds only | Overrides the device number of the home folder. A non-numeric value is an error. Ignored by release builds. | unset |
| `TURBOSPARK_TEST_MOUNT_TABLE` | `turbospark-catalog` library mount table, debug builds only | Path of a file of mount-table text that replaces the system mount table. Ignored by release builds. | unset |
| `TURBOSPARK_TEST_VOLUMES_ROOT` | `turbospark-catalog` library mount table, debug builds only | Replaces `/Volumes` as the volumes root. Ignored by release builds. | unset |
| `TURBOSPARK_TEST_IMAGE_MODEL` | Swift test `RealImageModelTests` (via `make` swift test target) | Path to a verified `.image.gturbo` install for the real image-model test. | unset (test skips) |
| `TURBOSPARK_TEST_MAPPED_VALIDATION_CHILD` | `turbospark-streaming` test `mapped_page_preparation` | Internal marker set when the test re-executes itself as a child process to isolate a protected mapping. Not for manual use. | unset |
| `TURBOSPARK_TEST_MEGATTS3` | Swift test `AudioTests` (MegaTTS3) | Converted or installed MegaTTS3 model folder for the real clone gate. | unset (test skips) |
| `TURBOSPARK_TEST_MEGATTS3_EXPECTED` | Swift test `AudioTests` (MegaTTS3) | Optional WAV produced by the CLI, compared against the binding's output. | unset (no comparison) |
| `TURBOSPARK_TEST_VOICE_REFERENCE` | Swift tests `AudioTests` and `AudioVoiceCloneTests` | Reference WAV for the real voice-clone gates. | unset (test skips) |
| `TURBOSPARK_TEST_NETWORK` | Swift test `SurfaceTests` | Set to `1` to run the Hugging Face token validation step that needs the network. | unset (step skipped) |
| `TURBOSPARK_TEST_OMNIVOICE_OUT` | `turbospark-runtime` test `native_audio` (OmniVoice) | Path where the gate writes its generated WAV for transcription checks. | unset (no dump) |
| `TURBOSPARK_TTFT_DOC_TOKENS` | `turbospark-bench` test `turn_snapshot_ttft_probe` | Maximum number of document tokens used as the probe prompt. | `6000` |
| `TURBOSPARK_UNDERDOG_WOOF_NPZ` | `turbospark-audio` test (Underdog Woof) | Path to `woof_int8.npz` for the frozen-hash witness gate. | falls back to `~/models/underdog-woof/woof_int8.npz`, then `~/models/woof_int8.npz` |
| `TURBOSPARK_UOCR2_CHECKPOINT` | `turbospark-repack` test `unlimited_ocr2_local` | Source Unlimited-OCR-2 checkpoint directory. | required for the test |
| `TURBOSPARK_UOCR2_INSTALL_DIR` | `turbospark-repack` and `turbospark-runtime` tests (Unlimited-OCR-2) | Output directory of the repack, or the existing install used by the real runtime tests. | required for the tests |
| `TURBOSPARK_UOCR2_DUMP` | `turbospark-runtime` tests `unlimited_ocr2_real` and `unlimited_ocr2_tower_real` | Directory of reference dumps compared by the real tests. | required for the tests |
| `TURBOSPARK_VIBEVOICE_ASR_MODEL_DIR` | `turbospark-audio` test (VibeVoice ASR) | Pinned VibeVoice-ASR checkpoint directory. | unset (test skips) |
| `TURBOSPARK_VISION_SIDECAR_DIR` | `turbospark-bench` test `vision_sidecar_memory_oracle`, `turbospark-runtime` test `vision_tower_parity` | Standalone vision sidecar directory (for example `qwen38-vision-tower.gturbo-vision`). | unset (tests skip) |
| `TURBOSPARK_VOCOS_MODEL` | `turbospark-audio` test (Vocos codec) | Vocos checkpoint directory for the real gate. | unset (test skips) |
| `TURBOSPARK_VOICE_ISOLATOR_MODEL` | `turbospark-audio` and `turbospark-runtime` tests (voice isolator) | Directory of the released voice-isolator checkpoint files. Tests never download. | unset (test skips) |
| `TURBOSPARK_VOICE_ISOLATOR_COREML` | `turbospark-runtime` test `voice_isolator_live` | Directory of the exported Core ML step program for the live-session parity test. | required for that test |
| `TURBOSPARK_VOXTRAL_MODEL_DIR` | `turbospark-audio` test (Voxtral) | Pinned Voxtral snapshot for the ignored checkpoint test. | unset (test skips) |
| `TURBOSPARK_VOXTRAL_REALTIME_MODEL_DIR` | `turbospark-audio` test (Voxtral Realtime) | Pinned Voxtral Realtime checkpoint directory. | unset (test skips) |
| `TURBOSPARK_WAV2VEC_MODEL_DIR` | `turbospark-audio` tests (Wav2Vec2) | Pinned Wav2Vec2 checkpoint directory. | unset (test skips) |
| `TURBOSPARK_WAVVAE_MODEL` | `turbospark-audio` test (WavVAE) | Directory with `model.safetensors` for the real-checkpoint gate. Needs `TURBOSPARK_WAVVAE_GOLDEN` too. | unset (test skips) |
| `TURBOSPARK_WAVVAE_GOLDEN` | `turbospark-audio` test (WavVAE) | Directory with the `r_*.npy` reference traces for the gate. | unset (test skips) |
| `TURBOSPARK_WAVVAE_TOL` | `turbospark-audio` test (WavVAE) | Maximum allowed absolute drift for encoder and decoder outputs in the real gate. | `5e-3` |
| `TURBOSPARK_WHISTLE_REFERENCE` | `turbospark-audio` test (Whistle) | Directory holding `whistle.cact` and the reference audio for the ignored checkpoint test. | required for the test |
| `TURBOSPARK_ZIMAGE_MLX_VARIANT` | `turbospark` CLI test `zimage_mlx_install_network` | Selects one published Z-Image MLX source (`2bit`, `4bit`, `8bit`, `fp16`, `q4`, `q8`) for the full-install gate. | unset (test skips) |


### Set for plugin hooks (not read as settings)

The macOS app exports `TURBOSPARK_PLUGIN_ROOT` and `TURBOSPARK_PLUGIN_DATA`
into the environment of plugin hook commands (`AppHookCommandRunner.swift`).
Nothing reads them as settings, so setting them by hand has no effect.

### Scripts and app settings found in the last pass

| Variable | Affected Components | Description | Default |
| --- | --- | --- | --- |
| `TURBOSPARK_MODEL` | `scripts/bench_api_drive.sh` | The `.gturbo` install used for the `ts-*` benchmark arms. Bench only. | `~/models/qwen38-27b-mtp.gturbo` |
| `TURBOSPARK_SERVER` | `scripts/bench_api_drive.sh` | Path to the `turbospark-server` binary the bench script starts. Bench only. | `target/release/turbospark-server` under the repo |
| `TURBOSPARK_PROFILE` | macOS app (`UserProfile.swift`) | Pins the app to a profile id without editing the registry. A launch argument `-TurboSparkProfile <id>` wins over it, and the persisted active profile is used when neither is set. | unset (persisted active profile) |
| `TURBOSPARK_TTFT_DOC` | `crates/bench/tests/turn_snapshot_ttft_probe.rs` | Document file used as the long first turn of the time-to-first-token probe. Bench only. | `docs/MTP.md` |
| `TURBOSPARK_TTFT_DOC_TOKENS` | `crates/bench/tests/turn_snapshot_ttft_probe.rs` | Maximum tokens of the document used by the TTFT probe. Bench only. | `6000` |

The macOS app also sets `TURBOSPARK_APP=1` in the environment of shell commands
it runs for its own Terminal tool (`ShellOutputFormatting.swift`). It is an
output marker, not a setting.
