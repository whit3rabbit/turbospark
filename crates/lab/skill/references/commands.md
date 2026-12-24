# tslab commands

`tslab --help` prints the exact flags of the build you have. This page says
what each command is for, what it writes, and the traps.

Every command takes `--json` anywhere on the line (see `output.md`).
Measuring commands take the machine lock, record every run (dirty ones
too) in the experiment's ledger, and give each arm a fresh `tslab-worker`
process, which must sit beside `tslab`.

## Contents

- [Orientation (no GPU work)](#orientation-no-gpu-work)
- [Measuring a model](#measuring-a-model)
- [Checks beside the A/B](#checks-beside-the-ab)
- [The server path: serve-bench and soak](#the-server-path-serve-bench-and-soak)
- [Kernel benches](#kernel-benches-in-process-no-model-weights)
- [Pricing a kernel mode](#pricing-a-kernel-mode-no-gpu-work)
- [Results out](#results-out)
- [Running several commands at once](#running-several-commands-at-once)
- [Experiments against a code change](#experiments-against-a-code-change-repository-only)
- [Traps](#traps)

## Orientation (no GPU work)

| Command | Answers | Writes |
|---|---|---|
| `capabilities --model M` | What tslab can measure on this install, and why not the rest. `result.tags` drive workflow `when` clauses; `result.recommended` and `result.sweeps` are the family profile's entries that apply | nothing |
| `family [--model M \| --family F] [--findings] [--sweeps] [--dir DIR]` | The family profile (`crates/lab/families/`): recommended settings with why, the sweeps, the findings with ledger or doc provenance, open questions, traps. With `--model`, filtered to what applies and findings marked `same_install`. No argument lists every profile. `--dir` overlays edited copies | nothing |
| `inventory --model M` | Every weight shape the install binds, by dtype, with per-forward counts | nothing |
| `knobs` | Runtime switches tslab knows: env name, values, exactness, quotable, engagement lines; then the kernel modes (lanes): the bench that prices each and how it is compared | nothing |
| `pinned [--repo kapitsa\|omlx\|mlx-serve\|inferrax] [--class C] [--id ID] [--dir PATH]` | The verified kernel settings pinned from the engines this repo compares against, each traced to a source line and revision. The baseline is embedded in the binary. `--dir` layers edited copies over it for a sweep (a colliding `id` replaces the baseline) | nothing |
| `kernel --list` | Registered kernel benches | nothing |
| `serve [--port 7878] [--bind 127.0.0.1] [--lab DIR] [--open]` | The read-only dashboard over every ledger in the lab dir: the experiment table with filters and a compare form, one page per experiment with its charts, runs and notes, `/compare?exp=a,b` with the experiments' series regrouped onto shared axes and a verdict board, `/verdicts`, `/sweeps`, `/families` and `/family/<f>` (the profile over what the lab measured for it), `/record/<exp>/<id>`, and a JSON API under `/api`. Never takes the machine lock, so it stays open beside a measurement. Every response is `nosniff` plus a `default-src 'none'` CSP, and a loopback bind answers only loopback Host headers (the DNS-rebind guard); an off-loopback `--bind` answers any Host and prints a warning. Blocks until Ctrl-C | nothing |
| `schema` | JSON Schema of everything tslab writes | nothing |
| `ledger --experiment E [--kind K]` | The raw records of one experiment | nothing |

`--model` takes an install directory or a catalog alias. Text installs have a
`manifest.json`, audio installs a `config.json`.

## Measuring a model

| Command | Use | Writes (`kind`) |
|---|---|---|
| `profile --model M --prompt protocol:long-synthesis --decode 64` | Where a pass spends time: prefill and decode tok/s, phase buckets, peak footprint | `run`, `profile_summary` |
| `profile ... --arm A --arm B:KNOB=V` | Several arms in rotated rounds, no verdict | same |
| `profile ... --dispatch-probe 0,4,8,16` | Price of one chained dispatch (dense qwen and llama trunks); the arms price decode, so give `--decode 8` or more | adds `dispatch_probe` |
| `profile ... --standin attn,mlp,gdn` | Each block's in-place cost (dense qwen and llama trunks); also needs `--decode 8` or more | adds `standin` |
| `ab --model M --null` | This host's noise floor for an install, workload and metric. Run once per install and workload before any `ab`: another install's floor is not used | `null_calibration` |
| `ab --model M --baseline off --candidate on:KNOB=V` | Does a switch win? Paired, interleaved, with a fixed verdict rule | `run`, `verdict` |
| `sweep --model M --sweep ID\|all` | Every candidate of a profile sweep against its baseline, each by the same pair rule as `ab`, interleaved in one session; `--sweep-file F` or `--baseline A --candidate B --candidate C` for an ad hoc one. Workload flags override the sweep's workload. Exit 4 if any candidate is inconclusive, 3 only with `--fail-on-loss`. `--gate` runs the quality gate on each WIN at the sweep's declared exactness and `--enforce-memory` holds each WIN to the memory allowance; a WIN that fails either keeps its verdict but gets `rejected` and is never `best` | `run`, one `verdict` per candidate, `sweep` |
| `trace --model M --prompt ... --decode 64 [--window-tokens N]` | Metal System Trace of the measured work: GPU busy, idle gaps, per-kernel shares. `--window-tokens N` (the tokens decoded inside the window) divides idle ms, busy ms and command buffers per token; it is never guessed | `trace` |
| `profile ... --arm "s96@96/streamed:TURBOSPARK_CB1_TRACE=/path/s96.tsv"` | qwen4exp decode, one TSV row per layer command buffer: `commit()`, wait, GPU busy, idle before, expert I/O. Wait minus busy is host-visible latency the GPU did not spend computing. Rows append across runs and `pass` restarts per run, so split runs where it drops. Unquotable | `run` (dirty) |
| `profile ... --arm "taps@auto/auto:TURBOSPARK_QWEN4_TAP_FILE=/path/x.bin"` | qwen4exp: the DFlash2 drafter's context features per position (hyper-connection mean after layers 5,15,25,35,45). Forces token-by-token prefill. For offline drafter acceptance against the target's own greedy stream (`docs/QWEN4_EXP.md`, DFlash2 acceptance). Unquotable | `run` (dirty) |
| `tree-replay --model M --drafter mtp\|dflash` | Would tree verify accept more than the chain at equal rows | `tree_replay` |
| `chain-capture` then `depth-replay` | Best speculative depth policy, priced from modeled or ledger round costs | `chain_capture`, `depth_replay` |
| `chain-capture` then `hybrid-replay [--ngram 4] [--lookup-draft 8] [--tuned 3,1,1,2] [--cap 7]` | Would prompt lookup over the MTP chain commit more per round than the head alone, against fixed 2, the shipped controller and a tuned one. Needs a capture written with the token ids (this build's `chain-capture`); older captures are refused with that reason. Lookup rounds are priced at the MTP table's round of the same width, so the tok/s delta is conservative; the committed-per-round delta needs no cost table | `hybrid_replay` |
| `ane-plan --path PROGRAM.mlpackage\|DIR [--units ane\|all\|gpu\|cpu] [--function NAME]` | Where Core ML places a program's ops (`MLComputePlan`), as cost shares on ANE, GPU and CPU plus the ops left off the ANE. No timing and no model install. Needs a macOS with compute plans. A multifunction program is planned for its default function only, and the others print `no op placed: not planned`: rerun with `--function NAME` for each | `ane_plan` |
| `expert-census --model M [workload]` | One router capture run of a MoE install, reduced: the share of selections in experts used 8/16/17/32+ times within an executed batch, the largest in-batch group, experts per layer covering 50/80/95% of selections, the expert union per full batch against 16/32/64/96 slots, and the routed sub-batch sizes per union cap. The capture run itself is unquotable | `run`, `expert_census` |
| `moe-cache-replay (--capture PATH \| --from-experiment EXP \| --model M) [...]` | Offline CPU replay of ten cache policies on equal capacity: per-layer LRU/LFU/decay32, global LRU/SLRU/SLRU-scan, and ClassLRU and the offline optimum in both placements. Also missed layers per token and 4-way verify-block expert sharing. Repeat `--capture` to replay requests back to back through one cache; `--skip N[,N...]` leaves the first N decode tokens of each capture uncounted, which a flat capture (no phase tags) needs for its prompt | `moe_cache_replay` |

## Checks beside the A/B

| Command | Use | Writes (`kind`) |
|---|---|---|
| `sanity --model M [--file F] [--tools] [--needle all\|N,..] [--candidate SPEC]` | Eight exact golden answers through the chat template (`workloads/golden.json`), optional tool calls and a needle grid; exit 1 on a miss, or with `--candidate` on any case it loses against `--arm`. The `garbage_flag` and `think_leak` fields are advisory. A miss on a new family is a finding to read, not proof of a bug | `run`, `sanity` |
| `noise --model M [--runs 5] [--arm SPEC]` | The same arm in fresh processes: distinct outputs per prompt and the first diverging token. The `token_divergence` class reads the record of its own baseline arm | `run`, `noise` |
| `floor --model M` | The arm quality-gated against itself, kept under the family; `gate` then prints limit, floor and margin. A floor never widens a bound | `run`, `floor` |
| `quant-ab --ref M --base M --cand M` | Each install replays the reference's ids: a candidate passes only with no more bytes than the base and a KL from the reference no worse (2% slack) | `run`, `quant_ab` |
| `launch-count --model M [--arm SPEC]...` | Dispatches and command buffers per decoded token, and the pipelines each arm used. Counts only: `TURBOSPARK_LAUNCH_COUNT=1` perturbs timing | `run`, `launch_count` |
| `spec-rounds --model M --arm NAME~mtp:4 [--synth-len 1.5,2,3]` | Speculative rounds under the runtime probe: verify time by run age, expert reads per committed token, and costs at a forced acceptance. Synthetic output is wrong by design | `run`, `spec_rounds` |
| `image-stage --model INSTALL --fixtures DIR [--against EXP]` | Each Z-Image denoise step from the reference latent (the repository's `scripts/z_image_capture.py`): update error and output hash; exit 3 when a step's bits changed. No quality bound | `image_stage` |
| `idle-gap --model M [--arm SPEC]` | First decode step after 0.5, 1, 2, 4 and 8 s gaps, and how long its first command buffer waited for the GPU; under 20% worse than the 0.5 s gap, drop the idle-GPU idea. Cause arms (KERN-05): `--arm "wake:TURBOSPARK_LAB_IDLE_PRESTEP=wake"` runs one empty dispatch after the gap, `touch:...=touch` reads one word per page of the resident weights (trunk only), `prewarm:...=prewarm` runs the Inkling 2 open-time prewarm and waits (names every resident expert buffer and the trunk, reads one element of each; refused by name on other installs), `touch-all:...=touch-all` reads one word per page of the trunk and every resident expert buffer. Keep-warm arms (KERN-05 Step 2) set `TURBOSPARK_LAB_IDLE_KEEPWARM_MS=<50..5000>` and `TURBOSPARK_LAB_IDLE_KEEPWARM=<wake\|touch\|prewarm\|touch-all>` together, e.g. `--arm "kw250:TURBOSPARK_LAB_IDLE_KEEPWARM_MS=250,TURBOSPARK_LAB_IDLE_KEEPWARM=prewarm"`: the action runs every period strictly inside each gap, on the probe thread, so the gap still ends in up to one period of idle. The runtime's own keep-warm (KERN-05 Step 3, `--arm "kw:TURBOSPARK_INKLING2_KEEPWARM_MS=750"`, optionally `TURBOSPARK_INKLING2_KEEPWARM_WINDOW_S`) runs on its own thread instead, and each row counts it over the gap in `runner_keep_warm` (`fired`, `paused`, `failed`). All actions only read model buffers, and each row's `decode_digest` must match the `none` run. Every row also carries IOReport GPU P-state shares (`GPUPH`, machine-wide) for the gap, prestep, first step and busy steps, the sum and count of the first step's submit waits (`first_submit_total_ms`, `first_submit_buffers`), the first five busy steps (`busy_head_ms`), modeled gap energy (`gap_energy`, machine-wide), `footprint_bytes`, and swap and compressor movement over the row | `run`, `idle_gap` |
| `anchor --model M --file F [--update]` | Greedy digests on three prompts keyed by family and toolchain; exit 3 lists changes for a person | `run`, `anchor` |
| `release-gate --base-worker PATH --model M... [--declared F]` | A released `tslab-worker` against this one, interleaved: PASS, FAIL (undeclared loss, or an install the released build runs and this one refuses, crashes or times out on), NEEDS-KL-GATE (output moved, undeclared), PASS-with-note, SKIP (the released build cannot run the install either). Its workload is fixed (three protocol prompts, chunk 128), so it does not measure a family at another default chunk | `run`, `release_gate` |
| `type1` | False WIN and LOSS rates of the pair rule, replayed on every stored null calibration | nothing |
| `serve-bench`, `soak` | The server path over HTTP/SSE on loopback (see below) | `serve_bench`, `soak` |
| `xengine-kl --model M --gguf FILE.gguf [--llama-cpp SRC] [--install-env KEY]` | This port against llama.cpp on the same GGUF bytes: runs `logit_dump` (`cargo test -p turbospark-bench`), then the repository's `scripts/kld_llamacpp.py` through `uv`, which also prints llama.cpp's own shape and backend floors. Clears the last dump and every other exported `TURBOSPARK_*_INSTALL_DIR` first, and stops if the dump names another install. Takes the lock. Checkout and `uv` only. The install env var is picked for inkling2_loop, gemma4, deepseek2, gpt_oss and flint; another family needs `--install-env`. Procedure: `.claude/docs/cross-engine-kl.md` | no ledger record: `<lab>/<exp>/xengine/report.json` |

Workload flags: `--prompt protocol:ID|messages:PATH|text:PATH|corpus:N|chat:PATH`
(repeatable), `--decode N`, `--chunk N|off`, `--context N`. An audio install
takes `--audio-job JOB.json` instead (`workloads/audio/`), and its metrics are
`audio_run_s` and `rtf`.

Arm syntax: `NAME[@SLOTS/RESIDENCY][~DRAFTER:BLOCK[a]][~hog:N][~ballast:GIB][~cold][:KEY=V,...]`,
for example `mtp2~mtp:2:spec_stats=1`. `KEY` is a `TURBOSPARK_*` name or a
knob short name. `~hog:N` runs N busy threads beside the worker for the
whole run (controlled contention, never quotable); its run records keep
`controlled_contention` and, with `ane_prefill_stats=1`, `ane_stats` with
the handoff share. `~cold` drops the install's resident pages
(`msync(MS_INVALIDATE)`, no sudo) before each of the arm's runs; variables
follow it directly (`c~cold:prefill_steel=0`). `trace`
applies none of these three and refuses an arm that names one.
`~ballast:GIB` (1 to 12) holds touched memory beside the worker to emulate a
smaller Mac: refused when over 2048 MiB of swap is already in use, dirty on
swap growth over 256 MiB unless you set `--max-swap-growth-mib`, and never
quoted in a doc.

A `chat:` file may add `"edit_variants": [..]` (two or more): after the
follow-ups the last message is edited A B C C B A from one history
(`chats/edit-last-turn.chat.json`).

`ab` and `sweep` warn when a baseline that sets anything lost a default lane.
A null run with under 3 clean pairs records no floor.

`ab --noninferior 0.02 --pairs 10` also asks "not worse than 2%?" with
one-sided bounds (0 to 0.03, and refused unless `--pairs` is at least 10).
`sweep --guard METRIC[:MAX]` (MAX defaults to 0.02 and cannot exceed it) refuses a WIN that taxes a
second metric (`expert_hit_rate` among them), and prints how many false WINs
its candidate count allows.

Metrics: `prefill_tok_s`, `decode_tok_s`, `prefill_s`, `peak_bytes`,
`expert_hit_rate`,
`followup_ttft_s`, `audio_run_s`, `rtf`, and the modeled-energy pair
`prefill_j`, `decode_j` (IOReport, whole machine, comparable within one
experiment; never a wall-power claim).

Host flags: `--max-foreign-cpu 150`, `--max-single-cpu 90`, `--allow-battery`,
`--quiet-wait-min 5`, `--min-free-gb 10`, `--timeout-min 60`. Loosening them
gets you numbers from a busy host, which is all they then are. Opt-in dirty
rules, off until calibrated on this host's null runs:
`--max-compressions N`, `--max-swap-growth-mib N`, `--require-full-power`,
`--require-normal-pressure`.

## The server path: serve-bench and soak

```
serve-bench (--server http://127.0.0.1:PORT [--pid P] | --server-bin PATH --model M [--server-arg A]... [--env K=V]...)
    [--sizes short,4k,16k] [--seeds 3] [--max-tokens 512] [--burst 4] [--warmup 1]
    [--arrival closed|periodic|poisson [--rate R] [--requests N] [--concurrency 4] [--rounds 1]
     [--slo-first-output-s S] [--slo-duration-s S]]
soak (same target) [--duration 3600] [--concurrency 3] [--max-tokens 64] [--disconnect-pct 10]
    [--long-prompt-tokens 8192] [--stall-s 180] [--max-failures 1]
```

- Target: a running loopback server (`/health` must answer 200), or
  `--server-bin`, which spawns one with a cleared env and `--port 0` and logs
  to `<lab>/<exp>/server-<id>.log`. Mixing the two is refused.
- `serve-bench` reports latency, server usage, aggregate throughput, open-loop
  goodput, and the growth of the server's `turbospark_text_*` series
  (`server_metrics`, from `/v1/metrics`). It warns when the server's token
  count differs from what the client received. `soak` watches footprint,
  threads and stalls.
- `--rate` is required for `periodic` and `poisson` and refused for `closed`.
- No request is retried and load is never lowered. Exit 3 when a request
  failed or the soak failed.
- Of the host flags only `--allow-battery` is accepted; the default rules
  apply.
- These are server rows: their `methodology` keeps them apart from in-process
  `ab` numbers. A server claim needs `serve-bench`, not `ab`. It writes rows,
  not a verdict: to compare two servers, run it against each under the same
  flags and report both rows, without calling the difference a WIN.

## Kernel benches (in process, no model weights)

`kernel --model M [--bench NAME[,NAME]|all] [--rows ...] [--contexts ...] [--case LABEL] [--reps 5] [--hash] [--programs DIR] [--ane-dir DIR] [--contend N]`

`--model shape:<family>` (such as `shape:qwen35`) runs a bench at that family's
baseline shape with nothing installed. Counts and tensor roles are then
unknown, so `project` cannot price a shape curve.

A bench may declare flags of its own (`--routes` on `moe_routed` and `moe_kquant`; `--steps`,
`--prefill`, `--chunk`, `--layers` on `gdn_trajectory`; `--oracle` on
`gdn_delta`). A flag that no selected bench takes is an error
(`--NAME: no selected bench takes it`), so select the bench that owns it.

Every case records an `energy` delta over its run when the host has the
IOReport counters. `--bench ane_matmul` (a `tslab` built with
`--features ane-prefill`) needs `--programs DIR` from
`crates/coreml/tools/gen_ane_sweep_programs.py` and prints the exact
generator line for the install's shapes when they are missing: per shape
and token count it times Steel, the ANE program (conversions and handoff
included) and the row split at several shares, records where Core ML
planned each program, puts joules on each point, and fits the `ane gate`
thresholds in its notes. Extra arms: `ane_pred_x1` and `ane_pred_x2` (raw
predictions on one model and on two models driven by two threads: does a
second prediction in flight overlap), `tsplit` (the ANE takes the first half
of the tokens through every row), and, with `--const-int4` programs, `ane_c4`
and `split_c4@S` (weights baked into the program as uint4). `--case
real:LAYER.NAME` runs Steel, the F16-plane split and the baked split on one
tensor's own bytes from the install, with programs from
`crates/coreml/tools/bake_ane_prefill_programs.py`, and prints each ANE row
set's error against Steel's output. On an install with a vision tower,
`vision_qkv`, `vision_proj`, `vision_fc1` and `vision_fc2` cases time one
tower block's projections: `gpu` is the tower's own FP16 kernel
(`gpu::encode_vision_matmul`, bias included), `ane` is a program with the
weights baked as F16 constants plus the activation scale and output convert
the runtime split pays, and `ane_predict` is the prediction alone inside the
same runs. Programs come from
`crates/coreml/tools/bake_ane_vision_programs.py --config INSTALL`, whose
buckets are patch rows (default 1280, 2048, 4096). A CPU-planned point is
timed, marked in the note, and left out of the fit and the break-even.

`vision_encode` loads the install's weights, unlike the rest of this table:
it opens the runner (512-token context), runs
`encode_image_with_stages` on three synthetic pages (1536x1536, 1024x1280,
512x640, the vision memory oracle's sizes) with reps interleaved across
pages and the first rep discarded (kept as `cold`), and also appends a
`vision_encode` record per run: per page the stage medians, patches/s,
`stream_share` (block read over block read plus block GPU) and the peak
sampled `phys_footprint`. For a text-only trunk with a tower-only sidecar
(`turbospark-model pull-vision`), pass `--vision-sidecar DIR`: the bench
attaches it after open, reads the tower's shape and its
`preprocessor_config.json` from the sidecar, and records the path as the
case's `sidecar`. A trunk that already has a tower refuses the flag.

| Bench | Measures |
|---|---|
| `int4_matmul` | Per-row GEMV, scalar GEMM, Steel tiles, the 8-row MMA tile and the small-N prefill route (`small_n`, only on shapes too narrow for a whole Steel tile, such as the 48-row GDN gates) over M, at every INT4 shape the install binds. `strips_mma8` (up to 16 rows) and `strips_gemv` (one row) time the tile and the GEMV on weights in 64-row strips, a layout no install has: they price a format and are never a setting to recommend |
| `int8_matmul` | INT8 GEMV against the batched GEMM (routers, shared gates, INT8 installs) |
| `attn_decode` | Decode attention over context, per variant (full, sliding, sinks). Arms `barrier`, `gqa`, `tq4_barrier`, `tq3.5_barrier` (TurboQuant KV at 4 and 3.5 bits), `tq4_unpacked` (4-bit rows decoded into an FP16 scratch, then `gqa`, as Qwen2 runs it). The TurboQuant arms run only on full-attention layers with a head_dim the RHT supports and are marked unsupported elsewhere |
| `attn_decode_gemma4` | `attn_decode` at Gemma 4's head_dim 512 shapes (`gemma4_full_attn`, `gemma4_sliding_attn`, window 1024) on any install. Records keep `bench: "attn_decode"` |
| `attn_decode_qwen4` | `attn_decode` at qwen4_exp's 24q/2kv head_dim 256 shape (`qwen4_full_attn`, group 12, which the `gqa` arm runs as two sub-groups of 6) on any install. Dense attention only: above the 2,048-token QSA budget the install runs the indexed kernel instead. Records keep `bench: "attn_decode"` |
| `rows_attn` | Multi-row prefill attention against the per-row loop, with layout arms, one case per context |
| `moe_routed` | Routed-expert pair: M decode pairs (`sequential_decode_pairs`) against one route-list pair, in `(token, rank)` order (`route_list_pair`) and sorted by expert (`route_list_pair_sorted`). `--routes uniform\|zipf:S\|trace:CAPTURE.json` picks where the unions come from: `uniform` (default) models them, so the batched arm is an upper end; a trace capture comes from a run with `TURBOSPARK_ROUTER_TRACE=1` and `TURBOSPARK_ROUTER_HIST=PATH`. A non-uniform source gets its own case label (`@zipf<s>`, `@trace_<fnv>`). An M whose union passes the binding cap is skipped |
| `moe_kquant` | qwen4_exp's matrix-unit K-quant expert pair (`mma`) against the byte-at-a-time read it replaced (`mma_bytes`) and two layouts no install has (`mma_blocks8`, `mma_strips`), plus `exact` and `mma_one_blob` (weights kept in cache: the most a memory-order change could win). Use `--rows 3,16`: 16 is the prefill micro-batch, 3 a depth-2 MTP verify. `--routes` as for `moe_routed`. The notes and `subject.ratios` hold each arm's time over `mma`, paired within a round and per phase; below 1 is faster. A candidate whose bits differ from `mma` fails the run |
| `verify_ladder` | Whole-model GEMM cost per verify width, under the arm the engine routes each width to. Default widths 1 to 64 plus 96; a width whose logits pass 256 MiB is refused. Widths above 16 price the sliced route, which no speculative verify in this build takes: a cost, not a width that runs. `subject.step_edges` marks where the route changes. Routed experts are priced per (token, expert) route, one one-row GEMV each. `--verify-from EXP` adds the measured non-GEMM marginal, on the route each run's `engaged` list names (null without one, or with `int4_strips`) |
| `gdn_trajectory` | Gated-DeltaNet state run for many steps through two routes (`decode_vs_prefill`, `decode_vs_lazy_fold`), with state, conv tail and output hashed after every step, A before B and B before A. Nothing is timed. A one-ULP injected fault must be found first, or the bench errors. `subject` holds `bit_exact`, `order_stable`, `first_mismatch{layer,step,what}`. Flags `--steps 256`, `--prefill 128`, `--chunk 1` (max 64), `--layers`. Synthetic inputs, layers not chained: it tests each route's arithmetic on the state, not a forward. Refused without a GDN layer |
| `ane_matmul` | Steel against ANE programs and row splits per shape and token count (see above; `--features ane-prefill` build, `--programs DIR`) |
| `qkv_concurrent` | The attention q/k/v triple in a serial pass against a concurrent compute encoder (shared input, no barrier); `c(M)` is each arm's time over the serial arm's |
| `qsa_indexer` | QSA block top-k selection (KERN-25) on `qwen4_exp` shapes (`select_q1`, `select_q8`): current `O(N^2)` `rank` vs single-TG `radix` vs 2048-bin `histogram` over `--blocks` (default `600,4096,32768`) |
| `gdn_delta` | Gated-DeltaNet delta kernels (decode, eager and lazy prefill, state fold) at the install's geometry. One build per process: put `TURBOSPARK_GDN_DK128=0` on the `tslab` process for the runtime-Dk build. `--oracle on` also checks decode and eager prefill against an FP64 reference (`turbospark_compute::oracle`) over four seeds and records `subject.oracle`: the kernel's error, the tolerance `max(floor x |ref|, 3 x incumbent)` and a run with `dt_bias` shifted by 0.01, which must exceed it or the bench errors |
| `music3_grid` | Music 3 corpus: output hashes against goldens, per-config timing. On another install, name one mode with `--case` (`hashes`, `dit_hashes`, `conv_hashes`, `timing`, `conv_timing`) |
| `whisper_linear` | Whisper encoder GEMM, decoder GEMV, GEMM at one row |
| `ane_handoff` | Host handoff of one ANE prefill split point, `wait` against `poll`, quiet and under `--contend N` self-made CPU load. Needs a build with `--features ane-prefill`, a dense qwen install and its program set (`--ane-dir`, else the runtime's search list) |
| `vision_encode` | The vision tower per stage over x = patches: `total` (less the diagnostic readbacks), `block_read` (host `pread` of each block from `packed_vision/`, serialized with compute), `block_gpu` (blocks' GPU intervals, with TFLOP/s), `block_host`, `patch_embed_gpu`, `deepstack_gpu`, `merger_gpu`, `host_prep`, `scratch`, `readback`. Needs an install streamed with its tower, or `--vision-sidecar DIR` on a text-only trunk |

`--hash` stores each point's output-bit hash and the hash of the first output
row alone, and prints an exactness hint per arm: `bit-equal` or `DIFFERS`
against the first arm, and whether the first row is `invariant` or `VARIES`
as the batch grows. A tile that DIFFERS but is row-invariant is the
shared-arithmetic signature (decode and verify can share it, frozen digests
re-freeze); one that DIFFERS and VARIES is a drift bound. These are hints
from one seed, never a gate: the parity tests are the gate.

`int4_matmul` and `moe_routed` results carry `subject.tile_pin` and a "tile
pin by ..." note: per bucket of the swept variable, the layout that is no
slower than the baseline at every point and faster over the bucket by more
than 2%, else the baseline. It is one chip's medians with no noise estimate,
so it proposes a setting; it is not a verdict and says nothing about
arithmetic (check `winner_bit_equal`).

`hash-diff
--experiment A --against B` compares two hashed runs (two builds) and exits 3
if any output changed. It exits 4, with `missing` in the record, when nothing
changed but points of A have no counterpart in B (an arm B no longer serves,
fewer cases or `--rows`): those were not compared, so the runs are not
`identical`.

## Pricing a kernel mode (no GPU work)

| Command | Answers | Writes (`kind`) |
|---|---|---|
| `project --knob K --curves EXP --x N --base-from EXP:ARM` | What a mode should do to a decode token, prefill token or round, from kernel curves, per-forward counts and a measured base. Prints the per-shape table, `coverage` (the share of the base the benched kernels explain) and whether the effect clears the noise floor | `projection` |
| `project --knob K --default-from A --mode-from B ...` | The same for a switch the gpu crate reads once per process (`gdn_dk128`): one arm timed by two `tslab kernel` processes | `projection` |
| `calibrate --projection EXP --verdict EXP` | Predicted against measured, and whether it is a miss (wrong sign, or off by more than the floor). A verdict record that names no metric (older `experiment` and `confirm` ones) needs `--metric` | `calibration` |
| `calibrate --measured X --source TEXT ...` | The same for a number read off a doc row, with where it came from | `calibration` |
| `calibrate --all` | Every calibration in the lab dir and the mean signed error per bench and arm pair | nothing |

Base: `--base-ms X`, `--base-from EXP[:ARM]` (a `profile_summary`, decode or
`--base-metric prefill_tok_s`), or `--round-from EXP --width W [--round-source DRAFTER] [--flags L]
[--kv N] [--phase verify]` (`round_cost` records). Add `--dispatches N
--probe-from EXP` for a mode that changes the dispatch count, `--floor-from
EXP` for the host's null floor, `--share-from EXP --block gdn|mlp|attn` to
read the benched kernels against a stand-in block. `--min-rows N` leaves
shapes under the mode's routing threshold on the default (the 8-row tile
serves 4096 rows and up), and `--shapes` prices only the named cases. `--counts LABEL=N,...` overrides a
case's recorded per-forward count (a routed expert shape that collides with a
shared expert's in the resident index records the shared one), and `--scale S`
multiplies every count (layers, or routes per row group). Read `coverage` first: a
projection that explains 40% of the base says nothing about the other 60%,
and the 8-row tile's lever 9 was exactly that.

A weight layout is priced by its arms, not by `--knob`:
`project --bench int4_matmul --default mma8 --mode strips_mma8 --curves E --x 8
--min-rows 4096 --round-from R --width 8`. Three traps:

- Counts come from the resident index, which holds a drafter's layers too. On
  a DFlash2 or MTP install, price plain decode with `--counts` at the trunk's
  counts, and `LABEL=0` for shapes only the drafter has.
- `round_cost` records need `spec_stats=1` on the profiled arm, but that switch
  is not part of their flags label, so `--flags` stays at its default. The label
  holds the switches that change the verify round (`TURBOSPARK_INT4_MMA8`,
  `TURBOSPARK_GDN_LAZY_TAPE`, `TURBOSPARK_INT4_STRIPS`,
  `TURBOSPARK_QWEN4_VERIFY_MMA`), joined with `+`: a strips arm is
  `--flags TURBOSPARK_INT4_STRIPS=1`.
- Records of two drafters or two installs are refused, not pooled. Pick one with
  `--round-source dflash`, or `ledger:EXP~dflash` in `--costs`. A term is a
  drafter name or 8 or more characters of a manifest hash; join two with `~`.

To pair the strips layout on a model:
`ab --model M --baseline row~dflash:7 --candidate strips~dflash:7:int4_strips=1`.
The switch rearranges the weights at open and is ignored without a drafter that
takes the tile. It adds about 16 GiB of process memory on the 27B, so run one
model at a time.

## Results out

| Command | Output |
|---|---|
| `export --experiment E[,F]\|--all [--format jsonl\|json\|csv] [--redact-paths] [--out P]` | `tslab/1` series, one per plottable line or bar group |
| `report --experiment E --html OUT.html` | One self-contained HTML page with charts and tables |
| `report --experiment E --md OUT.md` | A text record: environment, the spec to reproduce, verdicts, gates and "claims not made" derived from the records; a missing field reads `unrecorded`. It prints the spec's own paths, so it refuses `--redact-paths` (and `--kind`) |

## Running several commands at once

`workflow NAME|--plan PLAN.json [--model M] [--experiment E] [--var KEY=V]... [--step ID] [--from ID] [--resume RUN] [--dry-run]` runs several of these commands in order as one resumable, lock-holding run (`--list` and `--print NAME` need no model). It writes `workflow_step` and `workflow_run`. The built-in plans: [workflows.md](workflows.md).

## Experiments against a code change (repository only)

`gate`, `run-experiment` and `confirm` take a spec file, check the git diff
against `--base`, build the worker from the tree, run required tests, the
quality gate, the paired A/B and the memory check, and print a `DECISION`.
The quality gate compares final-position prefill logits and, when the
workload decodes, a teacher-forced decode trace: the baseline's greedy ids
replayed by the candidate for up to 256 steps on three document and two chat prompts, each class judged on its own
on mean KL over every position, with any top-1 flip the reference led by 2
logits or more failing. `gate --decode-trace` forces the trace; `gate
--noise-arms` also compares each arm with itself. A spec may add
`exactness: token_divergence` for a change of verify width (the arms' speculation must differ): outputs may part only on a near tie and no more often than the baseline arm's own `noise` record. Without one the floor is zero, so run `tslab noise --model M --arm <that baseline>` first (same variables, slots, residency and speculation).
A prefill quality gate also compares the logits at every chunk end. A spec may add
`also_changes` (extra arm differences, each with a reason; otherwise the arms
may differ only in `knob_env`), `secondary_guard` and
`noninferiority_limit` (needs `min_pairs` of 10).
They need the TurboSpark source tree, and outside it they refuse. The procedure
is `crates/lab/program.md`.

## Traps

- `ab` and an ad hoc `sweep` default to `--metric prefill_tok_s` (a profile
  sweep carries its own metric). A decode claim needs
  `--metric decode_tok_s` on the null run and the A/B alike; the header line
  says which metric ran. Under `--chunk off` the prefill metric times the
  same per-token step as decode, so it moves in the same direction but by a
  different amount, and it is still not a decode number.
- After a switch becomes the default, the A/B flips: baseline `default`,
  candidate the old value (`barrier:attn_decode_kernel=barrier`). A LOSS then
  confirms the default and a KEEP means a regression. Flip the family
  profile's sweep the same way.
- Prove each arm ran its lane from the ledger, not the arm name: every run
  record carries `engaged` (the `[engaged]` lines). A default-on lane shows
  on the baseline with no env set, and a kill switch's arm must lack it.
- A rebase or merge can bring a new default route that engages on your arm
  (`prefill_small_n` reached the lfm3 chunk driver this way). Read the
  `engaged` list again and re-run the KL probe before carrying old numbers
  across the change.
- `preflight.sh` lists a `tslab serve` as busy. The dashboard is read-only
  and never takes the lock; check its command line before stopping anything,
  and never stop another session's process. It also lists a
  `turbospark-server`: when that is the server a `serve-bench` targets, it is
  expected. Clear the other entries, not the target.
- Installs outside the catalog store (`~/models/...`) need the path for
  `--model`, not an alias.
- `ane-plan` says where ops run, not how fast. "Supported on the ANE" is not
  "placed there": read the cost share, and measure the ANE+Steel split as an
  ordinary `ab` arm (`ane_prefill` knob) on a worker built with `ane-prefill`.
- A forced-kernel variable such as `TURBOSPARK_ATTN_DECODE_KERNEL=barrier`
  changes more than the arm you meant (the trunk's verify too). The baseline
  is the variable unset.
- Probe, stand-in, trace and dispatch-profile runs are never quotable.
- One measuring session per machine. If the lock is held, wait.
- In zsh, a glob that matches nothing aborts the whole command line
  (`rm -f dir/*.tsv` before the first run), so the tslab command after it
  never starts. Use `rm -f -- dir/*.tsv(N)` or skip the cleanup.
- Arm env values go after the slots part: `NAME@SLOTS/RESIDENCY:KEY=V`. A
  knob name works for `KEY` (`expert_slots_wired=1`), and so does a raw
  `TURBOSPARK_*` variable for diagnostics the registry marks unquotable.
- Under `int4_mma8` an adaptive arm (`~mtp:Na`) with N above 7 runs at cap
  7: the runtime holds the cap to the 8-row tile. The record still says
  block N, so compare caps above 7 with the tile off, or not at all.
- A cold page cache looks like a slow kernel. Let the warmup round absorb it,
  and check `sysctl vm.swapusage` before timing.
- A pass started on a cold device runs several times slower for its whole
  length, and only tens of milliseconds of work queued ahead of it bring the
  device up (1024 or 4096 tiny dispatches did not, 16384 did). `int4_matmul`
  commits a primer of that size right before every timed pass;
  `subject.primer.gpu_ms_median` on the record should read tens of ms. A
  bench of your own that times tiny passes with host work between them
  measures the device's state, not the kernel.
