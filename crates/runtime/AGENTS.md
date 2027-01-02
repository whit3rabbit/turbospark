# turbospark-runtime

Model opening, family dispatch, forward passes, state, sessions, and memory
policy.

## Read first

- [Detailed module guide](../../.claude/docs/modules/runtime.md)
- [Load guard](../../docs/LOAD_GUARD.md)
- [Family checklist](../../docs/NEW_MODEL.md)
- [Flint family](../../docs/FLINT.md)
- [SkyCUA computer use](../../docs/SKYCUA.md) for `skycua/`
- [Speech to text](../../docs/SPEECH_TO_TEXT.md)
- [Core ML models](../../docs/COREML.md), and
  [EmbeddingGemma 2 word CTC](../../docs/EMBEDDINGGEMMA2_WORD_CTC.md) for
  `coreml::embeddinggemma2_ctc`
- [Whisper runner](../../docs/WHISPER.md)
- [Audio models](../audio/MODELS.md)
- [Audio music generation](../../docs/audio/music.md)
- [Model gates](../../.claude/docs/model-gates.md)
- [Kernel modes](../../docs/KERNEL_MODES.md): read before adding an
  alternative kernel path behind a switch.

## Rules

- Keep `#![forbid(unsafe_code)]`.
- Select the decode flow from `ArchConfig.family`, never from tensor names.
  New family support must trace the enum and persisted string through every
  consumer.
- Forward producers return logits. The sampler owns softmax, temperature,
  top-k, and top-p.
- Reset every recurrent, convolutional, KV, and speculative state on session
  reset. A fluent output can still be wrong after stale state.
- A family that speculates needs `supports_chunked_drafter_prefill`, or the
  loop silently reads the prompt one token at a time: several times slower, and
  on a family with a KL-bounded prefill default the KV then differs from plain
  decode's, so greedy text can part at a near-tie while speculation itself is
  exact. Tell the two apart by turning the prefill default off on the plain
  side (Inkling 2: `TURBOSPARK_INKLING2_PREFILL_MMA=0`). A speculative gate's
  plain side must call the loop the shipped paths call
  (`run_raw_completion_chunked`), not `run_raw_completion`.
- Dispatch routed experts in router ranking order. That order is reduction
  order.
- Use an inner Metal autorelease pool for repeated forward passes and preserve
  KV ring capacity in pipeline specialization.
- Memory guard decisions must distinguish resident allocations, expert slot
  capacity, KV, and streamed on-disk weights.
- MegaTTS3 sessions open on Metal by default on macOS; the portable CPU
  reference path runs only as an opt-in fallback when Metal cannot open
  (`megatts3_devices` in `src/native_audio.rs`, gated by `allow_portable`). Memory
  admission must size for Metal device allocations.
- Enhancement and separation are CPU portable paths except the voice
  isolator, which opens on Metal and falls back to the CPU when Metal fails
  (`TURBOSPARK_VOICE_ISOLATOR_DEVICE=cpu` forces the host). Enhancement
  family detection reads `config.json` `model_type`, else the released
  weight file names, because the upstream repositories ship no config.
  `voice_isolator_live::LiveDenoiser` takes no heavy-work guard and must keep
  reporting per-push lateness, the host's only signal to fall back to raw
  audio. Its Core ML step runs on CPU and GPU (the fp16 program does not
  compile for the Neural Engine). See
  `../audio/src/sts/voice_isolator/README.md` and `COREML.md` there.
- Real-model validation needs greedy, sampled, and memory-oracle coverage. A
  compile or synthetic fixture is not a runtime parity claim.
- Core ML pipelines check each program's input and output names, dtypes, and
  shapes at open and refuse a mismatch. `coreml::embeddinggemma2_ctc` also
  refuses before macOS 15. Its `Transcriber` appends 0.5 s of silence because
  word spikes trail the word. Changing `TAIL_PADDING_SAMPLES` changes
  transcripts, so re-run the ignored reference-clip test.
- Qwen MoE batched prefill (`qwenGdnMoe`) batches resident weight reads by
  default on INT4 installs, while routed experts keep the per-token loop.
  Reduction-order drift flips routing near-ties, held to a 1e-2 nats mean KL
  probe bound with top-1 agreement >= 50% (the dense bound is 1e-3), see
  `crates/bench/tests/qwen36_prefill_arm_probe.rs`. The family covers Qwen 3.6
  and Ornith 35B. MiniCPM-V 4.7 (BF16 resident matrices) keeps the per-token
  path. `TURBOSPARK_BATCHED_GEMV=0` opts out to the byte-identical per-token
  path. `TURBOSPARK_ROUTED_BATCH=1` (opt-in) also batches the routed half on
  top of the batched arm, bit-identical to its per-token routed loop. It binds
  each sub-batch's expert union, not every slot, so it serves more than 32
  slots, and route slots there are BINDING indices. See
  `docs/BATCHED_PREFILL.md`.
- Flint (`ModelFamily::Flint`) has its own flow in `families/flint/`: learned
  attention sinks, per-head QK norm before RoPE, NoPE by layer mask, an INT8
  sigmoid router, an ungated shared expert, and a dense lead. No other family's
  flow has more than two of those, so a neighbour's flow would decode fluently
  and wrongly. Decode streams the 256 routed experts (top-6) through the expert
  slot cache; mapped expert residency is refused at open. Prefill runs the
  layer-batched chunk driver by default; `TURBOSPARK_FLINT_CHUNKED_PREFILL=0`
  (read once) restores the sequential produce path, which repeats the
  same dispatches in the same order and must stay byte-identical to
  the driver. A flint prefill chunk refuses `TURBOSPARK_BATCHED_GEMV` and
  `TURBOSPARK_ROUTED_BATCH` by name. Every flint install is rebalanced at
  intake by a fixed 2^6 up/down rebalance (`crates/repack/src/flint_rebalance.rs`)
  that keeps the SwiGLU product inside FP16, and the flow relies on it. FP16
  range is the family's open risk; `TURBOSPARK_FLINT_DEBUG` and
  `TURBOSPARK_FLINT_ROUTER_DUMP` are the readback diagnostics. The default
  build (`mlx-community/flint-mixed-3-4bit`) carries 3-bit routed experts:
  `RoutedBlobLayout::AffineInt3`, resolved per phase from the blob's
  weight-to-scale byte ratio, which refuses any affine width without a
  kernel. See `docs/FLINT.md` and `docs/FLINT_PHASE0.md`.
- `mistral_large5` (`families/mistral5/`) reads the router's input from the
  streams BEFORE the mixer writes to them, gates its DeltaProduct output before
  the norm (gated DeltaNet does it after), and caches an indexer key on every
  token, because the first one past `index_top_k` scores all of them. Getting
  any of these wrong is fluent. Its recurrent state is copied only across a
  speculative verify: no other rewind, and a token or chunk that fails part way
  needs a reset. Parity is `tests/real_forward_mistral5.rs`, on a synthetic
  install only.
  Its chunked prefill (`prefill.rs`) is held bit-identical to the token walk,
  so a multi-row kernel added to it needs the same proof, and its default chunk
  is its own (`default_prefill_chunk`): experts are read once per chunk.
  Its MTP head (`mtp.rs`) caches rows made from the trunk's hidden state only.
  Every new trunk pass must encode the rows the head is owed
  (`encode_mistral5_owed`) and leave its own in `h`, or the next draft is
  refused. Gate: `tests/mistral5_mtp.rs`.
  Decode and prefill both commit a layer's mixer after its router and read
  experts while it runs, so hold that pass with `waiting_on_drop`: an error
  must not let a reset race the recurrent state it is writing.
- `nemotron_h` (`families/nemotron_h/`) runs decode and chunked prefill through
  one driver, and both must give the same bits. Its attention has NO positional
  encoding although the config and the GGUF carry rope keys, its Mamba-2 gate
  multiplies before the group norm, and its router selects on score plus bias
  but weighs by the unbiased score. All three are fluent when wrong. The
  recurrent state has no snapshot: a prompt that does not extend the last one
  is reread, and a failed pass needs a reset. Parity is
  `tests/real_forward_nemotron_h.rs`, on MLX and GGUF synthetic installs. See
  `docs/NEMOTRON_H_PHASE0.md`.
- The ANE+Steel prefill split (`families/qwen/ane_split.rs`) is opt-in twice:
  cargo feature `ane-prefill` and `TURBOSPARK_ANE_PREFILL` (or via FFI/Swift
  `AnePrefillMode`). When set to `Auto`, it activates on Apple Silicon M4+ /
  A18+ (`hardware_supports_ane_prefill`) for dense Qwen, falling back to
  Steel with a warning if programs are missing or hardware is older. The
  staged layer functions it calls (`batched_layers.rs`, `prefill_layers.rs`)
  must keep the default arm's dispatch order. The default rows of
  `qwen38_prefill_arm_probe` and the greedy md5 are the check. A split
  micro-batch redoes on Steel from a GDN snapshot after any failure. Anything
  new it mutates in place must be undone there too. It widens the micro-batch
  to 2048 only while no MTP head is open, and while no DFlash2 drafter is open
  unless `TURBOSPARK_ANE_PREFILL_DFLASH=1`. See
  `docs/SPEEDUP_PLAYBOOK.md`.
- Qwen batched prefill, speculative verify, and MTP priming encode their small
  per-row operations (q/gate split, q/k norm, RoPE, output gate, FFN
  activation, residual adds and norms) as a single multi-row dispatch across
  all rows. Each row computes the same bits.
  `TURBOSPARK_QWEN_BATCHED_ROW_OPS=0` restores the per-row form.
- The dense qwen chunked prefill primes an open drafter only through
  `prefill_chunk_priming_drafter`: the MTP head per row, the DFlash2 drafter
  from aux captures (`Priming::Dflash` in `families/qwen/prefill.rs`);
  Inkling 2 has its own (`families/inkling2/prefill.rs`). The
  DFlash2 variant must end in the token walk's state: cursor and
  `capture_base` on the last prompt row, `capture_rows = 1`, that row at
  capture row 0. Its context write is sliced at 16 rows because
  `encode_gemm_any` caps the batch there. `TURBOSPARK_DFLASH_CHUNKED_PREFILL=0`
  keeps the walk. `real_forward_qwen35_dflash_chunked.rs` is the check. The
  plain entry point serves a turn that does not speculate and leaves the open
  drafter unprimed.
- The ACE Music V1 Flash language model (`ModelFamily::AceFlashLoop`,
  `ace_flash_lm.rs`) runs the dense qwen flow over a list in which layers 8 to
  15 appear once per pass, with shared weights and separate state
  (`families/qwen/looped.rs`). Its config and tensors read as a plain Qwen
  3.5, so only its own open accepts it and a chat open refuses it by name. It
  has no Steel or GQA verdict and uses neither.
- Inkling 2 (`ModelFamily::Inkling2Loop`, `families/inkling2/`) is a looped
  core (the core layers run three times per token, later passes mixing the
  previous pass's messages), so the llama or qwen flow would decode fluently
  and wrongly. Resident experts give one command buffer per token. Streamed
  experts have no multi-row form: chunked prefill and speculative verify refuse
  there by name. Prefill, speculative verify and their kernels default on and
  each has a `=0` kill switch, read once: `TURBOSPARK_INKLING2_FUSED` (decode),
  `TURBOSPARK_INKLING2_CHUNKED_PREFILL`, `TURBOSPARK_INKLING2_PREFILL_MMA`
  (matrix-unit prefill GEMM, KL-bounded against sequential decode, never used
  by decode or verify), `TURBOSPARK_INKLING2_PREWARM`. Opt-in:
  `TURBOSPARK_INKLING2_KEEPWARM_MS` (bounded keep-warm while idle) and
  `TURBOSPARK_INKLING2_VERIFY_CUT` (DSpark only, shortens a round, never
  changes output). The block drafters (DSpark, DFlash2; directories from
  `TURBOSPARK_INKLING2_DSPARK` / `_DFLASH2`) only propose, so a drafter bug
  costs acceptance, not output. They prime from the chunked prefill when
  `inkling2_chunked_drafter_prefill` holds (no image prompt, no loop-CD);
  `TURBOSPARK_DFLASH_CHUNKED_PREFILL=0` keeps the token walk. Conventions:
  `docs/INKLING2_PHASE0.md`.
- Metal silently skips a dispatch over the pipeline's thread limit, so the gpu
  crate panics on one. A non-test runtime pass commits through
  `commit_checked` and maps that to `Err`. Keep new forward paths on it.
- Greedy fixed-depth DFlash2 rounds verify a tree by default
  (`TURBOSPARK_DFLASH_TREE=0` keeps the chain). The tree spec rides
  `BatchedScratch::tree` for one `dflash_verify_tree` call and is read only
  by the attention and linear cores. Any new per-row buffer
  that the round-end reads (rollback, fold, next context write) must join
  the gather in `families/qwen/dflash_tree.rs`, or a branching round commits
  another branch's rows. `real_forward_qwen35_dflash_tree.rs` is the check;
  its fixture is the wide-head one because the tree kernels need head_dim
  128/256 and a GDN key dim of 128.
- Music 3 zero-tolerance MLX matches are device-bound. The GitHub macOS
  runner's GPU ("Apple Paravirtual device") returns different cos and sin than
  the M4 Max that produced the pinned references, so `music3_rope` moves in the
  last bit (`fast::` and `precise::` alike) and the `affine4` tiny profile in
  `tests/music3_metal.rs` flips a bf16 rounding. That comparison runs only on
  `Apple M4 Max` (or with `TURBOSPARK_MUSIC3_ORACLE_ANY_DEVICE=1`); other GPUs
  still check reset, finiteness and sizes. Do not widen the tolerance or chase
  it in the quantized kernels (explicit `fma` changed nothing). Details:
  `docs/audio/minimax_music3.md`.
- `TURBOSPARK_QWEN_FUSED_FFN` (default on, `=0` is the kill switch, read once in
  `families/qwen/mod.rs:fused_ffn`) selects fused INT4 FFN dispatches (gate+up+act
  GEMV and down+epilogue GEMV) for Qwen dense and MoE shared expert decode.
  Must remain bit-exact with the sequential separate GEMV and activation dispatches.
- `TURBOSPARK_INT4_MMA8` (read once) routes INT4
  projections of at least 4096 output rows through the small-M matrix-unit
  GEMM: `1` in both decode and verify, `verify` in batched calls only. Decode
  and verify stay bit-exact against each other, but decode numerics change, so
  frozen digests do not hold. Unset means `dflash`: `1` for the length of a
  DFlash2 speculative run on a dense trunk (`set_speculating`), off otherwise,
  so a sequential arm compared with one must call `set_speculating(true)`.
  `0` is the kill switch. `TURBOSPARK_INT4_MMA8_MIN_ROWS` overrides the
  row threshold for tests. The gate is shape-based (`int4_mma8_takes` in
  `real_forward_dispatch.rs`), not family-based: the Qwen dense and MoE shared
  expert fused FFN, the GDN in-proj and the DFlash serving block size all
  consult it. See
  `docs/INT4_SMALL_M_MMA.md`.
- `int4_strips.rs` rearranges those matrices into 64-row strips on a dense Qwen
  open whose DFlash2 runs take the tile (Muse Glimmer when asked by name, never
  under `auto`). Front ends ask with `set_int4_strips`
  and `TURBOSPARK_INT4_STRIPS` wins; without either it is off, so keep harnesses
  from calling the setter (`auto` depends on free memory). They carry dtype 244, which no install may store, so a reader that
  checks for dtype 4 must either handle it or refuse by name: never read a
  dtype 244 tensor as row-major. A batched pass over strips needs the tile on.
- `TURBOSPARK_GDN_LAZY_TAPE` (default on, `=0` is the kill switch, read once in
  `real_forward_rollback.rs`) records rank-1 conv and delta updates during
  speculative verify and folds them asynchronously at round commit, bypassing
  recurrent state snapshots on clean state. `checkpoint_round` snapshots recurrent
  state only when the trunk was dirtied. Eager advances take deferred snapshots.
  Checkpoints remain valid across speculative rollbacks prior to commit. On
  verify failure, `discard_pending` restores clean state; with `=0` the verify
  already advanced it, so prefix reuse is refused until a reset. See
  `docs/KAPITSA_KERNELS.md`.

## Checks

```sh
cargo test -p turbospark-runtime
cargo fmt --check
```

Read the family-specific gate page before changing a decode path or model
family.
