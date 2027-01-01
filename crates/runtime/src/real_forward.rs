//! A real (not scripted) `LogitProducer`: runs an actual dense
//! transformer forward pass through the real GPU kernels
//! `turbospark_gpu` wires (`rmsnorm_no_scale`, `rope_proportional_neox`,
//! `dequant_int4_gemv_simd`, `logit_softcap_softmax`, and the two-pass
//! split-KV decode `attention_decode`) against real, resident,
//! INT4-affine-quantized weights loaded through `turbospark_model_io`.
//! macOS/Metal only, matching `turbospark_gpu`'s own platform gate.
//!
//! Memory model (matching the Swift original):
//! - Weights: ONE zero-copy `MTLBuffer` over the mmap of
//!   `model_weights.bin` (`gpu::ResidentGpuWeights`); every projection
//!   binds weights/scales/biases as offsets into it. No weight bytes are
//!   staged or copied per dispatch.
//! - KV: persistent per-layer GPU buffers (`gpu::KvCacheManager`),
//!   allocated once; the K projection is written directly into its cache
//!   slot by the GEMV and RoPE'd there in place. `attention_k_eq_v`
//!   architectures bind the K buffer as V too, so V buffers stay
//!   untouched (their pages never become resident).
//! - Dispatch: the whole token is encoded into ONE command buffer with a
//!   serial compute encoder (`gpu::PassEncoder`) for dense architectures
//!   -- one commit + one wait per token. The FP16 residual stream and all
//!   intermediates live in preallocated GPU scratch (`DecodeScratch`);
//!   the hot path allocates no Metal buffers. Residual adds and the
//!   gated-FFN activation run on the GPU (`utility.metal`), FP16, as the
//!   Swift original does.
//!
//! MoE layers follow the Swift CB1/CB2 decode shape: the router GEMV
//! rides the first command buffer, its logits are the one host readback
//! per layer (top-k selection + the expert `pread` need them on the CPU),
//! then a second command buffer runs the real vendored `moe.metal`
//! decode kernels (`moe_phase1_gate_up_act_u16load` +
//! `moe_phase2_down_reduce_k8`), reading the expert blobs IN PLACE from
//! the streamer's zero-copy slot buffers through a `RoutedBlobs` argument
//! buffer. No expert byte reaches the host on streamed installs.
//!
//! What this is NOT yet: production parity with the Swift
//! `RealForwardRunner`. Resident-expert MoE installs (a synthetic-only
//! shape) still use the CPU `compute::run_ffn` bridge; top-k selection is
//! host arithmetic (`topk_softmax`), not the `router_topk_select_k8`
//! kernel; the router readback is a full command-buffer wait, not the
//! `MTLSharedEvent` passive wait + phase1-hit/pipelined-CB overlap the
//! Swift original layers on top; and no learned norm weights, separate V
//! projection, per-head q/k norms, or shared-expert branch are wired yet
//! (the `rmsnorm_bf16w` kernel is dispatched and parity-tested, awaiting
//! a real-checkpoint tensor mapping) -- see `DEVIATIONS.md`.
//!
//! Full-attention (mask 1) and sliding-window (mask 0, via attention
//! `kv_start` over the linear KV layout) layers are supported; linear
//! (Qwen GDN) and compressed (DeepSeek DSV4) layers are not (their
//! kernels are unported). FFN may be dense, routed-resident, or
//! routed-streamed. The synthetic installs in `turbospark_repack`
//! (`build_synthetic_gemma4_install` and its `_swa`/`_moe`/
//! `_moe_streamed` variants) are the shapes this runner is exercised
//! against, since no trained `.gturbo` checkpoint exists in this
//! environment.

use model_io::{ArchConfig, ResidentIndex};

use crate::real_forward_layout::RoutedLayerLayout;
pub use crate::real_forward_rollback::RollbackPoint;
use crate::real_forward_types::DecodeScratch;
pub use crate::real_forward_types::{dispatch_profile_report, PhaseCounters, RealForwardError};

/// Matches `foundation::DEFAULT_CACHE_SLOTS`; callers that want another
/// allowed value pass it to `open_with_options`.
pub(crate) const EXPERT_CACHE_SLOTS: usize = 16;
/// Mirrors the Swift RuntimeConfiguration default `prefillChunkTokens`
/// (128). Ring capacity per SWA layer is `min(max_context, sliding_window
/// plus this)`, i.e. 1152 for real Gemma 4 at the 4096 default. The chunk
/// headroom is no longer notional: `ChunkedPrefillRunner` writes M KV rows
/// before reading any of them back, and this is the budget that guarantees
/// a sliding-window ring still holds every row the chunk will attend over.
pub(crate) const MAX_PREFILL_CHUNK_TOKENS: usize = 128;
pub(crate) const PACKED_LAYOUT_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// KV capacity when the caller does not say otherwise; matches the CLI's
/// `--max-context` default. `open_with_max_context` overrides it.
pub(crate) const DEFAULT_MAX_CONTEXT: usize = 4096;

pub struct RealForwardRunner {
    /// The token ids behind the current KV contents, so a following turn can
    /// continue from it instead of re-prefilling the whole transcript. See
    /// `crate::kv_prefix`; consulted only through
    /// `LogitProducer::reusable_prefix`, and only when the caller opted in.
    pub(crate) kv_prefix: crate::kv_prefix::KvPrefix,
    /// Whether `crate::LogitProducer::reusable_prefix` may answer non-zero.
    /// Off by default: a reusing producer is NOT reset between turns, so it
    /// carries state across generations that every frozen row in
    /// `docs/BENCHMARKS.md` was measured without. The multi-turn callers
    /// (server, app, chat REPL) opt in; the benchmark protocol, both oracles
    /// and both quality gates run one generation per process, where reuse
    /// could never fire anyway.
    pub(crate) prefix_reuse_enabled: bool,
    /// Parked sessions this runner may swap the live `kv`/`real_qwen.gdn`/
    /// `kv_prefix` fields against, so more than one conversation can reuse
    /// its own KV state against one runner instead of each turn discarding
    /// the others' (`crate::session_pool`, `--session-slots`). Empty unless
    /// the caller asked for more than one slot at open, which is what keeps
    /// every existing caller's behavior byte-identical.
    pub(crate) session_pool: crate::session_pool::SessionPool,
    /// Whether the `reset()` that preceded the CURRENT generation had to
    /// evict a still-nonempty parked session to make room. Read back through
    /// `LogitProducer::session_slot_evicted` at the end of a generation loop
    /// and reported on `RawDecodeResult`.
    pub(crate) session_slot_evicted: bool,
    pub(crate) context: gpu::MetalContext,
    pub(crate) startup_stats: crate::startup::StartupStats,
    /// GPU work that reads `weights` with nobody waiting on it. Declared
    /// before `weights`, so that it stops before the mapping goes away.
    pub(crate) trunk_readers: crate::families::inkling2::TrunkReaders,
    /// The whole resident region as one zero-copy `MTLBuffer` over the
    /// mmap (see `gpu::ResidentGpuWeights`); every GPU projection binds
    /// weights/scales/biases as offsets into it, Swift-style. No weight
    /// bytes are staged or copied per dispatch.
    pub(crate) weights: gpu::ResidentGpuWeights,
    pub(crate) index: ResidentIndex,
    pub(crate) arch: ArchConfig,
    /// Persistent per-layer GPU K/V buffers (allocated once, written one
    /// token-stride per step, reset via `MADV_DONTNEED`) -- the Swift
    /// original's `KVCacheManager` shape, replacing the old host
    /// `Vec<f16>` history that was re-uploaded whole every token.
    pub(crate) kv: gpu::KvCacheManager,
    pub(crate) scratch: DecodeScratch,
    /// One zero-copy `MTLBuffer` per streamer slot, wrapped once at open
    /// over the slot's page-aligned allocation -- the GPU MoE kernels read
    /// expert weights straight out of these through the `RoutedBlobs`
    /// argument buffer. Declared BEFORE `streamers` so the buffers drop
    /// before the allocations they alias.
    pub(crate) slot_buffers: Vec<Vec<gpu::MetalBuffer>>,
    pub(crate) streamers: Vec<Option<streaming::PreadExpertStreamer>>,
    /// MAPPED expert residency (`TURBOSPARK_EXPERT_RESIDENCY=mapped`): the
    /// routed experts read in place out of one `mmap` per layer instead of
    /// being `pread`-copied into the slots above. Empty unless the seam is
    /// on, and when it is on `streamers` and `slot_buffers` are empty
    /// instead -- the two are alternatives, which is why the routed path
    /// branches on `mapped.buffers[layer].is_some()` rather than on a
    /// separate mode flag that could disagree with what was allocated.
    pub(crate) mapped: crate::real_forward_init::MappedResidency,
    /// What the slot policy actually resolved to, kept so a caller can
    /// REPORT it. Under `ExpertCacheSlots::Auto` the number is a property of
    /// this machine and this install, so a startup line that echoed the
    /// request rather than the resolution would be describing nothing --
    /// and every throughput or footprint figure has to be read beside it.
    pub(crate) expert_cache_slots: usize,
    /// Which residency MODE this open took (ROADMAP P1 item 3), kept beside
    /// the resolved slot count for the same reason: under
    /// `--expert-residency auto` the mode can come from the environment
    /// seam, so a startup line echoing the request rather than the
    /// resolution would describe nothing, and every footprint figure has to
    /// be read beside the mode -- a mapped row and a streamed row differ by
    /// the entire slot cache.
    pub(crate) resolved_residency: model_io::ResolvedExpertResidency,
    /// What became of the slot-wiring request at open (`docs/ENV.md`,
    /// `TURBOSPARK_EXPERT_SLOTS_WIRED`).
    pub(crate) expert_slot_wiring: crate::real_forward_init::ExpertSlotWiringOutcome,
    pub(crate) int4_strips: crate::int4_strips::Int4StripsOutcome,
    /// Blob-relative sub-tensor offsets, ONE ENTRY PER LAYER, and the
    /// reusable argument buffer. Empty when the install does not pack
    /// experts.
    pub(crate) moe_offsets: Vec<gpu::MoeExpertOffsets>,
    pub(crate) routed_blobs: Option<gpu::RoutedBlobsBuffer>,
    /// Banks 1.. of the routed argument buffer, for the chunked prefill
    /// driver alone; bank 0 is `routed_blobs` above, which every family
    /// and the sequential path use. A separate field rather than widening
    /// `routed_blobs` into a `Vec` because five families read that one and
    /// none of them has a second bank to choose from.
    pub(crate) routed_blobs_banks: Vec<gpu::RoutedBlobsBuffer>,
    /// Real-checkpoint (verbatim `language_model.` tensor naming) decode
    /// state: learned norms, INT8 router effective scales, per-expert
    /// scales, layer scalars. `None` for synthetic short-name installs,
    /// which keep the plain no-scale flow. See `real_forward_gemma4.rs`.
    pub(crate) real: Option<crate::families::gemma4::RealGemmaState>,
    /// Real-checkpoint Qwen decode state: the GDN recurrent buffers and
    /// the Qwen-only scratch, for BOTH the MoE `qwen36` family and the dense
    /// `qwen3_5` one (ROADMAP's 1-bit entry), which it tells apart by
    /// `num_experts`. Mutually exclusive with `real`; kept as its own
    /// `Option` rather than folded into an enum so the Gemma path's borrow
    /// shape is untouched.
    pub(crate) real_qwen: Option<crate::families::qwen::RealQwenState>,
    /// The multi-token-prediction head's draft state, for the dense
    /// `qwen3_5` family (`docs/MTP_SPECULATIVE.md`, step 2). `None` unless
    /// `TURBOSPARK_MTP_DRAFT` asked for a depth AND the install carries a
    /// head, which is read off the resident index rather than a manifest
    /// field so nothing can disagree with the bytes.
    pub(crate) real_mtp: Option<crate::families::qwen::MtpState>,
    pub(crate) real_dflash: Option<crate::families::qwen::DflashState>,
    /// The last batched verify's tape record (`crate::real_forward_rollback::
    /// VerifyTape`), `None` until one runs and after any other trunk pass or
    /// any rollback consumes or invalidates it. This is what lets a partial
    /// speculative round replay the accepted prefix's recurrent state over
    /// recorded row inputs instead of re-running a whole forward pass.
    pub(crate) batched_tape: Option<crate::real_forward_rollback::VerifyTape>,
    /// Whether the live GDN state provably EQUALS the last committed
    /// boundary: a fold (`RealForwardRunner::commit_pending`, or the one
    /// inside a lazy retaining rollback), a restore, or a reset just ran and
    /// no eager advance (`produce`, a prefill) has happened since. Only
    /// consulted under `TURBOSPARK_GDN_LAZY_TAPE`: a checkpoint taken while
    /// clean needs NO snapshot, because the state a rollback returns to is
    /// still sitting in the live buffers -- that is what removes the
    /// snapshot blit from every speculative round after the first. Any
    /// eager advance clears it.
    pub(crate) gdn_state_clean: bool,
    /// A ROUND checkpoint (`checkpoint_round`) that skipped its snapshot is
    /// ALIVE while the live state still equals the state it names. An eager
    /// advance first takes the snapshot it skipped (`deferred_gdn_snapshot`)
    /// and retires the flag, so the point stays fully general. A fold or a
    /// restore that moves the state past it TAINTS it instead: a copy at that
    /// moment would cost the blit the skip exists to save every round, and
    /// rolling back past a committed round is not something the speculative
    /// loop does, so rollback refuses loudly rather than restore nothing.
    pub(crate) unsnapshotted_checkpoint_alive: bool,
    pub(crate) unsnapshotted_checkpoint_tainted: bool,
    /// The snapshot an alive round checkpoint skipped, taken when the first
    /// eager advance arrived (the live state still equalled the point then).
    pub(crate) deferred_gdn_snapshot: Option<gpu::GdnSnapshot>,
    /// The recurrent state a few tokens before the last prompt's end, kept
    /// so the next turn can rewind a GDN model to it (`crate::turn_snapshot`,
    /// `TURBOSPARK_GDN_TURN_SNAPSHOT`). `None` unless that switch is on.
    /// Describes the LIVE session only: every reset and session swap drops it.
    pub(crate) turn_snapshot: Option<crate::turn_snapshot::TurnSnapshot>,
    /// `scratch.x` row 0's bytes from JUST BEFORE `produce_batched`'s own
    /// trailing copy overwrites them with row `batch - 1`'s residual. Only
    /// set alongside `batched_tape`, and only needed because a
    /// `rollback_retaining` call with `keep_rows == 1` has no OTHER row left
    /// to rebuild row 0 from -- row 0 IS the kept row in that case, and the
    /// trailing copy already clobbered it by the time the rollback runs.
    pub(crate) batched_tape_row0: Option<Vec<u8>>,
    /// An in-flight non-blocking fold pass from commit_pending or lazy
    /// rollback_retaining, executed asynchronously on the GPU without blocking
    /// CPU drafting.
    pub(crate) pending_gdn_fold: Option<gpu::CommittedPass>,
    /// Present for a `llama`-architecture install (ROADMAP Phase M2), which
    /// is Mixtral-style MoE only; a dense one is refused at build.
    pub(crate) real_llama: Option<crate::families::llama::RealLlamaState>,
    pub(crate) real_deepseek2: Option<crate::families::deepseek2::RealDeepseek2State>,
    pub(crate) real_unlimited_ocr2: Option<crate::families::unlimited_ocr2::RealUnlimitedOcr2State>,
    /// Present for a `flint` install. Its own state: sinks, NoPE by layer
    /// mask, per-head QK norm, a sigmoid router, an ungated shared expert and
    /// a dense lead are each inside the layer. `docs/FLINT_PHASE0.md`.
    pub(crate) real_flint: Option<crate::families::flint::RealFlintState>,
    pub(crate) real_inkling2: Option<crate::families::inkling2::RealInkling2State>,
    /// Present for a `mistral_large5` install: three residual streams, the
    /// gated-DeltaProduct states and the indexer's key cache.
    pub(crate) real_mistral5: Option<crate::families::mistral5::RealMistral5State>,
    /// `nemotron_h`'s state, set only on that family.
    pub(crate) real_nemotron_h: Option<crate::families::nemotron_h::RealNemotronHState>,
    /// Present for a `gpt-oss` install (ROADMAP M5). Its own state rather
    /// than a flag on `real_llama` because all four of this architecture's
    /// differences are inside the layer: a YaRN frequency table, the
    /// per-layer router bias, attention sinks and per-projection biases.
    pub(crate) real_gpt_oss: Option<crate::families::gptoss::RealGptOssState>,
    pub(crate) real_muse: Option<crate::families::museglimmer::RealMuseState>,
    /// Present for a `spark2_5` install. Its own state for the same reason
    /// muse's is: the differences are inside the layer (fused QKV, per-class
    /// rope, headwise gate, erf GELU), and the buffers it needs -- the fused
    /// QKV row staging and the per-head gate -- are shapes no shared scratch
    /// carries.
    pub(crate) real_spark: Option<crate::families::spark::RealSparkState>,
    /// Present for an `lfm3` install: the short-conv tails and the in_proj /
    /// gate staging no shared scratch carries.
    pub(crate) real_lfm3: Option<crate::families::lfm3::RealLfm3State>,
    /// Present for a `qwen4_exp` install (Phase 3 of its bring-up,
    /// `docs/QWEN4_PHASE0.md`). Its own state rather than a variant of
    /// `real_qwen`: the residual stream is `hc_count` times wider, every
    /// layer runs two hyper-connections in place of a plain residual add,
    /// and one layer carries the PLE n-gram table -- none of which
    /// `RealQwenState`'s buffers are shaped for.
    pub(crate) real_qwen4: Option<crate::families::qwen4::RealQwen4State>,
    pub(crate) phases: PhaseCounters,
    /// Whether the shared-expert branch rides its own command buffer so it
    /// overlaps the host's expert `pread` (see `real_forward_gemma4.rs`).
    /// `TURBOSPARK_SHARED_CB=0` reverts to encoding it after the pread, the
    /// A/B seam the Swift original keeps as `TURBOSPARK_ROUTER_EVENT=0`:
    /// same kernels, same order, identical output, different overlap.
    pub(crate) shared_cb_overlap: bool,
    /// Whether a layer's routed-expert command buffer is committed at the
    /// END of that layer and retired one layer later (after the next
    /// layer's router wait), Swift's one-layer-pipelined routed CB.
    /// `TURBOSPARK_ROUTED_PIPELINE=0` reverts to folding the routed work
    /// uncommitted into the next layer's first command buffer: same
    /// kernels, same order, identical output, different overlap.
    pub(crate) routed_pipeline: bool,
    /// Whether the chunked-prefill driver runs each layer's routed half
    /// as ONE batched dispatch pair over a route list
    /// (`docs/BATCHED_PREFILL.md` steps 2 and 3) instead of per token.
    /// `TURBOSPARK_ROUTED_BATCH=1` turns it on; UNSET keeps the per-token
    /// path, so the seam A/Bs the two halves of the chunk driver the way
    /// `TURBOSPARK_SHARED_CB` A/Bs decode overlap. Output is byte-identical
    /// either way (the batched kernels are bit-exact against M decode
    /// passes), so this is a throughput axis only. INT4-affine blobs
    /// only: a GGUF install is refused by layout when the seam is on,
    /// never silently looped.
    pub(crate) routed_batch_prefill: bool,
    /// `TURBOSPARK_ROUTED_BATCH` unset and no [`Self::set_routed_batch_prefill`]
    /// call: the qwen4_exp chunked driver then takes the batched routed half
    /// by itself wherever it qualifies (`families/qwen4/prefill.rs`,
    /// `qwen4_prefill_arms`). Bit-identical either way. Every other family
    /// ignores it and keeps the env-only seam above.
    pub(crate) routed_batch_prefill_auto: bool,
    /// `TURBOSPARK_ROUTED_BATCH_OVERLAP=1`: under the batched routed half,
    /// plan and `pread` each sub-batch's experts while the previous
    /// sub-batch runs on the GPU, into slots it does not hold
    /// (`families/qwen/moe_batch.rs`). Byte-identical either way: the plan
    /// only moves which slot an expert lands in, and phase 2 reduces over
    /// ranks. Qwen MoE only; the other routed drivers ignore it.
    pub(crate) routed_batch_overlap: bool,
    /// `TURBOSPARK_QWEN4_GROUPED_MOE=1`: under the qwen4_exp batched routed
    /// half, K-quant layers run the expert-grouped pair (each expert's rows
    /// decoded once per sub-batch for all its routed pairs) with a binding
    /// table as wide as the slot cache, instead of the per-route pair capped
    /// at 32 experts. Bit-identical either way. Needs
    /// `TURBOSPARK_ROUTED_BATCH=1`; refused, not ignored, without it.
    pub(crate) qwen4_grouped_moe: bool,
    /// `TURBOSPARK_QWEN4_GROUPED_MOE` unset and no
    /// [`Self::set_qwen4_grouped_moe`] call: on by default wherever every
    /// routed layer is K-quant and the routed batch runs.
    pub(crate) qwen4_grouped_moe_auto: bool,
    /// `TURBOSPARK_QWEN4_PREFILL_MMA=1`: the grouped pair runs on matrix
    /// units (up to 32 pairs per expert chunk, FP32 simdgroup_matrix).
    /// KL-BOUNDED, not bit-identical. Needs the grouped pair; an explicit
    /// `=1` is refused without it.
    pub(crate) qwen4_prefill_mma: bool,
    /// `TURBOSPARK_QWEN4_PREFILL_MMA` unset and no
    /// [`Self::set_qwen4_prefill_mma`] call: on by default wherever the
    /// grouped pair runs (2026-12-06, user decision on a +34% reading and a
    /// passed real-install KL gate).
    pub(crate) qwen4_prefill_mma_auto: bool,
    /// `TURBOSPARK_QWEN4_PREFILL_Q8_MMA=1`: the qwen4_exp chunked driver's
    /// Q8_0 M-row GEMMs (the batched cb1's projections and hyper-connections,
    /// and the shared expert) run on matrix units (`dequant_q8_0_gemm_mma`).
    /// KL-BOUNDED, not bit-identical; chunking-independent. Needs
    /// `TURBOSPARK_BATCHED_GEMV=1`; refused without it.
    pub(crate) qwen4_prefill_q8_mma: bool,
    /// Whether the chunked-prefill driver runs its RESIDENT GEMVs -- the
    /// four attention projections and the shared expert's three -- as
    /// M-row GEMMs instead of one dispatch per token
    /// (`docs/BATCHED_PREFILL.md`, the 29.7% row of the prefill dispatch
    /// ranking). `TURBOSPARK_BATCHED_GEMV=1` turns it on; UNSET keeps the
    /// per-token path, exactly as the routed seam above does for the other
    /// half of the layer.
    ///
    /// The GEMM itself is bit-exact: `dequant_int4_gemm_simd` and
    /// `dequant_int4_gemv_simd` agree bit-for-bit on a fixture built to
    /// see reassociation, against a positive control
    /// (`dequant_int4_gemm_mma`) that differs on ~39% of outputs on the
    /// same data (`crates/gpu/tests/dequant_int4_gemm_parity.rs`). The qwen
    /// dense arm is NOT byte-identical end to end, because its multi-row
    /// GDN and attention kernels sit at a 6e-8 to 1.5e-5 nat logit floor
    /// (`families/qwen/prefill.rs`'s module doc). INT4-affine only: any
    /// other dtype is refused BY NAME when the seam is on, never silently
    /// looped.
    ///
    /// **WHICH DISPATCHES IT MOVES, EXACTLY, because "batched GEMVs" is
    /// wider than what it does.** The four attention projections always.
    /// The shared expert's three ONLY when [`Self::routed_batch_prefill`]
    /// is also on: the per-token routed pass reads a single-row `h1` at
    /// offset 0, and that read is on the DECODE path's signature
    /// (`families/gemma4/moe.rs`), so pointing it at an M-row buffer is a
    /// decode change rather than a prefill one. The batched routed half
    /// already writes `batch_h1` per token and needs no such change.
    pub(crate) batched_gemv_prefill: bool,
    /// `TURBOSPARK_BATCHED_GEMV` unset and no [`Self::set_batched_gemv_prefill`]
    /// call: the qwen DENSE chunked driver then takes the batched arm by
    /// itself wherever it qualifies and the per-token arm elsewhere
    /// (`families/qwen/prefill.rs`). 1.9-3.0x prefill on Qwen3.8-27B with
    /// identical generated text (`docs/BATCHED_PREFILL.md`). The qwen4_exp
    /// chunked driver takes it as well (`qwen4_prefill_arms`). Every other
    /// family ignores it and keeps the env-only seam above.
    pub(crate) batched_gemv_prefill_auto: bool,
    /// Whether the batched prefill arm of a family that passed Steel's gates
    /// (dense qwen, `qwen2`, `lfm3`, `muse_glimmer`) runs its INT4 GEMMs on the
    /// vendored Steel kernel at a 64-row micro-batch
    /// (`real_forward_types::QWEN_STEEL_PREFILL_BATCH`). On unless
    /// `TURBOSPARK_PREFILL_STEEL=0`. Prefill only: decode and the drafters'
    /// verify never see it.
    pub(crate) prefill_steel: bool,
    /// Whether the qwen dense chunked driver's batched arm primes an open
    /// MTP head one micro-batch at a time (`mtp_prime_rows_batched`) rather
    /// than one command buffer per prompt row. On unless
    /// `TURBOSPARK_MTP_BATCHED_PRIME=0`. The per-token arm always primes per
    /// row.
    pub(crate) mtp_batched_prime: bool,
    /// Whether the qwen dense batched prefill arm runs a micro-batch's
    /// attention through the multi-row GQA partial, one K/V read per group
    /// of rows, instead of the one-row kernel per row. On unless
    /// `TURBOSPARK_PREFILL_ROWS_ATTN=0`. Prefill only, like Steel.
    pub(crate) prefill_rows_attention: bool,
    /// The opt-in ANE+Steel prefill split for the dense qwen family
    /// (`families/qwen/ane_split.rs`), off unless `TURBOSPARK_ANE_PREFILL`
    /// or [`Self::set_ane_prefill`] asks for it.
    #[cfg(feature = "ane-prefill")]
    pub(crate) ane_prefill: crate::families::qwen::AnePrefill,
    /// Which layout each layer's routed expert blobs use, PER PHASE.
    pub(crate) routed_layouts: Vec<RoutedLayerLayout>,
    /// Per-layer expert-selection histogram, `None` unless
    /// `TURBOSPARK_ROUTER_HIST=/path.json`. Written on drop; see
    /// `router_hist.rs`.
    pub(crate) router_hist: Option<crate::router_hist::RouterHistogram>,
    /// Dense-FFN activation census, `None` unless
    /// `TURBOSPARK_FFN_HIST=/path.json` on a family whose flow feeds the
    /// capture (museGlimmer today). Written on drop; see `ffn_hist.rs`.
    pub(crate) ffn_hist: Option<crate::ffn_hist::FfnActHist>,
    /// Per-layer residual stream at the last prompt token, `None` unless
    /// `TURBOSPARK_RESID_CAPTURE=/path.json` on a family whose flow feeds the
    /// capture (the qwen flow today). Written on drop; see
    /// `resid_capture.rs`. This is what a steering direction is extracted
    /// FROM (ROADMAP item 9's prerequisite).
    pub(crate) resid_capture: Option<crate::resid_capture::ResidCapture>,
    /// Whether the current `prefill_chunk` call contains the prompt's final
    /// token. Direct API calls retain the historical final-chunk behavior;
    /// the chunked generation driver supplies the outer-span status.
    pub(crate) prefill_chunk_is_final: bool,
    /// The directional-steering state, `None` unless a caller passed a
    /// policy carrying a direction set. Built at open; see `steering.rs`.
    pub(crate) steering: Option<crate::steering::SteeringState>,
    /// The install's own directory, kept so the vision tower can open its
    /// `packed_vision/` streamer lazily. Nothing else needs it: every other
    /// file is read at `open` and mapped or parsed there.
    pub(crate) install_dir: std::path::PathBuf,
    /// The vision tower (ROADMAP M-V4), built on the FIRST image rather than
    /// at open.
    ///
    /// Lazy because `arch.vision` is read by nothing else in this crate, so
    /// an eager open would charge every text-only session on a vision install
    /// the tower's pinned slots and layout parse for a component it never
    /// touches. **`None` therefore means "not yet asked for", never "this
    /// install has none"** -- that question is `arch.vision.is_active()`.
    pub(crate) vision: Option<crate::vision::VisionTower>,
    /// The Gemma 4 tower, lazily opened by
    /// [`RealForwardRunner::encode_image_gemma4`]. A separate field because
    /// the two towers share no weights layout or forward pass; `None` means
    /// "not yet asked for", as with `vision`.
    pub(crate) gemma4_vision: Option<crate::vision::gemma4::Gemma4VisionTower>,
    /// The `gemma4_unified` embedder, the encoder-free sibling behind the
    /// same [`RealForwardRunner::encode_image_gemma4`].
    pub(crate) gemma4_unified_vision: Option<crate::vision::gemma4_unified::Gemma4UnifiedEmbedder>,
    /// The Qwen2.5-VL tower, opened lazily on the first image like the others.
    pub(crate) qwen25_vision: Option<crate::vision::qwen25::Qwen25VisionTower>,
    /// The Qwen2-VL tower (the pre-2.5 sibling), opened lazily on the first
    /// image like the others.
    pub(crate) qwen2_vision: Option<crate::vision::qwen2::Qwen2VisionTower>,
    /// The MiniCPM-V tower, lazily opened by `encode_image` on a `minicpm_v`
    /// install (combined installs only).
    pub(crate) minicpm_vision: Option<crate::vision::minicpm::MiniCpmVisionTower>,
    /// The LFM3-VL tower, lazily opened by [`RealForwardRunner::encode_image`]
    /// on an install whose tower kind is `lfm3_vl`. Separate from `vision` for
    /// the same reason `gemma4_vision` is: no shared weights layout or
    /// forward pass.
    pub(crate) lfm3_vision: Option<crate::vision::lfm3_vl::Lfm3VlVisionTower>,
    /// The CLIP tower (LLaVA), lazily opened by
    /// [`RealForwardRunner::encode_image_clip`]; a third field for the same
    /// reason as the Gemma 4 one.
    pub(crate) clip_vision: Option<crate::vision::clip::ClipVisionTower>,
    /// The Muse-Glimmer tower, opened lazily on the first image.
    pub(crate) muse_vision: Option<crate::vision::muse::MuseVisionTower>,
    /// The Inkling 2 tower, opened lazily on the first image.
    pub(crate) inkling2_vision: Option<crate::vision::inkling2::Inkling2VisionTower>,
    /// The Pixtral tower, opened lazily on the first image.
    pub(crate) pixtral_vision: Option<crate::vision::pixtral::PixtralVisionTower>,
    /// The SigLIP tower (DeepSeek-VL2), lazily opened by
    /// [`RealForwardRunner::encode_image_siglip`].
    pub(crate) siglip_vision: Option<crate::vision::siglip::SiglipVisionTower>,
    /// The DeepSeek-OCR tower (SAM + CLIP-L), lazily opened by
    /// [`RealForwardRunner::encode_image_deepseek_ocr`].
    pub(crate) deepseek_ocr_vision: Option<crate::vision::deepseek_ocr::DeepseekOcrVisionTower>,
    /// The LLaVA-OneVision SigLIP tower, lazily opened by
    /// [`RealForwardRunner::encode_image_clip`].
    pub(crate) onevision_vision: Option<crate::vision::onevision::OneVisionTower>,
    /// The InternViT tower (the InternVL wrappers), lazily opened by
    /// [`RealForwardRunner::encode_image_internvl`]; a fourth field for the
    /// same reason the Gemma 4 one is a separate field.
    pub(crate) internvl_vision: Option<crate::vision::internvl::InternVlVisionTower>,
    /// The Idefics3 / SmolVLM tower, lazily opened by
    /// [`RealForwardRunner::encode_image_idefics3`].
    pub(crate) idefics3_vision: Option<crate::vision::idefics3::Idefics3VisionTower>,
    /// A sidecar tower directory attached after open (vision memory
    /// sidecar, Part A2), via [`RealForwardRunner::attach_vision_sidecar`].
    /// `None` on every session that never called it, which is every session
    /// before this feature and every one opening a combined install.
    ///
    /// Set at ATTACH time, before the tower itself opens: the lazy-open
    /// contract stays the same either way (`vision.is_none()` still means
    /// "no image yet", not "no tower"), and `open_vision_tower` reads this
    /// field to decide whether the first image's lazy open goes through
    /// [`crate::vision::VisionTower::open_with_sidecar`] (this field `Some`)
    /// or [`crate::vision::VisionTower::open`] against `install_dir` (this
    /// field `None`, the pre-existing combined-install path).
    pub(crate) vision_sidecar_dir: Option<std::path::PathBuf>,
    /// One prompt's image rows and mRoPE position table (ROADMAP M-V5), set
    /// by [`RealForwardRunner::set_prompt_vision`] between encoding the images
    /// and prefilling the prompt they belong to.
    ///
    /// **`None` is the whole degenerate-equivalence guarantee.** Every text
    /// prompt, every install without a tower, and every caller that has not
    /// asked for injection leaves it unset, and the two sites that read it
    /// (the embedding blit and the rope position, both in
    /// `families/qwen/produce.rs`) then execute exactly the statements they
    /// executed before vision existed.
    ///
    /// Survives both `reset()` and `rollback`: `reset()` is called at the
    /// start of generation after the caller sets the injection map, and a
    /// speculative rewind stays inside the prompt. Explicitly cleared by
    /// [`RealForwardRunner::clear_prompt_vision`].
    pub(crate) prompt_vision: Option<crate::vision::PromptVision>,
    /// Set for the duration of one `LogitProducer::produce_prefill` call:
    /// the caller is discarding this token's logits, so the output head
    /// (final norm, full-vocab GEMV, softcap, host readback) is skipped.
    /// Everything else, including committing and waiting on the open command
    /// buffer and advancing the KV cache, still runs.
    pub(crate) skip_head: bool,
    /// One host-supplied input row (`hidden_size` f16 values, little-endian)
    /// that replaces this pass's embedding lookup. Set per pass by
    /// [`crate::hidden_trunk::HiddenTrunk`] and cleared after it; `None` for
    /// every other caller.
    pub(crate) host_embed: Option<Vec<u8>>,
    /// Run the final norm and stop there: no head GEMV and no logits
    /// readback. The caller reads the post-norm hidden state from
    /// `scratch.normed`. Set per pass by `HiddenTrunk`.
    pub(crate) hidden_out: bool,
    /// Opened as a headless trunk (`model_io::trunk_role`): there is no LM
    /// head, so a pass that is not a `hidden_out` pass is refused.
    pub(crate) headless: bool,
}
