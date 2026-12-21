//! Core runtime types, error definitions, phase accounting counters,
//! and GPU activation scratch allocation for real forward runner execution.

use model_io::{ArchConfig, KvQuant};

#[derive(Debug)]
pub enum RealForwardError {
    Model(model_io::ModelError),
    Gpu(gpu::GpuError),
    MissingTensor(String),
    Unsupported(String),
}

impl std::fmt::Display for RealForwardError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RealForwardError::Model(e) => write!(f, "{e}"),
            RealForwardError::Gpu(e) => write!(f, "{e}"),
            RealForwardError::MissingTensor(name) => {
                write!(f, "missing resident tensor: {name}")
            }
            RealForwardError::Unsupported(detail) => write!(f, "unsupported: {detail}"),
        }
    }
}

impl std::error::Error for RealForwardError {}

/// The per-dispatch ranking inside each command buffer, or `None` unless
/// `TURBOSPARK_DISPATCH_PROFILE=1`. One level below [`PhaseCounters`]'s
/// per-buffer GPU busy numbers; `calls` is the forward-pass count those
/// counters cover, so every row reads per token. Re-exported here so
/// callers that already hold a runner do not need their own `gpu`
/// dependency. Read `gpu::dispatch_profile`'s module doc first: profiling
/// serializes the decode it measures.
pub fn dispatch_profile_report(calls: u64) -> Option<String> {
    gpu::dispatch_profile_report(calls)
}

/// Cumulative per-phase decode accounting, the port's answer to the Swift
/// original's `TURBOSPARK_PHASES=1` breakdown. Every field is summed over
/// every `produce` call this runner has served, prefill included, so a
/// caller reporting decode cost should generate enough tokens for decode
/// to dominate the prompt.
///
/// The buckets are disjoint and all lie on the critical path of one token:
/// `gpu_wait` is time blocked in `wait_until_completed` on a LAYER's
/// attention+router buffer (once per layer, ~30 times per token on real
/// Gemma 4), `final_wait` is the single end-of-token wait split out from
/// it so the two can be told apart, `router` is the
/// logit readback plus host top-k plus slot planning, `expert_io` is the
/// blocking `pread` of missing expert blobs, `bind` is the routing
/// weight upload plus argument-buffer rebind, and `pipeline_wait` is time
/// blocked retiring the previous layer's pipelined routed command buffer
/// (expected ~0 per layer: it was committed before the buffer just
/// waited on, so it has already completed; the post-loop drain of the
/// LAST layer's routed work is the one real payer). What `total` minus
/// those leaves is CPU dispatch encoding plus the final logits readback.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PhaseCounters {
    pub calls: u64,
    pub total_nanos: u64,
    pub gpu_wait_nanos: u64,
    /// The end-of-token commit+wait only, disjoint from `gpu_wait_nanos`
    /// (which is the per-layer waits). Split out because the two answer
    /// different questions: this one is the entire ceiling on deferring
    /// the last wait, and under `skip_head` with the routed pipeline on
    /// it is a wait on an EMPTY command buffer (the last layer commits
    /// its routed pass and opens a fresh one it never encodes into), so
    /// what is left is commit plus completion latency, not device time.
    pub final_wait_nanos: u64,
    pub router_nanos: u64,
    pub expert_io_nanos: u64,
    pub bind_nanos: u64,
    pub pipeline_wait_nanos: u64,
    /// GPU-side busy time (`GPUEndTime - GPUStartTime`) per command-buffer
    /// class: a SEPARATE axis from the wall-clock buckets above, never part
    /// of their sum (a wall-clock wait on one buffer pays for everything
    /// queued before it; these attribute the GPU's own time). `cb1` is the
    /// per-layer attention+router buffer (in the non-pipelined arm it also
    /// carries the previous layer's routed tail), `routed_cb` is the
    /// pipelined routed buffer (zero when `TURBOSPARK_ROUTED_PIPELINE=0`),
    /// `final_cb` is the end-of-token norm+head buffer. The shared-expert
    /// and hit-phase-1 buffers are dropped unwaited and stay unattributed.
    pub cb1_gpu_nanos: u64,
    pub routed_cb_gpu_nanos: u64,
    pub final_cb_gpu_nanos: u64,
    /// Expert slots asked for across every layer (`top_k` per layer per
    /// call) and how many were already resident. The miss rate is what
    /// `--expert-cache-slots` buys.
    pub expert_requests: u64,
    pub expert_hits: u64,
    /// Byte-level accounting for the same reads `expert_io_nanos` times,
    /// summed across every layer's streamer. A THIRD axis, like the
    /// `*_gpu_nanos` buckets: bytes, never part of the wall-clock sum.
    ///
    /// `bytes_requested` is always collected and is one expert stride per
    /// cache MISS (a hit reads nothing). `bytes_physical` is what actually
    /// came off the device and is zero-and-meaningless unless
    /// `TURBOSPARK_EXPERT_DISK_IO=1` -- check `io_samples` before dividing,
    /// because an unmeasured run and a perfectly cache-resident one are
    /// indistinguishable in `bytes_physical` alone.
    ///
    /// The ratio is what settles a question this port has been asserting
    /// rather than measuring: whether a given run's expert reads were a
    /// page-cache memcpy (`crates/streaming/CLAUDE.md` Gotcha 3) or genuine
    /// disk I/O, which is the condition `docs/EXPERT_ROUTING.md` names as
    /// the one that would reverse the prefetch decision.
    pub expert_io_bytes_requested: u64,
    pub expert_io_bytes_physical: u64,
    pub expert_io_samples: u64,
    /// Experimental scheduling counters prove the measured arm executed.
    /// Mapped preparation bytes are logical page spans, not physical I/O.
    pub qwen_shared_submissions: u64,
    /// Routed prefill sub-batches whose experts were read while the previous
    /// one ran (`TURBOSPARK_ROUTED_BATCH_OVERLAP`), and Mistral 5 decode
    /// layers whose experts were read while their mixer ran
    /// (`TURBOSPARK_MISTRAL5_DECODE_OVERLAP`).
    pub routed_read_aheads: u64,
    /// Routed prefill sub-batches the expert-grouped pair ran
    /// (`TURBOSPARK_QWEN4_GROUPED_MOE`).
    pub grouped_sub_batches: u64,
    pub mapped_prepare_calls: u64,
    pub mapped_prepared_bytes: u64,
    pub mapped_page_touches: u64,
    pub mapped_advice_calls: u64,
    pub mapped_advice_failures: u64,
    pub mapped_prepare_nanos: u64,
}

/// How many prompt tokens a chunked prefill may carry through one layer
/// together. A scratch bound, not a protocol one: the outer chunk is the
/// runtime config's (`foundation::ALLOWED_CHUNK_SIZES`, default 128) and
/// this is how finely the runner micro-batches inside it, on the precedent
/// of `gpu::dequant_int4_batch`'s `MAX_BATCH_ROWS`. Sixteen rows of a
/// Gemma 4 hidden state is 80 KiB, which is why it is allocated for every
/// family rather than only for the ones with a chunk driver.
pub(crate) const MAX_PREFILL_BATCH: usize = 16;

/// The qwen dense driver's micro-batch when its batched arm runs the vendored
/// Steel INT4 GEMM (`gpu::encode_dequant_int4_gemm_steel`). The matrix
/// kernel reads each weight once per micro-batch, and at Qwen3.8's
/// projection shapes it measured 2.5-2.9x the 16-row scalar kernel at 32
/// rows, 2.7-3.0x at 64 and 2.9-3.1x at 128
/// (`crates/gpu/tests/qwen38_int4_prefill_gemm_probe.rs`), so 64 takes nearly
/// all of the gain at a quarter of 128's scratch.
pub(crate) const QWEN_STEEL_PREFILL_BATCH: usize = 64;

/// Rows of the shared `x` scratch: the widest micro-batch any driver runs.
pub(crate) const MAX_PREFILL_ROWS: usize = if QWEN_STEEL_PREFILL_BATCH > MAX_PREFILL_BATCH {
    QWEN_STEEL_PREFILL_BATCH
} else {
    MAX_PREFILL_BATCH
};

/// Depth of the routed-expert command-buffer pipeline INSIDE a chunk, and
/// therefore how many copies exist of the routed resources the HOST writes.
///
/// Two, matching the one-layer-deep pipeline the sequential path already
/// runs (`routed_pipeline`): a layer's routed pass is committed and retired
/// one token later, so at most two tokens' banks are live at once.
///
/// **Only host-written resources are banked, and the distinction is the
/// whole safety argument.** Command buffers on one queue execute in commit
/// order, so a GPU-only intermediate (`h1`, `h2`, `moe_acts`, `ffn_normed`)
/// is safe to reuse across the tokens of a chunk -- token t+1's dispatch
/// cannot start before token t's finishes. What is NOT safe is the host
/// writing `routing_w` or rebinding the routed argument buffer while token
/// t's buffer is in flight reading them, because those writes are not on
/// the queue at all. That is what these banks are for.
///
/// Raising it is not free in the way it looks: every extra bank is another
/// token whose EXPERT SLOTS must stay resident while its buffer is in
/// flight, and the slot cache asserts rather than degrades when it cannot
/// place a plan around them.
pub(crate) const ROUTED_BANKS: usize = 2;

/// Activation scratch, allocated once at open (the decode hot path never
/// allocates a Metal buffer): the FP16 residual stream `x`, the normed /
/// projection / FFN intermediates, the attention partials, and the final
/// logits+probs. The whole token chains through these on the GPU inside
/// one (dense) or a few (MoE) command buffers.
///
/// `x` holds [`MAX_PREFILL_BATCH`] rows and everything else holds one, and
/// that split is the whole shape of the chunk driver: `x` is the residual
/// stream, so it crosses layers and every token in flight needs its own,
/// while the projection and FFN intermediates are consumed inside the
/// dispatch run that produced them. A serial compute encoder executes
/// dispatches in order, so reusing a single-row intermediate across the
/// tokens of one chunk is correct; it just serializes them, which is the
/// trade step 1 makes on purpose.
pub(crate) struct DecodeScratch {
    pub(crate) x: gpu::MetalBuffer,
    pub(crate) normed: gpu::MetalBuffer,
    pub(crate) q: gpu::MetalBuffer,
    pub(crate) attn_out: gpu::MetalBuffer,
    pub(crate) o: gpu::MetalBuffer,
    pub(crate) o_normed: gpu::MetalBuffer,
    pub(crate) ffn_gate: gpu::MetalBuffer,
    pub(crate) ffn_up: gpu::MetalBuffer,
    pub(crate) ffn_act: gpu::MetalBuffer,
    pub(crate) ffn_out: gpu::MetalBuffer,
    pub(crate) ffn_normed: gpu::MetalBuffer,
    pub(crate) logits: gpu::MetalBuffer,
    /// Router logits (`num_experts` halfs), the per-slot activation rows
    /// (`top_k * moe_inter` halfs), the 8-slot routing-weight vector, and
    /// an all-zero residual (the phase-2 kernel fuses a residual add; the
    /// sandwich-norm path needs the raw combined output, so it feeds
    /// zeros) -- MoE-only, allocated tiny for dense architectures.
    pub(crate) router_logits: gpu::MetalBuffer,
    pub(crate) moe_acts: gpu::MetalBuffer,
    pub(crate) routing_w: gpu::MetalBuffer,
    pub(crate) zero_hidden: gpu::MetalBuffer,
    pub(crate) attn: gpu::AttentionScratch,
    /// TurboQuant-quantized-layer staging: the FP16 row(s) a K/V projection
    /// lands in before `kv_write::encode_kv_commit` norms/RoPEs it and
    /// quantizes it into the cache. `None` when `kv_quant` is
    /// [`KvQuant::Off`] -- so a run that never opts in allocates none of
    /// it, matching every other feature-gated scratch field in this struct.
    pub(crate) kv_stage: Option<KvStage>,
    /// The TurboQuant decode attention pass's own scratch
    /// (`gpu::TqAttentionScratch`), sized for the widest FULL-attention
    /// head_dim -- the only layers TurboQuant ever quantizes. `None` under
    /// [`KvQuant::Off`], for the reason [`Self::kv_stage`] is.
    pub(crate) tq_attn: Option<gpu::TqAttentionScratch>,
}

/// Staging buffers for one quantized layer's K and V projection, one row
/// wide (sequential decode only; chunked/batched prefill under `--kv-bits`
/// is not wired yet -- see `docs/TRUBOQUANT.md`'s follow-ups). Sized for
/// `MAX_PREFILL_BATCH` rows even though only row 0 is used today, so
/// widening the write path to more than one row at a time later is a
/// dispatch-count change rather than a buffer-resize one.
pub(crate) struct KvStage {
    pub(crate) k: gpu::MetalBuffer,
    pub(crate) v: gpu::MetalBuffer,
}

impl KvStage {
    fn new(context: &gpu::MetalContext, kv_dim: u64) -> Self {
        let bytes = (MAX_PREFILL_BATCH as u64 * kv_dim).max(1) * 2;
        Self {
            k: context.new_output_buffer(bytes),
            v: context.new_output_buffer(bytes),
        }
    }
}

impl DecodeScratch {
    pub(crate) fn new(context: &gpu::MetalContext, arch: &ArchConfig, kv_quant: KvQuant) -> Self {
        let hidden = arch.hidden_size as u64;
        // Mixed-attention architectures (real Gemma 4) project different
        // head dims on SWA vs full layers; size Q/attention scratch for
        // the widest.
        let max_head_dim = arch.head_dim.max(arch.full_head_dim);
        let qk_dim = (arch.num_heads * max_head_dim) as u64;
        let inter = arch.intermediate_size.max(arch.moe_intermediate_size) as u64;
        let vocab = arch.vocab_size as u64;
        let halfs = |n: u64| context.new_output_buffer(n.max(1) * 2);
        // TurboQuant only ever quantizes FULL-attention layers, so staging
        // is sized off that width alone even on a mixed-attention model.
        let full_kv_dim = (arch.num_full_kv_heads * arch.full_head_dim) as u64;
        // A cache with recent FP16 rows writes into those and attends with the
        // FP16 kernels, so it needs neither.
        let staged = kv_quant.is_on() && !model_io::keeps_recent_rows(arch, kv_quant);
        Self {
            x: halfs(hidden * MAX_PREFILL_ROWS as u64),
            normed: halfs(hidden),
            q: halfs(qk_dim),
            attn_out: halfs(qk_dim),
            o: halfs(hidden),
            o_normed: halfs(hidden),
            ffn_gate: halfs(inter),
            ffn_up: halfs(inter),
            ffn_act: halfs(inter),
            ffn_out: halfs(hidden),
            ffn_normed: halfs(hidden),
            logits: halfs(vocab),
            router_logits: halfs(arch.num_experts.max(1) as u64),
            // Sized for ALL EIGHT kernel slots, not just top_k, and
            // zero-filled once: moe_phase2_down_reduce_k8 unconditionally
            // reads acts[slot * F] for slots 0..7, so padded slots must
            // read finite (zero) activations -- a recycled-heap garbage row
            // can be NaN, and 0 * NaN = NaN would poison the whole reduce.
            moe_acts: {
                let n =
                    (gpu::MAX_STREAMED_EXPERTS as u64) * arch.moe_intermediate_size.max(1) as u64;
                let buffer = context.new_output_buffer(n * 2);
                gpu::write_buffer_bytes(&buffer, 0, &vec![0u8; (n * 2) as usize]);
                buffer
            },
            // ROUTED_BANKS copies laid end to end. This one is HOST-written
            // per token, so a chunk's token t+1 would otherwise overwrite
            // weights token t's in-flight command buffer is still reading.
            // The sequential path uses bank 0 and is unchanged.
            routing_w: {
                let n = gpu::MAX_STREAMED_EXPERTS * ROUTED_BANKS;
                let buffer = context.new_output_buffer(n as u64 * 2);
                gpu::write_buffer_bytes(&buffer, 0, &vec![0u8; n * 2]);
                buffer
            },
            zero_hidden: {
                let buffer = context.new_output_buffer(hidden.max(1) * 2);
                gpu::write_buffer_bytes(&buffer, 0, &vec![0u8; hidden.max(1) as usize * 2]);
                buffer
            },
            // The GQA-shared decode partial: one K/V read per group instead
            // of per Q head and no per-position barrier. Default for the
            // families whose installs won it in the lab (2026-10-29, ledger
            // llama-mistral-sweep-20261029 / qwen2-sweep-20261029 /
            // qwen3-sweep-20261029 / qwen3vl-sweep-20261029 /
            // spark25-sweep-20261029; findings in
            // `crates/lab/families/*.json`). Timing verdicts plus greedy
            // identity: each sweep's gqa and barrier arms produced the same
            // 64-token decode_digest on every run, but no KL gate has run on
            // any of them yet. `lfm3` (16 Q over 4 KV at head_dim 128) takes
            // it after its quality gates re-froze on both installs
            // (`docs/LFM3_PHASE0.md`), and Flint (32 Q over 4 KV at head_dim
            // 128, sinks, a 513-position ring on 35 of 49 layers) is held to
            // its mlx-vlm KL in docs/FLINT.md. The encoder still falls back to
            // the barrier kernel for a shape
            // `gpu::attention_decode_gqa_supported` rejects (head_dim 64
            // installs, for example), and
            // `TURBOSPARK_ATTN_DECODE_KERNEL=barrier` overrides process-wide.
            // `Llama` is dense only: the same family string covers the
            // Mixtral MoEs, which were never measured. Qwen3Moe's gqa arm
            // decoded different tokens (qwen3moe-sweep-20261029) with no
            // moe_kl gate run, so it stays on Barrier with the families that
            // have no gqa verdict or whose shapes the kernel cannot serve
            // (MiniMax M2, gpt-oss, Gemma 4, DeepSeek). Muse Glimmer (32 Q
            // over 2 KV at head_dim 128, a group of 16 run as two sub-groups
            // of 8) takes it on its KL and paired gates
            // (`muse15_prefill_arm_probe`), run on 1.5 only.
            // `Qwen4Exp` (24 Q over 2 KV at head_dim 256 on REAP-288, a group
            // of 12 run as two sub-groups of 6; 16 over 2 on the 35B-A3B)
            // takes it on a user decision over noise-level evidence: kernel
            // 0.45 against 3.00 ms per token at 2,048 context, whole-model
            // +2.3% inside a 5.59% null floor, golden answers unchanged
            // (finding `qwen4exp.decode-lanes-35b-2026-12-04`). It reaches
            // only the dense path; QSA above budget runs the indexed kernel.
            attn: gpu::AttentionScratch::new(context, arch.num_heads as u32, max_head_dim as u32)
                .with_decode_kernel(match arch.family {
                    model_io::ModelFamily::Llama if arch.num_experts == 0 => {
                        gpu::DecodeAttentionKernel::GqaShared
                    }
                    model_io::ModelFamily::QwenGdnDense
                    | model_io::ModelFamily::Qwen2Dense
                    | model_io::ModelFamily::Qwen3Dense
                    | model_io::ModelFamily::Qwen3Vl
                    | model_io::ModelFamily::Spark25
                    | model_io::ModelFamily::Lfm3
                    | model_io::ModelFamily::Flint
                    | model_io::ModelFamily::MuseGlimmer
                    | model_io::ModelFamily::Qwen4Exp => gpu::DecodeAttentionKernel::GqaShared,
                    _ => gpu::DecodeAttentionKernel::Barrier,
                })
                // Gemma 2's attention-score cap. Zero for every other family,
                // which compiles to exactly the pipeline it always did; a
                // nonzero cap also forces the barrier kernel, the only one
                // that applies it.
                .with_softcap(if arch.family == model_io::ModelFamily::Gemma2 {
                    model_io::GEMMA2_ATTN_LOGIT_SOFTCAP
                } else {
                    0.0
                }),
            kv_stage: staged.then(|| KvStage::new(context, full_kv_dim)),
            tq_attn: staged.then(|| {
                gpu::TqAttentionScratch::new(
                    context,
                    arch.num_heads as u32,
                    arch.full_head_dim as u32,
                )
            }),
        }
    }
}
