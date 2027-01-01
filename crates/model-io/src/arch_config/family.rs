/// Model family discriminator. Selects the tensor-name contract, the layer
/// graph shape, and family-specific kernel behavior. Stored in
/// `manifest.json -> arch.family`; absent means Gemma 4 (the format's
/// original architecture).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModelFamily {
    Gemma4,
    QwenGdnMoe,
    DeepseekV4Flash,
    /// The `llama` GGUF architecture, which covers dense Llama 2/3.x and
    /// Mistral AND the Mixtral MoEs -- one string, distinguished only by
    /// `expert_count` (ROADMAP Phase M2). The baseline is Mixtral's because
    /// every behavioural field is shared and only shape fields differ.
    Llama,
    /// The `qwen3moe` GGUF architecture (Qwen3-30B-A3B and siblings), the
    /// first FINE-GRAINED MoE brought up after Mixtral showed that being MoE
    /// is not enough for this engine's memory result (AGENTS.md Gotcha 36).
    ///
    /// It runs through the SAME decode flow as [`ModelFamily::Llama`]
    /// (`crates/runtime/src/families/llama/`), because the layer graph is
    /// identical: plain GQA, raw residual add, one post-attention norm
    /// feeding router and routed experts, no shared expert, no softcap,
    /// full-head NeoX RoPE. It differs in exactly two places, both carried
    /// by `RealLlamaState`: it norms q and k PER HEAD before RoPE, and its
    /// RMS epsilon is 1e-6 where the `llama` architecture's is 1e-5.
    Qwen3Moe,
    /// The `qwen3` GGUF architecture / HF `model_type: "qwen3"` (Qwen3-0.6B
    /// through 32B dense, Qwen3-Coder's dense sizes,
    /// DeepSeek-R1-0528-Qwen3-8B), the TENTH family and the SECOND to run on
    /// [`ModelFamily::Llama`]'s flow rather than its own.
    ///
    /// It is exactly the combination of two switches that flow already
    /// carries separately, tested together here for the first time: the
    /// per-head q/k norm and 1e-6 RMS epsilon [`ModelFamily::Qwen3Moe`]
    /// already keys on `RealLlamaState`, plus the DENSE FFN arm `Llama`
    /// already derives from `num_experts == 0` for Mistral/Llama 3.x. The
    /// GGUF tensor inventory confirms it structurally: llama.cpp's
    /// `MODEL_ARCH.QWEN3` tensor list is `MODEL_ARCH.QWEN3MOE`'s list minus
    /// the four routed-expert rows, plus plain `FFN_GATE`/`FFN_UP`/
    /// `FFN_DOWN` -- i.e. `qk_norm=true, dense=true`, nothing else moved.
    /// Facts: `docs/QWEN3_PHASE0.md`.
    ///
    /// **NOT to be confused with [`ModelFamily::QwenGdnDense`]**, which is
    /// the unrelated gated-DeltaNet dense family (`model_type: "qwen3_5"`).
    /// The two share only the word "dense": this one is plain GQA, that one
    /// is a hybrid linear-attention architecture at a different `head_dim`.
    ///
    /// `qwen2` / `qwen2.5` (QwQ-32B, the older R1-distill-Qwen line) is a
    /// SEPARATE architecture string with a different config schema (no
    /// per-head QK-norm) and is represented by [`ModelFamily::Qwen2Dense`].
    Qwen3Dense,
    /// Dense Qwen2/Qwen2.5 full-attention models. This shares the Llama flow
    /// with Qwen3 dense, but carries Q/K/V projection biases and uses the
    /// Qwen2 RMS epsilon of 1e-6 without Q/K normalization.
    Qwen2Dense,
    /// The `gpt-oss` GGUF architecture (ROADMAP M5), the third fine-grained
    /// MoE and the FIFTH real family. Chosen by the M5 Phase 0 survey on
    /// AGENTS.md Gotcha 36's axis: 12.6 MiB per expert against Llama 4
    /// Scout's 77.8 and DeepSeek-V3's 34.5, both of which want tens of GiB
    /// of slot cache and cannot stream here.
    ///
    /// Unlike [`ModelFamily::Qwen3Moe`] this is NOT another family on an
    /// existing flow. Its layer differs from every flow here in four ways,
    /// each a first for this port: per-projection BIASES on q/k/v/output and
    /// on the router and every routed expert, ATTENTION SINKS (one learned
    /// logit per q head, added to the softmax denominator only), YARN rope
    /// scaling, and a CLAMPED SwiGLU whose activation is a swish with alpha
    /// times `(up + 1)` rather than silu times `up`. Its alternating
    /// 128-token sliding window is the one part that is free, because
    /// Gemma's SWA ring already exists.
    GptOss,
    /// The `qwen3_5` HF architecture: the gated-DeltaNet hybrid in its DENSE
    /// form. Two published checkpoints, `prism-ml/Bonsai-27B-mlx-1bit`
    /// (ROADMAP's 1-bit entry) and `Qwen/Qwen3.8-27B`, which share one
    /// `ArchConfig` exactly and differ only in quantization.
    ///
    /// **NAMED FOR THE ARCHITECTURE, NOT A VERSION, AND ITS WIRE STRING IS
    /// FROZEN AT THE OLD SPELLING.** [`ModelFamily::as_str`] still returns
    /// `"qwen35"` and [`ModelFamily::parse`] still reads it, because that
    /// string is written into every install's `manifest.json` and read back
    /// at load: renaming it would invalidate every `.gturbo` directory ever
    /// built. So the on-disk identifier is a FORMAT CONSTANT, historical and
    /// deliberately not descriptive, while this Rust name is free to say
    /// what the family is. Do not "fix" the string to match the variant.
    ///
    /// The variant was called `Qwen35` until 2026-08-15 and the rename is
    /// what stopped the drift: upstream keeps `model_type: qwen3_5` stable
    /// across checkpoints named 3.5, 3.6 and 3.8, so a version-shaped name
    /// reads as "the 3.5 one" when it means "the gated-DeltaNet dense one".
    /// Its sibling was worse -- `Qwen36` was named after the Qwen 3.6
    /// checkpoint while matching `model_type: qwen3_5_moe`.
    ///
    /// It runs through the SAME decode flow as [`ModelFamily::QwenGdnMoe`]
    /// (`crates/runtime/src/families/qwen/`), because every BEHAVIOURAL
    /// field is shared -- gated DeltaNet on the linear layers, gated full
    /// attention on every fourth, `attn_output_gate`, `head_dim` 256,
    /// `partial_rotary_factor` 0.25 at theta 1e7, no sandwich norms, no
    /// softcap, silu -- and only SHAPE fields differ (hidden 5120 against
    /// 2048, 64 layers against 40, 24 q heads over 4 kv). Read off the
    /// checkpoint's own `config.json`, not assumed.
    ///
    /// It differs in exactly two ways, and the first is why it needs a
    /// branch rather than just a baseline: it is DENSE, one
    /// `mlp.{gate,up,down}_proj` per layer where Qwen 3.6 has a router, a
    /// shared expert and 256 routed ones. The second is mrope
    /// (`mrope_section [11, 11, 10]`), which on TEXT positions reduces to
    /// the `rope_neox_subdim` already here -- a claim to verify against
    /// the reference, not to assume.
    ///
    /// **A SEPARATE VARIANT DESPITE SHARING A FLOW, and the precedent is
    /// [`ModelFamily::Qwen3Moe`] rather than [`ModelFamily::Llama`].**
    /// `qwen3moe` shares `families/llama/`'s flow ENTIRELY and is still
    /// its own variant, because its architecture string differs. `llama`
    /// covers a dense and an MoE half under one variant only because
    /// Mixtral and Mistral report the SAME string. Strings decide the
    /// variant; flows are shared separately.
    QwenGdnDense,
    /// The `muse_glimmer` HF architecture (`mlx-community/Muse-Glimmer-30B-4bit`,
    /// an MLX INT4 conversion of `meta-models/Muse-Glimmer-30B`), the SEVENTH
    /// family and the SIXTH decode flow.
    ///
    /// A dense 52-layer GQA stack (32 q heads over 2 kv, head_dim 128) with an
    /// alternating three-sliding/one-full window at 2048, sandwich norms and a
    /// logit softcap of 20. Its closest existing graph is Gemma 4's, and it
    /// still needs its own flow, because TEN differences are inside the layer
    /// and every one of them produces fluent WRONG text rather than an error
    /// if a neighbour's flow is used (the `gpt-oss` precedent, which bought a
    /// fifth flow with four such differences):
    ///
    /// 1. Its four per-layer norms are CENTERED -- the effective scale is
    ///    `1 + w` -- where every other family here, Gemma included, applies a
    ///    plain `w`.
    /// 2. Its FINAL norm is a plain `w`. Two conventions in one model, so
    ///    this is not a family-wide switch on the norm kernel.
    /// 3. TWO epsilons: 1e-5 on the input, pre-FFN, q/k and embedding norms,
    ///    and 1e-8 on the two POST norms.
    /// 4. NoPE on the thirteen full-attention layers (`layer_rope_theta` is
    ///    literally 0 there), so the rotation is per layer rather than
    ///    per model.
    /// 5. `qk_scale_factor` 3.87 multiplies Q after its norm, separately from
    ///    the `128^-0.5` attention scale.
    /// 6. The attention output gate is its OWN tensor, `self_attn.gate_proj`,
    ///    not Qwen's packing into `q_proj` -- see `muse_glimmer_30b`'s header
    ///    for why `attn_output_gate` is nonetheless false.
    /// 7. Its q/k norms are NO-SCALE and per-head; Gemma's and `qwen3moe`'s
    ///    are learned, and no `q_norm.weight` exists in the checkpoint.
    /// 8. The embedding row is NORMED (no-scale RMS) where Gemma scales it by
    ///    `sqrt(hidden)` and `llama` does neither.
    /// 9. An `output_multiplier` of `26^-0.5` multiplies the logits before
    ///    the softcap.
    /// 10. The FFN is dense, so there is no router, no shared expert and no
    ///     streamed expert blob at all.
    ///
    /// It is a VISION-language model and this port ingests the TEXT tower
    /// only: `vision_tower.`, `vision_adapter.` and `vision_projection.` are
    /// excluded at repack, as `qwen3_5`'s vision tensors already are.
    MuseGlimmer,
    /// The `qwen4_exp` HF architecture (`Qwen3.8-Flash-Next`), the EIGHTH
    /// family and the first of the Qwen 4 line. Two published checkpoints
    /// share it exactly: `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit` at 512
    /// experts and `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`, which is
    /// expert-pruned to 288 and differs in `num_experts` and NOTHING ELSE.
    ///
    /// 48 layers on a three-linear/one-full pattern, so 36 gated-DeltaNet
    /// (mask 2) against 12 full-attention (mask 1). 512 routed experts at
    /// top-10 plus a gated shared expert, `head_dim` 256 over 24 q and 2 kv
    /// heads, `partial_rotary_factor` 0.25 at theta 1e7, `attn_output_gate`,
    /// per-head q/k norms, no sandwich norms, no softcap. That much is
    /// [`ModelFamily::QwenGdnMoe`]'s graph at different shapes.
    ///
    /// **IT NEEDS ITS OWN FLOW BECAUSE THE RESIDUAL STREAM IS NOT ONE STREAM.**
    /// The embedding is tiled `hc_count` times, so the stream is
    /// `4 * hidden_size` wide for the whole stack, and every residual ADD is
    /// replaced by a gated-residual read/inject pair
    /// ([`super::sub_configs::HyperConnectionConfig`]). There is no final
    /// `model.norm` at all -- the closing mixer carries it. No line of
    /// `families/qwen/`'s per-token function survives that unchanged, which is
    /// the `gpt-oss` precedent rather than the `qwen3moe` one.
    ///
    /// Three further firsts, each documented where it lives. Its GDN output
    /// gate is SIGMOID where every earlier family's is silu
    /// (`output_gate_sigmoid`, `crates/gpu` Gotcha 12). It carries a hashed
    /// n-gram per-layer embedding at layer index 1
    /// ([`super::sub_configs::PleConfig`]), which is 30.8% of the checkpoint
    /// and streams from its own table. And its full-attention layers carry a
    /// query-sparse INDEXER that selects blocks of compressed keys
    /// (`families/qwen4/attn.rs`) -- see
    /// [`super::sub_configs::CompressedAttentionConfig::sparse_below`] for why
    /// attention at or below `indexer_budget` is exactly dense.
    ///
    /// It is a VISION-language model and this port ingests the TEXT tower
    /// only, as `qwen3_5` and `muse_glimmer` already do.
    Qwen4Exp,
    /// The `spark2_5` architecture (`XHToken/Spark-X2.5-4B`), the NINTH
    /// decode flow and the first family whose GGUF conventions come from an
    /// upstream llama.cpp merge rather than a fork (PR 27868, 2026-09-06).
    ///
    /// A dense 36-layer stack whose hybrid window is byte-identical to
    /// [`ModelFamily::MuseGlimmer`]'s: `[swa, swa, swa, full]` repeating, 27
    /// sliding layers at window 512 against 9 full. It runs its own flow
    /// (`crates/runtime/src/families/spark/`) because four things inside the
    /// layer are each a first for this port, and every one of them produces
    /// fluent WRONG text on a neighbour's flow:
    ///
    /// 1. PER-CLASS RoPE WITH A PER-CLASS PARTIAL FACTOR: full layers rotate
    ///    only the leading 64 of 256 dims at theta 5e6, SWA layers rotate all
    ///    256 at theta 1e4. Gemma 4 shares the per-class theta shape and its
    ///    factor-1.0-on-SWA hard-coding, but applies `rope_proportional_neox`
    ///    semantics; Spark's divisor is the ROTARY dim (64), which is
    ///    `rope_neox_subdim`'s convention.
    /// 2. A HEADWISE SCALAR output gate: `g_proj` maps hidden to num_heads (16
    ///    scalars), sigmoid, broadcast over head_dim before `o_proj`. Qwen
    ///    packs a full-width per-head gate into `q_proj`; muse's separate
    ///    gate is full-width. `attn_output_gate` is false with the muse
    ///    precedent: the gate is its own tensor and the flow applies it
    ///    unconditionally.
    /// 3. EXACT-ERF GELU on a gated MLP (`hidden_act: "gelu"`, and the
    ///    reference implementation refuses anything else). Trunk paths only
    ///    had silu and tanh-GELU.
    /// 4. FUSED `q_k_v_proj` with no gate packed inside, so the QKV split is
    ///    plain 4096/1024/1024.
    ///
    /// No QK-norm, no sandwich norms, no softcap, no embedding scaling,
    /// attention scale exactly `256^-0.5`, tied embeddings. Everything else
    /// -- the SWA ring, the split-KV decode attention, the dequant GEMV
    /// matrix -- is composition over existing kernels. Facts:
    /// `docs/SPARK_PHASE0.md`.
    Spark25,
    /// MiniMax-M2: full GQA with whole-projection Q/K norms and sigmoid MoE.
    MiniMaxM2,
    /// The `qwen3_vl` HF architecture (`Qwen3-VL-4B-Instruct` and siblings),
    /// the FIFTEENTH family and the THIRD to run on
    /// [`ModelFamily::Llama`]'s flow rather than its own.
    ///
    /// A dense 36-layer GQA stack (32 q heads over 8 kv, `head_dim` 128 -- an
    /// independent field, since 32 x 128 does not divide hidden 2560), full
    /// rotary over the whole head, per-head q/k RMSNorm before RoPE at eps
    /// 1e-6, a plain gated FFN, TIED embeddings, no softcap, no sliding
    /// window, no biases. That is exactly [`ModelFamily::Qwen3Dense`]'s
    /// switch combination (`QkNorm::PerHead` plus the dense-FFN arm) at
    /// different shapes, so `RealLlamaState` carries it with one new family
    /// arm and no new flow.
    ///
    /// **`partial_rotary_factor` is 1.0 and `rope_neox_subdim` is false**, so
    /// the flow dispatches full-width `rope_proportional_neox`. The
    /// checkpoint declares `mrope_interleaved: true` with
    /// `mrope_section [24, 20, 20]`, but on TEXT positions the reference's
    /// mRoPE gives every token `t == h == w` and the three sections collapse
    /// to one position, which is bit-identical to plain full-width NeoX rope
    /// (`docs/VISION_PHASE0.md` item 2, and `families/qwen/attn.rs`'s
    /// degenerate-arm note). The mRoPE kernel is only needed where an image
    /// makes the three components diverge, which is the vision bring-up this
    /// family's text-first pass deliberately defers.
    ///
    /// It is a VISION-language model -- the checkpoint ships a SigLIP-class
    /// tower this port already has the kernels for, plus three DEEPSTACK
    /// mergers (the one genuinely new component: intermediate block outputs
    /// merged and raw-added into trunk layers 0-2's residuals) -- and this
    /// port ingests the TEXT tower only in this pass, as `qwen3_5` and
    /// `muse_glimmer` already do: every `vision_tower.*` tensor, the 18
    /// deepstack ones included, is `ExcludedMultimodal` at repack. Facts:
    /// `docs/QWEN3VL_PHASE0.md`.
    Qwen3Vl,
    /// The `deepseek2` GGUF architecture / HF `model_type: "deepseek_v2"`:
    /// multi-head latent attention plus fine-grained MoE. The pinned
    /// witness is `DeepSeek-V2-Lite-Chat` (16B, 64 experts top-6 plus a
    /// fused shared expert, one dense lead layer); the same string reports
    /// DeepSeek V2/V3, Kimi K2.5/K2.6, GLM-4.7-Flash and Mistral-Large-3,
    /// which is why the roadmap calls it the highest-leverage unlock.
    ///
    /// Its attention compresses each token's KV into ONE row per layer --
    /// `[latent 512 ; rope-carried key 64]` -- and runs the ABSORBED form
    /// (q_nope folded through the up-projection, V read from the cached
    /// row itself), which converts the attention into MQA over that row.
    /// Every layer is mask 5, a kind no earlier family carries. Facts:
    /// `docs/DEEPSEEK2_PHASE0.md`.
    Deepseek2,
    /// Recursive Flint (`model_type: "flint"`, `FlintForCausalLM`): a
    /// 40B-A2.5B MoE with two dense leading layers, 47 MoE layers (256
    /// routed experts, top-6 SIGMOID router renormalised over the selected,
    /// one ungated shared expert), a 35-sliding (window 513) / 14-full
    /// attention pattern, per-head QK RMSNorm, one learned attention sink
    /// per head, and NoPE on exactly the full-attention layers. The two
    /// dense lead layers are also full-attention layers. Facts:
    /// `docs/FLINT_PHASE0.md`.
    Flint,
    /// LiquidAI LFM3 (`model_type: "lfm3"`, GGUF `general.architecture =
    /// "lfm3"`; the two agree), witnessed on `LFM3-1.7B`: a DENSE 24-layer
    /// hybrid of 13 gated short-convolution layers, 6 full-attention and 5
    /// sliding-window (256) layers, the first family here with a mixer that
    /// is neither attention nor gated DeltaNet. Its own flow
    /// (`crates/runtime/src/families/lfm3/`), for three firsts:
    ///
    /// 1. THE SHORT CONVOLUTION (mask 6): `B, C, x = split3(in_proj(h))`,
    ///    `y = C * causal_depthwise_conv7(B * x)`, then `out_proj`. No
    ///    activation, no KV; the state is a fixed `[6, hidden]` tail.
    /// 2. ZERO-TAIL PARTIAL RoPE on the full layers: `rope_proportional_neox`
    ///    over 32 of 64 pairs at theta 1e6 (head_dim divisor, NOT spark's
    ///    `rope_neox_subdim`); the SWA layers rotate the whole head at 1e4.
    ///    The GGUF encodes the zero tail as a `rope_freqs.weight` vector,
    ///    which repack checks by VALUE and drops.
    /// 3. SANDWICH NORMS ON A DENSE TRUNK, per-head q/k RMSNorm, and spark's
    ///    headwise scalar sigmoid output gate on separate q/k/v projections.
    ///
    /// Silu SwiGLU, tied head, no softcap, no embedding scaling, attention
    /// scale `128^-0.5`. Facts: `docs/LFM3_PHASE0.md`.
    Lfm3,
    /// Baidu's Unlimited-OCR-2 (`model_type: "unlimited-ocr"` carrying a
    /// `sparse_attention_config` whose `training_stage` is `dash`): a
    /// DeepSeek-V2-shaped MoE decoder over SAM and CLIP towers.
    ///
    /// NOT `deepseek2`, though the FFN half is. The attention is plain q/k/v
    /// rather than MLA, over a full KV cache read through a per-layer router
    /// (DASH: a 128-token local window plus 12 routed 32-token blocks, each
    /// with a learned log-prior bias), and positions are page2d rather than
    /// absolute. Selection and page state live in `compute::dash`.
    ///
    /// v1 shares the `model_type` and has no DASH: its R-SWA ring is a
    /// different cache, and it runs through Core ML here
    /// (`runtime::coreml::unlimited_ocr`), so the config parser refuses it.
    /// Facts: `docs/UNLIMITED_OCR2_PHASE0.md`.
    UnlimitedOcr2,
    /// Google Gemma 3 text (`gemma3` GGUF architecture, HF `gemma3_text`,
    /// and the text tower of `gemma3`). Witnessed on the 1B instruct model.
    ///
    /// **A SEPARATE VARIANT THAT RUNS THE GEMMA 4 FLOW** (the
    /// [`ModelFamily::Qwen3Dense`]-on-`Llama` precedent): flow selection keys
    /// on the family, and labelling a Gemma 3 file `Gemma4` would make every
    /// Gemma 4 behaviour apply silently. The Gemma 4 flow's dense arm is
    /// exact for Gemma 3 only with these family-keyed switches, each read off
    /// real bytes or the config (`docs/GEMMA3_PHASE0.md`):
    ///
    /// 1. NO V NORM. Gemma 4 applies a weightless per-head RMS norm to V.
    /// 2. NO `layer_scalar` (it is 1.0). Gemma 4 scales each layer's output.
    /// 3. NO `router_scaled` (dense only, no router at all).
    /// 4. `attention_scale` is `query_pre_attn_scalar^-0.5`, not 1.0.
    /// 5. The norm convention needs no install-time change for a GGUF: Gemma
    ///    3's RMSNorm applies `1 + w` and llama.cpp bakes the `+1` into the
    ///    file, so the plain `x * w` kernel is already right. (An MLX or HF
    ///    install carries the unbaked `w` and would need the `+1`; that
    ///    path is not implemented.)
    ///
    /// 4B and up (linear rope scaling factor 8 on the global layers) are
    /// refused, not decoded wrongly.
    Gemma3,
    /// Thinking Machines Inkling 2 Mini (`inkling2_loop`, HF
    /// `Inkling2LoopForConditionalGeneration`). Witnessed on
    /// `thinkingmachines/Inkling-2-Mini` at `ed40e7da`.
    ///
    /// **ITS OWN FLOW, NOT A VARIANT OF ANY OTHER.** 24 physical layers run
    /// as 48 applications per token: layers 6-17 loop three times with
    /// cross-pass messages and learned controllers. No RoPE (a per-head
    /// relative-position bias carries position), per-token attention sinks,
    /// L2-clipped q/k/r, causal short convolutions around attention and the
    /// MoE, block attention residuals over earlier blocks, a sigmoid router
    /// with a selection-only bias, and routed experts kept in their trained
    /// NVFP4 (layers 0-19) or MXFP8 (20-23) formats.
    ///
    /// `ArchConfig.num_layers` is the PHYSICAL count (24): the expert
    /// streamer opens one layout entry per checkpoint layer and the flow maps
    /// each application back to its layer. The loop and the other
    /// Inkling-only settings live in the install's `inkling2.json` sidecar
    /// (`crate::inkling2_config`), not in `ArchConfig`.
    /// Facts: `docs/INKLING2_PHASE0.md`.
    Inkling2Loop,
    /// Gemma 2 (2B, 9B, 27B). The Gemma 3 flow's ancestor: sandwich norms,
    /// centered `1 + w` norms, tied head, embedding scaled by sqrt(hidden),
    /// GELU, NO V norm, NO `layer_scalar`; but NO per-head q/k norms (Gemma 3
    /// added them), the ATTENTION-SCORE soft cap `50 * tanh(s / 50)`
    /// (`GEMMA2_ATTN_LOGIT_SOFTCAP`, applied by the barrier decode kernel only),
    /// the final-logit cap 30, and local and global layers alternating one for
    /// one with the SAME rope base. Runs on the Gemma flow, keyed on this
    /// family; refuses the TurboQuant KV path, which does not apply the cap.
    /// Facts: the header read in `arch_baselines/gemma2.rs`.
    Gemma2,
    /// Mistral 5 (`model_type: "mistral_large5"`,
    /// `MistralLarge5ForConditionalGeneration`): NemoChonk-Nano-95B-A7B.
    /// Witnessed on `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`;
    /// reference implementation jundot/omlx#6567
    /// (`omlx/patches/mistral_large5/`).
    ///
    /// **ITS OWN FLOW.** 40 layers: 32 gated DeltaProduct (mask 7, three
    /// Householder delta steps per token) and 8 NoPE multi-query attention
    /// layers with a DSA lightning indexer past 2048 positions. Three
    /// wide-residual streams instead of one residual. A second per-layer
    /// array picks the FFN: none, a dense clamped-ReLU2 FFN, or a shortcut
    /// latent MoE (512 MXFP4 experts in a 768-wide latent, top-10 sigmoid
    /// routing with a selection-only bias, one shared expert). The router
    /// reads the streams BEFORE the mixer runs. All of it lives in
    /// [`super::sub_configs::Mistral5Config`].
    ///
    /// Not related to [`ModelFamily::Llama`], which carries dense Mistral and
    /// Mixtral: those are plain GQA with RoPE.
    MistralLarge5,
    /// The language model of ACE Music V1 Flash, which writes a song plan and
    /// then music tokens. Witnessed on `ACE-Music/ACE-Music-V1-Flash`
    /// (`lm-mlx-4bit`) at `24af681c`.
    ///
    /// **THE CHECKPOINT CALLS ITSELF `qwen3_5` AND IS NOT ONE.** Its layers
    /// are [`ModelFamily::QwenGdnDense`]'s, tensor for tensor, but layers 8
    /// to 15 run one to three times per token with shared weights and their
    /// own cache and recurrent state per visit, and a learned write and decay
    /// step runs before each visit. Decoded as plain `qwen3_5` it is fluent
    /// and wrong, so no intake path infers this family: a caller names it.
    ///
    /// `ArchConfig.num_layers` is the PHYSICAL count (24). The loop settings
    /// live in the install's `ace_flash_loop.json` sidecar
    /// (`crate::ace_flash_loop_config`), and the runtime expands the layers
    /// into visits at open. It writes music tokens, not chat, so a chat open
    /// refuses it. Facts: `docs/audio/ace_music_flash.md`.
    AceFlashLoop,
    /// Nemotron-H MoE (`model_type: "nemotron_h"`, GGUF `nemotron_h_moe`):
    /// Nemotron Labs Cascade 3 30B-A3B and the Nemotron 3 Nano it tunes.
    /// Witnessed on `mlx-community/Nemotron-Labs-Cascade-3-30B-A3B-MLX-4bit`.
    ///
    /// **ITS OWN FLOW.** One mixer per layer, `x + mixer(rms_norm(x))`, and
    /// three mixers: Mamba-2 (mask 8), NoPE GQA (mask 1) and a MoE that is
    /// the whole layer (mask 9). Experts have no gate projection and a plain
    /// squared ReLU. `rope_theta` in the config is not applied by any
    /// reference. Facts: `docs/NEMOTRON_H_PHASE0.md`.
    NemotronH,
}

impl ModelFamily {
    /// Exhaustive list of all 24 model families.
    pub const ALL: [ModelFamily; 24] = [
        ModelFamily::Gemma4,
        ModelFamily::QwenGdnMoe,
        ModelFamily::DeepseekV4Flash,
        ModelFamily::Llama,
        ModelFamily::Qwen3Moe,
        ModelFamily::GptOss,
        ModelFamily::QwenGdnDense,
        ModelFamily::MuseGlimmer,
        ModelFamily::Qwen4Exp,
        ModelFamily::Spark25,
        ModelFamily::Qwen3Dense,
        ModelFamily::MiniMaxM2,
        ModelFamily::Qwen2Dense,
        ModelFamily::Deepseek2,
        ModelFamily::Qwen3Vl,
        ModelFamily::Flint,
        ModelFamily::Lfm3,
        ModelFamily::UnlimitedOcr2,
        ModelFamily::Gemma3,
        ModelFamily::Inkling2Loop,
        ModelFamily::Gemma2,
        ModelFamily::MistralLarge5,
        ModelFamily::AceFlashLoop,
        ModelFamily::NemotronH,
    ];

    /// Returns static string identifier for the model family.
    ///
    /// **THESE STRINGS ARE AN ON-DISK FORMAT AND TWO OF THEM NO LONGER MATCH
    /// THEIR VARIANT'S NAME. That is deliberate.** Every `.gturbo` install
    /// records this value in `manifest.json`, and [`ModelFamily::parse`]
    /// reads it back at load, so a string here is a compatibility promise to
    /// artifacts already on disk -- not a label to keep tidy.
    ///
    /// `QwenGdnMoe` therefore still writes `"qwen36"` and `QwenGdnDense`
    /// still writes `"qwen35"`, the version-shaped names both variants were
    /// called before 2026-08-15. Changing either would make every existing
    /// install of those families unloadable (`parse` returns `None`, and the
    /// open path reports an unknown family) for a cosmetic gain. The Rust
    /// names carry the meaning; these carry the history.
    ///
    /// A NEW family is free to pick a matching string, because nothing has
    /// been written with it yet.
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelFamily::Gemma4 => "gemma4",
            ModelFamily::QwenGdnMoe => "qwen36",
            ModelFamily::DeepseekV4Flash => "deepseekV4Flash",
            ModelFamily::Llama => "llama",
            ModelFamily::Qwen3Moe => "qwen3moe",
            ModelFamily::GptOss => "gptOss",
            ModelFamily::QwenGdnDense => "qwen35",
            // A NEW family, so the string is free to match the variant: no
            // `.gturbo` directory has ever been written with it.
            ModelFamily::MuseGlimmer => "museGlimmer",
            ModelFamily::Qwen4Exp => "qwen4exp",
            // Also new, and it matches the GGUF `general.architecture` string
            // AND the HF `model_type`, which agree ("spark2_5").
            ModelFamily::Spark25 => "spark2_5",
            // Also new, and matches the GGUF `general.architecture` string
            // AND the HF `model_type`, which agree ("qwen3").
            ModelFamily::Qwen3Dense => "qwen3",
            ModelFamily::MiniMaxM2 => "minimax_m2",
            ModelFamily::Qwen2Dense => "qwen2",
            // New, and it matches the GGUF `general.architecture` string.
            // The HF `model_type` is "deepseek_v2"; the GGUF spelling won
            // because the pinned witness is a GGUF and the registry key
            // must not have a second copy.
            ModelFamily::Deepseek2 => "deepseek2",
            // New, and it matches the HF `model_type` ("qwen3_vl"). The
            // pinned witness is an MLX safetensors conversion, so the HF
            // spelling won; there is no GGUF `general.architecture` row for
            // this family (its `gguf_names` arm is `None`).
            ModelFamily::Qwen3Vl => "qwen3_vl",
            // New, and it matches the HF `model_type` ("flint").
            ModelFamily::Flint => "flint",
            // New, and it matches the HF `model_type` AND the GGUF
            // `general.architecture` string, which agree ("lfm3").
            ModelFamily::Lfm3 => "lfm3",
            ModelFamily::UnlimitedOcr2 => "unlimited_ocr2",
            // New, and it matches the GGUF `general.architecture` string
            // ("gemma3"); the HF `model_type` is `gemma3_text` / `gemma3`.
            ModelFamily::Gemma3 => "gemma3",
            // New, and it matches the HF `model_type` ("inkling2_loop").
            ModelFamily::Inkling2Loop => "inkling2_loop",
            ModelFamily::Gemma2 => "gemma2",
            // New, and it matches the HF `model_type` ("mistral_large5").
            ModelFamily::MistralLarge5 => "mistral_large5",
            // New. Deliberately NOT the checkpoint's `model_type`, which is
            // `qwen3_5` and belongs to `QwenGdnDense`.
            ModelFamily::AceFlashLoop => "ace_flash_loop",
            // New, and it matches the HF `model_type` ("nemotron_h").
            ModelFamily::NemotronH => "nemotron_h",
        }
    }

    /// Parses string identifier into model family.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "gemma4" => Some(ModelFamily::Gemma4),
            "qwen36" => Some(ModelFamily::QwenGdnMoe),
            "deepseekV4Flash" => Some(ModelFamily::DeepseekV4Flash),
            "llama" => Some(ModelFamily::Llama),
            "qwen3moe" => Some(ModelFamily::Qwen3Moe),
            "gptOss" => Some(ModelFamily::GptOss),
            "qwen35" => Some(ModelFamily::QwenGdnDense),
            "museGlimmer" => Some(ModelFamily::MuseGlimmer),
            "qwen4exp" => Some(ModelFamily::Qwen4Exp),
            "spark2_5" => Some(ModelFamily::Spark25),
            "qwen3" => Some(ModelFamily::Qwen3Dense),
            "minimax_m2" => Some(ModelFamily::MiniMaxM2),
            "qwen2" => Some(ModelFamily::Qwen2Dense),
            "deepseek2" => Some(ModelFamily::Deepseek2),
            "qwen3_vl" => Some(ModelFamily::Qwen3Vl),
            "flint" => Some(ModelFamily::Flint),
            "lfm3" => Some(ModelFamily::Lfm3),
            "unlimited_ocr2" => Some(ModelFamily::UnlimitedOcr2),
            "gemma3" => Some(ModelFamily::Gemma3),
            "inkling2_loop" => Some(ModelFamily::Inkling2Loop),
            "gemma2" => Some(ModelFamily::Gemma2),
            "mistral_large5" => Some(ModelFamily::MistralLarge5),
            "ace_flash_loop" => Some(ModelFamily::AceFlashLoop),
            "nemotron_h" => Some(ModelFamily::NemotronH),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_families_matches_every_variant_exhaustively() {
        for (idx, &family) in ModelFamily::ALL.iter().enumerate() {
            let expected_idx = match family {
                ModelFamily::Gemma4 => 0,
                ModelFamily::QwenGdnMoe => 1,
                ModelFamily::DeepseekV4Flash => 2,
                ModelFamily::Llama => 3,
                ModelFamily::Qwen3Moe => 4,
                ModelFamily::GptOss => 5,
                ModelFamily::QwenGdnDense => 6,
                ModelFamily::MuseGlimmer => 7,
                ModelFamily::Qwen4Exp => 8,
                ModelFamily::Spark25 => 9,
                ModelFamily::Qwen3Dense => 10,
                ModelFamily::MiniMaxM2 => 11,
                ModelFamily::Qwen2Dense => 12,
                ModelFamily::Deepseek2 => 13,
                ModelFamily::Qwen3Vl => 14,
                ModelFamily::Flint => 15,
                ModelFamily::Lfm3 => 16,
                ModelFamily::UnlimitedOcr2 => 17,
                ModelFamily::Gemma3 => 18,
                ModelFamily::Inkling2Loop => 19,
                ModelFamily::Gemma2 => 20,
                ModelFamily::MistralLarge5 => 21,
                ModelFamily::AceFlashLoop => 22,
                ModelFamily::NemotronH => 23,
            };
            assert_eq!(idx, expected_idx);
        }
        assert_eq!(ModelFamily::ALL.len(), 24);
    }
}
