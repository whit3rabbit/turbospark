/// YaRN rope scaling, as `gpt-oss` declares it (ROADMAP M5). Zeroed for
/// architectures that scale nothing, which is every other family here.
///
/// A grouped struct rather than four flat fields for the reason
/// [`LinearAttentionConfig`] is one: the four values are meaningless apart,
/// and one `NONE` in fifteen `ArchConfig` literals is less to get wrong than
/// four zeros in each.
///
/// THE VALUES ARE READ FROM THE FILE, NOT ASSUMED. `gpt-oss` publishes
/// `rope.scaling.{factor, original_context_length, yarn_beta_fast,
/// yarn_beta_slow}`, so this is a metadata path rather than a baseline
/// constant -- unlike the clamped SwiGLU's `alpha`, which llama.cpp
/// hardcodes and which therefore lives in the baseline.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeScalingConfig {
    /// YaRN's `factor`. The interpolation scale is its reciprocal. ZERO
    /// means no scaling at all, which is what makes this struct's `NONE`
    /// unambiguous -- 1.0 would read as "declared, and the identity".
    pub factor: f64,
    /// The context length the checkpoint was trained at, which is what the
    /// correction dims are computed against.
    pub original_context: i64,
    /// YaRN's `beta_fast`, the high-frequency end of the correction ramp.
    pub beta_fast: f64,
    /// YaRN's `beta_slow`, the low-frequency end.
    pub beta_slow: f64,
    /// YaRN's `mscale` family parameter (`rope_scaling.mscale_all_dim` in
    /// the HF configs), which scales BOTH the rope magnitude and the
    /// attention score: the effective multiplier is
    /// `(1 + 0.1 * mscale * ln(factor))` where the plain-YaRN value uses
    /// `mscale = 1`. ZERO means the plain value, which is what preserves
    /// every manifest written before the field existed -- gpt-oss's and
    /// DeepSeek's only differ by this one number (1.0 against 0.707), read
    /// off the checkpoint's own `rope_scaling` (`yarn_log_multiplier` is
    /// `0.1 * mscale` in the GGUF spelling) and NOT from a baseline
    /// constant, because the checkpoint states it and both engines apply
    /// it. See `docs/DEEPSEEK2_PHASE0.md` for the two derived floats.
    pub mscale: f64,
    /// Llama 3's `low_freq_factor` (`rope_scaling.type == "llama3"`). Llama 3
    /// scaling is NOT YaRN: pairs whose wavelength is under
    /// `original_context / high_freq_factor` keep their frequency, pairs over
    /// `original_context / low_freq_factor` are divided by `factor`, and the
    /// band between is smoothly interpolated. It reuses `factor` and
    /// `original_context`; the two ramp ends live here. ZERO (with
    /// `high_freq_factor`) means this is not Llama 3 scaling, which is every
    /// manifest written before the field existed. Read it through
    /// [`Self::is_llama3`].
    pub low_freq_factor: f64,
    /// Llama 3's `high_freq_factor`. See [`Self::low_freq_factor`].
    pub high_freq_factor: f64,
    /// Linear rope scaling (`rope_scaling.type == "linear"`, Gemma 3 4B and
    /// up): every pair's frequency is divided by this factor. Applies to the
    /// GLOBAL (full-attention) layers only; sliding layers keep their own base
    /// unscaled, as llama.cpp's Gemma 3 does. ZERO means none. Separate from
    /// `factor`, which means YaRN, so `is_active` stays a YaRN question.
    pub linear_factor: f64,
    /// LongRoPE's `attn_factor` (Phi-3.5, `rope.scaling.attn_factor`): the
    /// magnitude multiplier on cos and sin, so q and k are each scaled by it
    /// and `q.k` by its square. ZERO means no LongRoPE. The per-pair factor
    /// vectors it divides frequencies by are LEARNED, so they travel as two
    /// resident FP32 tensors (`rope_factors_short` and `rope_factors_long`),
    /// not as parameters; `original_context` says which one a context
    /// window selects. Read it through [`Self::is_longrope`].
    pub longrope_attn_factor: f64,
}

impl RopeScalingConfig {
    /// No rope scaling, for the four families that declare none.
    pub const NONE: RopeScalingConfig = RopeScalingConfig {
        factor: 0.0,
        original_context: 0,
        beta_fast: 0.0,
        beta_slow: 0.0,
        mscale: 0.0,
        low_freq_factor: 0.0,
        high_freq_factor: 0.0,
        linear_factor: 0.0,
        longrope_attn_factor: 0.0,
    };

    /// Whether LongRoPE applies (a short/long factor table pair and an
    /// `attn_factor`), which also needs `original_context` to pick between
    /// them.
    pub fn is_longrope(&self) -> bool {
        self.longrope_attn_factor > 0.0 && self.original_context > 0
    }

    /// Whether linear scaling applies.
    pub fn is_linear(&self) -> bool {
        self.linear_factor > 0.0
    }

    /// Whether Llama 3 scaling applies. Mutually exclusive with YaRN: a
    /// config that sets both ramps and a YaRN beta is not a thing any
    /// checkpoint publishes, and the repack refuses to build one.
    pub fn is_llama3(&self) -> bool {
        self.factor > 0.0 && self.low_freq_factor > 0.0 && self.high_freq_factor > 0.0
    }

    /// Whether YaRN applies at all.
    pub fn is_active(&self) -> bool {
        self.factor > 0.0 && !self.is_llama3()
    }

    /// The rope magnitude (and, squared, the attention-score) multiplier:
    /// `1 + 0.1 * mscale_param * ln(factor)`, where an absent `mscale`
    /// parameter (zero) means the plain-YaRN 1.0. Identity (1.0) when no
    /// scaling is active.
    pub fn yarn_mscale(&self) -> f64 {
        if self.factor <= 0.0 {
            return 1.0;
        }
        let mscale_param = if self.mscale > 0.0 { self.mscale } else { 1.0 };
        1.0 + 0.1 * mscale_param * self.factor.ln()
    }
}

/// Gated-DeltaNet (linear attention) dimensions. Zeroed for architectures
/// without linear-attention layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearAttentionConfig {
    /// Number of key heads in linear attention.
    pub num_k_heads: i64,
    /// Number of value heads in linear attention.
    pub num_v_heads: i64,
    /// Key head dimension.
    pub key_head_dim: i64,
    /// Value head dimension.
    pub value_head_dim: i64,
    /// Depthwise convolution kernel size.
    pub conv_kernel_size: i64,
    /// The activation the gated output norm applies to `z`: sigmoid when true,
    /// silu when false. The checkpoint's `output_gate_type`.
    ///
    /// **NOT COSMETIC, AND FALSE IS THE PRE-`qwen4_exp` BEHAVIOUR.** Every
    /// family that reached `gdn_gated_norm` before `qwen4_exp` declares silu,
    /// which is why the kernel hardcoded it (`crates/gpu` Gotcha 12). Reading
    /// the wrong one is a one-character difference that produces fluent WRONG
    /// output rather than an error, so it is a field rather than a family
    /// constant: AGENTS.md Gotcha 61's shape, which is exactly a per-family
    /// property left standing in shared code.
    pub output_gate_sigmoid: bool,
    /// INSTALL-TIME ONLY, never persisted: the SOURCE file already stores the
    /// V heads in the grouped order the runtime uses, so the GGUF walk must
    /// not run its tiled-to-grouped restore. True for a `qwen3next` GGUF
    /// (llama.cpp's converter reorders V heads only for Qwen 3.5, see
    /// `_LinearAttentionVReorderBase`); false for every other source, which is
    /// the previous behavior. A manifest does not carry it, so a re-read
    /// manifest reports false, which is correct because the install already
    /// holds the grouped order.
    pub source_v_heads_grouped: bool,
}

impl LinearAttentionConfig {
    /// Empty linear attention configuration for non-linear architectures.
    pub const NONE: LinearAttentionConfig = LinearAttentionConfig {
        num_k_heads: 0,
        num_v_heads: 0,
        key_head_dim: 0,
        value_head_dim: 0,
        conv_kernel_size: 0,
        output_gate_sigmoid: false,
        source_v_heads_grouped: false,
    };

    /// Fused qkv projection rows: 2 * K-dim + V-dim. Also the depthwise conv
    /// channel count.
    pub fn qkv_dim(&self) -> i64 {
        2 * self.num_k_heads * self.key_head_dim + self.num_v_heads * self.value_head_dim
    }

    /// Value dim, also the z-gate projection rows and out_proj columns.
    pub fn value_dim(&self) -> i64 {
        self.num_v_heads * self.value_head_dim
    }
}

/// The `qwen3_5` vision tower's dimensions (ROADMAP M-V3). Zeroed for every
/// architecture without one, which today is every architecture this port
/// DECODES -- the tower is ingested before any flow can run it, so `NONE` is
/// what all fifteen existing baselines carry and the feature is off unless a
/// checkpoint's `vision_config` put something here.
///
/// A grouped struct with a `NONE`, for [`LinearAttentionConfig`]'s reason: the
/// values are meaningless apart, and one `NONE` per `ArchConfig` literal is
/// less to get wrong than a dozen zeros in each.
///
/// **EVERY FIELD IS READ OFF THE CHECKPOINT'S `vision_config`, none is a
/// baseline constant.** Both published `qwen3_5` checkpoints
/// (`Qwen/Qwen3.8-27B`, `prism-ml/Bonsai-27B-mlx-1bit`) declare an identical
/// block, so a value here that disagrees with the file is a parse bug rather
/// than a variant. `docs/VISION_PHASE0.md` item 1 has the inventory this was
/// read from; note `intermediate_size` is **4304** and not the 4608 the
/// planning table guessed by analogy with the merger's hidden width.
///
/// There are NO float fields on purpose. `arch_validation` compares manifest
/// floats with `!=` against a serde_json parser accurate to ~1 ULP, so a
/// non-binary-fraction float here could not round-trip (AGENTS.md Gotcha 24).
/// Everything the tower needs is an integer count or a token id.
#[derive(Debug, Clone, PartialEq)]
pub struct VisionConfig {
    /// Transformer blocks in the tower. ZERO is the inactive sentinel and is
    /// unambiguous: a real tower cannot have none.
    pub depth: i64,
    /// The tower's own residual width, unrelated to the text trunk's.
    pub hidden_size: i64,
    /// Per-block MLP width (`mlp.linear_fc1` rows).
    pub intermediate_size: i64,
    /// Attention heads. `head_dim` is `hidden_size / num_heads` and is
    /// derived rather than stored, because the checkpoint states neither and
    /// no consumer may guess a third value (AGENTS.md Gotcha 39).
    pub num_heads: i64,
    /// Spatial patch edge in pixels.
    pub patch_size: i64,
    /// Frames per patch. 2 on this family, which is why a still image is
    /// fed as a duplicated pair.
    pub temporal_patch_size: i64,
    /// Input image channels.
    pub in_channels: i64,
    /// Patch merge edge. `spatial_merge_size ^ 2` patches become one text
    /// token, so 2 means 4 patches per token.
    pub spatial_merge_size: i64,
    /// Rows in the learned position-embedding table, a square grid
    /// (2304 = 48x48) bilinearly interpolated to the page's own grid.
    pub num_position_embeddings: i64,
    /// The merger's output width, which equals the TEXT trunk's
    /// `hidden_size` -- the merger writes straight into the residual stream.
    pub out_hidden_size: i64,
    /// mRoPE's `(t, h, w)` channel split, summing to `rotary_dim / 2`.
    /// Read from `text_config.rope_parameters.mrope_section` rather than
    /// from the vision block; it describes how the TRUNK consumes image
    /// positions, and it is here because nothing else carries it.
    pub mrope_section: [i64; 3],
    /// Block indices whose outputs feed the DEEPSTACK mergers
    /// (`vision_config.deepstack_visual_indexes`), raw-added into the trunk
    /// residual at image positions after trunk layers `0..len` respectively
    /// (mlx-vlm `qwen3_vl/language.py::_deepstack_process`; index `k`'s
    /// merger output belongs after trunk layer `k`, NOT after block
    /// `indexes[k]`). EMPTY on every `qwen3_5` checkpoint, where the key is
    /// present but `[]`; absent means the same thing, because the format's
    /// own default is an empty list (`qwen3_vl/config.py`'s
    /// `default_factory`), not a sibling's answer (AGENTS.md Gotcha 39).
    ///
    /// A `Vec` rather than a fixed array because families without deepstack
    /// use an empty list. Supported deepstack checkpoints have at most
    /// [`MAX_VISION_DEEPSTACK_MERGERS`] entries; intake and runtime both
    /// enforce that allocation bound.
    pub deepstack_visual_indexes: Vec<i64>,
    /// `<|vision_start|>`.
    pub vision_start_token_id: i64,
    /// `<|vision_end|>`.
    pub vision_end_token_id: i64,
    /// `<|image_pad|>`, the token whose positions the merger's rows replace.
    pub image_token_id: i64,
    /// `<|video_pad|>`. Carried for completeness; no video path exists here.
    pub video_token_id: i64,
    /// Which tower these numbers describe. The two towers share their shapes
    /// almost exactly and nothing else (`docs/GEMMA4_VISION_PHASE0.md`), so
    /// every tower-specific path keys on this, never on a shape.
    pub tower: VisionTowerKind,
    /// Muse-Glimmer only: sample the learned position table in `ij`
    /// (height, width) order instead of the `xy` order the 1.0 checkpoint
    /// was trained with. `vision_config.use_ij_pos_encoding`, true on
    /// Muse-Glimmer 1.5. FALSE is the default on purpose: a 1.0 config has
    /// no key, and a 1.0 install written before the field existed has none
    /// in its manifest either, so both resolve to the trained `xy` order
    /// without a repack (`docs/MUSEGLIMMER_VISION_PHASE0.md`). Every other
    /// tower kind carries false and never reads it.
    pub use_ij_pos_encoding: bool,
}

/// The vision tower architecture, `manifest.json`'s `visionTower`.
///
/// For [`VisionTowerKind::Gemma4`] some shared fields change meaning:
/// `spatial_merge_size` is the POOLING kernel (3: nine patches average into
/// one soft token), `num_position_embeddings` is the length of EACH of the
/// two axial position tables, `out_hidden_size` is the projector's output
/// (the trunk width), `temporal_patch_size` is 1, `mrope_section` is zero,
/// and the start/end ids are `boi`/`eoi`. The tower's rope theta (100), its
/// standardize step and its 4-bit projector are properties of the kind,
/// checked at intake rather than stored, which keeps this struct float-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VisionTowerKind {
    /// The qwen3_5 / Qwen3-VL SigLIP-class tower with the patch merger.
    /// The default because every install written before `visionTower`
    /// existed carries this tower and no other.
    #[default]
    QwenSiglip,
    /// The Gemma 4 tower: sandwich RMSNorms, axial rope, 3x3 pooling, and
    /// the `embed_vision` projector.
    Gemma4,
    /// The Muse-Glimmer tower: LayerNorm blocks with separate q/k/v, an
    /// exact-GELU MLP, a 32x32 learned position table with half-pixel
    /// interpolation, window attention (32-patch windows) on all but every
    /// fourth block, a dim-major pixel shuffle, and a two-GELU adapter plus
    /// projection ending in a no-scale RMSNorm. Shared fields that change
    /// meaning: `out_hidden_size` is the TRUNK width the projection writes
    /// into, `spatial_merge_size` the pixel-shuffle edge, and the start and
    /// end ids are `<|image_start|>` / `<|image_end|>`, which the processor
    /// wraps around the placeholder run
    /// (`docs/MUSEGLIMMER_VISION_PHASE0.md`).
    MuseGlimmer,
    /// The Qwen2.5-VL tower: RMSNorm blocks, a gated SiLU MLP, no absolute
    /// position table, 2-D rope, and window attention on all but every
    /// eighth block. The window size (112 pixels) and the full-attention
    /// pattern (blocks 7, 15, 23, 31) are properties of the kind, checked at
    /// intake rather than stored, which keeps this struct float-free and
    /// matches how Gemma 4's rope theta is handled
    /// (`docs/QWEN25_VL_VISION_PHASE0.md`).
    Qwen25Vl,
    /// The LFM3-VL tower: RMSNorm blocks that alternate a gated depthwise
    /// 3x3 spatial convolution with grouped-query attention, a neox-style
    /// 2-D rope, a SwiGLU MLP, and a pixel-unshuffle projector
    /// (`docs/LFM3_VL_VISION_PHASE0.md`). `spatial_merge_size` is the
    /// unshuffle factor (2), `num_position_embeddings` is zero (the tower
    /// has no position table), and `out_hidden_size` is the trunk width.
    Lfm3Vl,
    /// The CLIP ViT tower LLaVA-1.5 carries (`docs/LLAVA_VISION_PHASE0.md`):
    /// class token, learned absolute positions, a LayerNorm before the first
    /// block, quick-GELU blocks, the hidden state of the second-to-last
    /// block with the class row dropped, then a two-layer GELU projector.
    ///
    /// Field meanings: `depth` is the blocks THAT RUN (23 of the checkpoint's
    /// 24, the last is never read), `spatial_merge_size` is 1, `temporal_patch_size`
    /// is 1, `num_position_embeddings` counts the class row (577), and
    /// `out_hidden_size` is the projector's output (the trunk width). The
    /// start and end ids are 0: the placeholder run is bare.
    Clip,
    /// The MiniCPM-V 4.7 tower (`docs/MINICPMV_VISION_PHASE0.md`): a SigLIP
    /// encoder with bucketed position ids, a 2x2 window attention-merger after
    /// block 6, and a second 2x2 merger MLP into the trunk. `spatial_merge_size`
    /// is the TOTAL per-axis downsample (4 in the default `16x` mode), the
    /// start and end ids are `<image>` and `</image>`, and
    /// `num_position_embeddings` is the table length (70 x 70). The merger
    /// geometry, the insert layer, the thumbnail-only slicing and the canvas
    /// ids are properties of the kind, checked at intake.
    MiniCpmV,
    /// The same MiniCPM-V tower under a `minicpmv4_6` wrapper over a dense
    /// qwen3.5 trunk. Its own kind because the trunk is driven differently:
    /// the 4.6 reference gives every prompt token, image rows included, its
    /// plain sequential position, where 4.7 places them on a canvas. Sharing
    /// one persisted string would let a build that only knows 4.7 run a 4.6
    /// install with the wrong positions instead of refusing it.
    MiniCpmV46,
    /// The Pixtral tower (Pixtral-12B, `docs/PIXTRAL_VISION_PHASE0.md`): a
    /// bias-free patch conv, an RMSNorm before the first block, RMSNorm
    /// blocks with 2-D rope and a gated SiLU MLP, bidirectional attention over
    /// the whole image, then a two-layer GELU projector. No class token, no
    /// position table, variable image size.
    ///
    /// Field meanings: `depth` is 24, `spatial_merge_size` is 1,
    /// `temporal_patch_size` is 1, `num_position_embeddings` is 0,
    /// `out_hidden_size` is the trunk width. `vision_start_token_id` is
    /// `[IMG_BREAK]` and `vision_end_token_id` is `[IMG_END]`: Pixtral puts a
    /// break between patch rows and an end after the last, and the prompt
    /// builders read the two ids from here. `image_token_id` is `[IMG]`.
    /// The rope theta (10000) and epsilon (1e-5) are properties of the kind.
    Pixtral,
    /// The SigLIP-so400m tower DeepSeek-VL2 carries
    /// (`docs/DEEPSEEK_VL2_VISION_PHASE0.md`): LayerNorm blocks with a fused
    /// qkv and a tanh-GELU MLP, 729 learned absolute positions and no class
    /// row, a final LayerNorm, then a 2x2 unfold projector and two linears.
    ///
    /// Field meanings: `depth` is 27, `patch_size` is 14 (a 384 px tile reads
    /// 27 x 27 patches, the 6 trailing pixels never reach the conv),
    /// `spatial_merge_size` is the projector's unfold factor (2),
    /// `num_position_embeddings` is 729, `out_hidden_size` is the trunk width,
    /// `temporal_patch_size` is 1. The start and end ids are 0: the image run
    /// is a bare block of `image_token_id` positions.
    SigLip,
    /// The DeepSeek-OCR encoder (`docs/DEEPSEEK_OCR_VISION_PHASE0.md`): a
    /// SAM-ViT-B (768 wide, window and global attention with decomposed
    /// relative positions, a conv neck and two stride-2 convs) whose 16 x 16
    /// output is the patch embedding of a CLIP-L, the two concatenated into
    /// a linear projector.
    ///
    /// Field meanings describe the STREAMED half, the CLIP-L: `depth` is 24,
    /// `hidden_size` 1024, `num_heads` 16, `intermediate_size` 4096,
    /// `num_position_embeddings` 257 (class row included). `patch_size` is
    /// the SAM patch (16) and `spatial_merge_size` the processor's
    /// `downsample_ratio` (4: a 1024 px view is 64 patches wide, 16 after the
    /// two stride-2 convs and the unused factor). `out_hidden_size` is the
    /// trunk width. The SAM geometry (12 blocks, 768, 12 heads, 14-wide
    /// windows, global blocks 2, 5, 8, 11) is a property of the kind, checked
    /// at intake. The start and end ids are 0: the image run is a bare block
    /// of `image_token_id`, and the newline and separator rows are learned
    /// embeddings written into it.
    DeepseekOcr,
    /// The SigLIP-so400m tower LLaVA-OneVision carries
    /// (`docs/LLAVA_ONEVISION_VISION_PHASE0.md`): the DeepSeek-VL2 tower's
    /// blocks (the feature layer is the LAST block, 26 of them), no final
    /// norm and no unfold, then a two-linear projector applied to every
    /// patch row. The anyres tiling and the `image_newline` packing are the
    /// front end's.
    ///
    /// Field meanings: `depth` is 26, `patch_size` 14, `spatial_merge_size`
    /// 1 (no merge), `num_position_embeddings` 729, `out_hidden_size` the
    /// trunk width, `image_token_id` the bare `<image>` marker. The start and
    /// end ids are 0.
    SigLipOv,
    /// The Inkling 2 Mini tower (`docs/INKLING2_VISION_PHASE0.md`): a
    /// CLIP-style ViT with a class row, LayerNorm blocks with separate biased
    /// q/k/v, per-branch layer scale, an exact-GELU MLP, a learned 32x32
    /// position table resampled bilinearly with border clamping, 2-D rope
    /// (theta 10000, `[w | h]`, 1-indexed, class row at `(0, 0)`), full
    /// attention within one image, and a bias-free two-linear GELU merger
    /// over each 2x2 patch block. No resize: images are padded to 40 px.
    ///
    /// Field meanings: `depth` 23, `patch_size` 20, `spatial_merge_size` 2
    /// (one trunk token per 40 px tile), `temporal_patch_size` 1 (the
    /// checkpoint's `temporal_patch_size: 2` is unused for still images: the
    /// patch embedding has no temporal axis), `num_position_embeddings`
    /// 1024 (the 32x32 table, the class row is separate), `out_hidden_size`
    /// the trunk width. `vision_start_token_id` is `<|content_image|>`, which
    /// the template renders right before the placeholder; the end id is 0
    /// (no image end token). The rope theta, the layer-norm epsilon (1e-5)
    /// and the cap of 4,096 tiles are properties of the kind.
    Inkling2,
    /// The Qwen2-VL tower, the pre-2.5 sibling of [`VisionTowerKind::Qwen25Vl`]
    /// (`docs/QWEN2VL_VISION_PHASE0.md`): the same conv patch embed, the same
    /// 2-D rope with no absolute position table, and the same fused-qkv
    /// attention with biases -- but LayerNorm blocks (weight AND bias, eps
    /// 1e-6) instead of RMSNorm, a plain two-layer GELU MLP (`mlp.fc1` /
    /// `mlp.fc2`) instead of the gated SiLU one, FULL attention on every
    /// block (the reference has no window machinery at all), and a two-layer
    /// merger whose `ln_q` is a LayerNorm. The checkpoint's `mlp_ratio` width
    /// relation, the layer-norm epsilon and the block MLP's activation (the
    /// reference runs the fast sigmoid-GELU approximation) are properties of
    /// the kind, checked at intake rather than stored, which keeps this
    /// struct float-free.
    ///
    /// Field meanings: `hidden_size` is `vision_config.embed_dim` (the
    /// tower's own residual width), `out_hidden_size` is
    /// `vision_config.hidden_size` (the trunk width the merger writes into),
    /// `intermediate_size` is `embed_dim * mlp_ratio`, and
    /// `num_position_embeddings` is zero. The start/end/image/video ids are
    /// the config's, all four of which the 2B checkpoint declares at the
    /// root.
    Qwen2Vl,
    /// The InternViT tower the InternVL wrappers carry
    /// (`docs/INTERNVL_VISION_PHASE0.md`): a conv patch embed, a class row,
    /// a learned position table (`(image_size / patch_size)^2 + 1` rows)
    /// bicubically interpolated to whatever grid a tile needs, LayerNorm
    /// blocks with attention biases and a per-block layer scale
    /// (`ls1`/`ls2`, checkpoint tensors rather than constants), no rope, no
    /// mask, and no final norm (the MLX conversions carry none; verified
    /// against the published indexes). The projector is a LayerNorm, a
    /// Linear, a GELU and a Linear over the pixel-shuffled rows.
    ///
    /// Field meanings: `depth` is 24, `spatial_merge_size` is the pixel
    /// shuffle's factor (2, the square root of `1 / downsample_ratio^2`),
    /// `temporal_patch_size` is 1, `num_position_embeddings` counts the
    /// class row (1025 at 448/14), `out_hidden_size` is the trunk width.
    /// `image_token_id` is `<IMG_CONTEXT>` and the start and end ids are
    /// `<img>` / `</img>`, all three resolved from the checkpoint's own
    /// tokenizer rather than constants, because two published vocabularies
    /// spell them differently. The layer-norm epsilon (1e-6), the exact GELU,
    /// the ImageNet normalization constants and the 448 px tile edge are
    /// properties of the kind, checked at intake rather than stored, which
    /// keeps this struct float-free.
    InternViT,
    /// The variable-size SigLIP tower the Idefics3 and SmolVLM wrappers carry
    /// (`docs/IDEFICS3_VISION_PHASE0.md`; SmolVLM is an Idefics3 subclass and
    /// imports its tower and connector verbatim). A conv patch embed with NO
    /// class row, a learned absolute position table of
    /// `(image_size / patch_size)^2` rows whose LOOKUP INDEX is rescaled to a
    /// tile's own grid (fractional coordinates bucketed against the native
    /// grid's boundaries -- the NaViT-derived position rule; the table itself
    /// is never interpolated), LayerNorm blocks with attention biases, a tanh
    /// GELU MLP, and a post-encoder LayerNorm over the LAST block's rows.
    /// The connector is a pixel shuffle plus one bias-free Linear.
    ///
    /// Field meanings: `spatial_merge_size` is the pixel shuffle's factor
    /// (the config's `scale_factor`, which is 2 on Idefics3-8B and 3 and 4 on
    /// the published SmolVLM builds -- read per checkpoint, never assumed),
    /// `temporal_patch_size` is 1, `num_position_embeddings` is
    /// `(image_size / patch_size)^2` with no class row, and
    /// `out_hidden_size` is the trunk width. `image_token_id` is the config's
    /// `<image>` id; the `<fake_token_around_image>`, `<global-img>` and
    /// `<row_X_col_Y>` separator ids are tokenizer-resolved at attach time
    /// (on Idefics3-8B the row tags tokenize as BPE pieces; the published
    /// tokenizer carries no single tokens for them), so the start and end
    /// ids are 0. The layer-norm epsilon (1e-6), the tanh GELU and the
    /// 0.5/0.5 normalization pair are properties of the kind, checked at
    /// intake rather than stored, which keeps this struct float-free.
    SigLipNaViT,
    /// `gemma4_unified`'s encoder-free embedder: LayerNorm, linear,
    /// LayerNorm, a 2-D position table and LayerNorm over 48 px model
    /// patches, then the no-scale RMSNorm and `embed_vision` projector
    /// (`docs/GEMMA4_UNIFIED_VISION_PHASE0.md`). `depth` is 1 (one embedder
    /// stage in one blob, no encoder), `hidden_size` is `mm_embed_dim`,
    /// `spatial_merge_size` the pooling kernel, `num_position_embeddings`
    /// is `mm_posemb_size`, and `intermediate_size` and `num_heads` are 0.
    /// The trunk side (span prefill, image-id expansion) is Gemma 4's.
    Gemma4Unified,
    /// LLaVA-NeXT (LLaVA 1.6, `docs/LLAVA_NEXT_VISION_PHASE0.md`): the same
    /// CLIP weights and projector as [`VisionTowerKind::Clip`] plus a learned
    /// `image_newline`, run once per anyres tile (a squashed base and a 336 px
    /// grid) and packed into one run. A kind of its own so a 1.6 tower can
    /// never be driven as 1.5: both have patch 14 and 577 position rows, so
    /// nothing else in the config tells them apart.
    ///
    /// Field meanings are [`VisionTowerKind::Clip`]'s.
    ClipNext,
    /// Mage-ViT, the `mage_vl` tower, still images only
    /// (`docs/MAGE_VL_VISION_PHASE0.md`): the Qwen2-VL block layout with a
    /// LayerNorm before block 0, exact GELU everywhere, a 4:6:6 `(t, h, w)`
    /// rope with an interleaved rotation, one frame per patch, and a trunk
    /// that is plain `qwen3` with 1-D positions (no mRoPE).
    ///
    /// `hidden_size` is the tower width, `out_hidden_size` the trunk width,
    /// `num_position_embeddings` is zero. The 1e-6 epsilon and the 10,000
    /// rope base are properties of the kind, checked at intake.
    MageVit,
}

impl VisionTowerKind {
    /// Whether the trunk takes this tower's rows through Gemma 4's image
    /// span prefill and `boi` / `eoi` prompt layout.
    pub fn is_gemma4_trunk(self) -> bool {
        matches!(
            self,
            VisionTowerKind::Gemma4 | VisionTowerKind::Gemma4Unified
        )
    }

    /// Whether the tower is the MiniCPM-V one (both wrapper generations run
    /// the same weights layout, preprocessing and Metal path).
    pub fn is_minicpm_v(self) -> bool {
        matches!(
            self,
            VisionTowerKind::MiniCpmV | VisionTowerKind::MiniCpmV46
        )
    }

    /// The persisted spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            VisionTowerKind::QwenSiglip => "qwen_siglip",
            VisionTowerKind::Gemma4 => "gemma4",
            VisionTowerKind::Gemma4Unified => "gemma4_unified",
            VisionTowerKind::Qwen25Vl => "qwen25_vl",
            VisionTowerKind::Qwen2Vl => "qwen2_vl",
            VisionTowerKind::Lfm3Vl => "lfm3_vl",
            VisionTowerKind::Clip => "clip",
            VisionTowerKind::ClipNext => "clip_next",
            VisionTowerKind::MuseGlimmer => "muse_glimmer",
            VisionTowerKind::MiniCpmV => "minicpm_v",
            VisionTowerKind::MiniCpmV46 => "minicpm_v46",
            VisionTowerKind::Pixtral => "pixtral",
            VisionTowerKind::SigLip => "siglip",
            VisionTowerKind::DeepseekOcr => "deepseek_ocr",
            VisionTowerKind::SigLipOv => "siglip_ov",
            VisionTowerKind::Inkling2 => "inkling2",
            VisionTowerKind::InternViT => "internvit",
            VisionTowerKind::SigLipNaViT => "siglip_navit",
            VisionTowerKind::MageVit => "mage_vit",
        }
    }

    /// Parse a persisted spelling. `None` for anything unknown, which a
    /// loader must refuse rather than map onto a tower it has.
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "qwen_siglip" => Some(VisionTowerKind::QwenSiglip),
            "gemma4" => Some(VisionTowerKind::Gemma4),
            "gemma4_unified" => Some(VisionTowerKind::Gemma4Unified),
            "qwen25_vl" => Some(VisionTowerKind::Qwen25Vl),
            "qwen2_vl" => Some(VisionTowerKind::Qwen2Vl),
            "lfm3_vl" => Some(VisionTowerKind::Lfm3Vl),
            "clip" => Some(VisionTowerKind::Clip),
            "clip_next" => Some(VisionTowerKind::ClipNext),
            "muse_glimmer" => Some(VisionTowerKind::MuseGlimmer),
            "minicpm_v" => Some(VisionTowerKind::MiniCpmV),
            "minicpm_v46" => Some(VisionTowerKind::MiniCpmV46),
            "pixtral" => Some(VisionTowerKind::Pixtral),
            "siglip" => Some(VisionTowerKind::SigLip),
            "deepseek_ocr" => Some(VisionTowerKind::DeepseekOcr),
            "siglip_ov" => Some(VisionTowerKind::SigLipOv),
            "inkling2" => Some(VisionTowerKind::Inkling2),
            "internvit" => Some(VisionTowerKind::InternViT),
            "siglip_navit" => Some(VisionTowerKind::SigLipNaViT),
            "mage_vit" => Some(VisionTowerKind::MageVit),
            _ => None,
        }
    }
}

/// Maximum supported number of retained vision deepstack merger outputs.
///
/// Published Qwen3-VL checkpoints use three. Each output is copied into host
/// prompt storage and a Metal buffer, so this is also a request-time memory
/// amplification bound at the untrusted-model boundary.
pub const MAX_VISION_DEEPSTACK_MERGERS: usize = 3;

impl VisionConfig {
    /// No vision tower, for every architecture that declares none.
    pub const NONE: VisionConfig = VisionConfig {
        depth: 0,
        hidden_size: 0,
        intermediate_size: 0,
        num_heads: 0,
        patch_size: 0,
        temporal_patch_size: 0,
        in_channels: 0,
        spatial_merge_size: 0,
        num_position_embeddings: 0,
        out_hidden_size: 0,
        mrope_section: [0, 0, 0],
        deepstack_visual_indexes: Vec::new(),
        vision_start_token_id: 0,
        vision_end_token_id: 0,
        image_token_id: 0,
        video_token_id: 0,
        tower: VisionTowerKind::QwenSiglip,
        use_ij_pos_encoding: false,
    };

    /// Whether this install carries a tower at all. Every vision-conditional
    /// path keys on this rather than on the family, because the family says
    /// which ARCHITECTURE a checkpoint is and this says whether the publisher
    /// shipped the tower with it -- `mlx-community`'s conversions have
    /// dropped a component before (`mtp.*`), so the two questions are
    /// genuinely different.
    pub fn is_active(&self) -> bool {
        self.depth > 0
    }

    /// Per-head attention width. Derived, never stored: the checkpoint's
    /// `vision_config` declares no `head_dim`, so storing one would be this
    /// port inventing a third source for a value with two.
    pub fn head_dim(&self) -> i64 {
        if self.num_heads == 0 {
            0
        } else {
            self.hidden_size / self.num_heads
        }
    }

    /// Patches per merged output token (`spatial_merge_size ^ 2`).
    pub fn patches_per_token(&self) -> i64 {
        self.spatial_merge_size * self.spatial_merge_size
    }

    /// The merger's input width: `patches_per_token` patch rows concatenated.
    pub fn merger_input_dim(&self) -> i64 {
        self.patches_per_token() * self.hidden_size
    }
}

/// DeepSeek-V4 compressed-attention dimensions. Zeroed for architectures
/// without CSA/HCA layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompressedAttentionConfig {
    /// Rank for Q LoRA projection.
    pub q_lora_rank: i64,
    /// Rank for Out LoRA projection.
    pub o_lora_rank: i64,
    /// Output projection groups.
    pub o_groups: i64,
    /// RoPE head dimension.
    pub rope_head_dim: i64,
    /// Index attention head count.
    pub index_n_heads: i64,
    /// Index key/value head count. `qwen4_exp`'s `indexer_kv_heads`; 0 for
    /// DeepSeek-V4-Flash, whose indexer declares no separate KV head count.
    pub index_kv_heads: i64,
    /// Index head dimension.
    pub index_head_dim: i64,
    /// Index top-k selection count, in the unit the architecture selects in:
    /// TOKENS for DeepSeek-V4-Flash, BLOCKS for `qwen4_exp` (which derives it
    /// as `index_budget / csa_compress_rate`).
    pub index_top_k: i64,
    /// Context length below which the indexer selects nothing and attention is
    /// exactly causal. `qwen4_exp`'s `indexer_budget`; 0 where no such
    /// threshold exists. Read it through [`Self::sparse_below`].
    pub index_budget: i64,
    /// Compression rate for Compressed Sparse Attention (CSA). Also
    /// `qwen4_exp`'s `indexer_compress_ratio`, which is the same quantity:
    /// how many tokens pool into one selectable block.
    pub csa_compress_rate: i64,
    /// Compression rate for Heavily Compressed Attention (HCA).
    pub hca_compress_rate: i64,
    /// RoPE theta scaling base for compressed layers.
    pub compress_rope_theta: f64,
    /// RoPE scaling factor.
    pub rope_scaling_factor: f64,
    /// Original maximum sequence length for RoPE scaling.
    pub rope_scaling_original_max: i64,
    /// Beta fast parameter for YaRN RoPE scaling.
    pub rope_scaling_beta_fast: f64,
    /// Beta slow parameter for YaRN RoPE scaling.
    pub rope_scaling_beta_slow: f64,
}

impl CompressedAttentionConfig {
    /// Empty compressed attention configuration.
    pub const NONE: CompressedAttentionConfig = CompressedAttentionConfig {
        q_lora_rank: 0,
        o_lora_rank: 0,
        o_groups: 0,
        rope_head_dim: 0,
        index_n_heads: 0,
        index_kv_heads: 0,
        index_head_dim: 0,
        index_top_k: 0,
        index_budget: 0,
        csa_compress_rate: 0,
        hca_compress_rate: 0,
        compress_rope_theta: 0.0,
        rope_scaling_factor: 0.0,
        rope_scaling_original_max: 0,
        rope_scaling_beta_fast: 0.0,
        rope_scaling_beta_slow: 0.0,
    };

    /// The context length below which a query-sparse indexer selects nothing,
    /// so attention is exactly the plain causal case. 0 when the architecture
    /// declares no indexer.
    ///
    /// `qwen4_exp`'s indexer returns early at `kv_len <= indexer_budget`, which
    /// is what let this engine serve short contexts EXACTLY before it had the
    /// selector (and refuse longer ones); since 2026-09-05 the selector runs
    /// above it, and below it the same early return keeps attention dense.
    pub fn sparse_below(&self) -> i64 {
        self.index_budget
    }
}

/// DeepSeek V2 multi-head latent attention (MLA) dimensions, read off the
/// checkpoint (`docs/DEEPSEEK2_PHASE0.md`). Zeroed for architectures
/// without MLA layers, which is every family here except `deepseek2`.
///
/// A grouped struct with a `NONE`, for [`LinearAttentionConfig`]'s reason:
/// the values are meaningless apart, and one `NONE` per `ArchConfig`
/// literal is less to get wrong than five zeros in each.
///
/// **THIS IS NOT [`CompressedAttentionConfig`]**, which is DeepSeek V4's
/// block-sparse compressed attention with a query-side indexer. MLA has no
/// indexer and no compression of the token axis: it compresses the
/// per-token KV ROW itself into a low-rank latent (`kv_lora_rank`) plus a
/// small rope-carried key (`rope_head_dim`), and its layers are mask 5 --
/// distinct from mask 3 (CSA) and 4 (HCA) precisely so the two DeepSeek
/// mechanisms cannot be confused by a reader or by a gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlaConfig {
    /// The latent rank every head's key/value compresses into, and the
    /// per-token cache width that buys the memory result.
    pub kv_lora_rank: i64,
    /// The query low-rank. 0 on the lite variants (V2-Lite, Coder-V2-Lite),
    /// which project q straight to `num_heads * (nope + rope)`; nonzero on
    /// full V2/V3 and their descendants, which this port does not run yet.
    pub q_lora_rank: i64,
    /// Per-head nope (non-rotated) query/key width, `qk_nope_head_dim`.
    pub nope_head_dim: i64,
    /// Per-head rope-carried width, `qk_rope_head_dim`. Also the rope
    /// dimension count, and the tail of the q head: rope applies to the
    /// LAST `rope_head_dim` dims of each `nope + rope` head.
    pub rope_head_dim: i64,
    /// Per-head value width, `v_head_dim`: what the v-combine projection
    /// produces per head and what the output projection consumes.
    pub v_head_dim: i64,
}

impl MlaConfig {
    /// Empty MLA configuration, for every architecture without MLA layers.
    pub const NONE: MlaConfig = MlaConfig {
        kv_lora_rank: 0,
        q_lora_rank: 0,
        nope_head_dim: 0,
        rope_head_dim: 0,
        v_head_dim: 0,
    };

    /// Whether this architecture carries MLA layers.
    pub fn is_active(&self) -> bool {
        self.kv_lora_rank > 0
    }

    /// The full per-head q/k width: nope + rope. This is what the q
    /// projection emits per head and what `attention.key_length` reports.
    pub fn key_head_dim(&self) -> i64 {
        self.nope_head_dim + self.rope_head_dim
    }

    /// The compressed cache row: `[c (kv_lora_rank) ; k_pe
    /// (rope_head_dim)]`, in elements. The absorbed form's entire per-token
    /// state; V is read as the row's first `kv_lora_rank` halves.
    pub fn cache_row_dim(&self) -> i64 {
        self.kv_lora_rank + self.rope_head_dim
    }
}

/// Wide-residual dimensions. Zeroed for architectures with a plain
/// single-stream residual, which is every family here except DeepSeek-V4-Flash
/// and `qwen4_exp`.
///
/// **TWO MECHANISMS SHARE THIS STRUCT AND ONLY `mult` MEANS THE SAME THING IN
/// BOTH.** `mult` is the number of residual streams the hidden state is tiled
/// into, so the stream is `mult * hidden_size` wide for the whole stack. How
/// those streams are MIXED differs: DeepSeek's mHC is Sinkhorn-normalised
/// (`sinkhorn_iters`, `eps`), while `qwen4_exp`'s gated residual is a low-rank
/// silu/sigmoid mix through `lowrank`. A field one mechanism does not use is
/// zero there.
///
/// Which mixing math runs is decided by [`super::family::ModelFamily`] and
/// never by sniffing which fields are non-zero, following `crates/runtime`
/// Gotcha 3. A discriminant field here would be a second, staler copy of a
/// question the family already answers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HyperConnectionConfig {
    /// Number of residual streams. The stream is `mult * hidden_size` wide.
    pub mult: i64,
    /// Number of Sinkhorn iterations. DeepSeek mHC only; 0 for `qwen4_exp`.
    pub sinkhorn_iters: i64,
    /// Epsilon value for Sinkhorn normalization. DeepSeek mHC only.
    pub eps: f64,
    /// Rank of the stream-mixing bottleneck (`hc_lowrank`). `qwen4_exp` only;
    /// 0 for DeepSeek mHC, whose mix carries no bottleneck.
    pub lowrank: i64,
}

impl HyperConnectionConfig {
    /// Empty hyper connection configuration.
    pub const NONE: HyperConnectionConfig = HyperConnectionConfig {
        mult: 0,
        sinkhorn_iters: 0,
        eps: 0.0,
        lowrank: 0,
    };

    /// True when the residual is more than one stream wide.
    pub fn is_active(&self) -> bool {
        self.mult > 1
    }
}

/// The hashed n-gram per-layer-embedding (PLE) table, or [`PleConfig::NONE`].
///
/// A grouped struct with a `NONE`, for [`LinearAttentionConfig`]'s reason: the
/// values are meaningless apart, and one `NONE` per `ArchConfig` literal is
/// less to get wrong than nine zeros in each.
///
/// **EVERY FIELD IS A SHAPE SCALAR, AND THE TABLE'S OWN CONTENTS ARE NOT HERE.**
/// The per-head prime vocabulary sizes, their offsets and the hash multipliers
/// are int64 BUFFERS in the checkpoint (`layer_multipliers`,
/// `ngram_heads_vocab_sizes`, `ngram_heads_offsets`), so a flow reads them from
/// the resident index rather than recomputing them. `seed` and
/// `ngram_vocab_size_base` are kept because they are what the reference
/// recomputes those buffers FROM when a checkpoint omits them, which makes them
/// a cross-check on the buffers rather than a second source of truth.
///
/// Integers only, deliberately: `arch_validation` compares manifest floats with
/// `!=` against a parser accurate to ~1 ULP, so a non-binary-fraction float here
/// could not round-trip (AGENTS.md Gotcha 24).
#[derive(Debug, Clone, PartialEq)]
pub struct PleConfig {
    /// Longest n-gram hashed. 3 means bigram and trigram heads.
    pub ngram_size: i64,
    /// Hash heads per n-gram order. Total heads is
    /// `(ngram_size - 1) * heads_per_ngram`.
    pub heads_per_ngram: i64,
    /// Each head's vocabulary is the nth prime after this value, so the heads
    /// are near this size and no two are equal.
    pub ngram_vocab_size_base: i64,
    /// The concatenated row count is padded up to a multiple of this.
    pub make_divisible_by: i64,
    /// How many shards the padded table is split into.
    pub split_ngram_parts: i64,
    /// Width of one embedding row set, split evenly across the hash heads.
    pub ple_embed_dim: i64,
    /// Depthwise convolution kernel size over the gated output.
    pub conv_kernel_size: i64,
    /// ONE-BASED layer ids carrying a PLE block, exactly as the checkpoint
    /// spells them. `[2]` means layer INDEX 1. Kept in the checkpoint's own
    /// convention so a reader comparing against `config.json` sees the same
    /// number, with the conversion done once at the call site.
    pub layer_ids: Vec<i64>,
    /// Seed the hash multipliers derive from when the checkpoint omits them.
    pub seed: i64,
    /// PLE's n-gram context resets at EOS boundaries and pads the start of
    /// a sequence with EOS (`docs/QWEN4_PHASE0.md` item 4). This is
    /// `text_config.eos_token_id`, a SCALAR distinct from
    /// `generation_config.json`'s two-entry stop list -- a decode flow
    /// needs this at `open()`, before any tokenizer is in scope (`crates/runtime`
    /// does not depend on `crates/tokenizer`), so it is read once from the
    /// checkpoint's own config at parse time rather than threaded in from a
    /// caller. The reference's own `validate_architecture` refuses PLE with
    /// no EOS set, which is why this has no meaningful default: `0` here
    /// means "not read from the checkpoint" and a PLE-active config must
    /// override it.
    pub eos_token_id: i64,
}

impl PleConfig {
    /// No PLE table, which is every architecture here except `qwen4_exp`.
    pub const NONE: PleConfig = PleConfig {
        ngram_size: 0,
        heads_per_ngram: 0,
        ngram_vocab_size_base: 0,
        make_divisible_by: 0,
        split_ngram_parts: 0,
        ple_embed_dim: 0,
        conv_kernel_size: 0,
        layer_ids: Vec::new(),
        seed: 0,
        eos_token_id: 0,
    };

    /// True when this install carries an n-gram table.
    pub fn is_active(&self) -> bool {
        self.ngram_size > 0 && !self.layer_ids.is_empty()
    }

    /// Total hash heads: one table per head, each its own prime.
    pub fn ngram_heads(&self) -> i64 {
        (self.ngram_size - 1).max(0) * self.heads_per_ngram
    }

    /// Width of one head's row. The reference divides `ple_embed_dim` by the
    /// head count, so a config whose heads do not divide it evenly is refused
    /// at parse rather than silently truncated here.
    pub fn head_dim(&self) -> i64 {
        let heads = self.ngram_heads();
        if heads == 0 {
            return 0;
        }
        self.ple_embed_dim / heads
    }

    /// ZERO-BASED layer indices, which is what a decode flow loops over.
    /// `layer_ids` is one-based because the checkpoint spells it that way.
    pub fn layer_indices(&self) -> Vec<i64> {
        self.layer_ids.iter().map(|id| id - 1).collect()
    }
}

/// `mistral_large5`'s per-layer FFN kind: no FFN block at all.
pub const ML5_FFN_NONE: u8 = 0;
/// `mistral_large5`'s per-layer FFN kind: one dense clamped-ReLU2 FFN.
pub const ML5_FFN_DENSE: u8 = 1;
/// `mistral_large5`'s per-layer FFN kind: the shortcut latent MoE.
pub const ML5_FFN_MOE: u8 = 2;

/// The `mistral_large5` (Mistral 5 / NemoChonk) family extension, or
/// [`Mistral5Config::NONE`].
///
/// A grouped struct with a `NONE` for [`PleConfig`]'s reason. Every field is
/// a SHAPE or a constant of the layer graph that no shared `ArchConfig` field
/// carries. Behaviours the flow hardcodes (sigmoid routing, bias in score
/// space, renormalised top-k, NoPE, Mamba2-order gated norm) are refused at
/// parse when a checkpoint differs, not stored, so there is nothing here for
/// a flow to forget to read.
///
/// The two floats are short decimals (0.1 and 16.0). `arch_validation`
/// compares them with `!=` after a serde_json round trip, which holds for a
/// decimal of few digits; a test beside the baseline pins both.
#[derive(Debug, Clone, PartialEq)]
pub struct Mistral5Config {
    /// One entry per layer: [`ML5_FFN_NONE`], [`ML5_FFN_DENSE`] or
    /// [`ML5_FFN_MOE`]. Empty for every other family. A second per-layer
    /// array beside `full_attention_layer_mask` because the FFN kind does not
    /// follow the mixer kind here: GDP layers carry all three.
    pub ffn_layer_kinds: Vec<u8>,
    /// Width of the dense clamped-ReLU2 FFN (`intermediate_size`, 12288).
    /// Separate from `ArchConfig::intermediate_size`, which is the SHARED
    /// expert's width (4096) on this family as on every other.
    pub dense_intermediate_size: i64,
    /// Wide-residual stream count (`num_residual_streams`, 3).
    pub num_residual_streams: i64,
    /// Retention floor of a wide-residual write (`wide_residual_max_forget`,
    /// 0.1): `retention = 1 - max_forget * sigmoid(-retention_logit)`.
    pub wide_residual_max_forget: f64,
    /// Householder steps per token in a gated-DeltaProduct layer
    /// (`linear_num_householder`, 3). One step is exactly gated DeltaNet.
    pub num_householder: i64,
    /// Width of the latent space the routed experts run in
    /// (`moe_latent_size`, 768). `routed_expert_down_proj` maps hidden to it
    /// and `routed_expert_up_proj` maps it back.
    pub moe_latent_size: i64,
    /// `c * tanh(x / c)` before the squared ReLU
    /// (`activation_tanh_clamp_scale`, 16.0).
    pub activation_clamp: f64,
    /// DSA lightning-indexer query heads (`index_n_heads`, 4).
    pub index_n_heads: i64,
    /// DSA lightning-indexer head width (`index_head_dim`, 128).
    pub index_head_dim: i64,
    /// Positions a full-attention layer attends to once the context is
    /// longer (`index_topk`, 2048). At or below it, attention is dense.
    pub index_top_k: i64,
}

impl Mistral5Config {
    /// Not a `mistral_large5` install, which is every other family.
    pub const NONE: Mistral5Config = Mistral5Config {
        ffn_layer_kinds: Vec::new(),
        dense_intermediate_size: 0,
        num_residual_streams: 0,
        wide_residual_max_forget: 0.0,
        num_householder: 0,
        moe_latent_size: 0,
        activation_clamp: 0.0,
        index_n_heads: 0,
        index_head_dim: 0,
        index_top_k: 0,
    };

    /// True when this install is a `mistral_large5` one.
    pub fn is_active(&self) -> bool {
        !self.ffn_layer_kinds.is_empty()
    }
}

/// Mamba-2 geometry of a `nemotron_h` install, or [`Mamba2Config::NONE`].
///
/// SHAPES only. Behaviours the flow hardcodes (gate before the group norm,
/// conv bias, no projection bias, unclipped time steps) are refused at parse
/// when a checkpoint differs, as [`Mistral5Config`] does.
#[derive(Debug, Clone, PartialEq)]
pub struct Mamba2Config {
    /// State-space heads (`mamba_num_heads`, 64).
    pub num_heads: i64,
    /// Channels per head (`mamba_head_dim`, 64).
    pub head_dim: i64,
    /// States per channel (`ssm_state_size`, 128).
    pub state_size: i64,
    /// Groups that share one B and C row (`n_groups`, 8). Also the group
    /// count of the norm before `out_proj`.
    pub num_groups: i64,
    /// Causal depthwise conv taps (`conv_kernel`, 4).
    pub conv_kernel_size: i64,
}

impl Mamba2Config {
    /// No Mamba-2 layers, which is every other family.
    pub const NONE: Mamba2Config = Mamba2Config {
        num_heads: 0,
        head_dim: 0,
        state_size: 0,
        num_groups: 0,
        conv_kernel_size: 0,
    };

    /// True when this install carries Mamba-2 layers.
    pub fn is_active(&self) -> bool {
        self.num_heads > 0
    }

    /// Channels the state-space step runs on (`num_heads * head_dim`).
    pub fn inner_size(&self) -> i64 {
        self.num_heads.saturating_mul(self.head_dim)
    }

    /// Channels of the depthwise conv: X, then a B and a C row per group.
    pub fn conv_channels(&self) -> i64 {
        let bc = self.num_groups.saturating_mul(self.state_size);
        self.inner_size().saturating_add(bc.saturating_mul(2))
    }

    /// Rows of `in_proj`: the gate, the conv input, one time step per head.
    pub fn in_proj_rows(&self) -> i64 {
        self.inner_size()
            .saturating_add(self.conv_channels())
            .saturating_add(self.num_heads)
    }
}
