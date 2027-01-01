//! Quantization dtypes, GGUF block type tags, and MoE expert blob layout
//! resolution for real forward execution.

use crate::real_forward_types::RealForwardError;

/// Every GGUF block dtype tag the resident index can carry. Mirrors
/// `turbospark_repack::resident_writer`'s list, which is the writer-side home;
/// this crate must not depend on repack, so the two are held equal by
/// `crates/runtime/tests/gguf_install_refused.rs` exercising a real written
/// install rather than by an import.
///
/// IT HAD FALLEN ONE BEHIND THE WRITER AND THAT WEAKENED THE BACKSTOP: Q5_K
/// (13) landed in `resident_writer` in ROADMAP M2 and never arrived here, so
/// a resident tensor tagged 13 was not a "GGUF block dtype" as far as
/// `RealForwardRunner::open` was concerned. It did no harm while Q5_K was
/// executable -- the guard only fires on a type in this list and NOT in
/// [`EXECUTABLE_GGUF_DTYPES`] -- but the whole point of the guard is to
/// believe the bytes over the manifest, and a type missing here is one it
/// cannot see. Add to both lists when the writer gains a tag. It is spelled
/// out of the NAMED constants below rather than as bare literals for the same
/// reason: a literal list is what let one go missing.
pub(crate) const GGUF_BLOCK_DTYPES: [u8; 28] = [
    DTYPE_GGUF_Q8_0,
    DTYPE_GGUF_Q4_K,
    DTYPE_GGUF_Q6_K,
    DTYPE_GGUF_Q4_0,
    DTYPE_GGUF_IQ3_XXS,
    DTYPE_GGUF_IQ4_NL,
    DTYPE_GGUF_IQ4_XS,
    DTYPE_GGUF_Q5_K,
    DTYPE_GGUF_MXFP4,
    DTYPE_GGUF_Q2_K,
    DTYPE_GGUF_IQ2_XXS,
    DTYPE_GGUF_IQ2_XS,
    DTYPE_GGUF_IQ1_S,
    DTYPE_GGUF_IQ3_S,
    DTYPE_GGUF_IQ2_S,
    DTYPE_GGUF_IQ1_M,
    DTYPE_GGUF_Q3_K,
    DTYPE_GGUF_Q2_0,
    DTYPE_GGUF_Q5_0,
    DTYPE_GGUF_Q4_1,
    DTYPE_GGUF_Q5_1,
    DTYPE_GGUF_Q1_0,
    DTYPE_GGUF_TQ2_0,
    DTYPE_GGUF_TQ1_0,
    DTYPE_GGUF_NVFP4,
    DTYPE_GGUF_IQ1_XS,
    DTYPE_GGUF_IQ1_XXS,
    DTYPE_GGUF_IQ1_XXXS,
];
/// GGUF Q8_0: a resident GEMV, an embedding lookup, and a routed-expert
/// decode pair.
pub(crate) const DTYPE_GGUF_Q8_0: u8 = 6;
/// GGUF Q4_K: the same three, landed for Qwen 3.6's Q4_K_M.
pub(crate) const DTYPE_GGUF_Q4_K: u8 = 7;
/// GGUF Q6_K: a resident GEMV and nothing else, which is all any real file
/// asks for -- Qwen's Q4_K_M carries exactly one Q6_K tensor and it is
/// `output.weight`. An install that put Q6_K in an expert or the embedding
/// table would pass this gate and then fail at the dispatch site, by name.
pub(crate) const DTYPE_GGUF_Q6_K: u8 = 8;
/// GGUF Q4_0: a resident GEMV and an embedding lookup, no routed pair, on the
/// Q3_K footing. Tags 26 to 28 below are its legacy siblings; all four share
/// one kernel file (`dequant_legacy.metal`). Q4_0 held tag 9 as a parse-only
/// type before it had kernels, which is why it is not 26.
pub(crate) const DTYPE_GGUF_Q4_0: u8 = 9;
/// GGUF Q5_0, Q4_1 and Q5_1, mirroring `turbospark_repack`'s tags.
pub(crate) const DTYPE_GGUF_Q5_0: u8 = 26;
pub(crate) const DTYPE_GGUF_Q4_1: u8 = 27;
pub(crate) const DTYPE_GGUF_Q5_1: u8 = 28;
/// GGUF Q1_0: a resident GEMV and an embedding lookup (`dequant_ext.metal`),
/// no routed pair. Tag 29 mirrors the writer.
pub(crate) const DTYPE_GGUF_Q1_0: u8 = 29;
/// GGUF TQ2_0, TQ1_0 and NVFP4 (tags 30 to 32 mirror the writer): resident
/// GEMV and embedding lookup from `dequant_ext.metal`, no routed pair.
pub(crate) const DTYPE_GGUF_TQ2_0: u8 = 30;
pub(crate) const DTYPE_GGUF_TQ1_0: u8 = 31;
pub(crate) const DTYPE_GGUF_NVFP4: u8 = 32;
/// Unsloth fork IQ1_XS, IQ1_XXS, IQ1_XXXS (ggml ids 64 to 66; tags 33 to 35
/// mirror the writer): resident GEMV, embedding lookup and both routed phases.
pub(crate) const DTYPE_GGUF_IQ1_XS: u8 = 33;
pub(crate) const DTYPE_GGUF_IQ1_XXS: u8 = 34;
pub(crate) const DTYPE_GGUF_IQ1_XXXS: u8 = 35;
/// GGUF IQ3_XXS, IQ4_NL and IQ4_XS (ROADMAP Phase S). Each has a resident
/// GEMV; on the routed path IQ3_XXS and IQ4_XS have a phase 1 and IQ4_NL a
/// phase 2. IQ4_XS also has an embedding lookup for the Swift Qwen3.8 tier.
pub(crate) const DTYPE_GGUF_IQ3_XXS: u8 = 10;
pub(crate) const DTYPE_GGUF_IQ4_NL: u8 = 11;
pub(crate) const DTYPE_GGUF_IQ4_XS: u8 = 12;
/// GGUF Q5_K: a resident GEMV, plus an embedding lookup for Unsloth's UD mixes
/// (UD-IQ2_XXS keeps `token_embd` at Q5_K). Mixtral 8x7B's Q4_K_M carries Q5_K
/// on `attn_output` and its experts are Q4_K over Q6_K (ROADMAP Phase M2). No
/// routed-expert kernel.
pub(crate) const DTYPE_GGUF_Q5_K: u8 = 13;
/// GGUF MXFP4 (ROADMAP M5, `gpt-oss`). The NARROWEST footing of any type
/// here and the first with a routed pair but no resident GEMV: the only real
/// file carrying it puts MXFP4 in `ffn_{gate,up,down}_exps` and keeps
/// attention, `token_embd` and `output` at Q8_0. A tensor tagged MXFP4 in the
/// RESIDENT index is therefore something no walk has ever written, and it
/// fails at `encode_gemv_any` by name. The tag exists so this list and the
/// writer's stay structurally parallel.
pub(crate) const DTYPE_GGUF_MXFP4: u8 = 14;
pub(crate) const DTYPE_GGUF_Q2_K: u8 = 17;
pub(crate) const DTYPE_GGUF_IQ2_XXS: u8 = 18;
pub(crate) const DTYPE_GGUF_IQ2_XS: u8 = 19;
pub(crate) const DTYPE_GGUF_IQ1_S: u8 = 20;
pub(crate) const DTYPE_GGUF_IQ3_S: u8 = 21;
pub(crate) const DTYPE_GGUF_IQ2_S: u8 = 22;
pub(crate) const DTYPE_GGUF_IQ1_M: u8 = 23;
/// GGUF Q3_K (Dense Qwen2 roadmap item). A resident GEMV and an embedding
/// lookup, no routed pair, on the Q6_K footing: the pinned Qwen2.5 Q3_K_M
/// keeps every attention and FFN projection here, its embedding table at
/// Q4_K and its head at Q6_K. Tag 24 mirrors the writer, and for the same
/// displaced reason -- ggml's own Q3_K id is 11, which IQ4_NL took first.
pub(crate) const DTYPE_GGUF_Q3_K: u8 = 24;
/// GGUF Q2_0, used on all routed matrices by the experimental Swift Q2_0
/// tier and on routed down rows by its mixed-precision IQ2_XS tier.
/// The resident path has no reader, so this tag belongs in the all-block
/// guard above but not in [`EXECUTABLE_GGUF_DTYPES`].
pub(crate) const DTYPE_GGUF_Q2_0: u8 = 25;
/// The RAW (companion-less, unquantized) tag this port can read, and the only
/// one: every consumer of an unquantized resident tensor -- `norm_view`,
/// `read_bf16_host`, every kernel binding a `device const bfloat*` --
/// identifies it by BYTE SIZE and decodes it as BF16.
///
/// The writer also defines FP16 (2) and FP32 (3) tags, and for every TEXT
/// tensor nothing here reads either, which is why [`readable_resident_dtype`]
/// refuses them rather than letting them through to be misread. An F16 norm is
/// the dangerous case: it is the same width as BF16, so every length check
/// passes and the values come out wrong by up to 2^112. The repack side
/// narrows instead (`turbospark_repack`'s `narrow_raw_to_bf16`); this is the
/// backstop for a hand-made install, in the same relationship the GGUF dtype
/// gate has to `model_io::validate_quant`.
pub(crate) const DTYPE_RAW_BF16: u8 = 1;

/// FP16, readable for the VISION TOWER'S resident tensors alone (ROADMAP
/// M-V3). See [`readable_resident_dtype`] for why the exception is scoped by
/// NAME rather than granted outright.
pub(crate) const DTYPE_RAW_FP16: u8 = 2;

/// The prefix the tower's resident tensors carry, and the whole basis of the
/// FP16 exception. Written by `turbospark_repack`'s vision ingest; the two
/// spellings have to agree, and `the_vision_prefix_matches_the_writers`
/// asserts it rather than leaving it to a comment.
pub(crate) const VISION_PREFIX: &str = "vision.";

/// Whether a resident entry's dtype tag has a reader in this crate.
///
/// Listed rather than defaulted, for `encode_gemv_any`'s catch-all's reason:
/// a tag added to the writer and not here is refused at open with its number
/// in the message, where a permissive default would dispatch it as something
/// else.
///
/// **IT TAKES THE NAME BECAUSE THE ANSWER IS NOT A PROPERTY OF THE TAG ALONE**
/// (ROADMAP M-V3). The `qwen3_5` vision tower is FP16 end to end -- its Metal
/// kernels bind `half` where every other kernel in `crates/gpu` binds
/// `bfloat` -- so its resident tensors genuinely are tag 2 and narrowing them
/// to BF16 would cost three mantissa bits on the merger's two large matrices
/// to store a precision no consumer wants. But the hazard the blanket refusal
/// closes is real and unchanged for text: `norm_view` and `read_bf16_host` are
/// dtype-BLIND, resolving an unquantized tensor by byte width, so a tag-2
/// tensor either of them reaches is misread rather than rejected (AGENTS.md
/// Gotcha 45).
///
/// Scoping by prefix is what keeps both halves. Nothing under `vision.` is
/// reachable from any text-path helper -- the tower is read by
/// `crates/runtime/src/vision/` and by nothing else -- so the exception cannot
/// widen into the case it was written to prevent. Granting tag 2 outright
/// would reopen it for every family at once, and for a tensor whose reader is
/// dtype-blind that is not a narrower bug than the one being fixed, it is the
/// same one.
pub(crate) fn readable_resident_dtype(name: &str, dtype: u8) -> bool {
    if dtype == DTYPE_RAW_FP16 {
        return name.starts_with(VISION_PREFIX);
    }
    matches!(
        dtype,
        DTYPE_RAW_BF16
            | 4
            | 5
            | DTYPE_INT1_AFFINE
            | DTYPE_INT2_AFFINE
            | DTYPE_INT5_AFFINE
            | DTYPE_INT6_AFFINE
    ) || EXECUTABLE_GGUF_DTYPES.contains(&dtype)
}

/// 1-BIT AFFINE (ROADMAP's 1-bit entry), mirroring
/// `turbospark_repack::DTYPE_INT1_AFFINE`. Its number is 15 rather than
/// something beside the 4 and 5 of its affine siblings only because 6..=14
/// were taken by the GGUF tags first.
///
/// **It is NOT a GGUF block type and must never join [`GGUF_BLOCK_DTYPES`] or
/// [`EXECUTABLE_GGUF_DTYPES`].** Those two lists are about self-contained
/// blocks carrying their scale inline; a 1-bit affine tensor has the same
/// three planar regions an INT4 one has, and the guard at `open()` tests
/// membership of the first list before anything else, so a tag listed there
/// by accident would be refused as an unrunnable GGUF type.
pub(crate) const DTYPE_INT1_AFFINE: u8 = 15;

/// 2-BIT AFFINE (ROADMAP's ternary entry), mirroring
/// `turbospark_repack::DTYPE_INT2_AFFINE`. 16 for the tag above's reason: it
/// is the next free number after the GGUF block tags.
///
/// **It is NOT a GGUF block type either**, and the same warning applies. Note
/// what distinguishes it from the 1-bit tag at a dispatch: nothing but the
/// tag. All four affine widths share an entry shape of three planar regions,
/// so a 2-bit tensor read as 1-bit is a row of half the columns -- finite,
/// ordered, and wrong.
pub(crate) const DTYPE_INT2_AFFINE: u8 = 16;

/// MLX affine at 5 and 6 bits in the source's own packing, mirroring
/// `turbospark_repack::DTYPE_INT5_AFFINE` and `DTYPE_INT6_AFFINE`. Matrices
/// only: there is no embedding lookup at these widths.
pub(crate) const DTYPE_INT5_AFFINE: u8 = 37;
pub(crate) const DTYPE_INT6_AFFINE: u8 = 38;

/// The executable subset of [`GGUF_BLOCK_DTYPES`], and the resident-index
/// twin of `model_io::EXECUTABLE_GGUF_TYPES`. Grows only when a kernel plus
/// its parity test land, and the two lists have to move together or
/// `crates/runtime/tests/gguf_install_refused.rs` reddens.
///
/// "TWIN" IS NOT "COPY", AND MXFP4 IS THE FIRST TYPE TO SHOW THE DIFFERENCE.
/// The two lists answer different questions: `model_io`'s reads the
/// manifest's per-SLOT `ggmlType` and asks "does this type have the kernels
/// its slot needs", while this one reads a RESIDENT tensor's dtype tag and
/// asks "can this tensor be dispatched". MXFP4 is executable in the first
/// sense (it has a routed pair) and not in the second (it has no resident
/// GEMV at all, because the one real file carrying it puts it only in
/// `ffn_*_exps`). So `"mxfp4"` joins `EXECUTABLE_GGUF_TYPES` and 14 does NOT
/// join this list, and a hypothetical install with MXFP4 attention passes the
/// manifest gate and is stopped here -- which is the layering working, not a
/// leak.
pub(crate) const EXECUTABLE_GGUF_DTYPES: [u8; 28] = [
    DTYPE_GGUF_Q8_0,
    DTYPE_GGUF_Q4_K,
    DTYPE_GGUF_Q6_K,
    DTYPE_GGUF_IQ3_XXS,
    DTYPE_GGUF_IQ4_NL,
    DTYPE_GGUF_IQ4_XS,
    DTYPE_GGUF_Q5_K,
    DTYPE_GGUF_Q2_K,
    DTYPE_GGUF_IQ2_XXS,
    DTYPE_GGUF_IQ2_XS,
    DTYPE_GGUF_IQ1_S,
    DTYPE_GGUF_IQ3_S,
    DTYPE_GGUF_IQ2_S,
    DTYPE_GGUF_IQ1_M,
    DTYPE_GGUF_Q3_K,
    DTYPE_GGUF_Q4_0,
    DTYPE_GGUF_Q5_0,
    DTYPE_GGUF_Q4_1,
    DTYPE_GGUF_Q5_1,
    DTYPE_GGUF_Q1_0,
    DTYPE_GGUF_TQ2_0,
    DTYPE_GGUF_TQ1_0,
    DTYPE_GGUF_NVFP4,
    DTYPE_GGUF_Q2_0,
    DTYPE_GGUF_MXFP4,
    DTYPE_GGUF_IQ1_XS,
    DTYPE_GGUF_IQ1_XXS,
    DTYPE_GGUF_IQ1_XXXS,
];

/// Which layout one routed sub-tensor uses.
///
/// Forwarders in `real_forward_dispatch.rs` turn this into the right kernel; no
/// call site branches on it directly, so two of them cannot disagree and read
/// one blob two ways.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RoutedBlobLayout {
    /// The INT4-affine planes the vendored `moe.metal` pair reads.
    Affine,
    /// MLX affine INT3 planes (group 64, BF16 companions), the routed experts
    /// of `mlx-community/flint-mixed-3-4bit`. Same nine sub-tensors as
    /// [`Self::Affine`]; only the weight runs are 3/8 byte per element.
    AffineInt3,
    /// MLX affine at 5, 6 or 8 bits (group 64, BF16 companions), read by the
    /// width-generic pair (`gpu::encode_moe_phase{1,2}_affine_wide`). The
    /// mlx-community and unsloth Qwen4-35B-A3B repos route at these widths.
    /// Same nine sub-tensors; the weight runs are `bits`/8 byte per element.
    AffineWide(u8),
    /// GGUF Q8_0 blocks (Gemma 4's published GGUF is Q8_0 throughout).
    GgufQ8_0,
    /// GGUF Q4_K superblocks (Qwen 3.6's Q4_K_M puts its experts here).
    GgufQ4K,
    /// GGUF IQ3_XXS, the codebook type carrying 29 of the Phase S
    /// candidate's `ffn_gate_up_exps`. Phase 1 only.
    GgufIq3Xxs,
    /// GGUF IQ4_XS, on the candidate's layer 29 `ffn_gate_up_exps`. Phase 1
    /// only.
    GgufIq4Xs,
    /// GGUF IQ4_NL, carrying 29 of the candidate's `ffn_down_exps`. Phase 2
    /// only.
    GgufIq4Nl,
    /// GGUF MXFP4 (ROADMAP M5), which `gpt-oss` puts on ALL THREE routed
    /// sub-tensors. BOTH phases, unlike the four partial rows around it, and
    /// no resident GEMV, unlike every one of them -- that file keeps its
    /// attention, embedding and head at Q8_0.
    GgufMxfp4,
    /// GGUF Q6_K, carrying the `ffn_down_exps` of 16 of Mixtral 8x7B's 32
    /// layers while the other 16 are Q4_K (ROADMAP Phase M2). Phase 2 only,
    /// and the first type whose two layouts differ across LAYERS of one model
    /// rather than across the phases of one expert.
    GgufQ6K,
    /// GGUF Q2_0 routed rows; phase 2 has an exact top-10 reducer.
    GgufQ2_0,
    /// GGUF IQ2_S routed gate/up rows.
    GgufIq2S,
    /// GGUF IQ2_XXS routed gate/up rows.
    GgufIq2Xxs,
    /// GGUF IQ1_M routed gate/up rows.
    GgufIq1M,
    /// The element-addressed block types (legacy Q4_0/Q4_1/Q5_0/Q5_1 and
    /// Q1_0, TQ2_0, TQ1_0, NVFP4): both phases from `moe_gguf_ext.metal`.
    GgufExt(gpu::MoeExtType),
}

impl RoutedBlobLayout {
    /// The GGUF layout a `layout.json` sub-tensor dtype names.
    ///
    /// Only reached for a blob already known to be block-quantized, so an
    /// unrecognized name here is an error rather than a fallback to affine.
    /// That split matters: the affine writers spell their packed run `"U32"`
    /// (it is packed into u32 words), not `"int4"`, so a dtype allowlist for
    /// the affine side would have to track a spelling nothing else depends
    /// on. See the caller for the discriminator that is actually used.
    pub(crate) fn from_gguf_dtype(dtype: &str) -> Result<Self, RealForwardError> {
        Ok(match dtype {
            "q8_0" => RoutedBlobLayout::GgufQ8_0,
            "q4_k" => RoutedBlobLayout::GgufQ4K,
            "iq3_xxs" => RoutedBlobLayout::GgufIq3Xxs,
            "iq4_xs" => RoutedBlobLayout::GgufIq4Xs,
            "iq4_nl" => RoutedBlobLayout::GgufIq4Nl,
            "q6_k" => RoutedBlobLayout::GgufQ6K,
            "q2_0" => RoutedBlobLayout::GgufQ2_0,
            "q5_k" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5K),
            "q3_k" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q3K),
            "q2_k" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q2K),
            "iq2_xs" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Iq2Xs),
            "iq1_s" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Iq1S),
            "iq3_s" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Iq3S),
            "iq1_xs" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Iq1Xs),
            "iq1_xxs" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Iq1Xxs),
            "iq1_xxxs" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Iq1Xxxs),
            "iq2_s" => RoutedBlobLayout::GgufIq2S,
            "iq2_xxs" => RoutedBlobLayout::GgufIq2Xxs,
            "iq1_m" => RoutedBlobLayout::GgufIq1M,
            "mxfp4" => RoutedBlobLayout::GgufMxfp4,
            "q4_0" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q4_0),
            "q4_1" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q4_1),
            "q5_0" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5_0),
            "q5_1" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q5_1),
            "q1_0" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Q1_0),
            "tq2_0" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Tq2_0),
            "tq1_0" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Tq1_0),
            "nvfp4" => RoutedBlobLayout::GgufExt(gpu::MoeExtType::Nvfp4),
            other => {
                return Err(RealForwardError::Unsupported(format!(
                    "routed expert sub-tensor dtype {other} has no decode kernel in this port"
                )))
            }
        })
    }

    /// The library and a representative function name whose `RoutedBlobs`
    /// argument-buffer layout `RoutedBlobsBuffer` should reflect for this
    /// layout's group (S7). `Affine` is the vendored pair's own library;
    /// every GGUF variant compiles from `moe_gguf`'s ONE concatenated
    /// library (`crates/gpu/CLAUDE.md` Gotcha 4), so any one of its entry
    /// points reflects the same struct layout -- which kernel actually runs
    /// is still resolved per layer by `encode_moe_phase1_any`, this only
    /// picks which reflection the shared argument buffer is built from.
    pub(crate) fn source_function(self) -> (&'static str, &'static str) {
        match self {
            // INT3 reflects the INT4 kernel on purpose: same library, same
            // `RoutedBlobs` struct (pinned by `moe_decode_int3.rs`), so one
            // argument buffer serves a mixed-width install.
            RoutedBlobLayout::Affine
            | RoutedBlobLayout::AffineInt3
            | RoutedBlobLayout::AffineWide(_) => {
                (gpu::moe_decode_source(), "moe_phase1_gate_up_act_u16load")
            }
            RoutedBlobLayout::GgufQ8_0
            | RoutedBlobLayout::GgufQ4K
            | RoutedBlobLayout::GgufIq3Xxs
            | RoutedBlobLayout::GgufIq4Xs
            | RoutedBlobLayout::GgufIq4Nl
            | RoutedBlobLayout::GgufMxfp4
            | RoutedBlobLayout::GgufQ6K => (gpu::moe_gguf_source(), "moe_phase1_gate_up_act_q8_0"),
            RoutedBlobLayout::GgufIq2S
            | RoutedBlobLayout::GgufIq2Xxs
            | RoutedBlobLayout::GgufIq1M => (gpu::moe_gguf_source(), "moe_phase1_gate_up_act_q8_0"),
            RoutedBlobLayout::GgufExt(_) => (gpu::moe_gguf_source(), "moe_phase1_gate_up_act_q8_0"),
            RoutedBlobLayout::GgufQ2_0 => (gpu::moe_gguf_source(), "moe_phase1_gate_up_act_q2_0"),
        }
    }
}

/// Which layout each PHASE of one layer's routed experts uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct RoutedLayerLayout {
    /// Read by phase 1, from the `gate` and `up` runs.
    pub(crate) phase1: RoutedBlobLayout,
    /// Read by phase 2, from the `down` run.
    pub(crate) phase2: RoutedBlobLayout,
    /// The gated activation the MXFP4 phase-1 kernel applies. Read only when
    /// `phase1` is [`RoutedBlobLayout::GgufMxfp4`]; every other pair takes its
    /// activation from `use_silu` alone.
    pub(crate) mxfp4_activation: Mxfp4Swiglu,
}

/// Which gated activation an MXFP4 phase 1 runs, which is a FAMILY property
/// rather than a block-type one (`gpu::Mxfp4Activation`'s doc).
///
/// Chosen from `ArchConfig.family` and never from the blob: the same 17-byte
/// blocks carry `gpt-oss`'s experts and the MLX mxfp4 Qwen trunk's
/// (MiniCPM-V 4.7), and the two activate differently. Running `gpt-oss`'s
/// clamped `swiglu_oai` on a Qwen layer decodes finite, fluent, wrong text.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mxfp4Swiglu {
    /// `activation(gate) * up`, what every non-`gpt-oss` pair runs.
    Plain,
    /// llama.cpp's `swiglu_oai`: alpha 1.702, clamp 7, `(up + 1)`.
    GptOss,
}

impl Mxfp4Swiglu {
    pub(crate) fn for_family(family: model_io::ModelFamily) -> Self {
        if family == model_io::ModelFamily::GptOss {
            Mxfp4Swiglu::GptOss
        } else {
            Mxfp4Swiglu::Plain
        }
    }
}

/// Resolves each layer's phase-1 and phase-2 layout from `layout.json`'s
/// per-sub-tensor dtypes (ROADMAP Phase S).
///
/// Off the LAYOUT rather than the manifest, which is where this used to come
/// from, because the manifest has one `ggmlType` for the whole routed slot and
/// a mixed install has no single answer to give it. `gate` and `up` must agree
/// -- one phase-1 kernel reads both, so a blob where they differed could not
/// be dispatched at all -- and that is checked rather than assumed.
///
/// Affine and GGUF are told apart by the presence of the SCALE COMPANIONS,
/// not by the dtype string, which is the same discriminator
/// [`moe_offsets_from_layout`] uses for the same blobs a few lines below. An
/// affine blob has nine sub-tensors and a GGUF blob has three, so the test
/// cannot drift; matching on dtype names instead would mean tracking how each
/// writer spells its packed run (the affine ones say `"U32"`, since that is
/// what the nibbles are packed into).
fn require_ascending_layers(
    layout: &model_io::PackedExpertsLayout,
) -> Result<(), RealForwardError> {
    for pair in layout.layers.windows(2) {
        if pair[0].layer >= pair[1].layer {
            return Err(RealForwardError::Unsupported(format!(
                "packed layout layers are not in strictly ascending order: layer {} followed by {}",
                pair[0].layer, pair[1].layer
            )));
        }
    }
    Ok(())
}

/// The affine width of one routed sub-tensor, from its byte sizes.
///
/// Every affine routed blob is group 64 with BF16 companions (`validate_quant`
/// admits no other affine shape on `routedExpert`), so a `[rows, cols]` run at
/// `b` bits is `rows*cols*b/8` bytes against `rows*cols/32` scale bytes: the
/// ratio is `4*b`. The writer spells every affine weight run `"u32"`, so the
/// sizes are the only structural record of the width. Anything but 3, 4, 5, 6
/// or 8 is refused rather than read as INT4, which a 2-bit blob would
/// otherwise be.
fn affine_layout_of(
    subs: &std::collections::BTreeMap<String, model_io::SubTensorEntry>,
    role: &str,
    layer: usize,
) -> Result<RoutedBlobLayout, RealForwardError> {
    let size = |name: &str| -> Result<u64, RealForwardError> {
        subs.get(name)
            .map(|e| e.size)
            .ok_or_else(|| RealForwardError::MissingTensor(format!("expert blob {name}")))
    };
    let (weight, scales) = (size(role)?, size(&format!("{role}_scales"))?);
    let bits = (scales > 0 && weight % (4 * scales) == 0).then(|| weight / (4 * scales));
    match bits {
        Some(4) => Ok(RoutedBlobLayout::Affine),
        Some(3) => Ok(RoutedBlobLayout::AffineInt3),
        Some(bits @ (5 | 6 | 8)) => Ok(RoutedBlobLayout::AffineWide(bits as u8)),
        _ => Err(RealForwardError::Unsupported(format!(
            "layer {layer} routed {role} is {weight} weight bytes against {scales} scale bytes, \
             which is not 3-, 4-, 5-, 6- or 8-bit affine at group 64; no routed kernel reads it"
        ))),
    }
}

pub(crate) fn routed_layouts_from_layout(
    layout: &model_io::PackedExpertsLayout,
    family: model_io::ModelFamily,
) -> Result<Vec<RoutedLayerLayout>, RealForwardError> {
    let mxfp4_activation = Mxfp4Swiglu::for_family(family);
    require_ascending_layers(layout)?;
    layout
        .layers
        .iter()
        .map(|l| {
            let subs = &l
                .experts
                .first()
                .ok_or_else(|| {
                    RealForwardError::Unsupported(format!("layer {} has no experts", l.layer))
                })?
                .sub_tensors;
            if subs.contains_key("gate_scales") {
                let width = |role: &str| affine_layout_of(subs, role, l.layer);
                let (gate, up) = (width("gate")?, width("up")?);
                if gate != up {
                    return Err(RealForwardError::Unsupported(format!(
                        "layer {} packs a {gate:?} gate against a {up:?} up; one phase-1 \
                         kernel reads both, so they cannot differ",
                        l.layer
                    )));
                }
                return Ok(RoutedLayerLayout {
                    phase1: gate,
                    phase2: width("down")?,
                    mxfp4_activation,
                });
            }
            let of = |role: &str| -> Result<RoutedBlobLayout, RealForwardError> {
                let entry = subs.get(role).ok_or_else(|| {
                    RealForwardError::MissingTensor(format!("expert blob {role}"))
                })?;
                RoutedBlobLayout::from_gguf_dtype(&entry.dtype)
            };
            let (gate, up) = (of("gate")?, of("up")?);
            if gate != up {
                return Err(RealForwardError::Unsupported(format!(
                    "layer {} packs a {gate:?} gate against a {up:?} up; one phase-1 kernel \
                     reads both, so they cannot differ",
                    l.layer
                )));
            }
            Ok(RoutedLayerLayout {
                phase1: gate,
                phase2: of("down")?,
                mxfp4_activation,
            })
        })
        .collect()
}

/// Validates that the resolved routed layouts are compatible with the model's architecture
/// (specifically top-k routed experts).
///
/// The hand-written GGUF encoders assert `top_k <= gpu::PHASE2_FIXED_SLOTS`,
/// so an install past that has to be refused here or it panics on its first
/// token. The remaining GGUF types reduce up to eight slots or exactly ten.
/// The affine pair is sized by `top_k` and takes any width the family does.
pub(crate) fn validate_routed_layouts_for_top_k(
    layouts: &[RoutedLayerLayout],
    top_k: i64,
) -> Result<(), RealForwardError> {
    use RoutedBlobLayout as L;
    let fits_fixed = (1..=gpu::PHASE2_FIXED_SLOTS as i64).contains(&top_k);
    for (layer, l) in layouts.iter().enumerate() {
        let refuse = |plane: &str, layout: RoutedBlobLayout, needs: &str| {
            Err(RealForwardError::Unsupported(format!(
                "layer {layer} {plane} carries {layout:?} routed layout, which needs \
                 {needs} in this port (got top_k={top_k})"
            )))
        };
        if fits_fixed {
            continue;
        }
        if matches!(
            l.phase1,
            L::GgufQ8_0 | L::GgufQ4K | L::GgufIq3Xxs | L::GgufIq4Xs | L::GgufMxfp4
        ) {
            return refuse("gate/up", l.phase1, "top_k of at most 8");
        }
        match l.phase2 {
            L::Affine | L::AffineInt3 | L::AffineWide(_) => {}
            L::GgufQ8_0 | L::GgufQ4K | L::GgufQ6K | L::GgufIq4Nl | L::GgufMxfp4 => {
                return refuse("down", l.phase2, "top_k of at most 8");
            }
            // 9 would reduce a slot nothing wrote.
            _ if top_k != 10 => {
                return refuse("down", l.phase2, "top_k of 10 or at most 8");
            }
            _ => {}
        }
    }
    Ok(())
}

/// Resolves the shader's `ExpertOffsets` for every layer, from expert 0 of
/// each (the writer packs every expert of a layer identically).
///
/// Per layer since ROADMAP Phase S. It was one struct off layer 0, which held
/// while every blob in an install had the same shape; on a mixed install the
/// sub-tensor sizes differ per layer, so the offsets do too.
///
/// Two blob shapes reach this. An INT4-affine blob has all nine sub-tensors,
/// and its phase-2 down projection reads weight bytes with 4-byte loads, so
/// `down`'s offset must be 4-byte aligned. A GGUF blob has only the three
/// weight runs -- its scales live inside the blocks -- so the six companion
/// offsets resolve to zero for every type except MXFP4 and the GGUF kernels
/// never read them there. The GGUF kernels read the block bytes one at a
/// time, so no alignment applies to those.
///
/// **MXFP4 is the exception, and it is not covered by either clause above.**
/// `gpt-oss` writes real `gate_biases`/`up_biases`/`down_biases` sub-tensors
/// beside its three MXFP4 weight runs (the family carries per-expert
/// biases), and `moe_gguf.metal` reads each one through a `device const
/// float*` cast (Gotcha 29's per-type rule: MXFP4 rows are ODD-length, byte
/// for byte, so nothing about the blob layout guarantees 4-byte alignment
/// the way the affine writer's own layout does). The writer packs
/// sub-tensors back to back with no padding, so a bias offset is 4-byte
/// aligned only when the preceding tensor's own byte count happens to be a
/// multiple of 4 -- true on `gpt-oss-20b` (2,880 rows) and not guaranteed on
/// a differently-shaped MXFP4 checkpoint.
pub(crate) fn moe_offsets_from_layout(
    layout: &model_io::PackedExpertsLayout,
) -> Result<Vec<gpu::MoeExpertOffsets>, RealForwardError> {
    require_ascending_layers(layout)?;
    layout
        .layers
        .iter()
        .map(|l| {
            let entry = &l
                .experts
                .first()
                .ok_or_else(|| {
                    RealForwardError::Unsupported(format!("layer {} has no experts", l.layer))
                })?
                .sub_tensors;
            let get = |name: &str| -> Result<u32, RealForwardError> {
                let sub = entry.get(name).ok_or_else(|| {
                    RealForwardError::MissingTensor(format!("expert blob {name}"))
                })?;
                u32::try_from(sub.offset).map_err(|_| {
                    RealForwardError::Unsupported(format!(
                        "layer {} expert blob {name} offset {} exceeds 32-bit address space",
                        l.layer, sub.offset
                    ))
                })
            };
            // Absent companions mean a block-quantized blob, not a broken one.
            let companion = |name: &str| -> Result<u32, RealForwardError> {
                let Some(s) = entry.get(name) else {
                    return Ok(0);
                };
                u32::try_from(s.offset).map_err(|_| {
                    RealForwardError::Unsupported(format!(
                        "layer {} expert blob {name} offset {} exceeds 32-bit address space",
                        l.layer, s.offset
                    ))
                })
            };
            let planar = entry.contains_key("gate_scales");
            let offsets = gpu::MoeExpertOffsets {
                gate_w: get("gate")?,
                gate_s: companion("gate_scales")?,
                gate_b: companion("gate_biases")?,
                up_w: get("up")?,
                up_s: companion("up_scales")?,
                up_b: companion("up_biases")?,
                down_w: get("down")?,
                down_s: companion("down_scales")?,
                down_b: companion("down_biases")?,
            };
            if planar && offsets.down_w % 4 != 0 {
                return Err(RealForwardError::Unsupported(format!(
                    "layer {} down projection offset {} is not 4-byte aligned",
                    l.layer, offsets.down_w
                )));
            }
            if !planar {
                for (role, offset) in [
                    ("gate", offsets.gate_b),
                    ("up", offsets.up_b),
                    ("down", offsets.down_b),
                ] {
                    if offset != 0 && offset % 4 != 0 {
                        return Err(RealForwardError::Unsupported(format!(
                            "layer {} {role} bias offset {offset} is not 4-byte aligned \
                             (MXFP4's `device const float*` bias read requires it)",
                            l.layer
                        )));
                    }
                }
            }
            Ok(offsets)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use model_io::{ExpertEntry, LayerLayout, PackedExpertsLayout, SubTensorEntry};
    use std::collections::BTreeMap;

    fn make_test_layout(
        layer_indices: &[usize],
        gate_offset: u64,
    ) -> model_io::PackedExpertsLayout {
        let layers = layer_indices
            .iter()
            .map(|&layer| {
                let mut sub_tensors = BTreeMap::new();
                sub_tensors.insert(
                    "gate".to_string(),
                    model_io::SubTensorEntry {
                        offset: gate_offset,
                        size: 64,
                        dtype: "Q4_0".to_string(),
                    },
                );
                sub_tensors.insert(
                    "up".to_string(),
                    model_io::SubTensorEntry {
                        offset: 64,
                        size: 64,
                        dtype: "Q4_0".to_string(),
                    },
                );
                sub_tensors.insert(
                    "down".to_string(),
                    model_io::SubTensorEntry {
                        offset: 128,
                        size: 64,
                        dtype: "Q4_0".to_string(),
                    },
                );
                model_io::LayerLayout {
                    layer,
                    file: format!("layer_{layer}.bin"),
                    expert_stride: 256,
                    experts: vec![model_io::ExpertEntry {
                        expert: 0,
                        offset: 0,
                        size: 256,
                        sub_tensors,
                    }],
                }
            })
            .collect();
        model_io::PackedExpertsLayout {
            expert_stride: 256,
            num_layers: layer_indices.len(),
            experts_per_layer: 1,
            layers,
        }
    }

    fn sub(offset: u64) -> SubTensorEntry {
        SubTensorEntry {
            offset,
            size: 4,
            dtype: "mxfp4".to_string(),
        }
    }

    fn routed_dtype_layout(gate_up: &str, down: &str) -> PackedExpertsLayout {
        let entry = |offset, dtype: &str| SubTensorEntry {
            offset,
            size: 64,
            dtype: dtype.to_string(),
        };
        let mut sub_tensors = BTreeMap::new();
        sub_tensors.insert("gate".to_string(), entry(0, gate_up));
        sub_tensors.insert("up".to_string(), entry(64, gate_up));
        sub_tensors.insert("down".to_string(), entry(128, down));
        PackedExpertsLayout {
            expert_stride: 192,
            num_layers: 1,
            experts_per_layer: 1,
            layers: vec![LayerLayout {
                layer: 0,
                file: "layer_00.bin".to_string(),
                expert_stride: 192,
                experts: vec![ExpertEntry {
                    expert: 0,
                    offset: 0,
                    size: 192,
                    sub_tensors,
                }],
            }],
        }
    }

    /// An affine blob at Flint's routed shape (`[512, 2048]` gate/up,
    /// `[2048, 512]` down, group 64, BF16 companions) with each run's weight
    /// bytes at `bits` per element.
    fn affine_layout(gate_up_bits: u64, down_bits: u64) -> PackedExpertsLayout {
        let (rows, cols) = (512u64, 2048u64);
        let scales = rows * cols / 64 * 2;
        let mut sub_tensors = BTreeMap::new();
        let mut offset = 0u64;
        for (role, bits) in [
            ("gate", gate_up_bits),
            ("up", gate_up_bits),
            ("down", down_bits),
        ] {
            for (name, size) in [
                (role.to_string(), rows * cols * bits / 8),
                (format!("{role}_scales"), scales),
                (format!("{role}_biases"), scales),
            ] {
                sub_tensors.insert(
                    name,
                    SubTensorEntry {
                        offset,
                        size,
                        dtype: if size == scales { "bf16" } else { "u32" }.to_string(),
                    },
                );
                offset += size;
            }
        }
        PackedExpertsLayout {
            expert_stride: offset,
            num_layers: 1,
            experts_per_layer: 1,
            layers: vec![LayerLayout {
                layer: 0,
                file: "layer_00.bin".to_string(),
                expert_stride: offset,
                experts: vec![ExpertEntry {
                    expert: 0,
                    offset: 0,
                    size: offset,
                    sub_tensors,
                }],
            }],
        }
    }

    #[test]
    fn affine_routed_width_resolves_from_blob_sizes() {
        let flint = model_io::ModelFamily::Flint;
        let routed = routed_layouts_from_layout(&affine_layout(4, 4), flint).expect("int4");
        assert_eq!(routed[0].phase1, RoutedBlobLayout::Affine);
        assert_eq!(routed[0].phase2, RoutedBlobLayout::Affine);
        let routed = routed_layouts_from_layout(&affine_layout(3, 3), flint).expect("int3");
        assert_eq!(routed[0].phase1, RoutedBlobLayout::AffineInt3);
        assert_eq!(routed[0].phase2, RoutedBlobLayout::AffineInt3);
        // The phases are independent kernels, so a mixed blob resolves per phase.
        let routed = routed_layouts_from_layout(&affine_layout(4, 3), flint).expect("mixed");
        assert_eq!(routed[0].phase1, RoutedBlobLayout::Affine);
        assert_eq!(routed[0].phase2, RoutedBlobLayout::AffineInt3);
    }

    #[test]
    fn affine_routed_wide_widths_resolve_to_the_generic_pair() {
        let qwen4 = model_io::ModelFamily::Qwen4Exp;
        for bits in [5u8, 6, 8] {
            let b = u64::from(bits);
            let routed =
                routed_layouts_from_layout(&affine_layout(b, b), qwen4).expect("wide width");
            assert_eq!(routed[0].phase1, RoutedBlobLayout::AffineWide(bits));
            assert_eq!(routed[0].phase2, RoutedBlobLayout::AffineWide(bits));
        }
        // unsloth's MLX 4-bit routes some layers' down at 5 under 4-bit gate/up.
        let routed = routed_layouts_from_layout(&affine_layout(4, 5), qwen4).expect("mixed");
        assert_eq!(routed[0].phase1, RoutedBlobLayout::Affine);
        assert_eq!(routed[0].phase2, RoutedBlobLayout::AffineWide(5));
    }

    /// A 2-bit (or 7-bit) affine blob has no routed kernel here. 2-bit used
    /// to resolve to `Affine` and be read as INT4: finite, ordered, wrong.
    #[test]
    fn affine_routed_widths_without_kernels_are_refused() {
        for bits in [2, 7] {
            let err = routed_layouts_from_layout(
                &affine_layout(bits, bits),
                model_io::ModelFamily::Flint,
            )
            .expect_err("no kernel at this width");
            assert!(
                matches!(&err, RealForwardError::Unsupported(m) if m.contains("not 3-, 4-, 5-, 6- or 8-bit")),
                "{bits}-bit: {err:?}"
            );
        }
    }

    #[test]
    fn qwen4_exp_routed_gguf_dtypes_resolve_by_phase() {
        for (gate_up, expected) in [
            ("iq2_s", RoutedBlobLayout::GgufIq2S),
            ("iq2_xxs", RoutedBlobLayout::GgufIq2Xxs),
            ("iq1_m", RoutedBlobLayout::GgufIq1M),
        ] {
            let layout = routed_dtype_layout(gate_up, "q2_0");
            let routed = routed_layouts_from_layout(&layout, model_io::ModelFamily::Qwen4Exp)
                .expect("routed types resolve");
            assert_eq!(routed[0].phase1, expected, "gate/up dtype {gate_up}");
            assert_eq!(routed[0].phase2, RoutedBlobLayout::GgufQ2_0);
        }
        let q2_0 = routed_dtype_layout("q2_0", "q2_0");
        let routed = routed_layouts_from_layout(&q2_0, model_io::ModelFamily::Qwen4Exp)
            .expect("Q2_0 routes both phases");
        assert_eq!(routed[0].phase1, RoutedBlobLayout::GgufQ2_0);
        assert_eq!(routed[0].phase2, RoutedBlobLayout::GgufQ2_0);
    }

    /// A GGUF-shaped (non-planar) layer: three weight runs plus, as MXFP4
    /// does, three bias runs. `gate_biases` sits at offset 2 mod 4, which
    /// AGENTS.md/CLAUDE.md B2 says the writer can produce for any MXFP4
    /// checkpoint whose preceding tensor's byte count is not itself a
    /// multiple of 4 (real `gpt-oss-20b` happens to be 4-aligned by luck of
    /// its row count; this fixture is deliberately not).
    fn misaligned_mxfp4_layout() -> PackedExpertsLayout {
        let mut subs = BTreeMap::new();
        subs.insert("gate".to_string(), sub(0));
        subs.insert("up".to_string(), sub(100));
        subs.insert("down".to_string(), sub(200));
        subs.insert("gate_biases".to_string(), sub(302));
        subs.insert("up_biases".to_string(), sub(320));
        subs.insert("down_biases".to_string(), sub(340));
        PackedExpertsLayout {
            expert_stride: 400,
            num_layers: 1,
            experts_per_layer: 1,
            layers: vec![LayerLayout {
                layer: 0,
                file: "layer_00.bin".to_string(),
                expert_stride: 400,
                experts: vec![ExpertEntry {
                    expert: 0,
                    offset: 0,
                    size: 400,
                    sub_tensors: subs,
                }],
            }],
        }
    }

    #[test]
    fn out_of_order_layers_are_refused() {
        let layout = make_test_layout(&[1, 0], 0);
        let err = routed_layouts_from_layout(&layout, model_io::ModelFamily::Qwen4Exp)
            .expect_err("out of order layers");
        match err {
            RealForwardError::Unsupported(msg) => {
                assert!(
                    msg.contains("not in strictly ascending order"),
                    "msg: {msg}"
                );
            }
            other => panic!("expected Unsupported error, got {other:?}"),
        }

        let err2 = moe_offsets_from_layout(&layout).expect_err("out of order layers");
        match err2 {
            RealForwardError::Unsupported(msg) => {
                assert!(
                    msg.contains("not in strictly ascending order"),
                    "msg: {msg}"
                );
            }
            other => panic!("expected Unsupported error, got {other:?}"),
        }
    }

    #[test]
    fn offset_overflowing_u32_is_refused() {
        let layout = make_test_layout(&[0], (u32::MAX as u64) + 1);
        let err = moe_offsets_from_layout(&layout).expect_err("overflowing offset");
        match err {
            RealForwardError::Unsupported(msg) => {
                assert!(msg.contains("exceeds 32-bit address space"), "msg: {msg}");
            }
            other => panic!("expected Unsupported error, got {other:?}"),
        }
    }

    #[test]
    fn a_misaligned_mxfp4_bias_offset_is_refused() {
        let layout = misaligned_mxfp4_layout();
        let err = moe_offsets_from_layout(&layout).expect_err("2-mod-4 bias offset must refuse");
        let msg = err.to_string();
        assert!(msg.contains("gate"), "{msg}");
        assert!(msg.contains("4-byte aligned"), "{msg}");
    }

    #[test]
    fn a_4_byte_aligned_mxfp4_bias_offset_is_accepted() {
        let mut layout = misaligned_mxfp4_layout();
        for name in ["gate_biases", "up_biases", "down_biases"] {
            layout.layers[0].experts[0]
                .sub_tensors
                .get_mut(name)
                .unwrap()
                .offset &= !3;
        }
        let offsets = moe_offsets_from_layout(&layout).expect("4-byte-aligned offsets are fine");
        assert_eq!(offsets.len(), 1);
    }

    /// A GGUF blob with NO bias planes at all (every GGUF type before MXFP4)
    /// must stay accepted: the zero-offset companion sentinel is not itself
    /// a misalignment.
    #[test]
    fn a_gguf_layer_with_no_bias_planes_is_unaffected() {
        let mut subs = BTreeMap::new();
        subs.insert("gate".to_string(), sub(0));
        subs.insert("up".to_string(), sub(100));
        subs.insert("down".to_string(), sub(200));
        let layout = PackedExpertsLayout {
            expert_stride: 300,
            num_layers: 1,
            experts_per_layer: 1,
            layers: vec![LayerLayout {
                layer: 0,
                file: "layer_00.bin".to_string(),
                expert_stride: 300,
                experts: vec![ExpertEntry {
                    expert: 0,
                    offset: 0,
                    size: 300,
                    sub_tensors: subs,
                }],
            }],
        };
        let offsets = moe_offsets_from_layout(&layout).expect("no bias planes is fine");
        assert_eq!(offsets[0].gate_b, 0);
        assert_eq!(offsets[0].up_b, 0);
        assert_eq!(offsets[0].down_b, 0);
    }

    /// The activation follows the FAMILY over identical MXFP4 blobs: `gpt-oss`
    /// keeps `swiglu_oai`, and the MLX mxfp4 Qwen trunk (MiniCPM-V 4.7) gets
    /// the plain gated form. Getting this backwards is fluent wrong text, so
    /// both directions are pinned.
    #[test]
    fn mxfp4_activation_is_chosen_by_family_not_by_blob() {
        let layout = routed_dtype_layout("mxfp4", "mxfp4");
        for (family, expected) in [
            (model_io::ModelFamily::GptOss, Mxfp4Swiglu::GptOss),
            (model_io::ModelFamily::QwenGdnMoe, Mxfp4Swiglu::Plain),
        ] {
            let routed = routed_layouts_from_layout(&layout, family).expect("mxfp4 resolves");
            assert_eq!(routed[0].phase1, RoutedBlobLayout::GgufMxfp4);
            assert_eq!(routed[0].phase2, RoutedBlobLayout::GgufMxfp4);
            assert_eq!(routed[0].mxfp4_activation, expected, "{family:?}");
        }
    }

    #[test]
    fn q2_0_phase2_layout_accepts_top_10_or_at_most_8() {
        let q2_0_layout = vec![RoutedLayerLayout {
            phase1: RoutedBlobLayout::GgufQ2_0,
            phase2: RoutedBlobLayout::GgufQ2_0,
            mxfp4_activation: Mxfp4Swiglu::Plain,
        }];
        assert!(validate_routed_layouts_for_top_k(&q2_0_layout, 10).is_ok());

        // The hand-written phase 2 reduces ten slots, the generated one eight.
        for ok in [1, 2, 4, 6, 8] {
            assert!(
                validate_routed_layouts_for_top_k(&q2_0_layout, ok).is_ok(),
                "{ok}"
            );
        }
        for non_10 in [9, 11, 12, 16] {
            let err = validate_routed_layouts_for_top_k(&q2_0_layout, non_10)
                .expect_err("non-10 top_k must fail");
            match err {
                RealForwardError::Unsupported(msg) => {
                    assert!(msg.contains("top_k of 10 or at most 8"), "msg: {msg}");
                    assert!(msg.contains(&format!("got top_k={non_10}")), "msg: {msg}");
                }
                other => panic!("expected Unsupported error, got {other:?}"),
            }
        }

        // Other layouts (e.g. Q8_0, Q4_K, Affine) must accept non-10 top_k
        let affine_layout = vec![RoutedLayerLayout {
            phase1: RoutedBlobLayout::Affine,
            phase2: RoutedBlobLayout::Affine,
            mxfp4_activation: Mxfp4Swiglu::Plain,
        }];
        assert!(validate_routed_layouts_for_top_k(&affine_layout, 2).is_ok());

        let q8_0_layout = vec![RoutedLayerLayout {
            phase1: RoutedBlobLayout::GgufQ8_0,
            phase2: RoutedBlobLayout::GgufQ8_0,
            mxfp4_activation: Mxfp4Swiglu::Plain,
        }];
        assert!(validate_routed_layouts_for_top_k(&q8_0_layout, 2).is_ok());
    }

    /// Every GGUF type as phase 1 and as phase 2, at the widths the decode
    /// encoders serve: eight slots for all, exactly ten where a ten-slot
    /// kernel exists. The hand-written encoders assert past that, so an
    /// install that opens here would panic on its first token.
    #[test]
    fn a_width_no_routed_kernel_serves_is_refused_by_type() {
        use RoutedBlobLayout as L;
        let check = |phase1, phase2, top_k| {
            validate_routed_layouts_for_top_k(
                &[RoutedLayerLayout {
                    phase1,
                    phase2,
                    mxfp4_activation: Mxfp4Swiglu::Plain,
                }],
                top_k,
            )
        };
        let ten_slot = L::GgufExt(gpu::MoeExtType::Q5K);
        for (dtype, phase1_at_10, phase2_at_10) in [
            ("q8_0", false, false),
            ("q4_k", false, false),
            ("mxfp4", false, false),
            ("iq3_xxs", false, true),
            ("iq4_xs", false, true),
            ("q6_k", true, false),
            ("iq4_nl", true, false),
            ("q2_0", true, true),
            ("iq2_s", true, true),
            ("iq2_xxs", true, true),
            ("iq1_m", true, true),
            ("q5_k", true, true),
            ("tq1_0", true, true),
        ] {
            let layout = L::from_gguf_dtype(dtype).unwrap();
            assert!(check(layout, layout, 8).is_ok(), "{dtype} at 8");
            for (got, want, phase) in [
                (check(layout, ten_slot, 10), phase1_at_10, "gate/up"),
                (check(ten_slot, layout, 10), phase2_at_10, "down"),
            ] {
                assert_eq!(got.is_ok(), want, "{dtype} {phase} at 10: {got:?}");
                if let Err(e) = got {
                    let e = e.to_string();
                    assert!(e.contains(&format!("{layout:?}")), "{e}");
                    assert!(e.contains(phase) && e.contains("top_k=10"), "{e}");
                }
            }
            // No phase 2 reduces nine or eleven slots.
            for top_k in [9, 11, 16] {
                assert!(
                    check(ten_slot, layout, top_k).is_err(),
                    "{dtype} at {top_k}"
                );
            }
        }
        // The affine pair reduces as many slots as it is given.
        for affine in [L::Affine, L::AffineInt3, L::AffineWide(6)] {
            for top_k in [8, 9, 10, 16] {
                assert!(
                    check(affine, affine, top_k).is_ok(),
                    "{affine:?} at {top_k}"
                );
            }
        }
    }
}
