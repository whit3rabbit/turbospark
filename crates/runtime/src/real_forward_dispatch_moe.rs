use crate::real_forward_layout::{Mxfp4Swiglu, RoutedBlobLayout, RoutedLayerLayout};

/// The routed-expert decode pair, dispatched for whichever blob layout this
/// install carries: the vendored INT4-affine `moe.metal` kernels or one of
/// the port-local GGUF pairs in `moe_gguf.metal` (ROADMAP Phase G Stage 2).
///
/// A pair of forwarders rather than a branch at each call site, so a layout
/// cannot disagree between two of them and read one blob two ways.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_phase1_any(
    layer_layout: RoutedLayerLayout,
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    routed: &gpu::RoutedBlobsBuffer,
    offsets: &gpu::MoeExpertOffsets,
    x: (&gpu::MetalBuffer, u64),
    acts: (&gpu::MetalBuffer, u64),
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    use_silu: bool,
) -> Result<(), gpu::GpuError> {
    match layer_layout.phase1 {
        RoutedBlobLayout::GgufQ8_0 => gpu::encode_moe_phase1_q8_0(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufQ2_0 => gpu::encode_moe_phase1_q2_0(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufQ4K => gpu::encode_moe_phase1_q4_k(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufIq3Xxs => gpu::encode_moe_phase1_iq3_xxs(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufIq4Xs => gpu::encode_moe_phase1_iq4_xs(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufIq2S => gpu::encode_moe_phase1_iq2_s(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufIq2Xxs => gpu::encode_moe_phase1_iq2_xxs(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::GgufIq1M => gpu::encode_moe_phase1_iq1_m(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        // The activation is the FAMILY's (`Mxfp4Swiglu`), resolved at open:
        // `gpt-oss` runs `swiglu_oai` and the MLX mxfp4 Qwen trunk the plain
        // gated form, over identical blocks. `has_bias` is DERIVED rather
        // than assumed: a bias offset of 0 is what `moe_offsets_from_layout`
        // writes when the blob has no bias plane, and 0 cannot be a real one
        // because `gate_w` occupies it.
        RoutedBlobLayout::GgufMxfp4 => gpu::encode_moe_phase1_mxfp4(
            context,
            pass,
            routed,
            offsets,
            x,
            acts,
            d_dim,
            f_dim,
            top_k,
            use_silu,
            gpu::Mxfp4Activation {
                has_bias: offsets.gate_b != 0,
                ..match layer_layout.mxfp4_activation {
                    Mxfp4Swiglu::GptOss => gpu::Mxfp4Activation::GPT_OSS,
                    Mxfp4Swiglu::Plain => gpu::Mxfp4Activation::PLAIN,
                }
            },
        ),
        RoutedBlobLayout::GgufIq4Nl => gpu::encode_moe_phase1_ext(
            context,
            pass,
            gpu::MoeExtType::Iq4Nl,
            routed,
            offsets,
            x,
            acts,
            d_dim,
            f_dim,
            top_k,
            use_silu,
        ),
        RoutedBlobLayout::GgufQ6K => gpu::encode_moe_phase1_ext(
            context,
            pass,
            gpu::MoeExtType::Q6K,
            routed,
            offsets,
            x,
            acts,
            d_dim,
            f_dim,
            top_k,
            use_silu,
        ),
        RoutedBlobLayout::GgufExt(kind) => gpu::encode_moe_phase1_ext(
            context, pass, kind, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::Affine => gpu::encode_moe_phase1(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::AffineInt3 => gpu::encode_moe_phase1_int3(
            context, pass, routed, offsets, x, acts, d_dim, f_dim, top_k, use_silu,
        ),
        RoutedBlobLayout::AffineWide(bits) => gpu::encode_moe_phase1_affine_wide(
            context,
            pass,
            u32::from(bits),
            routed,
            offsets,
            x,
            acts,
            d_dim,
            f_dim,
            top_k,
            use_silu,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_phase2_any(
    layout: RoutedBlobLayout,
    context: &mut gpu::MetalContext,
    pass: &gpu::PassEncoder,
    routed: &gpu::RoutedBlobsBuffer,
    offsets: &gpu::MoeExpertOffsets,
    acts: (&gpu::MetalBuffer, u64),
    routing_w: (&gpu::MetalBuffer, u64),
    residual: (&gpu::MetalBuffer, u64),
    y: (&gpu::MetalBuffer, u64),
    d_dim: u32,
    f_dim: u32,
    top_k: u32,
    use_silu: bool,
) -> Result<(), gpu::GpuError> {
    match layout {
        RoutedBlobLayout::GgufQ8_0 => gpu::encode_moe_phase2_q8_0(
            context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim, top_k,
            use_silu,
        ),
        RoutedBlobLayout::GgufQ4K => gpu::encode_moe_phase2_q4_k(
            context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim, top_k,
            use_silu,
        ),
        RoutedBlobLayout::GgufQ6K => gpu::encode_moe_phase2_q6_k(
            context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim, top_k,
            use_silu,
        ),
        RoutedBlobLayout::GgufIq4Nl => gpu::encode_moe_phase2_iq4_nl(
            context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim, top_k,
            use_silu,
        ),
        RoutedBlobLayout::GgufQ2_0 => {
            if top_k == 10 {
                gpu::encode_moe_phase2_q2_0_top10(
                    context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim,
                    top_k, use_silu,
                )
            } else {
                gpu::encode_moe_phase2_ext(
                    context,
                    pass,
                    gpu::MoeExtType::Q2_0,
                    routed,
                    offsets,
                    acts,
                    routing_w,
                    residual,
                    y,
                    d_dim,
                    f_dim,
                    top_k,
                    use_silu,
                )
            }
        }
        // MXFP4 masks compute at a FIXED dispatch width rather than sizing
        // the dispatch to top_k the way the Affine arm below does (`gpt-oss`
        // routes top-4 of 32 experts against the kernel's fixed 8 slots);
        // see the shader's own comment for that specialization.
        RoutedBlobLayout::GgufMxfp4 => gpu::encode_moe_phase2_mxfp4(
            context,
            pass,
            routed,
            offsets,
            acts,
            routing_w,
            residual,
            y,
            d_dim,
            f_dim,
            top_k,
            use_silu,
            offsets.down_b != 0,
        ),
        RoutedBlobLayout::GgufIq3Xxs
        | RoutedBlobLayout::GgufIq4Xs
        | RoutedBlobLayout::GgufIq2S
        | RoutedBlobLayout::GgufIq2Xxs
        | RoutedBlobLayout::GgufIq1M => {
            let kind = match layout {
                RoutedBlobLayout::GgufIq3Xxs => gpu::MoeExtType::Iq3Xxs,
                RoutedBlobLayout::GgufIq4Xs => gpu::MoeExtType::Iq4Xs,
                RoutedBlobLayout::GgufIq2S => gpu::MoeExtType::Iq2S,
                RoutedBlobLayout::GgufIq2Xxs => gpu::MoeExtType::Iq2Xxs,
                _ => gpu::MoeExtType::Iq1M,
            };
            gpu::encode_moe_phase2_ext(
                context, pass, kind, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim,
                top_k, use_silu,
            )
        }
        RoutedBlobLayout::GgufExt(kind) => gpu::encode_moe_phase2_ext(
            context, pass, kind, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim,
            top_k, use_silu,
        ),
        RoutedBlobLayout::Affine => gpu::encode_moe_phase2(
            context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim, top_k,
            use_silu,
        ),
        RoutedBlobLayout::AffineInt3 => gpu::encode_moe_phase2_int3(
            context, pass, routed, offsets, acts, routing_w, residual, y, d_dim, f_dim, top_k,
            use_silu,
        ),
        RoutedBlobLayout::AffineWide(bits) => gpu::encode_moe_phase2_affine_wide(
            context,
            pass,
            u32::from(bits),
            routed,
            offsets,
            acts,
            routing_w,
            residual,
            y,
            d_dim,
            f_dim,
            top_k,
            use_silu,
        ),
    }
}
