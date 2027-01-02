//! Manifest quantization generation across families.

use model_io::ModelFamily;

use super::config::{Gemma4Quant, QuantMode};

/// The `manifest.json -> quant` object for a Gemma 4 install, derived
/// from the checkpoint's own per-tensor bits (slot bits are read from the
/// layer-0 base names; every slot is affine/BF16/group-64 in this format).
/// Production-shape manifests are rejected by `turbospark_model_io` without
/// this object.
pub fn gemma4_manifest_quant(quant: &Gemma4Quant) -> serde_json::Value {
    manifest_quant(quant, ModelFamily::Gemma4)
}

/// [`gemma4_manifest_quant`] for any family. The probe names are the only
/// difference: Qwen 3.6's layer 0 is a LINEAR layer, so its "attention"
/// slot has to be probed at `linear_attn.in_proj_qkv` -- there is no
/// `self_attn.q_proj` under layer 0 at all.
pub fn manifest_quant(quant: &Gemma4Quant, family: ModelFamily) -> serde_json::Value {
    manifest_quant_for(quant, family, true)
}

/// [`manifest_quant`] told whether the model HAS routed experts.
///
/// **`has_experts = false` makes the three MoE slots mirror the attention
/// one, which is `crates/repack` Gotcha 8's `or_attention` rule arriving on
/// the safetensors side.** The GGUF walk learned it in ROADMAP M4, at one
/// five-minute re-stream per slot; this side kept the old shape only because
/// no dense safetensors checkpoint existed until `qwen3_5`, and because its
/// dense path wrote no quant block at all so nothing ever read these.
///
/// A probe here cannot tell "found, at the default width" from "not found":
/// `bits_for` reads the OVERRIDES map, not the tensor list. So denseness is
/// passed in rather than inferred, and a slot describing a component the
/// model does not have says the same thing the attention slot does --
/// executable exactly when the install is.
pub fn manifest_quant_for(
    quant: &Gemma4Quant,
    family: ModelFamily,
    has_experts: bool,
) -> serde_json::Value {
    // The companion dtype and the group size are read off the CHECKPOINT, not
    // written as constants. They used to be `bf16`/64 literals, which was a
    // true statement about every install that existed and became a false one
    // the moment a 1-bit checkpoint could be walked: its companions are FP16
    // at group 128, and a manifest claiming otherwise describes bytes the
    // install does not contain. `model_io::validate_quant` reads exactly
    // these three fields together and refuses any other combination.
    //
    // Keying the dtype on the DEFAULT bits is sound only because
    // `is_supported_affine_shape` has already refused every mixture that
    // would break it: 1 and 2 bits exist at group 128 and nowhere else, and 4
    // and 8 exist at group 64 and nowhere else, so a per-tensor override can
    // change the width within a group size but can never straddle the two
    // shapes. It CAN move between 1 and 2 bits, which share both the group
    // size and the companion dtype, so this stays one answer per install.
    let companions = if quant.default_bits <= 2 {
        "fp16"
    } else {
        "bf16"
    };
    let group_size = quant.group_size;
    let slot = |bits: u32| {
        serde_json::json!({
            "weightBits": bits,
            "scheme": "affine",
            "scaleType": companions,
            "biasType": companions,
            "groupSize": group_size,
        })
    };
    let l0 = "language_model.model.layers.0";
    let (attention, router, shared, routed) = match family {
        // `qwen4_exp` probes at the same four paths, `l0` included. Its layer
        // 0 is LINEAR for the same reason Qwen 3.6's is (`(i + 1) % 4 == 0`
        // puts the first full-attention layer at index 3), it has a gated
        // shared expert, and its routed container is spelled the same.
        //
        // VERIFIED AGAINST THE PUBLISHED TENSOR INDEX, not assumed: all 3,215
        // names carry the `language_model.model.` prefix `l0` already builds.
        // The reference implementation reads them WITHOUT it, because its own
        // `sanitize()` strips the prefix on load -- so the reference is
        // evidence about that reader and not about the artifact, and taking
        // its spelling would have missed every tensor in the file.
        ModelFamily::QwenGdnMoe | ModelFamily::Qwen4Exp => (
            format!("{l0}.linear_attn.in_proj_qkv"),
            format!("{l0}.mlp.gate"),
            format!("{l0}.mlp.shared_expert.gate_proj"),
            format!("{l0}.mlp.switch_mlp.gate_proj"),
        ),
        // `qwen3_5` shares Qwen 3.6's layer 0 (a LINEAR layer, so the
        // attention probe is `in_proj_qkv` and not `self_attn.q_proj`) and
        // is DENSE. Its router and routed-expert probes therefore find
        // nothing and fall back to the default bits, which is the whole
        // model's width -- `crates/repack` Gotcha 8's rule, and the reason
        // `model_io::validate_quant` accepts the 1-bit shape on all five
        // slots. The shared-expert probe deliberately names the DENSE FFN,
        // which does exist, rather than a `shared_expert` path that never
        // will: the slot then reports a width that was actually measured.
        // `ace_flash_loop`'s layers are this family's, tensor for tensor.
        ModelFamily::QwenGdnDense | ModelFamily::AceFlashLoop => (
            format!("{l0}.linear_attn.in_proj_qkv"),
            format!("{l0}.mlp.gate"),
            format!("{l0}.mlp.gate_proj"),
            format!("{l0}.mlp.switch_mlp.gate_proj"),
        ),
        // The `llama` architecture shares Gemma's routed marker but names
        // its router the way Qwen does (`mlp.gate`, from GGUF's
        // `ffn_gate_inp`) and has NO shared expert -- that slot's probe finds
        // nothing and takes the default, which `validate_quant` accepts at
        // 4 or 8 bits either way.
        // `qwen3moe` names every one of these the way the `llama`
        // architecture does, shared expert included (it has none either).
        // Dense `qwen3` shares the same tensor names too (plain
        // `self_attn.q_proj`, dense `mlp.gate_proj`, no router, no shared
        // expert) but has no safetensors path this pass (GGUF only, see
        // `docs/QWEN3_PHASE0.md`), so like gpt-oss below it is grouped with
        // the family whose names it shares rather than given an arm that
        // cannot run.
        ModelFamily::Llama
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen3Dense
        | ModelFamily::Qwen2Dense
        | ModelFamily::MiniMaxM2 => (
            format!("{l0}.self_attn.q_proj"),
            format!("{l0}.mlp.gate"),
            format!("{l0}.mlp.gate_proj"),
            format!("{l0}.experts.switch_glu.gate_proj"),
        ),
        // `deepseek2` reaches this probe through the DeepSeek-VL2 MLX
        // conversion (its GGUF walk states its quant elsewhere). Layer 0 is
        // the dense lead, so the router, shared-expert and routed probes name
        // layer 1, the first MoE layer, with the canonical singular
        // `shared_expert` the header rename wrote
        // (`canonicalize_deepseek_vl2_header`). The attention probe stays on
        // layer 0.
        ModelFamily::Deepseek2 => {
            let l1 = "language_model.model.layers.1";
            (
                format!("{l0}.self_attn.q_proj"),
                format!("{l1}.mlp.gate"),
                format!("{l1}.mlp.shared_expert.gate_proj"),
                format!("{l1}.mlp.switch_mlp.gate_proj"),
            )
        }
        // `muse_glimmer`'s layer 0 IS a plain attention layer, unlike both
        // Qwen halves, so the attention probe is the ordinary
        // `self_attn.q_proj`. It is DENSE, so the router and routed probes
        // find nothing and fall back to the default bits (the whole model's
        // width) -- `crates/repack` Gotcha 8. The shared-expert probe names
        // the DENSE FFN, which exists, so that slot reports a width that was
        // actually measured rather than a default.
        //
        // `spark2_5` is dense the same way and takes the same probe shape.
        // It has no safetensors intake this pass (GGUF only), so the arm is
        // unreachable today; it is written in the shape the future
        // safetensors pass would want rather than parked on another
        // family's arm whose probes name tensors Spark does not have.
        //
        // `qwen3_vl` IS reached today (its pinned witness is an MLX
        // conversion) and its layer 0 is a plain attention layer with dense
        // `mlp.{gate,up,down}_proj`, so it takes this exact shape: the
        // attention probe measures `self_attn.q_proj`, the shared-expert
        // probe measures the dense FFN, and the router/routed probes take
        // the default.
        // `gemma3` (GGUF only this pass) has a plain attention layer 0 and a
        // dense FFN, the same probe shape.
        ModelFamily::MuseGlimmer
        | ModelFamily::Spark25
        | ModelFamily::Qwen3Vl
        | ModelFamily::Gemma3
        // `gemma2` is GGUF-only and dense, the same probe shape.
        | ModelFamily::Gemma2 => (
            format!("{l0}.self_attn.q_proj"),
            format!("{l0}.mlp.gate"),
            format!("{l0}.mlp.gate_proj"),
            format!("{l0}.experts.switch_glu.gate_proj"),
        ),
        // `flint`'s layers 0 and 1 are DENSE (`mlp_only_layers`), so the
        // router, shared-expert and routed probes must name layer 2, the
        // first MoE layer; every other arm probes layer 0. The attention
        // probe stays on layer 0, which is a plain `self_attn.q_proj`.
        // Names carry the canonical `language_model.` prefix because
        // `canonicalize_flint_header` has already renamed the header.
        // Layer 0 is the dense lead, as `flint`'s first two are, so the MoE
        // probes name layer 1. The names are canonical by now: the header
        // was renamed from `shared_experts`. The router's probe reports the
        // model's default for a BF16 tensor with no companions, which equals
        // the attention slot and so reads as defaulted (`validate_quant`):
        // the truth, since no router kernel runs for this family.
        ModelFamily::UnlimitedOcr2 => {
            let l1 = "language_model.model.layers.1";
            (
                format!("{l0}.self_attn.q_proj"),
                format!("{l1}.mlp.gate"),
                format!("{l1}.mlp.shared_expert.gate_proj"),
                format!("{l1}.mlp.switch_mlp.gate_proj"),
            )
        }
        // `inkling2_loop` has its own writer; these name its real layer-0
        // tensors so a probe reports the checkpoint's truth (BF16 attention
        // and router, no shared expert, stacked routed experts) if ever run.
        ModelFamily::Inkling2Loop => {
            let p = "model.llm.layers.0";
            (
                format!("{p}.attn.wq_du"),
                format!("{p}.mlp.gate"),
                format!("{p}.mlp.shared_expert.gate_proj"),
                format!("{p}.mlp.experts.w13_weight"),
            )
        }
        // `mistral_large5`'s layer 0 is a gated DeltaProduct layer whose one
        // trunk matrix in is `wqkv_gate`. Its first MoE layer is 3 (the
        // published `hybrid_layer_pattern`), so the MoE probes name it. The
        // shared expert has no gate (`shared_experts.w1` is its up side) and
        // the routed planes are `switch_mlp.w1`/`w2`, likewise gateless.
        ModelFamily::MistralLarge5 => {
            let l3 = "language_model.model.layers.3";
            (
                format!("{l0}.self_attn.wqkv_gate"),
                format!("{l3}.mlp.gate"),
                format!("{l3}.mlp.shared_experts.w1"),
                format!("{l3}.mlp.switch_mlp.w1"),
            )
        }
        // `nemotron_h`'s layer 0 is a Mamba-2 layer, whose largest matrix is
        // `in_proj`; layer 1 is the first MoE layer.
        ModelFamily::NemotronH => {
            let l1 = "language_model.model.layers.1";
            (
                format!("{l0}.mamba.in_proj"),
                format!("{l1}.mlp.gate"),
                format!("{l1}.mlp.shared_expert.up_proj"),
                format!("{l1}.mlp.switch_mlp.up_proj"),
            )
        }
        ModelFamily::Flint => {
            let l2 = "language_model.model.layers.2";
            (
                format!("{l0}.self_attn.q_proj"),
                format!("{l2}.mlp.gate"),
                format!("{l2}.mlp.shared_expert.gate_proj"),
                format!("{l2}.mlp.switch_mlp.gate_proj"),
            )
        }
        // `lfm3`'s layer 0 is a SHORT-CONV layer with no `self_attn` at all,
        // so the attention probe names layer 2, the first attention layer
        // (`config.layer_types`). The shared-expert probe measures the dense
        // FFN's gate, `feed_forward.w1`, which exists on every layer; the
        // router and routed probes find nothing and take the default, the
        // muse/spark rule for a dense family (`crates/repack` Gotcha 8).
        ModelFamily::Lfm3 => (
            "language_model.model.layers.2.self_attn.q_proj".to_string(),
            format!("{l0}.mlp.gate"),
            format!("{l0}.feed_forward.w1"),
            format!("{l0}.experts.switch_glu.gate_proj"),
        ),
        // gpt-oss has no safetensors path at all (it is GGUF-only here), so
        // it never reaches this probe; grouped with the families whose names
        // it shares rather than given an arm that cannot run.
        ModelFamily::Gemma4 | ModelFamily::DeepseekV4Flash | ModelFamily::GptOss => (
            format!("{l0}.self_attn.q_proj"),
            format!("{l0}.router.proj"),
            format!("{l0}.mlp.gate_proj"),
            format!("{l0}.experts.switch_glu.gate_proj"),
        ),
    };
    if quant.mode == QuantMode::Mxfp4 {
        return mxfp4_manifest_quant(
            quant,
            family,
            has_experts,
            [&attention, &router, &shared, &routed],
        );
    }
    // The three MoE slots mirror ATTENTION when there are no experts: see
    // this function's doc, and `crates/repack` Gotcha 8 for what refusing
    // them instead cost the GGUF side.
    // A resident tensor at a shape with no kernel of its own is written at
    // its lossless form (`pass_through_packed`), so its slot states that
    // width. Only the parsers that admit such shapes let one get here; for
    // every other family this is the declared width unchanged.
    let written = |probe: &str| quant.written_bits(probe);
    let attention_bits = written(&attention);
    // Routed experts are copied as declared (`expert_blobs.rs`), never
    // re-expressed, so that slot keeps the source width.
    let moe_slot = |probe: &str, resident: bool| {
        if !has_experts {
            slot(attention_bits)
        } else if resident {
            slot(written(probe))
        } else {
            slot(quant.bits_for(probe))
        }
    };
    // `qwen4_exp`'s router is force-quantized to INT8 at write time
    // regardless of what the checkpoint's own config declares
    // (`narrow.rs`'s `quantize_gating_matrix_int8`, called from
    // `orchestrate.rs` because this family's real checkpoint ships the
    // router raw rather than U32-prepacked). Its manifest slot states that
    // unconditionally instead
    // of trusting `quant.bits_for`, which for this checkpoint reports the
    // model's default width and not the router's -- mirroring the GGUF
    // walk's router slot, which is also a stated fact about the bytes rather
    // than a probe (`crates/repack` CLAUDE.md Gotcha 6).
    let router_slot = if !has_experts {
        slot(attention_bits)
    } else if matches!(
        family,
        ModelFamily::Qwen4Exp | ModelFamily::Flint | ModelFamily::Deepseek2
    ) {
        // `flint` ships its router as an unquantized BF16 gate that the
        // writer force-quantizes to INT8 (`int8_force_targets`), so the
        // probe would report the model's 4-bit default for a tensor that
        // carries no companions and `validate_quant` would refuse the
        // install. State the width of the bytes written, as `qwen4_exp` does.
        slot(8)
    } else if family == ModelFamily::NemotronH {
        // Written FP32 (`is_nemotron_h_fp32_tensor`).
        serde_json::json!({
            "weightBits": 32,
            "scheme": "raw",
            "scaleType": "none",
            "biasType": "none",
            "groupSize": 0,
        })
    } else {
        slot(quant.bits_for(&router))
    };
    serde_json::json!({
        "embedding": slot(written("language_model.model.embed_tokens")),
        "attention": slot(attention_bits),
        "router": router_slot,
        "sharedExpert": moe_slot(&shared, true),
        "routedExpert": moe_slot(&routed, false),
    })
}

/// The quant object for an MLX mxfp4 checkpoint, stated as what the writer
/// PUTS ON DISK rather than what the source declared, since the two differ:
///
/// - a resident tensor that is mxfp4 at source is dequantized to BF16
///   (`orchestrate.rs`'s `read_mxfp4_as_bf16`), and one that was never
///   quantized stays BF16, so either way its slot is raw BF16. The probe
///   cannot tell those two apart and does not need to;
/// - routed experts are re-blocked to GGUF MXFP4 (`expert_blobs.rs`);
/// - a per-tensor override is affine at its own bits and group size, with
///   BF16 companions (`pass_through_packed` refuses anything else).
fn mxfp4_manifest_quant(
    quant: &Gemma4Quant,
    family: ModelFamily,
    has_experts: bool,
    [attention, router, shared, routed]: [&str; 4],
) -> serde_json::Value {
    let raw_bf16 = serde_json::json!({
        "weightBits": 16,
        "scheme": "raw",
        "scaleType": "none",
        "biasType": "none",
        "groupSize": 0,
    });
    let resident = |probe: &str| {
        if quant.is_mxfp4(probe) {
            raw_bf16.clone()
        } else {
            serde_json::json!({
                "weightBits": quant.bits_for(probe),
                "scheme": "affine",
                "scaleType": "bf16",
                "biasType": "bf16",
                "groupSize": quant.group_for(probe),
            })
        }
    };
    let attention_slot = resident(attention);
    let (router, shared, routed) = if has_experts {
        let routed = if quant.is_mxfp4(routed) {
            serde_json::json!({
                "weightBits": 0,
                "scheme": "gguf",
                "ggmlType": "mxfp4",
                "scaleType": "inline",
                "biasType": "inline",
                "groupSize": 0,
            })
        } else {
            resident(routed)
        };
        // `mistral_large5`'s raw BF16 router is force-quantized to INT8 group
        // 64 (`int8_force_targets`); the probe would read it as an unlisted
        // tensor and report raw BF16, so the slot states the bytes written,
        // as the affine path does for `flint`.
        let router = if family == ModelFamily::MistralLarge5 {
            serde_json::json!({
                "weightBits": 8,
                "scheme": "affine",
                "scaleType": "bf16",
                "biasType": "bf16",
                "groupSize": 64,
            })
        } else {
            resident(router)
        };
        (router, resident(shared), routed)
    } else {
        let mirror = attention_slot.clone();
        (mirror.clone(), mirror.clone(), mirror)
    };
    serde_json::json!({
        "embedding": resident("language_model.model.embed_tokens"),
        "attention": attention_slot,
        "router": router,
        "sharedExpert": shared,
        "routedExpert": routed,
    })
}

#[cfg(test)]
mod qwen4_written_width_tests {
    use super::manifest_quant_for;
    use crate::gemma4_checkpoint::config::parse_qwen4_quantization;
    use model_io::ModelFamily;

    /// A 3-bit default with 5-bit routed `down` and 8-bit group-128 shared
    /// experts: resident slots state the re-expressed width (3 -> 4,
    /// 8@128 -> 8@64), the routed slot the width copied into the blobs.
    #[test]
    fn qwen4_slots_state_the_widths_written() {
        let json = r#"{"quantization": {"group_size": 64, "bits": 3,
            "language_model.model.layers.0.mlp.shared_expert.gate_proj": {"group_size": 128, "bits": 8},
            "language_model.model.layers.0.mlp.switch_mlp.gate_proj": {"group_size": 64, "bits": 5}
        }}"#;
        let quant = parse_qwen4_quantization(json).expect("admitted");
        let m = manifest_quant_for(&quant, ModelFamily::Qwen4Exp, true);
        assert_eq!(m["attention"]["weightBits"], 4);
        assert_eq!(m["embedding"]["weightBits"], 4);
        assert_eq!(m["sharedExpert"]["weightBits"], 8);
        assert_eq!(m["sharedExpert"]["groupSize"], 64);
        assert_eq!(m["routedExpert"]["weightBits"], 5);
        assert_eq!(m["router"]["weightBits"], 8);
    }
}

#[cfg(test)]
mod qwen_gdn_dense_written_width_tests {
    use super::manifest_quant_for;
    use crate::gemma4_checkpoint::config::parse_qwen_gdn_dense_quantization;
    use model_io::ModelFamily;

    /// Lumine2's 6-bit build is written at INT8 group 64, so every slot,
    /// the embedding included, must say 8 or `validate_quant` refuses the
    /// install at load.
    #[test]
    fn six_bit_dense_slots_state_int8() {
        let json = r#"{"quantization": {"group_size": 64, "bits": 6, "mode": "affine"}}"#;
        let quant = parse_qwen_gdn_dense_quantization(json).expect("admitted");
        let m = manifest_quant_for(&quant, ModelFamily::QwenGdnDense, false);
        for slot in [
            "embedding",
            "attention",
            "router",
            "sharedExpert",
            "routedExpert",
        ] {
            assert_eq!(m[slot]["weightBits"], 8, "{slot}");
            assert_eq!(m[slot]["groupSize"], 64, "{slot}");
        }
    }

    /// Ajax-9B's 4-bit build: 8-bit default, 4-bit group-128 matrices and a
    /// 4-bit group-32 embedding, which is stored as Q4_1.
    #[test]
    fn a_group_32_embedding_is_admitted_and_a_group_32_projection_is_not() {
        let json = |name: &str| {
            format!(
                r#"{{"quantization": {{"group_size": 64, "bits": 8, "mode": "affine",
                "language_model.model.layers.0.mlp.up_proj": {{"group_size": 128, "bits": 4}},
                "{name}": {{"group_size": 32, "bits": 4}}}}}}"#
            )
        };
        let quant =
            parse_qwen_gdn_dense_quantization(&json("language_model.model.embed_tokens")).unwrap();
        assert_eq!(quant.group_for("language_model.model.embed_tokens"), 32);
        assert_eq!(
            quant.group_for("language_model.model.layers.0.mlp.up_proj"),
            128
        );
        let m = manifest_quant_for(&quant, ModelFamily::QwenGdnDense, false);
        assert_eq!(m["embedding"]["weightBits"], 4);
        let err =
            parse_qwen_gdn_dense_quantization(&json("language_model.model.layers.0.mlp.gate_proj"))
                .unwrap_err();
        assert!(err.to_string().contains("at group 32"), "{err}");
    }
}
