//! GGUF manifest quantization spec generation.

use std::collections::BTreeMap;

use super::plan::Plan;
use super::types::ggml_scheme_name;
use crate::gguf_header::GgufHeader;

/// The `manifest.json -> quant` object for a GGUF-sourced install.
pub fn gguf_manifest_quant(header: &GgufHeader, plan: &Plan<'_>) -> serde_json::Value {
    let type_of = |suffixes: &[&str]| {
        header
            .tensors
            .iter()
            .find(|(name, _)| suffixes.iter().any(|s| name.ends_with(s)))
            .map(|(_, i)| ggml_scheme_name(i.ggml_type))
            .unwrap_or("absent")
    };
    // THE BIAS PLANES ARE COMPANIONS, NOT A QUANTIZATION SCHEME, and counting
    // them here put `F32` in the routed slot's type list and stopped a
    // perfectly runnable `gpt-oss` install at `validate_quant` (ROADMAP M5).
    //
    // The slot answers one question -- "does this type have the kernels its
    // slot needs" -- and a bias needs none: `moe_gguf.metal` reads it as a
    // plain `device const float*` off an offset the WEIGHT's kernel already
    // resolved. It is the same relationship the affine layout's `gate_scales`
    // has to its packed run, and those have never been counted either; they
    // only escaped notice because an affine blob's sources are not GGUF
    // tensors at all, so this loop never saw one.
    //
    // Keyed on the ROLE rather than on the dtype (`!= F32`) so that a future
    // checkpoint shipping BF16 biases, or an F32 weight, is classified by what
    // the sub-tensor IS rather than by what it happens to be stored as.
    let mut routed_counts: BTreeMap<&str, usize> = BTreeMap::new();
    for sources in plan.routed.values() {
        for s in sources {
            if s.roles.iter().all(|r| r.ends_with("_biases")) {
                continue;
            }
            *routed_counts
                .entry(ggml_scheme_name(header.tensors[s.name].ggml_type))
                .or_default() += 1;
        }
    }
    let mut routed_types: Vec<&str> = routed_counts.keys().copied().collect();
    routed_types.sort_by_key(|t| std::cmp::Reverse(routed_counts[t]));
    // Gemma 3's Q5_0 matrices are dequantized to BF16 at repack
    // (`transcode::gemma3_tensor_is_transcoded`), so a slot probing one
    // describes a raw BF16 matrix, which the resident BF16 GEMV serves.
    let gemma3 = header.architecture() == Some("gemma3");
    // Qwen4Exp BF16 sources (unsloth's UD-Q8_K_XL keeps attention, the GDN
    // and indexer projections and the shared experts BF16) pass through the
    // walk as raw BF16 resident matrices, so their slot is raw 16-bit too.
    // Declared as GGUF `BF16` it named a block type with no kernel, and
    // `validate_quant` refused a 58 GiB install after the download. Scoped to
    // the family that was run end to end, as the Gemma 3 rule is.
    let qwen4exp = header.architecture() == Some("qwen4exp");
    let slot = |ggml: &str| {
        if (gemma3 && ggml == "Q5_0") || (qwen4exp && ggml == "BF16") {
            return serde_json::json!({
                "weightBits": 16,
                "scheme": "raw",
                "scaleType": "none",
                "biasType": "none",
                "groupSize": 0,
            });
        }
        serde_json::json!({
            "weightBits": 0,
            "scheme": "gguf",
            "ggmlType": ggml,
            "scaleType": "inline",
            "biasType": "inline",
            "groupSize": 0,
        })
    };
    // Nemotron-H's resident matrices of these types are written as Q8_0
    // (`transcode::nemotron_h_widens_to_q8_0`).
    let nemotron_h = header.architecture() == Some("nemotron_h_moe");
    let written = |source: &'static str| match source {
        "Q4_0" | "Q5_0" | "IQ4_NL" if nemotron_h => "Q8_0",
        other => other,
    };
    let attention = written(type_of(&["attn_q.weight", "attn_qkv.weight"]));

    // EVERY SLOT NAMING A COMPONENT THE MODEL DOES NOT HAVE FALLS BACK TO
    // THE ATTENTION TYPE, and this is the rule rather than three patches.
    //
    // `manifest.quant` has five fixed slots and no architecture has all five.
    // A probe that finds nothing answers "absent", `validate_quant` refuses
    // "absent" because it is not a block type with a kernel, and a perfectly
    // runnable install fails to load with a message about a component it
    // never had. That has now happened three times, each found by the next
    // real checkpoint: the Qwen hybrid wrote `absent` for attention and
    // shared expert because it probed hardcoded `blk.0.` names on a model
    // whose layer 0 has no `attn_q` (AGENTS.md); Mixtral has no shared expert
    // at all; and ROADMAP M4's dense Mistral has neither a router nor routed
    // experts.
    //
    // Attention is the right fallback because it is executable exactly when
    // the install is, and because the resident core is what a reader would
    // take an inapplicable slot to describe. It is a defaulted statement, not
    // a measured one, so anything reading these slots for a DISPATCH must
    // read the resident index or `packed_experts/layout.json` instead
    // (crate Gotcha 10 already requires that).
    //
    // Worth knowing why the dense case surfaced only now: `is_production_arch`
    // keys on (num_layers, hidden_size), and Mistral 7B's (32, 4096) is
    // Mixtral 8x7B's exactly, so it is the first dense file held to the
    // production manifest rules at all. TinyLlama's (22, 2048) matches no
    // baseline and skips the check entirely.
    let or_attention = |found: &'static str| if found == "absent" { attention } else { found };

    let router_source = or_attention(type_of(&["ffn_gate_inp.weight"]));
    let router = if nemotron_h || header.architecture() == Some("minimax-m2") {
        serde_json::json!({"weightBits": 32, "scheme": "raw", "scaleType": "none", "biasType": "none", "groupSize": 0})
    } else if router_source == "F32" || (router_source == "F16" && !qwen4exp) {
        // What the walk writes for a float router. Qwen4Exp's own F16 arm
        // makes BF16 instead, which no router kernel reads.
        serde_json::json!({
            "weightBits": 8,
            "scheme": "affine",
            "scaleType": "bf16",
            "biasType": "bf16",
            "groupSize": 64,
        })
    } else {
        slot(router_source)
    };
    let shared = or_attention(if nemotron_h {
        written(type_of(&["ffn_up_shexp.weight"]))
    } else {
        type_of(&["ffn_gate.weight", "ffn_gate_shexp.weight"])
    });
    let routed_types: Vec<&str> = if routed_types.is_empty() {
        vec![attention]
    } else {
        routed_types
    };
    let routed_slot = {
        let mut v = slot(routed_types[0]);
        if routed_types.len() > 1 {
            v["ggmlTypes"] = serde_json::json!(routed_types);
        }
        v
    };
    serde_json::json!({
        "embedding": slot(type_of(&["token_embd.weight"])),
        "attention": slot(attention),
        "router": router,
        "sharedExpert": slot(shared),
        "routedExpert": routed_slot,
    })
}

#[cfg(test)]
mod tests {
    use super::super::plan::RoutedSource;
    use super::*;
    use crate::gguf_header::{GgufTensorInfo, GgufValue};

    const F32: u32 = 0;
    const Q8_0: u32 = 8;
    const BF16: u32 = 30;

    /// The UD-Q8_K_XL shape in miniature: BF16 attention and shared expert,
    /// Q8_0 embedding and routed experts, F32 router.
    fn header(arch: &str) -> GgufHeader {
        let info = |ggml_type| GgufTensorInfo {
            ggml_type,
            dims: vec![64, 64],
            offset: 0,
        };
        let mut tensors = BTreeMap::new();
        for (name, t) in [
            ("token_embd.weight", Q8_0),
            ("blk.3.attn_q.weight", BF16),
            ("blk.0.ffn_gate_inp.weight", F32),
            ("blk.0.ffn_gate_shexp.weight", BF16),
            ("blk.0.ffn_gate_exps.weight", Q8_0),
        ] {
            tensors.insert(name.to_string(), info(t));
        }
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".to_string(),
            GgufValue::String(arch.to_string()),
        );
        GgufHeader {
            version: 3,
            metadata,
            tensors,
            alignment: 32,
            data_region_start: 0,
        }
    }

    fn quant(header: &GgufHeader) -> serde_json::Value {
        let mut routed = BTreeMap::new();
        routed.insert(
            0,
            vec![RoutedSource {
                name: "blk.0.ffn_gate_exps.weight",
                roles: vec!["gate"],
            }],
        );
        let plan = Plan {
            resident: Vec::new(),
            ngram: None,
            routed,
            ignored: Vec::new(),
            rope_freqs: None,
            muse_qk_norms: Vec::new(),
            mtp_routed: Vec::new(),
        };
        gguf_manifest_quant(header, &plan)
    }

    /// The only form `validate_quant` admits for an unquantized 16-bit slot
    /// (its `raw_bf16` arm, on embedding, attention and shared expert).
    fn raw16() -> serde_json::Value {
        serde_json::json!({
            "weightBits": 16, "scheme": "raw", "scaleType": "none",
            "biasType": "none", "groupSize": 0,
        })
    }

    #[test]
    fn qwen4exp_bf16_slots_are_declared_raw_bf16() {
        let q = quant(&header("qwen4exp"));
        assert_eq!(q["attention"], raw16());
        assert_eq!(q["sharedExpert"], raw16());
        assert_eq!(q["embedding"]["ggmlType"], "Q8_0");
        assert_eq!(q["routedExpert"]["ggmlType"], "Q8_0");
        assert_eq!(q["router"]["scheme"], "affine");
    }

    /// Another family's BF16 keeps its GGUF declaration (and its refusal):
    /// only Qwen4Exp's BF16 path was run end to end.
    #[test]
    fn other_families_keep_the_gguf_bf16_declaration() {
        let q = quant(&header("qwen35moe"));
        assert_eq!(q["attention"]["scheme"], "gguf");
        assert_eq!(q["attention"]["ggmlType"], "BF16");
    }

    /// The walk narrows an F16 router to INT8 exactly as it does an F32 one,
    /// except on Qwen4Exp, whose F16 tensors all become BF16.
    #[test]
    fn an_f16_router_is_declared_as_the_int8_the_walk_writes() {
        let router = |arch: &str| {
            let mut h = header(arch);
            h.tensors
                .get_mut("blk.0.ffn_gate_inp.weight")
                .unwrap()
                .ggml_type = 1;
            quant(&h)["router"].clone()
        };
        assert_eq!(router("llama"), quant(&header("llama"))["router"]);
        assert_eq!(router("llama")["weightBits"], 8);
        assert_eq!(router("qwen4exp")["ggmlType"], "F16");
    }
}
