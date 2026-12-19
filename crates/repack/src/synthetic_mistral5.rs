//! Builds a tiny `mistral_large5` install through the REAL checkpoint walk,
//! in the published checkpoint's own form: `language_model.*` names, affine
//! 8-bit group-64 trunk matrices each with its own per-tensor quantization
//! entry, MXFP4 routed experts with no gate (`switch_mlp.w1`/`w2`), a raw
//! BF16 router, and the F32 tensors with no `.weight` suffix (wide-residual
//! logits, `A_log`, `dt_bias`, `router_biases`). The quantization block goes
//! through `parse_mistral_large5_quantization`, so the re-expression into the
//! mxfp4-default form is on the path a test exercises.
//!
//! Shapes and dtypes follow the published safetensors headers at fixture
//! scale. Layers are `M-*EMME` (GDP + dense, NoPE MQA + MoE, GDP with no FFN,
//! GDP + MoE), so the two routed layers are checkpoint layers 1 and 3 and
//! their blobs are positions 0 and 1. The MTP head's experts are position 2. A
//! vision tensor and a projector tensor ride along to prove they are left out
//! by name.
//!
//! Weights are deterministic but NOT trained: assert on structure, never on
//! generated text (AGENTS.md Gotcha 12).

use compute::f32_to_bf16;
use model_io::ArchConfig;

use crate::gemma4_checkpoint::{write_gemma4_install, write_gemma4_install_streamed, Gemma4Shards};
use crate::ranged_download::MemoryRangeSource;
use crate::safetensors_header::parse_header;
use crate::synthetic_qwen::moe_mxfp4::expert_mxfp4_pair;
use crate::synthetic_tensors::{
    assemble_safetensors, bf16_vector, deterministic_row, int8_triple, u16_le, Tensor,
};

const HIDDEN: usize = 64;
const NUM_HEADS: usize = 2;
const HEAD_DIM: usize = 32;
const LIN_HEADS: usize = 2;
const LIN_K_DIM: usize = 32;
const LIN_V_DIM: usize = 32;
/// Not 1: one Householder step is exactly gated DeltaNet, so 2 keeps the
/// fixture on the shape that differs.
const HOUSEHOLDER: usize = 2;
const CONV: usize = 4;
const STREAMS: usize = 3;
const NUM_EXPERTS: usize = 8;
const TOP_K: i64 = 2;
/// The routed AND shared expert width.
const MOE_INTER: usize = 64;
const LATENT: usize = 64;
/// The dense FFN's width, distinct from the shared expert's on purpose.
const DENSE_INTER: usize = 128;
const INDEX_HEADS: usize = 2;
const INDEX_DIM: usize = 32;
const INDEX_TOP_K: i64 = 8;
/// GDP + dense, NoPE MQA + MoE, GDP + none, GDP + MoE.
pub const TINY_MISTRAL5_PATTERN: &str = "M-*EMME";

/// A tiny `mistral_large5` config. Every behavioural field takes the real
/// baseline's value; only shapes shrink. `attention_scale` is
/// `HEAD_DIM^-0.5`, which is not a binary fraction at 32, so it is pinned to
/// the baseline's 0.0625 instead (AGENTS.md Gotcha 24).
pub fn tiny_mistral5_arch(vocab_size: i64) -> ArchConfig {
    let (mask, ffn) =
        model_io::mistral5_layer_pattern(TINY_MISTRAL5_PATTERN).expect("tiny pattern parses");
    let mut a = model_io::mistral5_nano_95b_a7b();
    a.hidden_size = HIDDEN as i64;
    a.intermediate_size = MOE_INTER as i64;
    a.moe_intermediate_size = MOE_INTER as i64;
    a.num_heads = NUM_HEADS as i64;
    a.num_kv_heads = 1;
    a.num_full_kv_heads = 1;
    a.head_dim = HEAD_DIM as i64;
    a.full_head_dim = HEAD_DIM as i64;
    a.vocab_size = vocab_size;
    a.num_layers = mask.len() as i64;
    a.num_experts = NUM_EXPERTS as i64;
    a.top_k_experts = TOP_K;
    a.full_attention_layer_mask = mask;
    a.linear_attention.num_k_heads = LIN_HEADS as i64;
    a.linear_attention.num_v_heads = LIN_HEADS as i64;
    a.linear_attention.key_head_dim = LIN_K_DIM as i64;
    a.linear_attention.value_head_dim = LIN_V_DIM as i64;
    a.linear_attention.conv_kernel_size = CONV as i64;
    a.mistral5.ffn_layer_kinds = ffn;
    a.mistral5.dense_intermediate_size = DENSE_INTER as i64;
    a.mistral5.num_residual_streams = STREAMS as i64;
    a.mistral5.num_householder = HOUSEHOLDER as i64;
    a.mistral5.moe_latent_size = LATENT as i64;
    a.mistral5.index_n_heads = INDEX_HEADS as i64;
    a.mistral5.index_head_dim = INDEX_DIM as i64;
    a.mistral5.index_top_k = INDEX_TOP_K;
    a
}

fn f32_vector(name: &str, n: usize, center: f32, seed: u64) -> Tensor {
    let bytes = deterministic_row(seed, n)
        .iter()
        .flat_map(|&j| (center + j * 0.5).to_le_bytes())
        .collect();
    Tensor {
        name: name.to_string(),
        dtype: "F32",
        shape: vec![n as u64],
        bytes,
    }
}

fn bf16_shaped(name: &str, shape: &[usize], seed: u64) -> Tensor {
    let n = shape.iter().product();
    let mut t = bf16_vector(name, n, 0.0, seed);
    t.shape = shape.iter().map(|&d| d as u64).collect();
    t
}

/// The three logits one wide-residual site carries (`shortcut` reads only).
fn wide_residual(ts: &mut Vec<Tensor>, prefix: &str, read_only: bool, seed: u64) {
    ts.push(f32_vector(
        &format!("{prefix}.read_logit"),
        STREAMS,
        0.0,
        seed,
    ));
    if !read_only {
        ts.push(f32_vector(
            &format!("{prefix}.write_logit"),
            STREAMS,
            0.0,
            seed + 1,
        ));
        ts.push(f32_vector(
            &format!("{prefix}.retention_logit"),
            STREAMS,
            2.0,
            seed + 2,
        ));
    }
}

/// The tensors of one routed MoE block under `prefix` (`...mlp`). The MTP
/// head's has no residual streams, so no shortcut read either.
fn moe_block(ts: &mut Vec<Tensor>, prefix: &str, trunk: bool, experts: usize, seed: u64) {
    ts.push(bf16_shaped(
        &format!("{prefix}.gate.weight"),
        &[experts, HIDDEN],
        seed,
    ));
    ts.push(f32_vector(
        &format!("{prefix}.router_biases"),
        experts,
        0.0,
        seed + 1,
    ));
    ts.extend(int8_triple(
        &format!("{prefix}.routed_expert_down_proj.weight"),
        LATENT,
        HIDDEN,
        seed + 2,
    ));
    ts.extend(int8_triple(
        &format!("{prefix}.routed_expert_up_proj.weight"),
        HIDDEN,
        LATENT,
        seed + 3,
    ));
    ts.push(bf16_vector(
        &format!("{prefix}.routed_expert_norm.weight"),
        LATENT,
        1.0,
        seed + 4,
    ));
    ts.extend(int8_triple(
        &format!("{prefix}.shared_experts.w1.weight"),
        MOE_INTER,
        HIDDEN,
        seed + 5,
    ));
    ts.extend(int8_triple(
        &format!("{prefix}.shared_experts.w2.weight"),
        HIDDEN,
        MOE_INTER,
        seed + 6,
    ));
    // Far from 1, unlike the other norms: reading one of those here instead
    // would otherwise move the router by less than the tests can see.
    let mut shortcut = bf16_vector(
        &format!("{prefix}.shortcut_norm.weight"),
        HIDDEN,
        1.0,
        seed + 7,
    );
    let spread: Vec<u16> = deterministic_row(seed + 7, HIDDEN)
        .iter()
        .map(|&j| f32_to_bf16(1.0 + j * 0.5))
        .collect();
    shortcut.bytes = u16_le(&spread);
    ts.push(shortcut);
    if trunk {
        wide_residual(
            ts,
            &format!("{prefix}.shortcut_wide_residual"),
            true,
            seed + 8,
        );
    }
    // Gateless: `w1` is up (`[E, inter, latent]`), `w2` down.
    ts.extend(expert_mxfp4_pair(
        &format!("{prefix}.switch_mlp.w1.weight"),
        experts,
        MOE_INTER,
        LATENT,
        seed + 9,
    ));
    ts.extend(expert_mxfp4_pair(
        &format!("{prefix}.switch_mlp.w2.weight"),
        experts,
        LATENT,
        MOE_INTER,
        seed + 10,
    ));
}

/// One NoPE MQA mixer and its key indexer under `sa` (`...self_attn`).
fn mqa_block(ts: &mut Vec<Tensor>, sa: &str, seed: u64) {
    // NoPE MQA: q for every head, one K and one V head.
    ts.extend(int8_triple(
        &format!("{sa}.qkv_proj.weight"),
        (NUM_HEADS + 2) * HEAD_DIM,
        HIDDEN,
        seed + 20,
    ));
    ts.extend(int8_triple(
        &format!("{sa}.o_proj.weight"),
        HIDDEN,
        NUM_HEADS * HEAD_DIM,
        seed + 21,
    ));
    let ix = format!("{sa}.indexer");
    ts.extend(int8_triple(
        &format!("{ix}.wq_b.weight"),
        INDEX_HEADS * INDEX_DIM,
        HIDDEN,
        seed + 22,
    ));
    ts.push(bf16_shaped(
        &format!("{ix}.wk.weight"),
        &[INDEX_DIM, HIDDEN],
        seed + 23,
    ));
    ts.push(bf16_shaped(
        &format!("{ix}.weights_proj.weight"),
        &[INDEX_HEADS, HIDDEN],
        seed + 24,
    ));
    for (i, (norm, width)) in [("q_input_norm", HIDDEN), ("k_norm", INDEX_DIM)]
        .into_iter()
        .enumerate()
    {
        let s = seed + 25 + 2 * i as u64;
        ts.push(bf16_vector(&format!("{ix}.{norm}.weight"), width, 1.0, s));
        ts.push(bf16_vector(&format!("{ix}.{norm}.bias"), width, 0.0, s + 1));
    }
}

/// What a synthetic checkpoint carries and which writer takes it.
#[derive(Clone, Copy, Default)]
pub struct SyntheticMistral5 {
    /// Leave the MTP head out of the checkpoint, as the trunk-only
    /// conversions do.
    pub headless: bool,
    /// Drop this one tensor (and its companions), for the refusal tests.
    pub omit: Option<&'static str>,
    /// Take the streamed writer, which is the one every real install uses.
    pub streamed: bool,
    /// Experts per routed layer, for the slot-policy tests. `None` is the 8
    /// every other test uses.
    pub experts: Option<usize>,
}

/// Writes a tiny `mistral_large5` `.gturbo` install with its MTP head and
/// returns the config to open it.
pub fn build_synthetic_mistral5_install(
    dir: &std::path::Path,
    vocab_size: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    build_synthetic_mistral5_install_with(dir, vocab_size, model_id, Default::default())
}

/// [`build_synthetic_mistral5_install`] with the head, a tensor or the writer
/// varied.
pub fn build_synthetic_mistral5_install_with(
    dir: &std::path::Path,
    vocab_size: i64,
    model_id: &str,
    options: SyntheticMistral5,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    let mut arch = tiny_mistral5_arch(vocab_size);
    let experts = options.experts.unwrap_or(NUM_EXPERTS);
    arch.num_experts = experts as i64;
    let vocab = vocab_size as usize;
    let lm = "language_model.model";
    let mut ts: Vec<Tensor> = Vec::new();

    ts.extend(int8_triple(
        &format!("{lm}.embed_tokens.weight"),
        vocab,
        HIDDEN,
        1,
    ));
    ts.extend(int8_triple(
        "language_model.lm_head.weight",
        vocab,
        HIDDEN,
        2,
    ));
    ts.push(bf16_vector(&format!("{lm}.norm.weight"), HIDDEN, 1.0, 3));
    wide_residual(&mut ts, &format!("{lm}.wide_residual_readout"), true, 4);

    for (l, (&mixer, &ffn)) in arch
        .full_attention_layer_mask
        .iter()
        .zip(&arch.mistral5.ffn_layer_kinds)
        .enumerate()
    {
        let p = format!("{lm}.layers.{l}");
        let seed = 1000 * (l as u64 + 1);
        ts.push(bf16_vector(
            &format!("{p}.input_layernorm.weight"),
            HIDDEN,
            1.0,
            seed,
        ));
        wide_residual(
            &mut ts,
            &format!("{p}.attention_wide_residual"),
            false,
            seed + 1,
        );
        let sa = format!("{p}.self_attn");
        if mixer == 7 {
            let conv_dim =
                LIN_HEADS * LIN_K_DIM * (1 + HOUSEHOLDER) + LIN_HEADS * HOUSEHOLDER * LIN_V_DIM;
            let out_dim = LIN_HEADS * LIN_V_DIM;
            ts.extend(int8_triple(
                &format!("{sa}.wqkv_gate.weight"),
                conv_dim + out_dim,
                HIDDEN,
                seed + 10,
            ));
            ts.push(bf16_shaped(
                &format!("{sa}.w_decay_beta.weight"),
                &[LIN_HEADS * (1 + HOUSEHOLDER), HIDDEN],
                seed + 11,
            ));
            ts.push(bf16_shaped(
                &format!("{sa}.conv1d.weight"),
                &[conv_dim, CONV, 1],
                seed + 12,
            ));
            ts.push(f32_vector(
                &format!("{sa}.A_log"),
                LIN_HEADS,
                0.0,
                seed + 13,
            ));
            ts.push(f32_vector(
                &format!("{sa}.dt_bias"),
                LIN_HEADS,
                0.0,
                seed + 14,
            ));
            ts.push(bf16_vector(
                &format!("{sa}.o_norm.weight"),
                out_dim,
                1.0,
                seed + 15,
            ));
            ts.extend(int8_triple(
                &format!("{sa}.o_proj.weight"),
                HIDDEN,
                out_dim,
                seed + 16,
            ));
        } else {
            mqa_block(&mut ts, &sa, seed);
        }
        if ffn == model_io::ML5_FFN_NONE {
            continue;
        }
        ts.push(bf16_vector(
            &format!("{p}.post_attention_layernorm.weight"),
            HIDDEN,
            1.0,
            seed + 30,
        ));
        wide_residual(&mut ts, &format!("{p}.ffn_wide_residual"), false, seed + 31);
        if ffn == model_io::ML5_FFN_DENSE {
            ts.extend(int8_triple(
                &format!("{p}.mlp.w1.weight"),
                DENSE_INTER,
                HIDDEN,
                seed + 40,
            ));
            ts.extend(int8_triple(
                &format!("{p}.mlp.w2.weight"),
                HIDDEN,
                DENSE_INTER,
                seed + 41,
            ));
        } else {
            moe_block(&mut ts, &format!("{p}.mlp"), true, experts, seed + 50);
        }
    }

    if !options.headless {
        let mtp = "language_model.mtp";
        ts.push(bf16_shaped(
            &format!("{mtp}.eagle_linear.weight"),
            &[HIDDEN, 2 * HIDDEN],
            9000,
        ));
        for (i, norm) in [
            "norm",
            "norm_e",
            "norm_h",
            "layers.0.input_layernorm",
            "layers.0.post_attention_layernorm",
        ]
        .into_iter()
        .enumerate()
        {
            ts.push(bf16_vector(
                &format!("{mtp}.{norm}.weight"),
                HIDDEN,
                1.0,
                9001 + i as u64,
            ));
        }
        mqa_block(&mut ts, &format!("{mtp}.layers.0.self_attn"), 9010);
        moe_block(
            &mut ts,
            &format!("{mtp}.layers.0.mlp"),
            false,
            experts,
            9050,
        );
    }
    // Left out by name: the Pixtral tower and its projector.
    ts.push(bf16_shaped(
        "vision_tower.transformer.layers.0.attention.q_proj.weight",
        &[32, 32],
        8,
    ));
    ts.push(bf16_vector("multi_modal_projector.norm.weight", 32, 1.0, 9));

    if let Some(omit) = options.omit {
        let base = omit.strip_suffix(".weight").unwrap_or(omit);
        let before = ts.len();
        ts.retain(|t| {
            !["", ".weight", ".scales", ".biases"]
                .iter()
                .any(|s| t.name == format!("{base}{s}"))
        });
        assert!(ts.len() < before, "{omit} is not in the fixture");
    }

    let quant = crate::parse_mistral_large5_quantization(&quantization_json(&ts).to_string())?;
    let blob = assemble_safetensors(&ts);
    let source = MemoryRangeSource::new(&blob);
    let header = parse_header(&blob, crate::safetensors_header::DEFAULT_MAX_HEADER_BYTES)?;
    if options.streamed {
        let shards = Gemma4Shards::single(&header, &source);
        write_gemma4_install_streamed(dir, &arch, model_id, &shards, &quant, |_| {})?;
    } else {
        write_gemma4_install(dir, &arch, model_id, &header, &source, &quant)?;
    }
    Ok(arch)
}

/// The published block's shape: an affine 4-bit default that no tensor uses,
/// an affine 8-bit entry per trunk matrix and an mxfp4 entry per routed
/// plane, derived from the tensors themselves so none can be missed.
fn quantization_json(ts: &[Tensor]) -> serde_json::Value {
    let mut q = serde_json::Map::new();
    q.insert("group_size".into(), 64.into());
    q.insert("bits".into(), 4.into());
    q.insert("mode".into(), "affine".into());
    for t in ts {
        let Some(base) = t.name.strip_suffix(".weight") else {
            continue;
        };
        if t.dtype != "U32" {
            continue;
        }
        let entry = if base.contains(".switch_mlp.") {
            serde_json::json!({"bits": 4, "group_size": 32, "mode": "mxfp4"})
        } else {
            serde_json::json!({"bits": 8, "group_size": 64, "mode": "affine"})
        };
        q.insert(base.to_string(), entry);
    }
    serde_json::json!({ "quantization": serde_json::Value::Object(q) })
}
