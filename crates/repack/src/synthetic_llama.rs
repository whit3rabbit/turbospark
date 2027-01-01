//! Builds a tiny Mixtral-shaped install through the REAL checkpoint repack
//! pipeline (ROADMAP Phase M2), the sibling of
//! [`crate::build_synthetic_qwen_gdn_moe_install`].
//!
//! Shorter than either sibling because the `llama` architecture is defined by
//! what it lacks: no linear-attention layers, no per-head q/k norms, no
//! packed query/gate rows, no shared expert, no sandwich norms, no softcap.
//! One layer kind, one RoPE base, one norm before attention and one before
//! the MoE.
//!
//! Shape: hidden 64, 4 query heads of 16 over 2 KV heads, expert FFN 64,
//! every layer full attention, `num_experts` routed experts at top-2 -- the
//! real 8x7B's ratio rather than a copy of its size.
//!
//! Weights are deterministic but NOT trained: generated tokens are
//! structurally real and semantically meaningless, and a short generation can
//! decode to the empty string. Assert on token counts and stop reasons, never
//! on text (AGENTS.md Gotcha 12).

use model_io::{
    ArchConfig, CompressedAttentionConfig, HyperConnectionConfig, LinearAttentionConfig, MlaConfig,
    ModelFamily, PleConfig, RopeScalingConfig, VisionConfig,
};

use crate::gemma4_checkpoint::{write_gemma4_install, Gemma4Quant};
use crate::ranged_download::MemoryRangeSource;
use crate::safetensors_header::parse_header;
use crate::synthetic_real::{
    assemble_safetensors, bf16_vector, expert_int4_triple, int4_triple, int8_triple, Tensor,
};
use crate::synthetic_tensors::deterministic_row;

const HIDDEN: usize = 64;
const NUM_HEADS: usize = 4;
// 32 rather than the smaller round number a synthetic fixture would
// otherwise pick: `--kv-bits`'s TurboQuant codec requires a head_dim that
// is a power of two in 32..=512 (`model_io::rht_supported`), and this
// fixture is what `real_forward_llama_kv_quant.rs` opens with quantization
// on. No existing test in this family asserts a frozen digest or a
// specific head_dim (per this file's own doc: weights are untrained, so
// only token counts and structural invariants are ever checked), which is
// what makes widening it here safe -- confirmed by re-running the full
// existing llama/qwen3moe suite after this change, not assumed.
const HEAD_DIM: usize = 32;
const NUM_KV_HEADS: usize = 2;
/// Per-expert FFN width. The real Mixtral publishes ONE
/// `feed_forward_length` and has no shared expert, so `intermediate_size`
/// and `moe_intermediate_size` are the same number here as there.
const INTER: usize = 64;

/// A tiny `llama`-architecture (Mixtral-shaped) config. Every non-shape field
/// takes `model_io::mixtral_8x7b()`'s own value, for the reason its two
/// siblings pin theirs: the manifest's optional family-extension fields fall
/// back to the GEMMA baseline whatever family the manifest claims (AGENTS.md
/// Gotcha 24), so anything else has to be written explicitly and matched
/// explicitly.
pub fn tiny_llama_arch(vocab_size: i64, num_layers: i64, num_experts: i64) -> ArchConfig {
    tiny_gqa_moe_arch(vocab_size, num_layers, num_experts, ModelFamily::Llama)
}

/// A tiny DENSE `llama` config: the same architecture with `num_experts` 0,
/// which is how one `general.architecture` string covers Mistral and Llama
/// 2/3.x as well as the Mixtral MoEs (ROADMAP M4).
///
/// Nothing else changes. That is the point of the pair: a dense Llama's
/// family-EXTENSION fields are Mixtral's exactly (no output gate, no sandwich
/// norms, no subdim rope), and those are the only fields
/// `arch_validation` really binds to a baseline (AGENTS.md Gotcha 24).
pub fn tiny_dense_llama_arch(vocab_size: i64, num_layers: i64) -> ArchConfig {
    tiny_gqa_moe_arch(vocab_size, num_layers, 0, ModelFamily::Llama)
}

/// The same shape for either family that runs this layer graph.
///
/// `ModelFamily::Qwen3Moe` is the identical config with a different `family`
/// tag: the two architectures share every shape and behavioural field, and
/// differ only in the per-head q/k norms (extra TENSORS, written by the
/// builder below) and the RMS epsilon (not an `ArchConfig` field at all).
///
/// `num_experts == 0` is the DENSE case and gives `top_k_experts` 0 with it.
pub fn tiny_gqa_moe_arch(
    vocab_size: i64,
    num_layers: i64,
    num_experts: i64,
    family: ModelFamily,
) -> ArchConfig {
    ArchConfig {
        hidden_size: HIDDEN as i64,
        intermediate_size: INTER as i64,
        moe_intermediate_size: INTER as i64,
        num_heads: NUM_HEADS as i64,
        num_kv_heads: NUM_KV_HEADS as i64,
        num_full_kv_heads: NUM_KV_HEADS as i64,
        head_dim: HEAD_DIM as i64,
        full_head_dim: HEAD_DIM as i64,
        vocab_size,
        sliding_window: 0,
        final_logit_softcap: 0.0,
        rope_theta: 1_000_000.0,
        full_rope_theta: 1_000_000.0,
        // Full rotary, as the real file's `rope.dimension_count == head_dim`
        // says.
        partial_rotary_factor: 1.0,
        num_layers,
        dense_lead_intermediate_size: 0,
        num_dense_leading_layers: 0,
        num_experts,
        top_k_experts: num_experts.min(2),
        tie_word_embeddings: false,
        attention_k_eq_v: false,
        full_attention_layer_mask: vec![1u8; num_layers as usize],
        hidden_activation: "silu".to_string(),
        family,
        attn_output_gate: false,
        // 0.25, not the real model's 128^-0.5. `validate_arch` compares this
        // f64 EXACTLY against the manifest's and serde_json's default parser
        // is only correct to ~1 ULP, so a scale that is not a binary fraction
        // cannot survive the round trip. These weights are untrained, so any
        // finite scale is equally meaningless. The REAL baseline's
        // `attention_scale` is not a binary fraction and is exercised by the
        // real install instead.
        attention_scale: 0.25,
        embedding_scaled_by_sqrt_hidden: false,
        router_scaled: false,
        ffn_sandwich_norms: false,
        shared_expert_gated: false,
        rope_neox_subdim: false,
        linear_attention: LinearAttentionConfig::NONE,
        mla: MlaConfig::NONE,
        compressed_attention: CompressedAttentionConfig::NONE,
        hyper_connections: HyperConnectionConfig::NONE,
        num_hash_routed_layers: 0,
        router_scoring_func: "softmax".to_string(),
        routed_scaling_factor: 1.0,
        swiglu_limit: 0.0,
        rope_scaling: RopeScalingConfig::NONE,
        vision: VisionConfig::NONE,
        short_conv_kernel_size: 0,
        rope_freq_factors: Vec::new(),
        mistral5: model_io::Mistral5Config::NONE,
        mamba2: model_io::Mamba2Config::NONE,
        ple: PleConfig::NONE,
    }
}

/// A tiny dense `qwen3_vl` config: the `Qwen3Moe` arm's per-head q/k norms
/// combined with the dense FFN and a TIED output head -- the real
/// architecture's switch combination at fixture scale. The tie is the one
/// field [`tiny_gqa_moe_arch`] does not already carry, and it changes the
/// builder below structurally: a tied install ships NO `lm_head` tensor and
/// the head reads the embedding table.
pub fn tiny_qwen3_vl_arch(vocab_size: i64, num_layers: i64) -> ArchConfig {
    let mut arch = tiny_gqa_moe_arch(vocab_size, num_layers, 0, ModelFamily::Qwen3Vl);
    arch.tie_word_embeddings = true;
    arch
}

/// Writes a tiny Mixtral-shaped `.gturbo` install and returns the
/// `ArchConfig` needed to open it.
///
/// Goes through [`write_gemma4_install`] rather than a family-specific
/// wrapper, because that walk is family-PARAMETERIZED: it classifies routed
/// tensors by `arch.family`'s marker, and this architecture shares Gemma's
/// (`.experts.switch_glu.`). Only Qwen needed its own name, and only because
/// its marker differs.
pub fn build_synthetic_llama_real_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    num_experts: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    build_synthetic_gqa_moe_install(
        dir,
        vocab_size,
        num_layers,
        num_experts,
        model_id,
        ModelFamily::Llama,
    )
}

/// Writes a tiny DENSE `llama` install: the same attention block with a
/// plain gated FFN (`mlp.gate_proj` / `mlp.up_proj` / `mlp.down_proj`) in
/// place of the router and the routed experts (ROADMAP M4).
///
/// Those three names are not invented for the fixture: they are exactly what
/// `gguf_names.rs` maps a dense `llama` file's `ffn_gate` / `ffn_up` /
/// `ffn_down` to, and exactly what
/// `families/gemma4/mod.rs::encode_shared_expert_branch` already reads.
///
/// The install comes out with ZERO packed-expert layer files, which the
/// writer already handles (`write_gemma4_install` routes an empty
/// `out.layers` to `write_gturbo_install_with_resident_index`).
pub fn build_synthetic_dense_llama_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    build_gqa_install(
        dir,
        vocab_size,
        num_layers,
        0,
        model_id,
        ModelFamily::Llama,
        0.0,
    )
}

/// Writes a tiny dense Qwen2-shaped install. It uses the same attention and
/// dense FFN dimensions as the Llama fixture, but includes the Q/K/V bias
/// vectors required by Qwen2's layer contract.
pub fn build_synthetic_qwen2_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    build_synthetic_qwen2_install_with_bias(dir, vocab_size, num_layers, model_id, 0.01)
}

/// Writes a tiny dense `qwen3_vl` install: per-head q/k norms (as
/// `Qwen3Moe`), the dense FFN (as Llama/Mistral), and a TIED head -- no
/// `lm_head` tensor, so the fixture is what proves the tied-head path
/// reads the embedding table rather than a missing tensor.
pub fn build_synthetic_qwen3_vl_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    build_gqa_install(
        dir,
        vocab_size,
        num_layers,
        0,
        model_id,
        ModelFamily::Qwen3Vl,
        0.0,
    )
}

/// Qwen2 fixture variant with an explicit bias value, used to prove that the
/// Q/K/V bias tensors affect logits rather than merely being present.
pub fn build_synthetic_qwen2_install_with_bias(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    model_id: &str,
    bias: f32,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    build_gqa_install(
        dir,
        vocab_size,
        num_layers,
        0,
        model_id,
        ModelFamily::Qwen2Dense,
        bias,
    )
}

/// Qwen2 fixture variant with an explicit K projection bias. Real Qwen2
/// checkpoints carry K biases far larger than the rest of the key row, which
/// the other Qwen2 fixtures (K bias near 0.01) cannot show.
pub fn build_synthetic_qwen2_install_with_key_bias(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    model_id: &str,
    key_bias: f32,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    let arch = tiny_gqa_moe_arch(vocab_size, num_layers, 0, ModelFamily::Qwen2Dense);
    let bias = Qwen2Bias {
        query: 0.01,
        key: key_bias,
    };
    write_gqa_checkpoint(dir, arch, model_id, bias, Vec::new())
}

/// The same builder for either family, which is what makes the pair a real
/// test of the shared flow: pass `ModelFamily::Qwen3Moe` and it additionally
/// writes the two `[head_dim]` q/k norm vectors that architecture carries.
pub fn build_synthetic_gqa_moe_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    num_experts: i64,
    model_id: &str,
    family: ModelFamily,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    assert!(
        num_experts > 0,
        "build_synthetic_gqa_moe_install is the MoE half; \
         use build_synthetic_dense_llama_install for num_experts == 0"
    );
    build_gqa_install(
        dir,
        vocab_size,
        num_layers,
        num_experts,
        model_id,
        family,
        0.0,
    )
}

/// One tower tensor of [`build_synthetic_idefics3_install`] under its
/// checkpoint name, with the values the checkpoint holds (after BF16
/// rounding), so a test can compute the forward pass independently.
#[derive(Debug, Clone)]
pub struct SyntheticTowerTensor {
    /// The published tensor name.
    pub name: String,
    /// Logical shape.
    pub shape: Vec<usize>,
    /// Row-major values.
    pub values: Vec<f32>,
}

/// Writes a tiny dense llama install carrying an Idefics3 / SmolVLM tower
/// under the names the published conversions use, through the real repack
/// walk (`docs/IDEFICS3_VISION_PHASE0.md`).
///
/// Tower: hidden 16, 2 heads, MLP 24, 2 blocks, patch 4 over an 18-pixel
/// tile (so the patch grid is a floored 4x4), pixel shuffle 2, `<image>` id
/// 200.
pub fn build_synthetic_idefics3_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    model_id: &str,
) -> Result<(ArchConfig, Vec<SyntheticTowerTensor>), Box<dyn std::error::Error>> {
    const H: usize = 16;
    const MLP: usize = 24;
    const DEPTH: usize = 2;
    const PATCH: usize = 4;
    const SIDE: usize = 4;
    const SCALE: usize = 2;
    let mut arch = tiny_gqa_moe_arch(vocab_size, num_layers, 0, ModelFamily::Llama);
    arch.vision = VisionConfig {
        depth: DEPTH as i64,
        hidden_size: H as i64,
        intermediate_size: MLP as i64,
        num_heads: 2,
        patch_size: PATCH as i64,
        temporal_patch_size: 1,
        in_channels: 3,
        spatial_merge_size: SCALE as i64,
        num_position_embeddings: (SIDE * SIDE) as i64,
        out_hidden_size: HIDDEN as i64,
        mrope_section: [0, 0, 0],
        deepstack_visual_indexes: Vec::new(),
        vision_start_token_id: 0,
        vision_end_token_id: 0,
        image_token_id: 200,
        video_token_id: 0,
        tower: model_io::VisionTowerKind::SigLipNaViT,
        use_ij_pos_encoding: false,
    };

    let mut tower: Vec<SyntheticTowerTensor> = Vec::new();
    let mut tensors: Vec<Tensor> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, center: f32, amplitude: f32| {
        let n: usize = shape.iter().product();
        let bits: Vec<u16> = deterministic_row(5_000 + tensors.len() as u64, n)
            .iter()
            .map(|&j| compute::f32_to_bf16(center + j * amplitude))
            .collect();
        tower.push(SyntheticTowerTensor {
            name: name.clone(),
            shape: shape.clone(),
            values: bits.iter().map(|&b| compute::bf16_to_f32(b)).collect(),
        });
        tensors.push(Tensor {
            name,
            dtype: "BF16",
            shape: shape.iter().map(|&d| d as u64).collect(),
            bytes: crate::synthetic_tensors::u16_le(&bits),
        });
    };
    let base = "vision_model.";
    add(
        format!("{base}embeddings.patch_embedding.weight"),
        vec![H, PATCH, PATCH, 3],
        0.0,
        0.2,
    );
    add(
        format!("{base}embeddings.patch_embedding.bias"),
        vec![H],
        0.0,
        0.2,
    );
    add(
        format!("{base}embeddings.position_embedding.weight"),
        vec![SIDE * SIDE, H],
        0.0,
        0.5,
    );
    for blk in 0..DEPTH {
        let p = format!("{base}encoder.layers.{blk}.");
        for norm in ["layer_norm1", "layer_norm2"] {
            add(format!("{p}{norm}.weight"), vec![H], 1.0, 0.2);
            add(format!("{p}{norm}.bias"), vec![H], 0.0, 0.2);
        }
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            add(format!("{p}self_attn.{proj}.weight"), vec![H, H], 0.0, 0.4);
            add(format!("{p}self_attn.{proj}.bias"), vec![H], 0.0, 0.2);
        }
        add(format!("{p}mlp.fc1.weight"), vec![MLP, H], 0.0, 0.3);
        add(format!("{p}mlp.fc1.bias"), vec![MLP], 0.0, 0.2);
        add(format!("{p}mlp.fc2.weight"), vec![H, MLP], 0.0, 0.3);
        add(format!("{p}mlp.fc2.bias"), vec![H], 0.0, 0.2);
    }
    add(format!("{base}post_layernorm.weight"), vec![H], 1.0, 0.2);
    add(format!("{base}post_layernorm.bias"), vec![H], 0.0, 0.2);
    add(
        "connector.modality_projection.proj.weight".to_string(),
        vec![HIDDEN, H * SCALE * SCALE],
        0.0,
        0.3,
    );

    let arch = write_gqa_checkpoint(dir, arch, model_id, Qwen2Bias::query(0.0), tensors)?;
    Ok((arch, tower))
}

/// Writes a tiny dense Qwen2 install carrying an InternViT tower under the
/// `internvl_chat` names, through the real repack walk, plus the sidecars an
/// image request needs end to end: a tokenizer, the TEXT-ONLY template shape
/// the published checkpoints ship (it concatenates `content`, so it cannot
/// render a part list) and `preprocessor_config.json`.
///
/// `tokenizer_json` is a small ChatML `tokenizer.json`; its added tokens are
/// renumbered to follow the base vocabulary so every id has a row in the
/// returned arch's `vocab_size`, and `<img>`, `</img>`, `<IMG_CONTEXT>` are
/// appended.
///
/// Tower: hidden 16, 2 heads, MLP 24, 2 blocks, patch 14 over a 56-pixel tile
/// (a 4x4 grid), pixel shuffle 2, so one tile is 4 context positions.
pub fn build_synthetic_internvl_install(
    dir: &std::path::Path,
    tokenizer_json: &str,
    num_layers: i64,
    model_id: &str,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    const H: usize = 16;
    const MLP: usize = 24;
    const DEPTH: usize = 2;
    const PATCH: usize = 14;
    const SIDE: usize = 4;
    const MERGE: usize = 2;

    let mut tokenizer: serde_json::Value = serde_json::from_str(tokenizer_json)?;
    let base_vocab = tokenizer["model"]["vocab"]
        .as_object()
        .and_then(|v| v.values().filter_map(serde_json::Value::as_u64).max())
        .ok_or("tokenizer.json has no model.vocab")?
        + 1;
    let added = tokenizer["added_tokens"]
        .as_array_mut()
        .ok_or("tokenizer.json has no added_tokens")?;
    let template_token = added.first().cloned().ok_or("added_tokens is empty")?;
    for content in ["<img>", "</img>", "<IMG_CONTEXT>"] {
        let mut token = template_token.clone();
        token["content"] = content.into();
        added.push(token);
    }
    for (offset, token) in added.iter_mut().enumerate() {
        token["id"] = (base_vocab + offset as u64).into();
    }
    // `<IMG_CONTEXT>` is the last one appended.
    let image_token_id = base_vocab as i64 + added.len() as i64 - 1;
    let vocab_size = image_token_id + 1;

    let mut arch = tiny_gqa_moe_arch(vocab_size, num_layers, 0, ModelFamily::Qwen2Dense);
    arch.vision = VisionConfig {
        depth: DEPTH as i64,
        hidden_size: H as i64,
        intermediate_size: MLP as i64,
        num_heads: 2,
        patch_size: PATCH as i64,
        temporal_patch_size: 1,
        in_channels: 3,
        spatial_merge_size: MERGE as i64,
        num_position_embeddings: (SIDE * SIDE + 1) as i64,
        out_hidden_size: HIDDEN as i64,
        mrope_section: [0, 0, 0],
        deepstack_visual_indexes: Vec::new(),
        vision_start_token_id: 0,
        vision_end_token_id: 0,
        image_token_id,
        video_token_id: 0,
        tower: model_io::VisionTowerKind::InternViT,
        use_ij_pos_encoding: false,
    };

    let mut tensors: Vec<Tensor> = Vec::new();
    let mut add = |name: String, shape: &[usize], center: f32, amplitude: f32| {
        let n: usize = shape.iter().product();
        let bits: Vec<u16> = deterministic_row(7_000 + tensors.len() as u64, n)
            .iter()
            .map(|&j| compute::f32_to_bf16(center + j * amplitude))
            .collect();
        tensors.push(Tensor {
            name,
            dtype: "BF16",
            shape: shape.iter().map(|&d| d as u64).collect(),
            bytes: crate::synthetic_tensors::u16_le(&bits),
        });
    };
    let base = "vision_model.embeddings.";
    add(format!("{base}class_embedding"), &[H], 0.0, 0.4);
    add(
        format!("{base}patch_embedding.weight"),
        &[H, PATCH, PATCH, 3],
        0.0,
        0.2,
    );
    add(format!("{base}patch_embedding.bias"), &[H], 0.0, 0.2);
    add(
        format!("{base}position_embedding"),
        &[SIDE * SIDE + 1, H],
        0.0,
        0.5,
    );
    for blk in 0..DEPTH {
        let p = format!("vision_model.encoder.layers.{blk}.");
        for norm in ["norm1", "norm2"] {
            add(format!("{p}{norm}.weight"), &[H], 1.0, 0.2);
            add(format!("{p}{norm}.bias"), &[H], 0.0, 0.2);
        }
        add(format!("{p}attn.qkv.weight"), &[3 * H, H], 0.0, 0.4);
        add(format!("{p}attn.qkv.bias"), &[3 * H], 0.0, 0.2);
        add(format!("{p}attn.proj.weight"), &[H, H], 0.0, 0.4);
        add(format!("{p}attn.proj.bias"), &[H], 0.0, 0.2);
        add(format!("{p}mlp.fc1.weight"), &[MLP, H], 0.0, 0.3);
        add(format!("{p}mlp.fc1.bias"), &[MLP], 0.0, 0.2);
        add(format!("{p}mlp.fc2.weight"), &[H, MLP], 0.0, 0.3);
        add(format!("{p}mlp.fc2.bias"), &[H], 0.0, 0.2);
        add(format!("{p}ls1"), &[H], 0.5, 0.2);
        add(format!("{p}ls2"), &[H], 0.5, 0.2);
    }
    let unfolded = H * MERGE * MERGE;
    add("mlp1.0.weight".into(), &[unfolded], 1.0, 0.2);
    add("mlp1.0.bias".into(), &[unfolded], 0.0, 0.2);
    add("mlp1.1.weight".into(), &[HIDDEN, unfolded], 0.0, 0.4);
    add("mlp1.1.bias".into(), &[HIDDEN], 0.0, 0.2);
    add("mlp1.3.weight".into(), &[HIDDEN, HIDDEN], 0.0, 0.4);
    add("mlp1.3.bias".into(), &[HIDDEN], 0.0, 0.2);

    let arch = write_gqa_checkpoint(dir, arch, model_id, Qwen2Bias::query(0.01), tensors)?;
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string())?;
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"eos_token":"<|im_end|>","pad_token":"<|endoftext|>"}"#,
    )?;
    std::fs::write(
        dir.join("chat_template.jinja"),
        "{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + \
         message.content + '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}\
         {{ '<|im_start|>assistant\\n' }}{% endif %}",
    )?;
    std::fs::write(
        dir.join("preprocessor_config.json"),
        format!(r#"{{"size":{}}}"#, SIDE * PATCH),
    )?;
    Ok(arch)
}

/// The shared body. `num_experts == 0` writes the dense FFN and omits the
/// router; anything above writes the router and the routed experts.
fn build_gqa_install(
    dir: &std::path::Path,
    vocab_size: i64,
    num_layers: i64,
    num_experts: i64,
    model_id: &str,
    family: ModelFamily,
    qwen2_bias: f32,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    // `qwen3_vl` is the one family here with a tied head, so its fixture
    // carries that in the ARCH (and in the manifest) rather than only in
    // the tensor list -- a tied flag the manifest contradicts would fail at
    // validation, and one the tensor list contradicts would fail at the
    // first head GEMV.
    let arch = if family == ModelFamily::Qwen3Vl {
        tiny_qwen3_vl_arch(vocab_size, num_layers)
    } else {
        tiny_gqa_moe_arch(vocab_size, num_layers, num_experts, family)
    };
    write_gqa_checkpoint(
        dir,
        arch,
        model_id,
        Qwen2Bias::query(qwen2_bias),
        Vec::new(),
    )
}

/// Centers of the Q and K projection biases a Qwen2 fixture writes. Ignored
/// by every other family.
#[derive(Clone, Copy)]
struct Qwen2Bias {
    query: f32,
    key: f32,
}

impl Qwen2Bias {
    fn query(query: f32) -> Self {
        Self { query, key: 0.01 }
    }
}

/// Builds the trunk checkpoint `arch` describes, appends `extra` tensors and
/// runs the real repack walk.
fn write_gqa_checkpoint(
    dir: &std::path::Path,
    arch: ArchConfig,
    model_id: &str,
    qwen2_bias: Qwen2Bias,
    extra: Vec<Tensor>,
) -> Result<ArchConfig, Box<dyn std::error::Error>> {
    let family = arch.family;
    let vocab_size = arch.vocab_size;
    let num_layers = arch.num_layers;
    let num_experts = arch.num_experts;
    let experts = num_experts as usize;
    let vocab = vocab_size as usize;

    let mut ts: Vec<Tensor> = Vec::new();
    // Untied for every family but `qwen3_vl`, whose real checkpoints tie the
    // head to the embedding table: a tied install ships NO `lm_head` tensor,
    // and the flow's head GEMV reads the embedding instead.
    let tied = family == ModelFamily::Qwen3Vl;
    ts.extend(int4_triple(
        "language_model.model.embed_tokens.weight",
        vocab,
        HIDDEN,
        1,
    ));
    if !tied {
        ts.extend(int4_triple(
            "language_model.lm_head.weight",
            vocab,
            HIDDEN,
            2,
        ));
    }

    let mut overrides = std::collections::HashMap::new();
    for l in 0..num_layers as usize {
        let p = format!("language_model.model.layers.{l}");
        let seed = 1000 * (l as u64 + 1);

        for (i, norm) in ["input_layernorm", "post_attention_layernorm"]
            .iter()
            .enumerate()
        {
            ts.push(bf16_vector(
                &format!("{p}.{norm}.weight"),
                HIDDEN,
                1.0,
                seed + 40 + i as u64,
            ));
        }

        // Plain GQA: q_proj emits exactly `num_heads * head_dim` rows, with
        // no gate half. The per-head q/k norms exist on `qwen3moe` and
        // `qwen3_vl` and not on `llama`, which is one of the two differences
        // the shared decode flow keys on the family for.
        if matches!(family, ModelFamily::Qwen3Moe | ModelFamily::Qwen3Vl) {
            for (i, norm) in ["q_norm", "k_norm"].iter().enumerate() {
                ts.push(bf16_vector(
                    &format!("{p}.self_attn.{norm}.weight"),
                    HEAD_DIM,
                    1.0,
                    seed + 60 + i as u64,
                ));
            }
        }
        ts.extend(int4_triple(
            &format!("{p}.self_attn.q_proj.weight"),
            NUM_HEADS * HEAD_DIM,
            HIDDEN,
            seed + 1,
        ));
        for (i, role) in ["k_proj", "v_proj"].iter().enumerate() {
            ts.extend(int4_triple(
                &format!("{p}.self_attn.{role}.weight"),
                NUM_KV_HEADS * HEAD_DIM,
                HIDDEN,
                seed + 2 + i as u64,
            ));
        }
        if family == ModelFamily::Qwen2Dense {
            ts.push(bf16_vector(
                &format!("{p}.self_attn.q_proj.bias"),
                NUM_HEADS * HEAD_DIM,
                qwen2_bias.query,
                seed + 11,
            ));
            for (i, (role, center)) in [("k_proj", qwen2_bias.key), ("v_proj", 0.01)]
                .into_iter()
                .enumerate()
            {
                ts.push(bf16_vector(
                    &format!("{p}.self_attn.{role}.bias"),
                    NUM_KV_HEADS * HEAD_DIM,
                    center,
                    seed + 12 + i as u64,
                ));
            }
        }
        ts.extend(int4_triple(
            &format!("{p}.self_attn.o_proj.weight"),
            HIDDEN,
            NUM_HEADS * HEAD_DIM,
            seed + 4,
        ));

        if experts == 0 {
            // The DENSE half: one gated FFN, resident like every other
            // non-routed tensor, and no router at all.
            for (i, role) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let (rows, cols) = if *role == "down_proj" {
                    (HIDDEN, INTER)
                } else {
                    (INTER, HIDDEN)
                };
                ts.extend(int4_triple(
                    &format!("{p}.mlp.{role}.weight"),
                    rows,
                    cols,
                    seed + 70 + i as u64,
                ));
            }
        } else {
            // INT8 router, INT4 routed experts, and NO shared expert.
            ts.extend(int8_triple(
                &format!("{p}.mlp.gate.weight"),
                experts,
                HIDDEN,
                seed + 50,
            ));
            overrides.insert(format!("{p}.mlp.gate"), 8u32);
            for (i, role) in ["gate_proj", "up_proj", "down_proj"].iter().enumerate() {
                let (rows, cols) = if *role == "down_proj" {
                    (HIDDEN, INTER)
                } else {
                    (INTER, HIDDEN)
                };
                ts.extend(expert_int4_triple(
                    &format!("{p}.experts.switch_glu.{role}.weight"),
                    experts,
                    rows,
                    cols,
                    seed + 70 + i as u64,
                ));
            }
        }
    }
    ts.push(bf16_vector(
        "language_model.model.norm.weight",
        HIDDEN,
        1.0,
        7,
    ));

    ts.extend(extra);
    let blob = assemble_safetensors(&ts);
    let source = MemoryRangeSource::new(&blob);
    let header = parse_header(&blob, crate::safetensors_header::DEFAULT_MAX_HEADER_BYTES)?;
    let quant = Gemma4Quant {
        default_bits: 4,
        group_size: 64,
        bits_overrides: overrides,
        ..Default::default()
    };
    write_gemma4_install(dir, &arch, model_id, &header, &source, &quant)?;
    Ok(arch)
}
