//! The probe's gates, with no network.
//!
//! **The refusal paths are the point.** A live probe of a curated row takes
//! the accepting path every time, so the branches that decide a model is
//! unusable -- and the wording that tells a reader why -- would otherwise
//! only ever be exercised by pointing the command at something broken and
//! reading the output by eye.
//!
//! `evaluate_gguf` and `evaluate_config` exist as separate entry points from
//! the fetching wrappers for exactly this.

use turbospark_catalog::{evaluate_config, evaluate_gguf, RepoRef, Verdict};

use repack::{
    build_synthetic_gemma4_gguf, parse_gguf_header, GgufBuilder, SyntheticGgufShape,
    GGUF_DEFAULT_MAX_HEADER_BYTES,
};

fn repo() -> RepoRef {
    RepoRef::new("owner/name", "main")
}

fn header_of(bytes: &[u8]) -> repack::GgufHeader {
    parse_gguf_header(bytes, GGUF_DEFAULT_MAX_HEADER_BYTES).expect("fixture parses")
}

// -- GGUF ------------------------------------------------------------------

#[test]
fn a_q8_0_gemma_fixture_is_runnable_and_reports_its_shape() {
    let shape = SyntheticGgufShape::default();
    let (bytes, _) = build_synthetic_gemma4_gguf(shape);
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", Some(4242));

    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.architecture.as_deref(), Some("gemma4"));
    assert_eq!(report.family, Some(model_io::ModelFamily::Gemma4));
    assert_eq!(report.download_bytes, Some(4242));
    let arch = report.arch.expect("an ArchConfig is derived");
    assert_eq!(arch.num_layers, shape.num_layers as i64);
    assert_eq!(arch.num_experts, shape.num_experts as i64);
    assert!(
        report
            .types
            .iter()
            .any(|t| t.name == "Q8_0" && t.executable),
        "Q8_0 should be reported as executable: {:?}",
        report.types
    );
}

/// **F32 must not read as blocked, and this is not hypothetical**: checking
/// the transcoded types against `EXECUTABLE_GGUF_TYPES` is exactly what
/// `scopes_the_dense_llama_candidates`' first run did, and it marked every
/// real candidate unusable (`crates/repack/CLAUDE.md` Gotcha 5).
#[test]
fn the_transcoded_types_do_not_block_an_install_and_are_labelled_as_such() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    let f32 = report
        .types
        .iter()
        .find(|t| t.name == "F32")
        .expect("the fixture carries F32 norms");
    assert!(f32.executable, "F32 must not block an install");
    assert!(
        f32.transcoded,
        "F32 is executable because it is TRANSCODED, not because it has a kernel; \
         printing 'has kernels' beside it states something false about this port"
    );
    assert_eq!(report.verdict, Verdict::Runnable);
}

/// The probe must refuse a tensor name the install walk refuses. It used to
/// skip any name `map_gguf_name` rejected, so it printed RUNNABLE for
/// Gemma 4 GGUFs whose `rope_freqs.weight` the install then refused by name.
/// Header-only: the probe never reads tensor bytes, so the injected entry
/// needs no data.
#[test]
fn a_tensor_name_the_install_refuses_is_refused_by_the_probe() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let mut header = header_of(&bytes);
    let template = header.tensors["output_norm.weight"].clone();
    header
        .tensors
        .insert("blk.0.something_new.weight".to_string(), template);
    let report = evaluate_gguf(&header, &repo(), "f.gguf", None);
    match &report.verdict {
        Verdict::Refused(why) => assert!(why.contains("blk.0.something_new.weight"), "{why}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// The same pass must not refuse what the install accepts: Gemma 4's
/// `rope_freqs.weight` maps to the zero-tail encoding, whose VALUES the
/// install checks (the probe cannot, having no bytes).
#[test]
fn a_gemma4_rope_freqs_tensor_does_not_block_the_probe() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let mut header = header_of(&bytes);
    let mut template = header.tensors["output_norm.weight"].clone();
    template.ggml_type = 0;
    template.dims = vec![16];
    header
        .tensors
        .insert("rope_freqs.weight".to_string(), template);
    let report = evaluate_gguf(&header, &repo(), "f.gguf", None);
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
}

/// A mixed K-quant file is the normal case, not the exotic one.
#[test]
fn a_mixed_k_quant_fixture_reports_every_type_it_carries() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::k_quant());
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    let names: Vec<&str> = report.types.iter().map(|t| t.name.as_str()).collect();
    assert!(names.contains(&"Q4_K"), "{names:?}");
    assert!(names.contains(&"Q6_K"), "{names:?}");
    assert!(
        report.types.iter().all(|t| t.executable),
        "a Q4_K_M-shaped file has kernels for every type: {:?}",
        report.types
    );
}

/// The expert-granularity arithmetic, which is the number that decides
/// whether a model FITS here (AGENTS.md Gotcha 36). It gates nothing, so
/// without a test it could silently become zero.
#[test]
fn an_moe_fixture_reports_an_expert_stride_and_a_slot_cache_that_scales() {
    let (bytes, _) = build_synthetic_gemma4_gguf(SyntheticGgufShape::default());
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    let stride = report.expert_stride.expect("an MoE fixture has a stride");
    assert!(stride > 0);

    let cache = report.slot_cache_bytes();
    assert_eq!(cache.len(), 3, "8/16/32 slots");
    let layers = report.arch.as_ref().unwrap().num_layers as u64;
    for (slots, bytes) in &cache {
        assert_eq!(
            *bytes,
            slots * layers * stride,
            "the slot cache is slots x layers x expert stride"
        );
    }
    // Doubling the slots doubles the cache. Stated because the whole reason
    // this is printed is that a reader can extrapolate it.
    assert_eq!(cache[1].1, cache[0].1 * 2);
    assert_eq!(cache[2].1, cache[1].1 * 2);
}

/// DeepSeek-V2-Lite's first layer is dense, so its experts start at layer 1.
/// Reading layer 0 found none and priced the whole file as resident.
#[test]
fn the_expert_stride_is_read_past_a_dense_lead_layer() {
    let experts = 4u64;
    let mut builder = GgufBuilder::new()
        .metadata_str("general.architecture", "deepseek2")
        .metadata_u32("deepseek2.block_count", 3)
        .metadata_u32("deepseek2.embedding_length", 64)
        .metadata_u32("deepseek2.feed_forward_length", 96)
        .metadata_u32("deepseek2.leading_dense_block_count", 1)
        .metadata_u32("deepseek2.attention.head_count", 4)
        .metadata_u32("deepseek2.attention.head_count_kv", 4)
        .metadata_u32("deepseek2.attention.key_length", 48)
        .metadata_u32("deepseek2.attention.value_length", 32)
        .metadata_u32("deepseek2.attention.kv_lora_rank", 64)
        .metadata_u32("deepseek2.rope.dimension_count", 16)
        .metadata_u32("deepseek2.expert_count", experts as u32)
        .metadata_u32("deepseek2.expert_used_count", 2)
        .metadata_u32("deepseek2.expert_feed_forward_length", 32)
        .metadata_u32("deepseek2.expert_shared_count", 2)
        .q8_0_tensor("token_embd.weight", &[64, 128], 1)
        .q8_0_tensor("blk.0.ffn_gate.weight", &[64, 96], 2);
    for layer in 1..3 {
        for (role, dims) in [
            ("gate", [64, 32, experts]),
            ("up", [64, 32, experts]),
            ("down", [32, 64, experts]),
        ] {
            builder = builder.q8_0_tensor(&format!("blk.{layer}.ffn_{role}_exps.weight"), &dims, 3);
        }
    }
    let (bytes, _) = builder.build();
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    let arch = report.arch.clone().expect("the fixture derives an arch");
    assert_eq!(arch.num_dense_leading_layers, 1);

    // Three 64x32 Q8_0 planes per expert, 34 bytes per 32 elements.
    let stride = 3 * (64 * 32 / 32 * 34);
    assert_eq!(report.expert_stride, Some(stride));
    // Two of the three layers hold slots.
    assert_eq!(report.slot_cache_bytes()[0], (8, 8 * 2 * stride));

    let install_bytes = 1_000_000;
    let fitted = turbospark_catalog::fit(
        &turbospark_catalog::Shape {
            install_bytes,
            expert_stride: report.expert_stride,
            arch: Some(arch),
            ..Default::default()
        },
        16 << 30,
        4096,
        model_io::ExpertCacheSlots::Fixed(8),
        model_io::LoadGuard::Relaxed,
    );
    assert!(fitted.slot_cache_bytes > 0);
    assert_eq!(fitted.resident_bytes, install_bytes - 2 * experts * stride);
}

/// A GGUF whose architecture this port recognizes and cannot run gets the
/// registry's own `needs` clause, which is far more useful than "unknown".
#[test]
fn a_planned_architecture_is_refused_with_what_it_would_need() {
    let (bytes, _) = GgufBuilder::new()
        // `llama4`, not `phi3`: phi3 became a supported row (2026-11-20), and
        // this test needs an architecture that is recognized but unported.
        .metadata_str("general.architecture", "llama4")
        .build();
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    match &report.verdict {
        Verdict::Refused(why) => {
            assert!(why.contains("llama4"), "{why}");
            assert!(
                why.contains("recognized but has no complete ingest-and-run path"),
                "a PLANNED architecture must not read as an unknown one: {why}"
            );
            assert!(why.contains("docs/NEW_MODEL.md"), "{why}");
        }
        other => panic!("llama4 should be refused, got {other:?}"),
    }
}

#[test]
fn an_unknown_architecture_is_refused_differently_from_a_planned_one() {
    let (bytes, _) = GgufBuilder::new()
        .metadata_str("general.architecture", "not-a-real-architecture")
        .build();
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    match &report.verdict {
        Verdict::Refused(why) => {
            assert!(why.contains("not in this port's registry"), "{why}");
            assert!(
                !why.contains("recognized but"),
                "an unknown architecture must not claim to be recognized: {why}"
            );
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_gguf_declaring_no_architecture_at_all_is_refused() {
    let (bytes, _) = GgufBuilder::new().build();
    let report = evaluate_gguf(&header_of(&bytes), &repo(), "f.gguf", None);
    assert!(!report.verdict.is_runnable());
}

// -- safetensors -----------------------------------------------------------

/// The minimum a `config.json` needs to reach the quantization gate. Deleting
/// or overriding keys from this is how the refusal cases below are built.
fn qwen35_config(bits: u32, group: u32) -> String {
    // Every fourth layer is full attention, which is `full_attention_interval
    // = 4` written out. The parser derives the layer mask from this list
    // rather than from the interval, so it cannot be omitted.
    let layer_types: Vec<&str> = (0..64)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                "\"full_attention\""
            } else {
                "\"linear_attention\""
            }
        })
        .collect();
    let layer_types = layer_types.join(", ");
    format!(
        r#"{{
        "model_type": "qwen3_5",
        "quantization": {{"bits": {bits}, "group_size": {group}}},
        "text_config": {{
            "model_type": "qwen3_5_text",
            "layer_types": [{layer_types}],
            "hidden_size": 5120, "intermediate_size": 20480,
            "num_hidden_layers": 64, "num_attention_heads": 40,
            "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 248320, "rms_norm_eps": 1e-05,
            "rope_parameters": {{"rope_theta": 5000000.0}},
            "tie_word_embeddings": false,
            "full_attention_interval": 4, "partial_rotary_factor": 0.5,
            "hidden_act": "silu",
            "linear_num_value_heads": 48, "linear_num_key_heads": 24,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4
        }}
    }}"#
    )
}

fn qwen2_config(bits: u32, group: u32) -> String {
    serde_json::json!({
        "model_type": "qwen2",
        "quantization": {"bits": bits, "group_size": group},
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "vocab_size": 152064,
        "max_position_embeddings": 32768,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1e6,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "use_sliding_window": false
    })
    .to_string()
}

#[test]
fn a_two_bit_group_128_config_is_runnable_and_reports_its_width() {
    let report =
        evaluate_config(&qwen35_config(2, 128), &repo(), Some(99)).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.affine, Some((2, 128)));
    assert_eq!(report.family, Some(model_io::ModelFamily::QwenGdnDense));
    assert_eq!(report.download_bytes, Some(99));
    assert_eq!(
        report.expert_stride, None,
        "this family is dense, so nothing streams"
    );
}

#[test]
fn qwen2_mlx_config_is_runnable_and_reports_the_dense_family() {
    let report = evaluate_config(&qwen2_config(4, 64), &repo(), Some(123)).unwrap();
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::Qwen2Dense));
    assert_eq!(report.affine, Some((4, 64)));
    assert_eq!(report.expert_stride, None);
    assert_eq!(report.download_bytes, Some(123));
    assert_eq!(report.arch.unwrap(), model_io::qwen2_5_7b());
}

/// **The affine shape is a CONJUNCTION, not two independent lists.** 2-bit
/// exists and group 64 exists, and `(2, 64)` is a pair no kernel implements.
/// A probe that checked the two axes separately would wave it through.
///
/// `qwen3_5` dense also admits 3/4/5/6/8-bit at any multiple of group 64,
/// which the install rewrites losslessly to INT4/INT8 group 64
/// (`repack::reexpressed_affine_bits`), so `(4, 128)` and `(3, 128)` are
/// controls here, and the refused group-32 shapes are not multiples of 64.
#[test]
fn an_affine_shape_no_kernel_implements_is_refused_even_though_both_axes_exist() {
    for (bits, group) in [(2, 64), (1, 64), (4, 32), (3, 32)] {
        let report =
            evaluate_config(&qwen35_config(bits, group), &repo(), None).expect("the config parses");
        match &report.verdict {
            Verdict::Refused(why) => assert!(
                why.contains(&format!("{bits}-bit at group {group}")),
                "the refusal should name the shape: {why}"
            ),
            other => panic!("({bits}, {group}) should be refused, got {other:?}"),
        }
    }
    // The controls: every shape that DOES have kernels passes.
    for (bits, group) in [(4, 64), (8, 64), (1, 128), (2, 128), (4, 128), (3, 128)] {
        let report = evaluate_config(&qwen35_config(bits, group), &repo(), None).unwrap();
        assert_eq!(
            report.verdict,
            Verdict::Runnable,
            "({bits}, {group}) has kernels and should pass"
        );
    }
}

/// OptiQ's Muse Glimmer 1.5 mixes ten affine shapes, every one of which the
/// install writes losslessly, and it ships a BF16 tower: no warning. A shape
/// without a lossless form is still refused by name.
#[test]
fn an_optiq_muse_glimmer_config_is_runnable_at_every_width_it_mixes() {
    let config = include_str!("../../repack/tests/fixtures/muse_glimmer_15_optiq_4bit_config.json");
    let report = evaluate_config(config, &repo(), None).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::MuseGlimmer));
    assert!(report.warnings.is_empty(), "{:?}", report.warnings);

    let mut value: serde_json::Value = serde_json::from_str(config).unwrap();
    value["quantization"]["model.layers.0.mlp.up_proj"] =
        serde_json::json!({"bits": 5, "group_size": 32});
    match evaluate_config(&value.to_string(), &repo(), None)
        .unwrap()
        .verdict
    {
        Verdict::Refused(why) => assert!(why.contains("5-bit at group 32"), "{why}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn an_unregistered_model_type_is_refused_and_the_string_is_still_reported() {
    // BOTH spellings, because `config_json_family` reads the root
    // `model_type` and then `text_config.model_type`: replacing only the
    // first still resolves through the second, which is the multimodal
    // checkpoints' convention working as designed.
    let config = qwen35_config(4, 64)
        .replace("\"qwen3_5\"", "\"olmo2\"")
        .replace("\"qwen3_5_text\"", "\"olmo2_text\"");
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    match &report.verdict {
        Verdict::Refused(why) => {
            assert!(why.contains("olmo2"), "{why}");
            assert!(why.contains("arch_registry.rs"), "{why}");
        }
        other => panic!("expected a refusal, got {other:?}"),
    }
    assert_eq!(
        report.architecture.as_deref(),
        Some("olmo2"),
        "an unrecognized model_type is more useful printed than elided"
    );
}

/// **An unquantized checkpoint must be refused, and the parser's own default
/// says the opposite.** `parse_gemma4_quantization` answers 4-bit group 64
/// when the block is absent, which is correct for callers that have already
/// established the checkpoint is MLX-quantized and catastrophic for a probe
/// whose whole job is asking. Without the presence check this test drives,
/// every BF16 checkpoint on Hugging Face reports as runnable INT4.
#[test]
fn an_unquantized_checkpoint_is_refused_by_name() {
    // A family quantize-on-install does NOT admit keeps the refusal. Flint is
    // the witness because it has a safetensors intake, so the refusal is the
    // quantization one rather than "no intake".
    let mut value: serde_json::Value = serde_json::from_str(&flint_mixed_config(None)).unwrap();
    assert!(value
        .as_object_mut()
        .unwrap()
        .remove("quantization")
        .is_some());
    let config = value.to_string();
    assert!(
        !config.contains("\"quantization\""),
        "fixture edit missed: {config}"
    );
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    match &report.verdict {
        Verdict::Refused(why) => assert!(
            why.contains("quantization"),
            "the refusal should name the missing quantization: {why}"
        ),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn an_unquantized_qwen2_checkpoint_is_runnable_with_an_unverified_parity_warning() {
    let config = qwen2_config(4, 64).replace(r#""quantization":{"bits":4,"group_size":64},"#, "");
    assert!(
        !config.contains("quantization"),
        "fixture edit missed: {config}"
    );
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert!(
        report
            .warnings
            .iter()
            .any(|w| w.contains("not been byte-checked")),
        "{:?}",
        report.warnings
    );
}

#[test]
fn an_unquantized_qwen35_checkpoint_is_runnable_through_quantize_on_install() {
    let config =
        qwen35_config(4, 64).replace(r#""quantization": {"bits": 4, "group_size": 64},"#, "");
    assert!(!config.contains("\"quantization\""), "fixture edit missed");
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.affine, Some((4, 64)));
    assert!(
        report.warnings.iter().any(|w| w.contains("quantizes")),
        "the probe should say the install quantizes: {:?}",
        report.warnings
    );
}

#[test]
fn a_config_that_is_not_json_is_an_error_rather_than_a_refusal() {
    // A parse failure is a broken input, not a model verdict, and collapsing
    // the two would report "this model will not run" for a truncated download.
    assert!(evaluate_config("{not json", &repo(), None).is_err());
}

// -- RepoRef ---------------------------------------------------------------

#[test]
fn a_repo_reference_parses_with_and_without_a_revision() {
    let plain = RepoRef::parse("owner/name").unwrap();
    assert_eq!(plain.revision, "main", "an omitted revision means main");
    let pinned = RepoRef::parse("owner/name@abc123").unwrap();
    assert_eq!(pinned.repo, "owner/name");
    assert_eq!(pinned.revision, "abc123");
    assert_eq!(
        pinned.file_url("config.json"),
        "https://huggingface.co/owner/name/resolve/abc123/config.json"
    );

    for bad in ["name", "owner/name/extra", "/name", "owner/", "owner/name@"] {
        assert!(RepoRef::parse(bad).is_err(), "{bad:?} should not parse");
    }
}

/// `file_url` and `api_url` interpolate by `format!`, and `parse` is fed a
/// hub-authored `cardData.base_model` during discovery. A query, fragment,
/// percent escape, or dot segment in either half would rewrite the request
/// path (`a/b#x` drops `/resolve/...`, `../..` climbs out of a mirror prefix).
#[test]
fn a_repo_reference_refuses_url_structure_characters() {
    for bad in [
        "owner/name?x=1",
        "owner/name#frag",
        "owner/na%2Fme",
        "../..",
        "owner/..",
        "./name",
        "owner/na me",
        "owner/name@main?x=1",
        "owner/name@main#frag",
        "owner/name@../../evil",
        "owner/name@ma%2Fin",
        "owner/name@a//b",
    ] {
        assert!(RepoRef::parse(bad).is_err(), "{bad:?} should not parse");
    }
    // Real repo ids and revisions keep parsing, including dotted names and
    // the slash-bearing PR refs the hub publishes.
    for good in [
        "mlx-community/gemma-4-26b-a4b-it-4bit",
        "Qwen/Qwen3-VL-4B-Instruct",
        "unsloth/Llama-3.1-8B.Q4_K_M",
        "owner/name@0123456789abcdef0123456789abcdef01234567",
        "owner/name@v1.0",
        "owner/name@refs/pr/3",
    ] {
        assert!(RepoRef::parse(good).is_ok(), "{good:?} should parse");
    }
}

#[test]
fn minimax_safetensors_remain_explicitly_refused() {
    let report = evaluate_config(r#"{"model_type":"minimax_m2"}"#, &repo(), None).unwrap();
    assert_eq!(report.family, Some(model_io::ModelFamily::MiniMaxM2));
    let Verdict::Refused(reason) = report.verdict else {
        panic!("MiniMax safetensors must not be admitted")
    };
    assert!(
        reason.contains("safetensors intake is not wired"),
        "{reason}"
    );
}

/// `mlx-community/MiniCPM-V-4.7-35B-A3B-mxfp4`'s own `config.json` (the
/// fixture `crates/repack` pins): a MiniCPM-V wrapper over a Qwen 3.6 trunk,
/// MLX mxfp4 with affine INT8 gates at group 64. Before this mode was read,
/// the group-64 overrides under a group-32 default refused it as "no usable
/// quantization block".
#[test]
fn the_minicpm_v47_mxfp4_config_is_runnable_as_qwen36() {
    let config = include_str!("../../repack/tests/fixtures/minicpm_v47_mxfp4_config.json");
    let report = evaluate_config(config, &repo(), None).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.architecture.as_deref(), Some("minicpmv4_7"));
    assert_eq!(report.family, Some(model_io::ModelFamily::QwenGdnMoe));
    assert!(report.mxfp4);
    assert_eq!(report.affine, None, "mxfp4 is not an affine default");
    assert_eq!(report.arch.expect("arch").vocab_size, 248_144);
}

/// `mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp`'s own config: affine
/// at the top with mxfp4 routed planes per tensor, which the generic reader
/// refuses. An affine routed plane has no gateless kernel, so it is refused.
#[test]
fn the_nemochonk_config_is_runnable_as_mistral_large5() {
    let config = include_str!("../../repack/tests/fixtures/nemochonk_nano_mtp_config.json");
    let report = evaluate_config(config, &repo(), None).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::MistralLarge5));
    assert!(report.mxfp4);
    assert_eq!(report.arch.expect("arch").num_experts, 512);

    let mut affine: serde_json::Value = serde_json::from_str(config).unwrap();
    affine["quantization"]["language_model.model.layers.7.mlp.switch_mlp.w1"] =
        serde_json::json!({"bits": 4, "group_size": 64, "mode": "affine"});
    let report = evaluate_config(&affine.to_string(), &repo(), None).expect("the config parses");
    let Verdict::Refused(reason) = report.verdict else {
        panic!("an affine routed plane must be refused")
    };
    assert!(reason.contains("gateless"), "{reason}");
}

/// `mlx-community/MiniCPM-V-4.6-4bit` is runnable as a dense qwen3.5; the same
/// config with no quantization block (the upstream and BF16 repos) is refused
/// instead of offered for quantize-on-install.
#[test]
fn the_minicpm_v46_config_is_runnable_only_when_pre_quantized() {
    let config = include_str!("../../repack/tests/fixtures/minicpm_v46_4bit_config.json");
    let report = evaluate_config(config, &repo(), None).expect("the config parses");
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::QwenGdnDense));
    assert_eq!(report.affine, Some((4, 64)));

    let mut bf16: serde_json::Value = serde_json::from_str(config).unwrap();
    bf16.as_object_mut().unwrap().remove("quantization");
    bf16.as_object_mut().unwrap().remove("quantization_config");
    let report = evaluate_config(&bf16.to_string(), &repo(), None).expect("the config parses");
    let Verdict::Refused(reason) = report.verdict else {
        panic!("an unquantized MiniCPM-V 4.6 must not be admitted")
    };
    assert!(reason.contains("minicpmv4_6"), "{reason}");
}

/// The override check is per tensor: a group-128 INT8 gate has no kernel
/// even inside an mxfp4 checkpoint (the parser refuses it first).
#[test]
fn an_mxfp4_config_with_an_unsupported_override_is_refused() {
    let config = include_str!("../../repack/tests/fixtures/minicpm_v47_mxfp4_config.json")
        .replacen(
            "\"language_model.model.layers.0.mlp.gate\": {\n            \"group_size\": 64,",
            "\"language_model.model.layers.0.mlp.gate\": {\n            \"group_size\": 128,",
            1,
        );
    assert!(
        config.contains("\"group_size\": 128"),
        "fixture edit applied"
    );
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    assert!(
        matches!(report.verdict, Verdict::Refused(_)),
        "{:?}",
        report.verdict
    );
}

/// Fish Audio Drama 3's real `config.json` (the repack fixture, copied from
/// `mlx-community/fish-audio-drama-3-4bit` @ cc639e27aba7edb73429d3e3806f471dcd79d316).
/// Its trunk is a headless `qwen36` that the audio catalog installs, so the
/// generic text probe must refuse it by name rather than call it unknown or,
/// worse, offer it as a chat model.
#[test]
fn a_headless_tts_trunk_is_refused_by_name() {
    let config = include_str!("../../repack/tests/fixtures/fish_drama3_4bit_config.json");
    let report = evaluate_config(config, &repo(), Some(1)).expect("the config parses");
    match &report.verdict {
        Verdict::Refused(why) => {
            assert!(why.contains("fish_drama3"), "{why}");
            assert!(why.contains("text-to-speech"), "{why}");
            assert!(!why.contains("not in this port's registry"), "{why}");
        }
        other => panic!("Drama 3 should be refused, got {other:?}"),
    }
    assert_eq!(report.family, None);
}

/// `mlx-community/flint-mixed-3-4bit`'s config, cut to what the probe reads:
/// the published Flint shape with MLX per-tensor entries putting every routed
/// projection at 3 bits and the embedding at 8. `extra` adds one more entry.
fn flint_mixed_config(extra: Option<(&str, u32)>) -> String {
    let full = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48];
    let layer_types: Vec<&str> = (0..49)
        .map(|i| {
            if full.contains(&i) {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    let mut quant = serde_json::json!({
        "group_size": 64,
        "bits": 4,
        "model.embed_tokens": {"group_size": 64, "bits": 8},
    });
    for layer in 2..49 {
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            quant[format!("model.layers.{layer}.mlp.switch_mlp.{proj}")] =
                serde_json::json!({"group_size": 64, "bits": 3});
        }
    }
    if let Some((name, bits)) = extra {
        quant[name] = serde_json::json!({"group_size": 64, "bits": bits});
    }
    serde_json::json!({
        "architectures": ["FlintForCausalLM"],
        "attention_bias": false,
        "attention_sink": true,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "layer_types": layer_types,
        "mlp_only_layers": [0, 1],
        "mlx_export": {"bits": 4, "embedding_bits": 8, "routed_expert_bits": 3},
        "model_type": "flint",
        "moe_intermediate_size": 512,
        "no_rope_layer_indices": full,
        "norm_topk_prob": true,
        "num_attention_heads": 32,
        "num_experts": 256,
        "num_experts_per_tok": 6,
        "num_hidden_layers": 49,
        "num_key_value_heads": 4,
        "quantization": quant,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "rope_theta": 10000.0,
        "router_expert_bias": false,
        "scoring_func": "sigmoid",
        "shared_expert_intermediate_size": 1024,
        "sliding_window": 513,
        "tie_word_embeddings": false,
        "use_sliding_window": true,
        "vocab_size": 150144
    })
    .to_string()
}

/// The probe parses Flint through Flint's own quant reader, so its 3-bit
/// routed experts (which have the `moe_*_int3` pair) pass, while 3-bit on any
/// other tensor, or on another family, is still refused.
#[test]
fn flints_three_bit_routed_experts_probe_as_runnable_and_nothing_else_does() {
    let report = evaluate_config(&flint_mixed_config(None), &repo(), None).unwrap();
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::Flint));

    let attn = Some(("model.layers.2.self_attn.q_proj", 3));
    let report = evaluate_config(&flint_mixed_config(attn), &repo(), None).unwrap();
    assert!(
        matches!(&report.verdict, Verdict::Refused(why) if why.contains("3-bit at group 64")),
        "{:?}",
        report.verdict
    );

    // Not `qwen3_5`: its dense reader rewrites 3-bit to INT4 losslessly.
    let report = evaluate_config(&qwen2_config(3, 64), &repo(), None).unwrap();
    assert!(
        matches!(&report.verdict, Verdict::Refused(why) if why.contains("3-bit at group 64")),
        "{:?}",
        report.verdict
    );
}

fn qwen3_config(bits: u32, group: u32) -> String {
    let mut v: serde_json::Value = serde_json::from_str(include_str!(
        "../../repack/tests/fixtures/qwen3_4b_config.json"
    ))
    .unwrap();
    v["quantization"] = serde_json::json!({"bits": bits, "group_size": group});
    v.to_string()
}

#[test]
fn a_prequantized_qwen3_mlx_config_is_runnable_as_the_dense_family() {
    let report = evaluate_config(&qwen3_config(4, 64), &repo(), Some(456)).unwrap();
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::Qwen3Dense));
    assert_eq!(report.affine, Some((4, 64)));
    assert_eq!(report.download_bytes, Some(456));
    assert_eq!(report.arch.unwrap(), model_io::qwen3_4b());
}

/// Quantize-on-install IS admitted for qwen3: its BF16 install was gated
/// against `mlx-community/Qwen3-4B-4bit` (`tests/qwen3_quantize_parity_local.rs`
/// in repack). Removing the admission in `family_admits_quantize_on_install`
/// turns this back into the missing-quantization refusal and fails here.
#[test]
fn an_unquantized_qwen3_checkpoint_is_runnable_through_quantize_on_install() {
    let config = include_str!("../../repack/tests/fixtures/qwen3_4b_config.json");
    assert!(
        !config.contains("\"quantization\""),
        "fixture carries a block"
    );
    let report = evaluate_config(config, &repo(), None).expect("the config parses");
    assert_eq!(report.family, Some(model_io::ModelFamily::Qwen3Dense));
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.affine, Some((4, 64)));
    assert!(
        report.warnings.iter().any(|w| w.contains("quantizes")),
        "{:?}",
        report.warnings
    );
    assert!(
        !report
            .warnings
            .iter()
            .any(|w| w.contains("not been byte-checked")),
        "qwen3 was byte-checked: {:?}",
        report.warnings
    );
}

#[test]
fn qwen3_moe_and_unknown_model_types_stay_refused() {
    for mt in ["qwen3_moe", "qwen3_next", "qwen3_totally_new"] {
        let mut v: serde_json::Value = serde_json::from_str(&qwen3_config(4, 64)).unwrap();
        v["model_type"] = mt.into();
        let report = evaluate_config(&v.to_string(), &repo(), None).unwrap();
        match &report.verdict {
            Verdict::Refused(why) => {
                assert!(why.contains("not in this port's registry"), "{mt}: {why}")
            }
            other => panic!("{mt}: expected a refusal, got {other:?}"),
        }
    }
}

/// `mlx-community/Llama-3.2-1B-Instruct-4bit` @
/// 08231374eeacb049a0eade7922910865b8fce912, trimmed to the keys the parser
/// reads (the witness for the `llama` HF row).
const LLAMA32_1B_MLX4: &str = r#"{
    "architectures": ["LlamaForCausalLM"], "model_type": "llama",
    "hidden_size": 2048, "intermediate_size": 8192, "num_attention_heads": 32,
    "num_hidden_layers": 16, "num_key_value_heads": 8, "head_dim": 64,
    "vocab_size": 128256, "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-05, "hidden_act": "silu", "rope_theta": 500000.0,
    "rope_scaling": {"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                     "original_max_position_embeddings": 8192, "rope_type": "llama3"},
    "tie_word_embeddings": true, "attention_bias": false, "mlp_bias": false,
    "quantization": {"group_size": 64, "bits": 4}
}"#;

#[test]
fn an_mlx_llama3_config_is_runnable_with_its_rope_divisors() {
    let report = evaluate_config(LLAMA32_1B_MLX4, &repo(), None).unwrap();
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::Llama));
    assert_eq!(report.affine, Some((4, 64)));
    let arch = report.arch.expect("arch");
    assert_eq!(arch.num_experts, 0);
    assert_eq!(arch.rope_freq_factors.len(), 32);
    assert!(arch.tie_word_embeddings);
}

/// No quantize-on-install parity gate exists for `llama` yet
/// (`quantize_on_install::families_without_a_gate_stay_unadmitted`), so a
/// BF16 HF Llama keeps the unquantized refusal and names the way out.
#[test]
fn an_unquantized_llama_checkpoint_is_refused_until_its_parity_gate_lands() {
    let config = LLAMA32_1B_MLX4.replace(
        "\"mlp_bias\": false,\n    \"quantization\": {\"group_size\": 64, \"bits\": 4}",
        "\"mlp_bias\": false",
    );
    assert!(
        !config.contains("quantization"),
        "fixture edit missed: {config}"
    );
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    match &report.verdict {
        Verdict::Refused(why) => assert!(why.contains("unquantized"), "{why}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

/// `openbmb/MiniCPM5-2B` @ 42433e90dad95123ab87729fd7011e7110629556 says
/// `model_type: llama` with `rms_norm_eps: 1e-06`, which the llama flow
/// does not apply. Refused, not installed with the wrong epsilon.
#[test]
fn a_llama_config_with_another_epsilon_is_refused() {
    let config = LLAMA32_1B_MLX4.replace("\"rms_norm_eps\": 1e-05", "\"rms_norm_eps\": 1e-06");
    let report = evaluate_config(&config, &repo(), None).expect("the config parses");
    match &report.verdict {
        Verdict::Refused(why) => assert!(why.contains("rms_norm_eps"), "{why}"),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn an_mlx_mistral_config_resolves_to_the_llama_family() {
    let config = r#"{
        "architectures": ["MistralForCausalLM"], "model_type": "mistral",
        "hidden_size": 4096, "intermediate_size": 14336, "num_attention_heads": 32,
        "num_hidden_layers": 32, "num_key_value_heads": 8, "vocab_size": 32000,
        "max_position_embeddings": 32768, "rms_norm_eps": 1e-05, "hidden_act": "silu",
        "rope_theta": 1000000.0, "sliding_window": null, "tie_word_embeddings": false,
        "quantization": {"group_size": 64, "bits": 4}
    }"#;
    let report = evaluate_config(config, &repo(), None).unwrap();
    assert_eq!(report.verdict, Verdict::Runnable, "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::Llama));
    assert!(report.arch.unwrap().rope_freq_factors.is_empty());
}
