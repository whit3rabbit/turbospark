//! `parse_muse_glimmer_quantization` against the real `config.json` of
//! `seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit`
//! @ `d9104ae7bbff869ab182e12ae97e244d275c18b5` (sha256 `fa121cf8...`,
//! unchanged since the first upload `c41827b01d`).
//!
//! The text trunk is MLX affine 4-bit group 64. The vision tower is
//! quantized at group 32 (4-bit q/k/proj/fc1, 8-bit v_proj/fc2) through 300
//! per-module overrides, which the shared parser refuses on group size and
//! the Muse tower reader cannot read. QAD installs text-only (user decision),
//! so a text-only parse sets those overrides aside and a vision parse
//! refuses by name.
//!
//! Offline: no network, milliseconds.

use turbospark_repack::{
    muse_glimmer_quantized_tower_module, parse_gemma4_quantization, parse_muse_glimmer_config,
    parse_muse_glimmer_quantization, QuantMode,
};

const QAD_CONFIG: &str = include_str!("fixtures/muse_glimmer_15_qad_int4_config.json");

#[test]
fn the_qad_text_trunk_is_int4_group_64_with_no_text_overrides() {
    let quant = parse_muse_glimmer_quantization(QAD_CONFIG, false).expect("text-only parses");
    assert_eq!(quant.default_bits, 4);
    assert_eq!(quant.group_size, 64);
    assert_eq!(quant.mode, QuantMode::Affine);
    assert!(
        quant.bits_overrides.is_empty(),
        "no text override expected: {:?}",
        quant.bits_overrides.keys().take(3).collect::<Vec<_>>()
    );
    assert!(quant.group_overrides.is_empty());
}

/// Why the Muse entry point exists: the shared parser reads the tower's
/// group-32 overrides and refuses the whole checkpoint.
#[test]
fn the_shared_parser_refuses_the_qad_tower_overrides() {
    let err = parse_gemma4_quantization(QAD_CONFIG).expect_err("group 32 is refused");
    assert!(err.to_string().contains("vision_tower."), "{err}");
}

#[test]
fn a_qad_vision_install_is_refused_by_name() {
    let err = parse_muse_glimmer_quantization(QAD_CONFIG, true).expect_err("tower is quantized");
    let msg = err.to_string();
    assert!(msg.contains("quantizes its vision tower"), "{msg}");
    assert!(msg.contains("group 32"), "{msg}");
    assert!(msg.contains("text-only"), "{msg}");

    let (name, bits, group) = muse_glimmer_quantized_tower_module(QAD_CONFIG)
        .unwrap()
        .expect("a quantized module");
    assert!(name.starts_with("vision_tower."), "{name}");
    assert!(matches!(bits, 4 | 8));
    assert_eq!(group, 32);
}

/// The text architecture is unchanged from 1.0: the 1.5 config parses
/// through the existing family parser.
#[test]
fn the_qad_text_config_parses_as_muse_glimmer() {
    let arch = parse_muse_glimmer_config(QAD_CONFIG).expect("parses");
    assert_eq!(arch.family, model_io::ModelFamily::MuseGlimmer);
    assert_eq!(arch.num_layers, 52);
    assert_eq!(arch.hidden_size, 6656);
}

/// With `quantization` absent, `quantization_config` is the block. The 8-bit
/// width proves it was read rather than defaulted to 4/64.
#[test]
fn quantization_config_is_read_when_quantization_is_absent() {
    let mut root: serde_json::Value = serde_json::from_str(QAD_CONFIG).unwrap();
    let obj = root.as_object_mut().unwrap();
    obj.remove("quantization");
    obj["quantization_config"]["bits"] = 8.into();
    let json = root.to_string();

    let text = parse_muse_glimmer_quantization(&json, false).expect("text-only parses");
    assert_eq!((text.default_bits, text.group_size), (8, 64));
    assert!(text.bits_overrides.is_empty());
    assert!(parse_muse_glimmer_quantization(&json, true).is_err());
    assert!(muse_glimmer_quantized_tower_module(&json)
        .unwrap()
        .is_some());
}

/// A transformers quantization block (GPTQ, AWQ, FP8) is not MLX affine and
/// is not read as one.
#[test]
fn a_non_mlx_quantization_config_is_not_an_mlx_block() {
    let json = r#"{"quantization_config": {"quant_method": "fp8", "bits": 8, "group_size": 128}}"#;
    let quant = parse_muse_glimmer_quantization(json, false).unwrap();
    assert_eq!((quant.default_bits, quant.group_size), (4, 64));
    assert!(quant.bits_overrides.is_empty());
    assert!(muse_glimmer_quantized_tower_module(json).unwrap().is_none());
    let root: serde_json::Value = serde_json::from_str(json).unwrap();
    assert!(turbospark_repack::muse_glimmer_quant_block(&root).is_none());
}

/// A bare `lm_head` override follows the header rename onto the name the
/// walk looks up.
#[test]
fn a_bare_lm_head_override_is_keyed_by_the_canonical_name() {
    let json = r#"{"quantization": {"bits": 4, "group_size": 64, "mode": "affine",
        "lm_head": {"bits": 8, "group_size": 64}}}"#;
    let quant = parse_muse_glimmer_quantization(json, false).unwrap();
    assert_eq!(quant.bits_for("language_model.lm_head"), 8);
    assert!(!quant.bits_overrides.contains_key("lm_head"));
}

/// A BF16 tower (no tower override) is admitted with vision on.
#[test]
fn a_bf16_tower_is_admitted_for_a_vision_install() {
    let json = r#"{"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}}"#;
    let quant = parse_muse_glimmer_quantization(json, true).unwrap();
    assert_eq!((quant.default_bits, quant.group_size), (4, 64));
    assert!(muse_glimmer_quantized_tower_module(json).unwrap().is_none());
}
