//! `parse_muse_glimmer_quantization` and the header rename against the real
//! `mlx-community/Muse-Glimmer-1.5-30B-OptiQ-4bit`
//! @ `56d17f59582e61cff335569b2cfc6e27895514e2`. The fixture is its
//! `config.json` minified, without `quantization_config` (a copy of
//! `quantization`).
//!
//! OptiQ picks a width per projection: 3 to 8 bits at groups 32, 64 and 128.
//! Offline: no network, milliseconds.

use std::collections::BTreeMap;

use turbospark_repack::{
    affine_fits_q4_1, muse_canonical_name, parse_gemma4_quantization, parse_muse_glimmer_config,
    parse_muse_glimmer_quantization, parse_vision_config, reexpressed_affine_bits,
};

const OPTIQ_CONFIG: &str = include_str!("fixtures/muse_glimmer_15_optiq_4bit_config.json");

/// The widths reach the names the walk looks up, and each has a lossless
/// form. The counts are the file's, read independently of the parser.
#[test]
fn every_projection_keeps_its_own_width_and_group() {
    // `true`: the tower ships BF16, so a vision install parses too.
    let quant = parse_muse_glimmer_quantization(OPTIQ_CONFIG, true).expect("parses");
    assert_eq!((quant.default_bits, quant.group_size), (4, 64));
    let mut shapes: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for name in quant.bits_overrides.keys() {
        assert!(name.starts_with("language_model."), "{name}");
        *shapes
            .entry((quant.bits_for(name), quant.group_for(name)))
            .or_default() += 1;
    }
    let want = [
        ((3, 32), 3),
        ((3, 64), 59),
        ((4, 64), 39),
        ((4, 128), 74),
        ((5, 64), 47),
        ((5, 128), 65),
        ((6, 64), 45),
        ((6, 128), 14),
        ((8, 64), 13),
        ((8, 128), 59),
    ];
    assert_eq!(shapes, BTreeMap::from(want));
    for (bits, group) in shapes.into_keys() {
        assert!(
            reexpressed_affine_bits(bits, group).is_some() || affine_fits_q4_1(bits, group),
            "{bits}-bit group {group}"
        );
    }
    let p = "language_model.model.layers.1.mlp.gate_proj";
    assert_eq!((quant.bits_for(p), quant.group_for(p)), (3, 32));
    assert_eq!(quant.bits_for("language_model.lm_head"), 6);
}

/// The shared reader still refuses these widths for families that have not
/// taken them.
#[test]
fn the_shared_parser_still_refuses_the_mix() {
    assert!(parse_gemma4_quantization(OPTIQ_CONFIG).is_err());
}

/// A width with no lossless form is refused by name.
#[test]
fn a_shape_without_a_lossless_form_is_refused() {
    for (bits, group) in [(5, 32), (8, 32), (2, 64), (7, 64), (3, 16)] {
        let json = serde_json::json!({"quantization": {
            "bits": 4, "group_size": 64,
            "model.layers.0.mlp.up_proj": {"bits": bits, "group_size": group},
        }});
        let err = parse_muse_glimmer_quantization(&json.to_string(), false).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("{bits}-bit at group {group}")),
            "{msg}"
        );
    }
}

#[test]
fn the_config_is_the_1_5_model() {
    let plain = include_str!("fixtures/muse_glimmer_15_4bit_config.json");
    assert_eq!(
        parse_muse_glimmer_config(OPTIQ_CONFIG).unwrap(),
        parse_muse_glimmer_config(plain).unwrap()
    );
    assert_eq!(
        parse_vision_config(OPTIQ_CONFIG).unwrap(),
        parse_vision_config(plain).unwrap()
    );
}

/// Only the three trunk roots move: a transformers export's names belong to
/// quantize-on-install, and a lookalike is not a root.
#[test]
fn only_the_bare_trunk_and_head_are_renamed() {
    for (from, to) in [
        (
            "model.embed_tokens.weight",
            "language_model.model.embed_tokens.weight",
        ),
        (
            "model.layers.3.mlp.up_proj",
            "language_model.model.layers.3.mlp.up_proj",
        ),
        ("model.norm.weight", "language_model.model.norm.weight"),
        ("lm_head.scales", "language_model.lm_head.scales"),
    ] {
        assert_eq!(muse_canonical_name(from).as_deref(), Some(to));
    }
    for name in [
        "model.language_model.layers.0.mlp.up_proj.weight",
        "language_model.model.norm.weight",
        "model.normalizer.weight",
        "vision_tower.ln_pre.weight",
    ] {
        assert_eq!(muse_canonical_name(name), None, "{name}");
    }
}
