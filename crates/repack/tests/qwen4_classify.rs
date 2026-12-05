//! `classify_for_family` against `qwen4_exp`'s REAL tensor-name inventory.
//!
//! **THE FALLBACK IS THE HAZARD, WHICH IS WHY THIS FILE IS PATTERN-COMPLETE
//! RATHER THAN EXAMPLE-DRIVEN.** Every name in this checkpoint sits under
//! `language_model.`, and that branch's last line is `LmResident`. So a name
//! with no arm is not refused, it is silently filed into
//! `model_weights.bin` -- which for the n-gram shards is 32 GB, 30.8% of the
//! checkpoint, into a file whose resident core is 3.8 GB. That is
//! `crates/repack` Gotcha 15's unrecognized-marker failure ("loads and
//! generates fine, just with the whole expert table pinned") at a size where
//! it cannot load at all.
//!
//! The names below are the DISTINCT PATTERNS of all 3,215 tensors in
//! `pipenetwork/Qwen3.8-Flash-Next-MLX-4bit`'s published
//! `model.safetensors.index.json`, with layer and shard numbers collapsed.
//! Read off the artifact rather than off the reference implementation, which
//! matters: the reference reads these names WITHOUT the `language_model.`
//! prefix, because its own `sanitize()` strips it on load. Taking the
//! reference's spelling would have matched nothing in the file (AGENTS.md
//! Gotcha 62 -- read the artifact, not the note about it).

use model_io::ModelFamily;
use turbospark_repack::{classify_for_family, Gemma4Bucket};

const LAYERS: usize = 48;

/// One representative of every distinct name pattern in the published index,
/// with `N` resolved to a real layer and `S` to a real shard.
///
/// Grouped by what each SHOULD classify as, so a reader can check the
/// expectation against the checkpoint rather than against the code.
fn every_pattern() -> Vec<(&'static str, &'static str)> {
    vec![
        // --- the table that must NOT be resident (384 tensors) ---
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            "shard:weight:0",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.scales",
            "shard:scales:0",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.biases",
            "shard:biases:0",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight",
            "shard:weight:127",
        ),
        // --- the SAME container, spelled PLURAL with a dot before the
        // index rather than singular with an underscore --
        // `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`'s own convention,
        // confirmed against a real streamed install rather than a
        // published index: a name under this spelling missed BOTH markers
        // before `NGRAM_SHARDS_MARKER` existed, fell through to
        // `LmResident`, and reached `pass_through_packed` with the trunk's
        // group size (64) instead of the table's own (32) -- a shape-
        // mismatch refusal that named a group-size arithmetic problem
        // rather than the real classification miss. The two publishers'
        // converters disagree on this one string; both are tested because
        // nothing here confirms `pipenetwork`'s form (above) stopped being
        // real when this one was found.
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight",
            "shard:weight:0",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.scales",
            "shard:scales:0",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.biases",
            "shard:biases:0",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.127.weight",
            "shard:weight:127",
        ),
        // --- the three int64 buffers, which BF16 narrowing would destroy ---
        (
            "language_model.model.layers.1.ple.ple_embedding.layer_multipliers",
            "meta:layer_multipliers",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_heads_offsets",
            "meta:ngram_heads_offsets",
        ),
        (
            "language_model.model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes",
            "meta:ngram_heads_vocab_sizes",
        ),
        // --- the routed experts (48 layers x 3 roles x 3 planes) ---
        (
            "language_model.model.layers.1.mlp.switch_mlp.gate_proj.weight",
            "routed:gate:1",
        ),
        (
            "language_model.model.layers.1.mlp.switch_mlp.up_proj.weight",
            "routed:up:1",
        ),
        (
            "language_model.model.layers.1.mlp.switch_mlp.down_proj.weight",
            "routed:down:1",
        ),
        // --- everything else in the file is resident ---
        // The rest of the PLE block: ordinary per-layer weights that happen
        // to sit under `ple.`. The container check must NOT swallow them.
        (
            "language_model.model.layers.1.ple.key_proj.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.ple.value_proj.scales",
            "resident",
        ),
        (
            "language_model.model.layers.1.ple.norm_key.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.ple.norm_query.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.ple.norm_conv.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.ple.conv1d.weight",
            "resident",
        ),
        // Hyper-connections, two per layer plus the closing mixer.
        (
            "language_model.model.layers.1.attn_hyper_connection.hc_norm.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.attn_hyper_connection.input_mix_weight_down.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.attn_hyper_connection.input_mix_weight_up.scales",
            "resident",
        ),
        (
            "language_model.model.layers.1.attn_hyper_connection.block_inject_weight.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.mlp_hyper_connection.hc_norm.weight",
            "resident",
        ),
        (
            "language_model.model.hyper_connection_mixer.hc_norm.weight",
            "resident",
        ),
        (
            "language_model.model.hyper_connection_mixer.input_mix_weight_down.weight",
            "resident",
        ),
        // Gated DeltaNet, 36 layers. `A_log` and `dt_bias` carry no `.weight`
        // suffix (Gotcha 15); `in_proj_a` / `in_proj_b` do and are BF16.
        (
            "language_model.model.layers.1.linear_attn.A_log",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.dt_bias",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.conv1d.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.in_proj_qkv.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.in_proj_z.scales",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.in_proj_a.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.in_proj_b.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.norm.weight",
            "resident",
        ),
        (
            "language_model.model.layers.1.linear_attn.out_proj.weight",
            "resident",
        ),
        // Full attention, 12 layers, INCLUDING the indexer this port does not
        // implement. Carried rather than dropped: they are tiny, and an
        // install missing them would need a re-stream the day QSA lands.
        (
            "language_model.model.layers.3.self_attn.q_proj.weight",
            "resident",
        ),
        (
            "language_model.model.layers.3.self_attn.k_norm.weight",
            "resident",
        ),
        (
            "language_model.model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "resident",
        ),
        (
            "language_model.model.layers.3.self_attn.indexer.q_layernorm.weight",
            "resident",
        ),
        (
            "language_model.model.layers.3.self_attn.indexer.k_layernorm.weight",
            "resident",
        ),
        // The shared expert and the two routers.
        (
            "language_model.model.layers.1.mlp.shared_expert.gate_proj.weight",
            "resident",
        ),
        ("language_model.model.layers.1.mlp.gate.weight", "resident"),
        (
            "language_model.model.layers.1.mlp.shared_expert_gate.weight",
            "resident",
        ),
        // Top level.
        ("language_model.model.embed_tokens.weight", "resident"),
        ("language_model.lm_head.weight", "resident"),
    ]
}

fn describe(bucket: &Gemma4Bucket) -> String {
    match bucket {
        Gemma4Bucket::NgramShard { role, shard } => format!("shard:{role}:{shard}"),
        Gemma4Bucket::NgramMeta { field } => format!("meta:{field}"),
        Gemma4Bucket::RoutedExpert { role, layer } => format!("routed:{role}:{layer}"),
        Gemma4Bucket::LmResident => "resident".to_string(),
        Gemma4Bucket::ExcludedMultimodal => "excluded".to_string(),
        Gemma4Bucket::MtpHead => "mtp".to_string(),
        Gemma4Bucket::DflashDrafter => "dflash".to_string(),
        Gemma4Bucket::HadamardSign => "hadamard-sign".to_string(),
        Gemma4Bucket::VisionTower => "vision".to_string(),
        Gemma4Bucket::Unknown => "unknown".to_string(),
    }
}

#[test]
fn every_real_ngram_name_is_classified() {
    for (name, want) in every_pattern() {
        let got = describe(&classify_for_family(name, LAYERS, ModelFamily::Qwen4Exp));
        assert_eq!(got, want, "classifying {name}");
    }
}

/// **THE CONTAINER MUST NOT SWALLOW ITS SIBLINGS** -- `key_proj`,
/// `value_proj`, the three norms and `conv1d` all sit under
/// `...layers.1.ple.`, one segment above the table.
///
/// **THIS CASE IS AN INVARIANT RATHER THAN A GUARD, AND THAT IS RECORDED
/// HERE INSTEAD OF BEING TUNED AWAY.** Mutation-checked 2026-09-01: it
/// reddens under NEITHER of the two mutations it reads as protecting against.
/// Widening `NGRAM_CONTAINER` to `.ple.` leaves it green, and so does making
/// the buffer arm a catch-all. The reason is structural: entry to
/// `classify_qwen4_ngram`'s arms is `split_once(NGRAM_CONTAINER)`, and no
/// `...ple.key_proj.weight` contains `.ple.ple_embedding.` at all, so these
/// six names cannot reach the arms whatever the arms say.
///
/// What DOES catch a shallow container is `every_real_ngram_name_is_classified`
/// (the shards stop resolving, because their tail gains a
/// `ple_embedding.` prefix the shard marker does not expect), and what catches
/// a catch-all buffer arm is
/// `an_unrecognized_name_under_the_container_is_documented_as_falling_through`.
///
/// It is kept because it states the BOUNDARY a reader would otherwise have to
/// derive, and because it becomes a real guard the day the entry condition
/// stops being one `split_once` -- which is exactly the change that would
/// make the risk live. AGENTS.md's mutation rule: a case that reddens
/// everything, or nothing, usually means an invariant is doing the work, and
/// that is a finding.
#[test]
fn the_ple_container_does_not_swallow_the_layers_other_tensors() {
    for leaf in [
        "key_proj.weight",
        "value_proj.weight",
        "norm_key.weight",
        "norm_query.weight",
        "norm_conv.weight",
        "conv1d.weight",
    ] {
        let name = format!("language_model.model.layers.1.ple.{leaf}");
        assert_eq!(
            classify_for_family(&name, LAYERS, ModelFamily::Qwen4Exp),
            Gemma4Bucket::LmResident,
            "{name} is an ordinary per-layer weight, not part of the table"
        );
    }
}

/// The n-gram arm is FAMILY-GATED, so no other checkpoint can reach it.
///
/// The pairing matters in both directions. `qwen3_5` and `qwen3_5_moe` share
/// this classifier and carry no such tensor, so the arm firing for them would
/// mean a name collision this walk had misread; and `qwen4_exp` NOT firing is
/// the 32 GB failure the file's header describes.
#[test]
fn only_qwen4_exp_reaches_the_ngram_arm() {
    let name = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    assert!(matches!(
        classify_for_family(name, LAYERS, ModelFamily::Qwen4Exp),
        Gemma4Bucket::NgramShard { .. }
    ));
    for other in [
        ModelFamily::QwenGdnMoe,
        ModelFamily::QwenGdnDense,
        ModelFamily::Gemma4,
        ModelFamily::MuseGlimmer,
    ] {
        assert_eq!(
            classify_for_family(name, LAYERS, other),
            Gemma4Bucket::LmResident,
            "{} must not reach the qwen4_exp n-gram arm",
            other.as_str()
        );
    }
}

/// An unrecognized plane or buffer under the container falls to `LmResident`,
/// which is the WRONG direction, so the arms are written to cover the
/// container exhaustively.
///
/// This case does not assert that is safe -- it PINS the fallback so a future
/// reader knows the shape of the risk, and so that adding a fourth plane to
/// the checkpoint reddens something. The published index carries exactly the
/// three planes and three buffers the arms name.
#[test]
fn an_unrecognized_name_under_the_container_is_documented_as_falling_through() {
    let bogus = "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.quantiles";
    assert_eq!(
        classify_for_family(bogus, LAYERS, ModelFamily::Qwen4Exp),
        Gemma4Bucket::LmResident,
        "a fourth plane would be filed resident; the arms cover the three that exist"
    );
    let bogus = "language_model.model.layers.1.ple.ple_embedding.some_future_buffer";
    assert_eq!(
        classify_for_family(bogus, LAYERS, ModelFamily::Qwen4Exp),
        Gemma4Bucket::LmResident
    );
}

/// The tower's names, read off `sh0wie/Qwen3.8-Flash-Next-REAP-288-MLX-4bit`
/// shard 1 at `668f31bc` (`docs/QWEN4EXP_VISION_PHASE0.md`), reach the tower
/// arm for `qwen4_exp`. Before vision this family dropped them. `muse_glimmer`
/// shares the prefix and has its own tower now, so it routes them too (the
/// caller's request decides whether they are ingested). Companions (`.scales`/`.biases`) never reach the classifier:
/// the walk reads them beside their `.weight`.
#[test]
fn qwen4_exp_and_muse_glimmer_both_route_their_towers() {
    for name in [
        "vision_tower.blocks.0.attn.qkv.weight",
        "vision_tower.blocks.26.mlp.linear_fc2.weight",
        "vision_tower.merger.linear_fc2.weight",
        "vision_tower.pos_embed.weight",
        "vision_tower.patch_embed.proj.weight",
    ] {
        assert_eq!(
            describe(&classify_for_family(name, LAYERS, ModelFamily::Qwen4Exp)),
            "vision",
            "{name}"
        );
        assert_eq!(
            describe(&classify_for_family(name, LAYERS, ModelFamily::MuseGlimmer)),
            "vision",
            "{name}"
        );
    }
}

/// mlx-community's plain conversions and unsloth's MLX repo spell the trunk
/// `model.*`, the head `lm_head.*` and (mlx-community) the tower
/// `model.vision_tower.*`. Each lands on the name the walk classifies, and a
/// header carrying both spellings is refused.
#[test]
fn model_spelled_qwen4_headers_canonicalize_onto_the_walk_namespace() {
    use std::collections::BTreeMap;
    use turbospark_repack::canonicalize_qwen4_header;
    use turbospark_repack::{SafetensorsHeader, TensorInfo};

    let info = || TensorInfo {
        dtype: "BF16".to_string(),
        shape: vec![1],
        data_offsets: (0, 2),
    };
    let header_of = |names: &[&str]| SafetensorsHeader {
        tensors: names
            .iter()
            .map(|n| (n.to_string(), info()))
            .collect::<BTreeMap<_, _>>(),
        metadata: None,
        header_len: 0,
    };
    let mut h = header_of(&[
        "model.embed_tokens.weight",
        "model.layers.0.mlp.switch_mlp.down_proj.scales",
        "model.hyper_connection_mixer.input_mix_weight_up.weight",
        "model.vision_tower.blocks.0.attn.qkv.weight",
        "lm_head.weight",
    ]);
    assert!(canonicalize_qwen4_header(&mut h).expect("renames"));
    let names: Vec<&str> = h.tensors.keys().map(String::as_str).collect();
    assert_eq!(
        names,
        [
            "language_model.lm_head.weight",
            "language_model.model.embed_tokens.weight",
            "language_model.model.hyper_connection_mixer.input_mix_weight_up.weight",
            "language_model.model.layers.0.mlp.switch_mlp.down_proj.scales",
            "vision_tower.blocks.0.attn.qkv.weight",
        ]
    );
    for name in &names[..4] {
        assert!(
            !matches!(
                classify_for_family(name, LAYERS, ModelFamily::Qwen4Exp),
                Gemma4Bucket::ExcludedMultimodal
            ),
            "{name} is dropped after canonicalization"
        );
    }

    let mut mixed = header_of(&["model.embed_tokens.weight", "language_model.lm_head.weight"]);
    assert!(canonicalize_qwen4_header(&mut mixed).is_err());

    // An already-canonical header (the oQ repos) is left untouched.
    let mut canonical = header_of(&["language_model.model.embed_tokens.weight"]);
    assert!(!canonicalize_qwen4_header(&mut canonical).expect("no-op"));
    assert!(canonical
        .tensors
        .contains_key("language_model.model.embed_tokens.weight"));
}

/// The oQ*-mtp head has no qwen4 draft flow yet, so it is left out rather
/// than refused (which would fail the trunk install) or filed resident.
#[test]
fn qwen4_mtp_head_tensors_are_left_out() {
    for name in [
        "mtp.fc_embedding.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "mtp.layers.0.mlp.switch_mlp.gate_proj.weight",
    ] {
        assert!(
            matches!(
                classify_for_family(name, LAYERS, ModelFamily::Qwen4Exp),
                Gemma4Bucket::ExcludedMultimodal
            ),
            "{name}"
        );
    }
}

/// The plain MLX conversions fuse `block_inject_weight` into the last `mult`
/// rows of `input_mix_weight_down`; the split is two views into the same
/// bytes, down first. Already-split (oQ) headers are left alone.
#[test]
fn fused_hyper_connection_down_splits_into_down_and_inject() {
    use turbospark_repack::{split_qwen4_fused_hc_down, SafetensorsHeader, TensorInfo};
    let stem = "language_model.model.layers.0.attn_hyper_connection";
    let mut tensors = std::collections::BTreeMap::new();
    // 260 rows x 768 words (3-bit over 8192 values), then 128-column companions.
    tensors.insert(
        format!("{stem}.input_mix_weight_down.weight"),
        TensorInfo {
            dtype: "U32".into(),
            shape: vec![260, 768],
            data_offsets: (1000, 1000 + 260 * 768 * 4),
        },
    );
    tensors.insert(
        format!("{stem}.input_mix_weight_down.scales"),
        TensorInfo {
            dtype: "BF16".into(),
            shape: vec![260, 128],
            data_offsets: (0, 260 * 128 * 2),
        },
    );
    let mut header = SafetensorsHeader {
        tensors: tensors.clone(),
        metadata: None,
        header_len: 0,
    };
    let bases = split_qwen4_fused_hc_down(&mut header, 256, 4).expect("split");
    assert_eq!(
        bases,
        [(
            format!("{stem}.input_mix_weight_down"),
            format!("{stem}.block_inject_weight")
        )]
    );
    let down = &header.tensors[&format!("{stem}.input_mix_weight_down.weight")];
    let inject = &header.tensors[&format!("{stem}.block_inject_weight.weight")];
    assert_eq!(down.shape, [256, 768]);
    assert_eq!(down.data_offsets, (1000, 1000 + 256 * 768 * 4));
    assert_eq!(inject.shape, [4, 768]);
    assert_eq!(
        inject.data_offsets,
        (1000 + 256 * 768 * 4, 1000 + 260 * 768 * 4)
    );
    let inject_scales = &header.tensors[&format!("{stem}.block_inject_weight.scales")];
    assert_eq!(inject_scales.data_offsets, (256 * 128 * 2, 260 * 128 * 2));

    // Split again: the down now has `lowrank` rows and is left alone.
    let before = header.tensors.clone();
    assert!(split_qwen4_fused_hc_down(&mut header, 256, 4)
        .expect("idempotent")
        .is_empty());
    assert_eq!(header.tensors, before);

    // A fused down beside a separate inject would read the inject twice.
    let mut both = SafetensorsHeader {
        tensors,
        metadata: None,
        header_len: 0,
    };
    both.tensors.insert(
        format!("{stem}.block_inject_weight.weight"),
        TensorInfo {
            dtype: "U32".into(),
            shape: vec![4, 768],
            data_offsets: (0, 4 * 768 * 4),
        },
    );
    assert!(split_qwen4_fused_hc_down(&mut both, 256, 4).is_err());
}
