//! The Muse-Glimmer vision tower's ingest (`docs/MUSEGLIMMER_VISION_PHASE0.md`).
//!
//! The checkpoint splits its vision side across three prefixes and the reader
//! here treats them as ONE tower:
//!
//! | source prefix | what | 1.0 (`Muse-Glimmer-30B-4bit`) | 1.5 (`Muse-Glimmer-1.5-30B-MLX-4bit`) |
//! |---|---|---|---|
//! | `vision_tower.` | patch embedding, position table, `ln_pre`/`ln_post`, 50 blocks | BF16 | BF16 |
//! | `vision_adapter.` | `fc1` 6144 -> 4096, `fc2` 4096 -> 4096 | 4-bit affine, group 64 | BF16 |
//! | `vision_projection.` | 4096 -> the trunk's 6656 | 4-bit affine, group 64 | BF16 |
//!
//! Every tensor lands as FP16 (the tower is FP16 end to end), so a packed
//! adapter and projection are dequantized here and cost the runtime no kernel,
//! and BF16 ones are narrowed like the tower. Only those three matrices may be
//! packed: a quantized tower tensor is refused (`check_muse_dtypes`), because
//! the shared dequantizer would otherwise accept it silently and no published
//! Muse checkpoint has been read with one.
//!
//! **q, k and v ARE FUSED AT INGEST.** The reference keeps three bias-ful
//! `Linear`s per block; the runtime's fused-qkv matmul path reads one
//! `[3 * hidden, hidden]` weight at three row offsets, so the blob stores the
//! three weights back to back (q, then k, then v) and the three biases the
//! same way. A concatenation of rows is exactly the fused weight, with no
//! arithmetic, so the fused tower computes the reference's three projections.
//!
//! The per-block blob roles are the qwen3 tower's twelve (`BLOCK_ROLES`), in
//! the same order, because the block has the same twelve sub-tensors once qkv
//! is fused.

use std::collections::BTreeSet;

use model_io::VisionConfig;

use super::classify::VISION_INSTALL_PREFIX;
use super::config::{Gemma4Error, Gemma4Quant};
use super::shards::{Gemma4Shards, GTURBO_PAGE_BYTES};
use super::vision::{read_tower_tensor, VisionRead, BLOCK_ROLES};
use crate::gturbo_writer::{ExpertBlob, LayerBlobs, SubTensor};
use crate::resident_writer::{RawTensorSpec, ResidentEntrySpec};

/// Source tensor sub-names that make up each blob role, in `BLOCK_ROLES`
/// order. The qkv roles have three sources, concatenated in this order.
pub const MUSE_BLOCK_SOURCES: [&[&str]; 12] = [
    &["norm1.weight"],
    &["norm1.bias"],
    &[
        "attn.q_proj.weight",
        "attn.k_proj.weight",
        "attn.v_proj.weight",
    ],
    &["attn.q_proj.bias", "attn.k_proj.bias", "attn.v_proj.bias"],
    &["attn.proj.weight"],
    &["attn.proj.bias"],
    &["norm2.weight"],
    &["norm2.bias"],
    &["mlp.fc1.weight"],
    &["mlp.fc1.bias"],
    &["mlp.fc2.weight"],
    &["mlp.fc2.bias"],
];

/// The non-block tensors: `(source name, install name under `vision.`)`.
pub const MUSE_RESIDENT_TENSORS: [(&str, &str); 9] = [
    (
        "vision_tower.patch_embedder.patch_embedding.weight",
        "patch_embed.proj.weight",
    ),
    (
        "vision_tower.patch_embedder.position_embedding_table.weight",
        "pos_embed.weight",
    ),
    ("vision_tower.ln_pre.weight", "ln_pre.weight"),
    ("vision_tower.ln_pre.bias", "ln_pre.bias"),
    ("vision_tower.ln_post.weight", "ln_post.weight"),
    ("vision_tower.ln_post.bias", "ln_post.bias"),
    ("vision_adapter.fc1.weight", "adapter.fc1.weight"),
    ("vision_adapter.fc2.weight", "adapter.fc2.weight"),
    ("vision_projection.weight", "projection.weight"),
];

/// Source prefixes the sidecar fetch has to pull.
pub const MUSE_SOURCE_PREFIXES: [&str; 3] =
    ["vision_tower.", "vision_adapter.", "vision_projection."];

const BLOCK_PREFIX: &str = "vision_tower.layers.";

/// The only source tensors that may arrive MLX-packed (`U32` with BF16
/// `.scales`/`.biases`). Each may instead be plain BF16 (1.5).
const MUSE_PACKABLE: [&str; 3] = [
    "vision_adapter.fc1.weight",
    "vision_adapter.fc2.weight",
    "vision_projection.weight",
];

/// Refuses, before any bytes move, a quantized tensor where the tower must be
/// float, an adapter or projection in any form but packed `U32` or BF16, and
/// a `.scales`/`.biases` companion that does not belong to a packed adapter or
/// projection weight. The walk skips companions when it lists bases, so
/// without this a stray one would be dropped without a word.
fn check_muse_dtypes(
    shards: &Gemma4Shards<'_>,
    expected: &BTreeSet<String>,
) -> Result<(), Gemma4Error> {
    let quantized_tower = |tensor: &str| Gemma4Error::UnsupportedTensor {
        tensor: tensor.to_string(),
        detail: "a quantized muse vision tower is not supported: the tower's blocks and \
                 residents must be unquantized (BF16), and only vision_adapter.fc1, \
                 vision_adapter.fc2 and vision_projection may be 4-bit packed"
            .to_string(),
    };
    for name in expected {
        let dtype = shards.info(name)?.dtype.as_str();
        if MUSE_PACKABLE.contains(&name.as_str()) {
            if !matches!(dtype, "U32" | "BF16") {
                return Err(Gemma4Error::UnsupportedDtype {
                    tensor: name.clone(),
                    dtype: format!(
                        "{dtype} (the muse adapter and projection are read as a 4-bit packed \
                         U32 plane or as BF16)"
                    ),
                });
            }
        } else if dtype == "U32" {
            return Err(quantized_tower(name));
        }
    }
    for name in shards.names() {
        if !MUSE_SOURCE_PREFIXES.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let Some(base) = name
            .strip_suffix(".scales")
            .or_else(|| name.strip_suffix(".biases"))
        else {
            continue;
        };
        let weight = format!("{base}.weight");
        if !MUSE_PACKABLE.contains(&weight.as_str()) {
            return Err(quantized_tower(name));
        }
        if shards.info(&weight)?.dtype != "U32" {
            return Err(Gemma4Error::UnsupportedTensor {
                tensor: name.clone(),
                detail: format!(
                    "a quantization companion beside {weight}, which is not a packed U32 plane"
                ),
            });
        }
    }
    Ok(())
}

/// Reads the whole tower. `vision_bases` is every `.weight`/`.bias` name under
/// the three prefixes (the packed planes' `.scales`/`.biases` companions are
/// read beside their weight and are not bases).
pub fn read_muse_vision_entries(
    shards: &Gemma4Shards<'_>,
    vision_bases: &[&str],
    vision: &VisionConfig,
    quant: Option<&Gemma4Quant>,
) -> Result<VisionRead, Gemma4Error> {
    let depth = usize::try_from(vision.depth)
        .ok()
        .filter(|d| crate::qwen36_config::SUPPORTED_MUSE_VISION_DEPTHS.contains(&(*d as i64)))
        .ok_or_else(|| {
            Gemma4Error::Config(format!(
                "muse vision depth {} is unsupported; expected one of {:?}",
                vision.depth,
                crate::qwen36_config::SUPPORTED_MUSE_VISION_DEPTHS
            ))
        })?;
    let hidden = vision.hidden_size as u64;

    // The exact set of names this tower is made of. Anything else is refused
    // by name before any bytes move, and anything missing is too.
    let mut expected: BTreeSet<String> = BTreeSet::new();
    for layer in 0..depth {
        for sources in MUSE_BLOCK_SOURCES {
            for suffix in sources {
                expected.insert(format!("{BLOCK_PREFIX}{layer}.{suffix}"));
            }
        }
    }
    for (source, _) in MUSE_RESIDENT_TENSORS {
        expected.insert(source.to_string());
    }
    let present: BTreeSet<&str> = vision_bases.iter().copied().collect();
    if let Some(name) = vision_bases.iter().find(|n| !expected.contains(**n)) {
        return Err(Gemma4Error::UnknownTensor(format!(
            "{name}: not one of the muse vision tower's tensors"
        )));
    }
    if let Some(name) = expected.iter().find(|n| !present.contains(n.as_str())) {
        return Err(Gemma4Error::MissingTensor(name.clone()));
    }
    check_muse_dtypes(shards, &expected)?;

    let mut lossy_conversion = Vec::new();
    let mut note_lossy = |name: &str, lossy: usize| {
        if lossy > 0 {
            lossy_conversion.push((name.to_string(), lossy));
        }
    };

    // The residents, shape-checked against the config so a tower this
    // config does not describe is refused here and not at a dispatch.
    let mut entries = Vec::with_capacity(MUSE_RESIDENT_TENSORS.len());
    let mut projector_hidden: Option<u64> = None;
    for (source, install) in MUSE_RESIDENT_TENSORS {
        let (converted, shape) = read_tower_tensor(shards, source, quant)?;
        note_lossy(source, converted.lossy);
        let bad = |why: String| Gemma4Error::ShapeMismatch {
            tensor: source.to_string(),
            detail: why,
        };
        match install {
            "patch_embed.proj.weight" => {
                let patch_dim = (vision.temporal_patch_size
                    * vision.in_channels
                    * vision.patch_size
                    * vision.patch_size) as u64;
                if shape != [hidden, patch_dim] {
                    return Err(bad(format!(
                        "expected [{hidden}, {patch_dim}], got {shape:?}"
                    )));
                }
            }
            "pos_embed.weight" => {
                if shape != [vision.num_position_embeddings as u64, hidden] {
                    return Err(bad(format!(
                        "expected [{}, {hidden}], got {shape:?}",
                        vision.num_position_embeddings
                    )));
                }
            }
            "adapter.fc1.weight" => {
                let merged =
                    hidden * (vision.spatial_merge_size * vision.spatial_merge_size) as u64;
                if shape.len() != 2 || shape[1] != merged {
                    return Err(bad(format!("expected [_, {merged}], got {shape:?}")));
                }
                projector_hidden = Some(shape[0]);
            }
            "adapter.fc2.weight" => {
                let p = projector_hidden.unwrap_or(0);
                if shape != [p, p] {
                    return Err(bad(format!("expected [{p}, {p}], got {shape:?}")));
                }
            }
            "projection.weight" => {
                let p = projector_hidden.unwrap_or(0);
                if shape != [vision.out_hidden_size as u64, p] {
                    return Err(bad(format!(
                        "expected [{}, {p}], got {shape:?}",
                        vision.out_hidden_size
                    )));
                }
            }
            _ => {
                if shape != [hidden] {
                    return Err(bad(format!("expected [{hidden}], got {shape:?}")));
                }
            }
        }
        entries.push(ResidentEntrySpec::Raw(RawTensorSpec {
            name: format!("{VISION_INSTALL_PREFIX}{install}"),
            dtype: converted.dtype,
            bytes: converted.bytes,
            shape: (
                shape[0] as u32,
                shape.get(1).copied().unwrap_or(0) as u32,
                0,
                0,
            ),
        }));
    }

    // The blocks: one blob each, the three projections fused.
    let mut experts = Vec::with_capacity(depth);
    let mut widest = 0u64;
    for layer in 0..depth {
        let mut sub_tensors = Vec::with_capacity(BLOCK_ROLES.len());
        let mut used = 0u64;
        for (role, sources) in BLOCK_ROLES.iter().zip(MUSE_BLOCK_SOURCES) {
            let mut bytes: Vec<u8> = Vec::new();
            let mut shape: Vec<u64> = Vec::new();
            for (k, suffix) in sources.iter().enumerate() {
                let name = format!("{BLOCK_PREFIX}{layer}.{suffix}");
                let (converted, part_shape) = read_tower_tensor(shards, &name, quant)?;
                note_lossy(&name, converted.lossy);
                if k == 0 {
                    shape = part_shape;
                } else if part_shape != shape[..] {
                    return Err(Gemma4Error::ShapeMismatch {
                        tensor: name,
                        detail: format!(
                            "fused projections must agree: {part_shape:?} against {shape:?}"
                        ),
                    });
                }
                bytes.extend_from_slice(&converted.bytes);
            }
            // The fused tensor stacks the parts along the leading axis.
            shape[0] *= sources.len() as u64;
            used += bytes.len() as u64;
            sub_tensors.push(SubTensor {
                role: role.0.to_string(),
                bytes,
                dtype: "fp16".to_string(),
                shape,
            });
        }
        widest = widest.max(used);
        experts.push(ExpertBlob {
            expert: layer,
            sub_tensors,
        });
    }

    Ok(VisionRead {
        entries,
        blocks: LayerBlobs { layer: 0, experts },
        block_stride: widest.div_ceil(GTURBO_PAGE_BYTES) * GTURBO_PAGE_BYTES,
        lossy_conversion,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_source_table_covers_the_published_tower() {
        // 16 source tensors per block (q/k/v counted separately) x 50 blocks
        // + the 6 tower residents = the 806 `vision_tower.` weights/biases
        // the published index carries, plus 3 adapter/projection weights.
        let per_block: usize = MUSE_BLOCK_SOURCES.iter().map(|s| s.len()).sum();
        assert_eq!(per_block, 16);
        assert_eq!(per_block * 50 + MUSE_RESIDENT_TENSORS.len(), 809);
        assert_eq!(MUSE_BLOCK_SOURCES.len(), BLOCK_ROLES.len());
    }

    const HID: u64 = 16;
    const INTER: u64 = 64;
    /// The adapter's inner width; 64 so every packed plane is whole groups.
    const PROJ: u64 = 64;
    const OUT: u64 = 32;

    fn tiny_vision() -> VisionConfig {
        VisionConfig {
            depth: 50,
            hidden_size: HID as i64,
            intermediate_size: INTER as i64,
            num_heads: 2,
            patch_size: 14,
            temporal_patch_size: 2,
            in_channels: 3,
            spatial_merge_size: 2,
            num_position_embeddings: 4,
            out_hidden_size: OUT as i64,
            tower: model_io::VisionTowerKind::MuseGlimmer,
            ..VisionConfig::NONE
        }
    }

    /// How the adapter and projection are stored, and what else to plant.
    #[derive(Clone, Copy, PartialEq)]
    enum Form {
        /// 1.0: 4-bit affine, group 64.
        Packed,
        /// 1.5: BF16.
        Bf16,
        /// 1.5 with a stray `.scales` beside a BF16 adapter weight.
        Bf16WithStrayScales,
        /// 1.0 with one tower block matrix quantized too.
        PackedTowerBlock,
        /// 1.5 with a projection one row short.
        Bf16BadProjectionShape,
    }

    fn read(form: Form) -> Result<VisionRead, Gemma4Error> {
        use crate::ranged_download::MemoryRangeSource;
        use crate::safetensors_header::{parse_header, DEFAULT_MAX_HEADER_BYTES};
        use crate::synthetic_tensors::{assemble_safetensors, bf16_vector, int4_triple, Tensor};
        let shaped = |name: &str, shape: Vec<u64>, seed: u64| {
            let n: u64 = shape.iter().product();
            let mut t = bf16_vector(name, n as usize, 0.5, seed);
            t.shape = shape;
            t
        };
        let mut ts: Vec<Tensor> = Vec::new();
        let mut bases: Vec<String> = Vec::new();
        let mut push = |ts: &mut Vec<Tensor>, t: Vec<Tensor>, base: &str| {
            ts.extend(t);
            bases.push(base.to_string());
        };
        for layer in 0..50u64 {
            for sources in MUSE_BLOCK_SOURCES {
                for suffix in sources {
                    let name = format!("{BLOCK_PREFIX}{layer}.{suffix}");
                    let shape = match *suffix {
                        s if s.ends_with("_proj.weight") || s == "attn.proj.weight" => {
                            vec![HID, HID]
                        }
                        "mlp.fc1.weight" => vec![INTER, HID],
                        "mlp.fc1.bias" => vec![INTER],
                        "mlp.fc2.weight" => vec![HID, INTER],
                        _ => vec![HID],
                    };
                    let t = if form == Form::PackedTowerBlock
                        && layer == 3
                        && *suffix == "mlp.fc2.weight"
                    {
                        int4_triple(&name, HID as usize, INTER as usize, 7)
                    } else {
                        vec![shaped(&name, shape, layer * 31 + suffix.len() as u64)]
                    };
                    push(&mut ts, t, &name);
                }
            }
        }
        let patch_dim = 2 * 3 * 14 * 14;
        for (name, shape) in [
            (
                "vision_tower.patch_embedder.patch_embedding.weight",
                vec![HID, patch_dim],
            ),
            (
                "vision_tower.patch_embedder.position_embedding_table.weight",
                vec![4, HID],
            ),
            ("vision_tower.ln_pre.weight", vec![HID]),
            ("vision_tower.ln_pre.bias", vec![HID]),
            ("vision_tower.ln_post.weight", vec![HID]),
            ("vision_tower.ln_post.bias", vec![HID]),
        ] {
            push(&mut ts, vec![shaped(name, shape, 3)], name);
        }
        let merged = HID * 4;
        let out_rows = if form == Form::Bf16BadProjectionShape {
            OUT - 1
        } else {
            OUT
        };
        for (name, rows, cols) in [
            ("vision_adapter.fc1.weight", PROJ, merged),
            ("vision_adapter.fc2.weight", PROJ, PROJ),
            ("vision_projection.weight", out_rows, PROJ),
        ] {
            let t = match form {
                Form::Packed | Form::PackedTowerBlock => {
                    int4_triple(name, rows as usize, cols as usize, 11)
                }
                _ => vec![shaped(name, vec![rows, cols], 5)],
            };
            push(&mut ts, t, name);
        }
        if form == Form::Bf16WithStrayScales {
            ts.push(shaped(
                "vision_adapter.fc1.scales",
                vec![PROJ, merged / 64],
                9,
            ));
        }
        let blob = assemble_safetensors(&ts);
        let header = parse_header(&blob, DEFAULT_MAX_HEADER_BYTES).unwrap();
        let source = MemoryRangeSource::new(&blob);
        let shards = Gemma4Shards::single(&header, &source);
        let refs: Vec<&str> = bases.iter().map(String::as_str).collect();
        let quant = Gemma4Quant {
            default_bits: 4,
            group_size: 64,
            ..Default::default()
        };
        // Through the shared entry point, so the tower-kind dispatch is part of
        // what is tested.
        super::super::vision::read_vision_entries_quantized(
            &shards,
            &refs,
            &tiny_vision(),
            Some(&quant),
        )
    }

    /// The refusal's text (`VisionRead` has no `Debug`, so no `unwrap_err`).
    fn refused(form: Form) -> String {
        match read(form) {
            Ok(_) => panic!("expected a refusal"),
            Err(e) => e.to_string(),
        }
    }

    /// A resident entry's name, dtype tag, shape and byte length.
    type Resident = (String, u8, (u32, u32, u32, u32), usize);

    fn residents(r: &VisionRead) -> Vec<Resident> {
        r.entries
            .iter()
            .map(|e| match e {
                ResidentEntrySpec::Raw(t) => (t.name.clone(), t.dtype, t.shape, t.bytes.len()),
                _ => panic!("muse vision residents are raw FP16"),
            })
            .collect()
    }

    #[test]
    fn the_packed_adapter_and_projection_of_1_0_dequantize_to_fp16() {
        let r = read(Form::Packed).expect("1.0 form reads");
        let res = residents(&r);
        assert_eq!(res.len(), MUSE_RESIDENT_TENSORS.len());
        let adapter = res
            .iter()
            .find(|e| e.0 == "vision.adapter.fc1.weight")
            .expect("fc1");
        assert_eq!(adapter.2, (PROJ as u32, (HID * 4) as u32, 0, 0));
        assert_eq!(adapter.3, (PROJ * HID * 4 * 2) as usize, "FP16 bytes");
        assert_eq!(r.blocks.experts.len(), 50);
    }

    #[test]
    fn the_bf16_adapter_and_projection_of_1_5_narrow_to_the_same_layout() {
        let bf16 = residents(&read(Form::Bf16).expect("1.5 form reads"));
        let packed = residents(&read(Form::Packed).expect("1.0 form reads"));
        assert_eq!(bf16, packed, "same names, dtypes, shapes and sizes");
        let projection = bf16
            .iter()
            .find(|e| e.0 == "vision.projection.weight")
            .expect("projection");
        assert_eq!(projection.2, (OUT as u32, PROJ as u32, 0, 0));
    }

    #[test]
    fn a_quantized_tower_block_is_refused_by_name() {
        let err = refused(Form::PackedTowerBlock);
        assert!(
            err.contains("vision_tower.layers.3.mlp.fc2")
                && err.contains("quantized muse vision tower"),
            "{err}"
        );
    }

    #[test]
    fn a_companion_beside_a_bf16_adapter_weight_is_refused() {
        let err = refused(Form::Bf16WithStrayScales);
        assert!(err.contains("vision_adapter.fc1.scales"), "{err}");
    }

    #[test]
    fn a_bf16_projection_of_the_wrong_shape_is_still_refused() {
        let err = refused(Form::Bf16BadProjectionShape);
        assert!(err.contains("vision_projection.weight"), "{err}");
    }

    #[test]
    fn qkv_is_the_only_fused_role_and_it_is_q_then_k_then_v() {
        for (role, sources) in BLOCK_ROLES.iter().zip(MUSE_BLOCK_SOURCES) {
            if role.0 == "qkv_w" || role.0 == "qkv_b" {
                assert_eq!(sources.len(), 3);
                assert!(sources[0].contains("q_proj"));
                assert!(sources[1].contains("k_proj"));
                assert!(sources[2].contains("v_proj"));
            } else {
                assert_eq!(sources.len(), 1, "{}", role.0);
            }
        }
    }
}
