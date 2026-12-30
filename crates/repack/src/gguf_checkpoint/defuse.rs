//! Splits the merged GGUF weights of `qwen4exp` and `qwen35` back into their
//! two halves.
//!
//! llama.cpp's converter writes four pairs of matmuls that read the same
//! input as ONE weight, so its runtime does one matmul (llama.cpp #32102 and
//! `conversion/qwen4exp.py`'s `_SHARED_INPUT_MERGES`):
//!
//! | merged | halves, in row order |
//! | --- | --- |
//! | `attn_qkv_gate` | `attn_qkv` (2 key_dim + value_dim), `attn_gate` (value_dim) |
//! | `ssm_beta_alpha` | `ssm_beta` (n_v_heads), `ssm_alpha` (n_v_heads) |
//! | `hc_attn_down_inject` | `hc_attn_down` (hc low rank), `hc_attn_inject` (hc count) |
//! | `hc_ffn_down_inject` | `hc_ffn_down` (hc low rank), `hc_ffn_inject` (hc count) |
//!
//! The merge is a plain `torch.cat([a, b], dim=0)` applied AFTER each half's
//! own V-head reorder, and llama.cpp's graph reads the halves back as row
//! views with the same scaling as the separate weights
//! (`src/models/qwen4exp.cpp`, `build_hc_mix` and `build_qkvz`). A GGUF
//! quantization block never crosses a row, so each half is an exact byte
//! sub-range of the merged tensor. This module rewrites the header so the
//! halves appear under the names the Flash-Next GGUFs used, and every later
//! stage (name map, transcode, V-head conventions, manifest) runs unchanged.
//!
//! `Qwen4-35B-A3B` (unsloth, 2026-12-03) is the first published file in this
//! form; the Flash-Next GGUF this walk was built on ships the halves.
//!
//! Dense `qwen35` files converted since then carry the first two pairs (it has
//! no hyper-connections). Row order and V-head order were read off real bytes,
//! `SimeronAI/Marlin-4B`'s Q4_K_M against its own BF16 safetensors: every row
//! of layer 0's four halves matches the expected source row at cosine 0.996 or
//! better. `qwen35moe` is left out until a published file shows the same.

use std::borrow::Cow;

use crate::gguf_header::{ggml_type_block, GgufHeader, GgufTensorInfo};

use super::GgufRepackError;

/// Row counts of the two halves for each merged suffix, from the header.
struct Widths {
    qkv: u64,
    gate: u64,
    v_heads: u64,
    /// `(low rank, count)`, `qwen4exp` only.
    hyper_connection: Option<(u64, u64)>,
}

fn meta_u64(header: &GgufHeader, key: &str) -> Result<u64, GgufRepackError> {
    header
        .metadata
        .get(key)
        .and_then(|v| v.as_u64())
        .filter(|&v| v > 0)
        .ok_or_else(|| GgufRepackError::ShapeMismatch {
            tensor: key.to_string(),
            detail: "merged-weight split needs this metadata as a positive integer".to_string(),
        })
}

fn widths(header: &GgufHeader, arch: &str) -> Result<Widths, GgufRepackError> {
    let meta = |key: &str| meta_u64(header, &format!("{arch}.{key}"));
    let state = meta("ssm.state_size")?;
    let groups = meta("ssm.group_count")?;
    let v_heads = meta("ssm.time_step_rank")?;
    // llama.cpp's own derivation: head_k_dim == head_v_dim == ssm_d_state.
    let key_dim = state * groups;
    let value_dim = state * v_heads;
    Ok(Widths {
        qkv: 2 * key_dim + value_dim,
        gate: value_dim,
        v_heads,
        hyper_connection: if arch == "qwen4exp" {
            Some((
                meta("hyper_connection.low_rank")?,
                meta("hyper_connection.count")?,
            ))
        } else {
            None
        },
    })
}

/// `(merged suffix, first half, second half, rows of each)`.
fn split_table(w: &Widths) -> Vec<(&'static str, &'static str, &'static str, u64, u64)> {
    let mut table = vec![
        (
            "attn_qkv_gate.weight",
            "attn_qkv.weight",
            "attn_gate.weight",
            w.qkv,
            w.gate,
        ),
        (
            "ssm_beta_alpha.weight",
            "ssm_beta.weight",
            "ssm_alpha.weight",
            w.v_heads,
            w.v_heads,
        ),
    ];
    if let Some((lowrank, count)) = w.hyper_connection {
        table.push((
            "hc_attn_down_inject.weight",
            "hc_attn_down.weight",
            "hc_attn_inject.weight",
            lowrank,
            count,
        ));
        table.push((
            "hc_ffn_down_inject.weight",
            "hc_ffn_down.weight",
            "hc_ffn_inject.weight",
            lowrank,
            count,
        ));
    }
    table
}

/// The header with every `qwen4exp` or `qwen35` merged weight replaced by its
/// halves.
/// Any other architecture, or a file with no merged weight, is returned as
/// is.
pub(crate) fn split_merged_weights(
    header: &GgufHeader,
) -> Result<Cow<'_, GgufHeader>, GgufRepackError> {
    let arch = match header.architecture() {
        Some(arch @ ("qwen4exp" | "qwen35")) => arch,
        _ => return Ok(Cow::Borrowed(header)),
    };
    let merged_suffixes = [
        "attn_qkv_gate.weight",
        "ssm_beta_alpha.weight",
        "hc_attn_down_inject.weight",
        "hc_ffn_down_inject.weight",
    ];
    let has_merged = header
        .tensors
        .keys()
        .any(|name| name.starts_with("blk.") && merged_suffixes.iter().any(|s| name.ends_with(s)));
    if !has_merged {
        return Ok(Cow::Borrowed(header));
    }

    let w = widths(header, arch)?;
    let table = split_table(&w);
    let mut out = header.clone();
    for (name, info) in &header.tensors {
        let Some(rest) = name.strip_prefix("blk.") else {
            continue;
        };
        let Some((block, suffix)) = rest.split_once('.') else {
            continue;
        };
        let Some(&(_, first, second, rows_a, rows_b)) =
            table.iter().find(|(merged, ..)| *merged == suffix)
        else {
            continue;
        };
        let bad = |detail: String| GgufRepackError::ShapeMismatch {
            tensor: name.clone(),
            detail,
        };
        if info.dims.len() != 2 || info.dims[1] != rows_a + rows_b {
            return Err(bad(format!(
                "merged weight dims {:?}; expected [_, {rows_a} + {rows_b}]",
                info.dims
            )));
        }
        let (block_elems, block_bytes) = ggml_type_block(info.ggml_type)
            .ok_or_else(|| bad(format!("unsupported ggml type {}", info.ggml_type)))?;
        if info.dims[0] % block_elems != 0 {
            return Err(bad(format!(
                "row width {} is not a whole number of {block_elems}-element blocks",
                info.dims[0]
            )));
        }
        let row_bytes = info.dims[0] / block_elems * block_bytes;
        let size = info
            .byte_size(name)
            .map_err(|e| bad(format!("byte size: {e:?}")))?;
        if row_bytes * (rows_a + rows_b) != size {
            return Err(bad(format!(
                "{size} bytes is not {} rows of {row_bytes}",
                rows_a + rows_b
            )));
        }
        let half_a = format!("blk.{block}.{first}");
        let half_b = format!("blk.{block}.{second}");
        for half in [&half_a, &half_b] {
            // Both forms at once would make the walk pick one silently.
            if header.tensors.contains_key(half) {
                return Err(bad(format!("{half} is also present as a separate tensor")));
            }
        }
        out.tensors.remove(name);
        out.tensors.insert(
            half_a,
            GgufTensorInfo {
                ggml_type: info.ggml_type,
                dims: vec![info.dims[0], rows_a],
                offset: info.offset,
            },
        );
        out.tensors.insert(
            half_b,
            GgufTensorInfo {
                ggml_type: info.ggml_type,
                dims: vec![info.dims[0], rows_b],
                offset: info.offset + rows_a * row_bytes,
            },
        );
    }
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::gguf_header::GgufValue;

    const Q8_0: u32 = 8;
    // Q8_0: 32 elements in 34 bytes.
    const Q8_ROW_2048: u64 = 2048 / 32 * 34;

    fn header(tensors: &[(&str, &[u64], u64)]) -> GgufHeader {
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "general.architecture".into(),
            GgufValue::String("qwen4exp".into()),
        );
        for (k, v) in [
            ("ssm.state_size", 128u64),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("hyper_connection.low_rank", 256),
            ("hyper_connection.count", 4),
        ] {
            metadata.insert(format!("qwen4exp.{k}"), GgufValue::U64(v));
        }
        GgufHeader {
            version: 3,
            metadata,
            tensors: tensors
                .iter()
                .map(|&(n, dims, offset)| {
                    (
                        n.to_string(),
                        GgufTensorInfo {
                            ggml_type: Q8_0,
                            dims: dims.to_vec(),
                            offset,
                        },
                    )
                })
                .collect(),
            alignment: 32,
            data_region_start: 0,
        }
    }

    /// The Qwen4-35B-A3B shapes: [2048, 12288] and [2048, 64] on a GDN layer,
    /// [8192, 260] for both hyper-connection pairs.
    #[test]
    fn the_35b_merged_weights_split_into_exact_row_ranges() {
        let h = header(&[
            ("blk.0.attn_qkv_gate.weight", &[2048, 12_288], 1000),
            ("blk.0.ssm_beta_alpha.weight", &[2048, 64], 50_000_000),
            ("blk.0.hc_attn_down_inject.weight", &[8192, 260], 60_000_000),
            ("blk.0.hc_ffn_down_inject.weight", &[8192, 260], 70_000_000),
            ("blk.0.ssm_out.weight", &[4096, 2048], 80_000_000),
        ]);
        let out = split_merged_weights(&h).expect("splits");
        let t = |n: &str| out.tensors.get(n).unwrap_or_else(|| panic!("{n} missing"));

        assert!(!out.tensors.contains_key("blk.0.attn_qkv_gate.weight"));
        assert_eq!(t("blk.0.attn_qkv.weight").dims, vec![2048, 8192]);
        assert_eq!(t("blk.0.attn_qkv.weight").offset, 1000);
        assert_eq!(t("blk.0.attn_gate.weight").dims, vec![2048, 4096]);
        assert_eq!(
            t("blk.0.attn_gate.weight").offset,
            1000 + 8192 * Q8_ROW_2048
        );

        assert_eq!(t("blk.0.ssm_beta.weight").dims, vec![2048, 32]);
        assert_eq!(t("blk.0.ssm_alpha.weight").dims, vec![2048, 32]);
        assert_eq!(
            t("blk.0.ssm_alpha.weight").offset,
            50_000_000 + 32 * Q8_ROW_2048
        );

        let q8_row_8192 = 8192 / 32 * 34;
        assert_eq!(t("blk.0.hc_attn_down.weight").dims, vec![8192, 256]);
        assert_eq!(t("blk.0.hc_attn_inject.weight").dims, vec![8192, 4]);
        assert_eq!(
            t("blk.0.hc_attn_inject.weight").offset,
            60_000_000 + 256 * q8_row_8192
        );
        assert_eq!(t("blk.0.hc_ffn_down.weight").offset, 70_000_000);
        assert_eq!(t("blk.0.hc_ffn_inject.weight").dims, vec![8192, 4]);

        // Untouched tensors pass through.
        assert_eq!(t("blk.0.ssm_out.weight").offset, 80_000_000);
        // Halves tile the parent exactly: no byte lost or shared.
        let parent_end = 1000 + 12_288 * Q8_ROW_2048;
        let gate = t("blk.0.attn_gate.weight");
        assert_eq!(gate.offset + 4096 * Q8_ROW_2048, parent_end);
    }

    #[test]
    fn a_file_without_merged_weights_is_borrowed_unchanged() {
        let h = header(&[("blk.0.attn_qkv.weight", &[2048, 8192], 0)]);
        assert!(matches!(
            split_merged_weights(&h).expect("ok"),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn a_wrong_row_count_or_a_duplicate_half_is_refused() {
        let h = header(&[("blk.0.attn_qkv_gate.weight", &[2048, 12_000], 0)]);
        let err = split_merged_weights(&h).expect_err("wrong rows");
        assert!(err.to_string().contains("attn_qkv_gate"), "{err}");

        let h = header(&[
            ("blk.0.ssm_beta_alpha.weight", &[2048, 64], 0),
            ("blk.0.ssm_beta.weight", &[2048, 32], 9_000_000),
        ]);
        let err = split_merged_weights(&h).expect_err("duplicate half");
        assert!(err.to_string().contains("ssm_beta.weight"), "{err}");
    }

    /// Marlin-4B's shapes. No `hyper_connection.*` metadata, which `qwen35`
    /// does not publish and the split must not ask for.
    #[test]
    fn dense_qwen35_splits_its_two_pairs_without_hyper_connection_metadata() {
        let mut h = header(&[
            ("blk.0.attn_qkv_gate.weight", &[2560, 12_288], 1000),
            ("blk.0.ssm_beta_alpha.weight", &[2560, 64], 50_000_000),
        ]);
        h.metadata = BTreeMap::from([
            (
                "general.architecture".into(),
                GgufValue::String("qwen35".into()),
            ),
            ("qwen35.ssm.state_size".into(), GgufValue::U32(128)),
            ("qwen35.ssm.group_count".into(), GgufValue::U32(16)),
            ("qwen35.ssm.time_step_rank".into(), GgufValue::U32(32)),
        ]);
        let out = split_merged_weights(&h).expect("splits");
        let row = 2560 / 32 * 34;
        let got: Vec<_> = out
            .tensors
            .iter()
            .map(|(n, t)| (n.as_str(), t.dims.clone(), t.offset))
            .collect();
        assert_eq!(
            got,
            vec![
                (
                    "blk.0.attn_gate.weight",
                    vec![2560, 4096],
                    1000 + 8192 * row
                ),
                ("blk.0.attn_qkv.weight", vec![2560, 8192], 1000),
                (
                    "blk.0.ssm_alpha.weight",
                    vec![2560, 32],
                    50_000_000 + 32 * row
                ),
                ("blk.0.ssm_beta.weight", vec![2560, 32], 50_000_000),
            ]
        );
    }

    #[test]
    fn other_architectures_are_never_rewritten() {
        let mut h = header(&[("blk.0.attn_qkv_gate.weight", &[2048, 12_288], 0)]);
        h.metadata.insert(
            "general.architecture".into(),
            GgufValue::String("qwen35moe".into()),
        );
        assert!(matches!(
            split_merged_weights(&h).expect("ok"),
            Cow::Borrowed(_)
        ));
    }
}
