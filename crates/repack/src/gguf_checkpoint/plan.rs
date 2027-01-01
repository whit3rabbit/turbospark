//! GGUF tensor classification, expert stride calculation, and layer planning.

use std::collections::BTreeMap;

use model_io::{ArchConfig, ModelFamily};

use super::types::{ggml_scheme_name, read_tensor, GgufRepackError, FUSED_GATE_FIRST};
use crate::gguf_header::GgufHeader;
use crate::gguf_names::{
    map_gguf_name, map_qwen4_exp_mtp_nextn, map_qwen_gdn_dense_mtp_head, GgufMapping,
    QWEN4EXP_MTP_HEAD_SUFFIXES, QWEN_GDN_DENSE_MTP_HEAD_TENSORS,
};
use crate::gturbo_writer::{ExpertBlob, LayerBlobs, SubTensor};
use crate::ranged_download::RangeSource;

/// One routed-expert source tensor, resolved but not yet read.
pub struct RoutedSource<'a> {
    /// GGUF tensor name.
    pub name: &'a str,
    /// Roles this tensor supplies, in blob order. Two for a fused gate/up.
    pub roles: Vec<&'static str>,
}

pub struct Plan<'a> {
    pub resident: Vec<&'a str>,
    /// Qwen4Exp's large IQ4_NL PLE table, streamed into its own row store.
    pub ngram: Option<&'a str>,
    /// layer -> role-bearing source tensors.
    pub routed: BTreeMap<usize, Vec<RoutedSource<'a>>>,
    pub ignored: Vec<String>,
    /// `rope_freqs.weight`, read by value before any write: `lfm3`'s
    /// zero-tail encoding (`rope_freqs::verify_plan`) or `llama`'s per-pair
    /// divisors (`rope_freqs::llama_factors`).
    pub rope_freqs: Option<&'a str>,
    /// Muse Glimmer's synthesized `attn_q_norm` / `attn_k_norm` tensors
    /// (`(name, is_q)`), verified by value before any write
    /// (`muse_qk_norms::verify_plan`).
    pub muse_qk_norms: Vec<(&'a str, bool)>,
    /// The `qwen4exp` multi-token-prediction head's routed experts (block
    /// `num_layers`), kept OUT of `routed` so the trunk's model-wide stride,
    /// blob positions and `layout.json` `layers` stay exactly what a headless
    /// install writes. Empty unless the head was ingested whole.
    pub mtp_routed: Vec<RoutedSource<'a>>,
}

/// The block index of a `blk.<n>.` tensor that sits ABOVE the trunk, or
/// `None` for anything the trunk owns.
///
/// `arch_from_gguf` subtracts `nextn_predict_layers` from `block_count`,
/// because this port's `num_layers` is the trunk alone and llama.cpp writes
/// a multi-token-prediction head as one more `blk.` block. That subtraction
/// has to reach the WALK too: without it the head's tensors map through the
/// trunk table into a phantom `layers.<num_layers>` group (silently, on a
/// dense file) or hit `Unmapped` on a head-only suffix and abort a multi-GB
/// stream naming the tensor rather than the head.
///
/// A file declaring no head has `num_layers == block_count`, so this is
/// `None` for every tensor of every GGUF this port installed before the key
/// was read.
pub(super) fn head_block_index(name: &str, num_layers: usize) -> Option<usize> {
    let (idx, _) = name.strip_prefix("blk.")?.split_once('.')?;
    let layer: usize = idx.parse().ok()?;
    (layer >= num_layers).then_some(layer)
}

pub fn classify<'a>(
    header: &'a GgufHeader,
    family: ModelFamily,
    num_layers: usize,
) -> Result<Plan<'a>, GgufRepackError> {
    let mut plan = Plan {
        resident: Vec::new(),
        ngram: None,
        routed: BTreeMap::new(),
        ignored: Vec::new(),
        rope_freqs: None,
        muse_qk_norms: Vec::new(),
        mtp_routed: Vec::new(),
    };
    // The dense `qwen35` head's one block, collected and decided as a WHOLE
    // after the loop: ingested only if every tensor maps and none is missing,
    // otherwise ignored exactly as before this was read. A partial head
    // would open and fail at `MtpState::build`; ignoring it keeps a file
    // that installed before installing the same way.
    let mut head: Vec<&'a str> = Vec::new();
    // The `qwen4exp` head block, decided whole after the loop the same way.
    let mut qwen4_head: Vec<&'a str> = Vec::new();
    for name in header.tensors.keys() {
        if family == ModelFamily::Qwen4Exp && name == "per_layer_token_embd.weight" {
            if plan.ngram.replace(name.as_str()).is_some() {
                return Err(GgufRepackError::ShapeMismatch {
                    tensor: name.to_string(),
                    detail: "multiple PLE tables are not supported".to_string(),
                });
            }
            continue;
        }
        if let Some(layer) = head_block_index(name, num_layers) {
            if family == ModelFamily::QwenGdnDense && layer == num_layers {
                head.push(name.as_str());
                continue;
            }
            if family == ModelFamily::Qwen4Exp && layer == num_layers {
                qwen4_head.push(name.as_str());
                continue;
            }
            plan.ignored.push(format!(
                "{name} (block {layer} is above the {num_layers}-block trunk: a \
                 multi-token-prediction head this port does not ingest from a GGUF)"
            ));
            continue;
        }
        let mapping = map_gguf_name(name, family)?;
        if family == ModelFamily::NemotronH {
            let ggml_type = header.tensors[name].ggml_type;
            if let Some(detail) = super::transcode::nemotron_h_type_refusal(&mapping, ggml_type) {
                return Err(GgufRepackError::ShapeMismatch {
                    tensor: name.to_string(),
                    detail,
                });
            }
        }
        match mapping {
            GgufMapping::Resident(canonical) => {
                if family == ModelFamily::MiniMaxM2
                    && (canonical.ends_with(".mlp.gate.weight")
                        || canonical.ends_with(".mlp.e_score_correction_bias"))
                    && header.tensors[name].ggml_type != 0
                {
                    return Err(GgufRepackError::ShapeMismatch {
                        tensor: name.to_string(),
                        detail: "MiniMax router and correction bias must be F32".into(),
                    });
                }
                plan.resident.push(name.as_str());
            }
            GgufMapping::Routed { layer, role } => {
                plan.routed.entry(layer).or_default().push(RoutedSource {
                    name,
                    roles: vec![role],
                });
            }
            GgufMapping::RoutedFusedGateUp { layer } => {
                let roles = if FUSED_GATE_FIRST {
                    vec!["gate", "up"]
                } else {
                    vec!["up", "gate"]
                };
                plan.routed
                    .entry(layer)
                    .or_default()
                    .push(RoutedSource { name, roles });
            }
            GgufMapping::Ignored { reason } => {
                plan.ignored.push(format!("{name} ({reason})"));
            }
            GgufMapping::MuseQkNorm { is_q } => {
                plan.muse_qk_norms.push((name.as_str(), is_q));
                plan.ignored.push(format!(
                    "{name} (synthesized by the converter; the flow keeps the q scale and the \
                     identity k norm as constants once the values are verified)"
                ));
            }
            GgufMapping::LlamaRopeFreqFactors => {
                plan.rope_freqs = Some(name.as_str());
                plan.ignored.push(format!(
                    "{name} (Llama 3.x per-pair rope divisors, carried as \
                     arch.ropeFreqFactors once its values are verified)"
                ));
            }
            GgufMapping::ZeroTailRopeFreqs => {
                plan.rope_freqs = Some(name.as_str());
                plan.ignored.push(format!(
                    "{name} (zero-tail partial rotary, carried as partial_rotary_factor \
                     once its values are verified)"
                ));
            }
        }
    }
    // Each bias sits immediately after the projection it belongs to, which is
    // the order `gemma4_checkpoint/orchestrate.rs` already documents for the
    // affine layout (`gate, gate_scales, gate_biases, up, ...`). Nothing
    // ADDRESSES a sub-tensor by position -- `moe_offsets_from_layout` resolves
    // every one by role through `layout.json` -- so this buys byte
    // reproducibility and readability rather than correctness. Leaving the
    // three M5 roles off the list would have sorted them all to the end in
    // whatever order the header happened to list them.
    const ORDER: [&str; 6] = [
        "gate",
        "gate_biases",
        "up",
        "up_biases",
        "down",
        "down_biases",
    ];
    if !head.is_empty() {
        // `blk.<n>.<suffix>`: the suffix is everything after the second dot.
        let suffix = |n: &str| n.splitn(3, '.').nth(2).map(str::to_string);
        // A set, so a file repeating a mapped name cannot count twice.
        let mapped: std::collections::BTreeSet<String> = head
            .iter()
            .filter_map(|n| suffix(n).and_then(|s| map_qwen_gdn_dense_mtp_head(&s)))
            .collect();
        let total = head.len();
        if mapped.len() == total && total == QWEN_GDN_DENSE_MTP_HEAD_TENSORS {
            plan.resident.extend(head);
        } else {
            for name in head {
                plan.ignored.push(format!(
                    "{name} (block {num_layers} is a multi-token-prediction head of {total} \
                     tensors, {} of them recognized, where this port maps exactly \
                     {QWEN_GDN_DENSE_MTP_HEAD_TENSORS}; the head is skipped and the trunk \
                     installs alone)",
                    mapped.len()
                ));
            }
        }
    }
    if !qwen4_head.is_empty() {
        classify_qwen4_head(&mut plan, qwen4_head, num_layers)?;
    }
    let rank = |r: &str| ORDER.iter().position(|o| *o == r).unwrap_or(ORDER.len());
    for sources in plan.routed.values_mut() {
        sources.sort_by_key(|s| rank(s.roles[0]));
    }
    plan.mtp_routed.sort_by_key(|s| rank(s.roles[0]));
    plan.resident.sort_unstable();
    Ok(plan)
}

/// Decide a `qwen4exp` head block (`blk.<num_layers>.`) as a whole: ingested
/// only when its suffixes are exactly [`QWEN4EXP_MTP_HEAD_SUFFIXES`], with
/// the `nextn.*` adapters as `mtp.*` residents, the layer tensors as trunk
/// residents of layer `num_layers`, and the three routed tensors in
/// `plan.mtp_routed`. Otherwise every tensor is ignored with a reason and
/// the trunk installs exactly as it did before the head was read.
fn classify_qwen4_head<'a>(
    plan: &mut Plan<'a>,
    head: Vec<&'a str>,
    num_layers: usize,
) -> Result<(), GgufRepackError> {
    let suffix = |n: &'a str| n.splitn(3, '.').nth(2).unwrap_or("");
    let found: std::collections::BTreeSet<&str> = head.iter().map(|n| suffix(n)).collect();
    let expected: std::collections::BTreeSet<&str> =
        QWEN4EXP_MTP_HEAD_SUFFIXES.iter().copied().collect();
    if found != expected || head.len() != expected.len() {
        let missing = expected.difference(&found).count();
        let unknown = found.difference(&expected).count();
        for name in head {
            plan.ignored.push(format!(
                "{name} (block {num_layers} is a qwen4exp multi-token-prediction head of {} \
                 tensors, {missing} expected ones missing and {unknown} unrecognized; the head \
                 is skipped and the trunk installs alone)",
                found.len()
            ));
        }
        return Ok(());
    }
    for name in head {
        let s = suffix(name);
        if map_qwen4_exp_mtp_nextn(s).is_some() {
            plan.resident.push(name);
            continue;
        }
        match map_gguf_name(name, ModelFamily::Qwen4Exp)? {
            GgufMapping::Resident(_) => plan.resident.push(name),
            GgufMapping::Routed { role, .. } => plan.mtp_routed.push(RoutedSource {
                name,
                roles: vec![role],
            }),
            other => {
                return Err(GgufRepackError::ShapeMismatch {
                    tensor: name.to_string(),
                    detail: format!("unexpected qwen4exp head mapping {other:?}"),
                })
            }
        }
    }
    Ok(())
}

/// Validate one routed source against the dimensions the kernels will use and
/// return its dims with the trailing expert dimension removed.
///
/// Rank 2 is accepted only for the three gpt-oss bias roles. Weight roles are
/// matrices and must exactly match the architecture; otherwise the runtime's
/// architecture-sized Metal dispatch could read beyond the packed slot.
fn routed_body_dims<'a>(
    info: &'a crate::gguf_header::GgufTensorInfo,
    source: &RoutedSource<'_>,
    arch: &ArchConfig,
) -> Result<&'a [u64], GgufRepackError> {
    let shape_mismatch = |detail: String| GgufRepackError::ShapeMismatch {
        tensor: source.name.to_string(),
        detail,
    };
    let hidden = u64::try_from(arch.hidden_size)
        .map_err(|_| shape_mismatch("architecture hidden size is negative".into()))?;
    let intermediate = u64::try_from(arch.moe_intermediate_size)
        .map_err(|_| shape_mismatch("architecture expert width is negative".into()))?;
    let experts = u64::try_from(arch.num_experts)
        .map_err(|_| shape_mismatch("architecture expert count is negative".into()))?;

    let expected = match source.roles.as_slice() {
        ["gate"] | ["up"] => vec![hidden, intermediate, experts],
        ["down"] => vec![intermediate, hidden, experts],
        ["gate", "up"] | ["up", "gate"] => vec![
            hidden,
            intermediate
                .checked_mul(2)
                .ok_or_else(|| shape_mismatch("fused expert width overflow".into()))?,
            experts,
        ],
        ["gate_biases"] | ["up_biases"] => vec![intermediate, experts],
        ["down_biases"] => vec![hidden, experts],
        roles => {
            return Err(shape_mismatch(format!(
                "unsupported routed role set {roles:?}"
            )))
        }
    };
    if info.dims != expected {
        return Err(GgufRepackError::ShapeMismatch {
            tensor: source.name.to_string(),
            detail: format!("expected routed shape {expected:?}, got {:?}", info.dims),
        });
    }
    if info.dims.len() == 2 && info.ggml_type != 0 {
        return Err(shape_mismatch(format!(
            "routed bias must be F32, got {}",
            ggml_scheme_name(info.ggml_type)
        )));
    }
    Ok(&info.dims[..info.dims.len() - 1])
}

/// Per-expert byte size of one routed source tensor, plus the number of
/// experts it carries. The expert index is GGUF's SLOWEST-varying dimension
/// (last, as stored), so each expert's bytes are one contiguous range.
pub fn per_expert_bytes(
    header: &GgufHeader,
    source: &RoutedSource<'_>,
    arch: &ArchConfig,
) -> Result<u64, GgufRepackError> {
    let name = source.name;
    let info = header
        .tensors
        .get(name)
        .ok_or_else(|| GgufRepackError::MissingTensor {
            name: name.to_string(),
        })?;
    routed_body_dims(info, source, arch)?;
    let total = info.byte_size(name)?;
    let num_experts = arch.num_experts as u64;
    if total % num_experts != 0 {
        return Err(GgufRepackError::ShapeMismatch {
            tensor: name.to_string(),
            detail: format!("{total} bytes is not divisible by {num_experts} experts"),
        });
    }
    Ok(total / num_experts)
}

/// The one model-wide expert stride, from the header alone, so a streaming
/// writer knows it before any expert byte is read.
pub fn expert_stride(
    header: &GgufHeader,
    arch: &ArchConfig,
    plan: &Plan<'_>,
) -> Result<u64, GgufRepackError> {
    if plan.routed.is_empty() {
        return Ok(0);
    }
    let mut max_blob = 0u64;
    for sources in plan.routed.values() {
        max_blob = max_blob.max(per_expert_blob_bytes(header, sources, arch)?);
    }
    page_align(max_blob)
}

/// Refusal for a header-derived byte count past u64. Release builds carry no
/// overflow checks, so an unchecked sum would wrap to a small, wrong stride.
fn size_overflow() -> GgufRepackError {
    GgufRepackError::ShapeMismatch {
        tensor: "routed experts".into(),
        detail: "byte count overflow".into(),
    }
}

/// Checked sum of one layer's per-expert bytes across its routed sources.
fn per_expert_blob_bytes(
    header: &GgufHeader,
    sources: &[RoutedSource<'_>],
    arch: &ArchConfig,
) -> Result<u64, GgufRepackError> {
    sources.iter().try_fold(0u64, |acc, s| {
        acc.checked_add(per_expert_bytes(header, s, arch)?)
            .ok_or_else(size_overflow)
    })
}

fn page_align(bytes: u64) -> Result<u64, GgufRepackError> {
    bytes
        .checked_next_multiple_of(crate::GTURBO_PAGE_BYTES)
        .ok_or_else(size_overflow)
}

/// Build one layer's per-expert blobs. Returns the blobs and the per-expert
/// bytes used (the caller pads to the model-wide stride).
pub fn plan_one_layer(
    header: &GgufHeader,
    source: &dyn RangeSource,
    arch: &ArchConfig,
    plan: &Plan<'_>,
    layer: usize,
) -> Result<(LayerBlobs, u64), GgufRepackError> {
    plan_one_layer_inner(header, Some(source), arch, plan, layer)
}

/// The same layer plan with NO network read: every sub-tensor gets a
/// correctly-SIZED run of zeros instead of its real bytes.
///
/// This exists for resume (ROADMAP Phase M2). A layer file already on disk
/// at its expected size does not need re-fetching, but the walk still has to
/// produce that layer's `layout.json` entry -- offsets, strides, dtypes and
/// shapes -- and every one of those is a function of the HEADER rather than
/// of the bytes. Zero-filling is what lets the entry be built by the same
/// `build_layer_file` the real path uses, so the two cannot disagree about a
/// layout; the zeros are allocated and dropped without ever being written.
pub fn plan_one_layer_shape(
    header: &GgufHeader,
    arch: &ArchConfig,
    plan: &Plan<'_>,
    layer: usize,
) -> Result<(LayerBlobs, u64), GgufRepackError> {
    plan_one_layer_inner(header, None, arch, plan, layer)
}

/// Bytes one layer's expert FILE occupies, from the header alone.
///
/// Needed BEFORE deciding whether to fetch a layer, so the decision cannot
/// depend on the fetch. Mirrors `build_layer_file`'s stride arithmetic; the
/// two are held together by the resume path asserting the size it predicted
/// against the size the writer produces.
pub fn layer_file_bytes(
    header: &GgufHeader,
    arch: &ArchConfig,
    plan: &Plan<'_>,
    layer: usize,
    max_stride: u64,
) -> Result<u64, GgufRepackError> {
    let experts = arch.num_experts as u64;
    let sources = plan
        .routed
        .get(&layer)
        .ok_or_else(|| GgufRepackError::MissingTensor {
            name: format!("layer {layer} routed experts"),
        })?;
    let used = per_expert_blob_bytes(header, sources, arch)?;
    let stride = page_align(used)?.min(max_stride);
    stride.checked_mul(experts).ok_or_else(size_overflow)
}

fn plan_one_layer_inner(
    header: &GgufHeader,
    source: Option<&dyn RangeSource>,
    arch: &ArchConfig,
    plan: &Plan<'_>,
    layer: usize,
) -> Result<(LayerBlobs, u64), GgufRepackError> {
    let sources = plan
        .routed
        .get(&layer)
        .ok_or_else(|| GgufRepackError::MissingTensor {
            name: format!("layer {layer} routed experts"),
        })?;
    blobs_from_sources(header, source, arch, sources, layer)
}

/// The `qwen4exp` head's expert blobs (`plan.mtp_routed`), tagged with
/// `layer` (the head's block index, `num_layers`), plus its OWN page-aligned
/// stride. The stride is not clamped to the trunk's: the head's experts can
/// be a wider type (Q8_0 on a Q4_K trunk) and live in their own layout entry.
/// `None` when the plan ingested no head.
pub fn plan_mtp_layer(
    header: &GgufHeader,
    source: &dyn RangeSource,
    arch: &ArchConfig,
    plan: &Plan<'_>,
    layer: usize,
) -> Result<Option<(LayerBlobs, u64)>, GgufRepackError> {
    let Some(stride) = mtp_layer_stride(header, arch, plan)? else {
        return Ok(None);
    };
    let (blobs, _) = blobs_from_sources(header, Some(source), arch, &plan.mtp_routed, layer)?;
    Ok(Some((blobs, stride)))
}

/// The stride [`plan_mtp_layer`] writes the head's experts at, from the
/// header alone. `None` when the plan has no head experts.
pub fn mtp_layer_stride(
    header: &GgufHeader,
    arch: &ArchConfig,
    plan: &Plan<'_>,
) -> Result<Option<u64>, GgufRepackError> {
    if plan.mtp_routed.is_empty() {
        return Ok(None);
    }
    let used = per_expert_blob_bytes(header, &plan.mtp_routed, arch)?;
    Ok(Some(page_align(used)?))
}

fn blobs_from_sources(
    header: &GgufHeader,
    source: Option<&dyn RangeSource>,
    arch: &ArchConfig,
    sources: &[RoutedSource<'_>],
    layer: usize,
) -> Result<(LayerBlobs, u64), GgufRepackError> {
    let experts = arch.num_experts as usize;

    let mut blobs: Vec<ExpertBlob> = (0..experts)
        .map(|e| ExpertBlob {
            expert: e,
            sub_tensors: Vec::new(),
        })
        .collect();
    let mut used = 0u64;

    let prefetched = source.map(crate::ranged_download::PrefetchedRangeSource::new);
    if let Some(prefetched) = &prefetched {
        let mut ranges = Vec::with_capacity(sources.len());
        for s in sources {
            let range =
                header
                    .absolute_range(s.name)
                    .ok_or_else(|| GgufRepackError::MissingTensor {
                        name: s.name.to_string(),
                    })??;
            ranges.push(range);
        }
        prefetched.prefetch(&ranges)?;
    }

    for s in sources {
        let info = &header.tensors[s.name];
        let per = per_expert_bytes(header, s, arch)? as usize;
        let bytes = match &prefetched {
            Some(prefetched) => read_tensor(header, prefetched, s.name)?,
            None => vec![0u8; per * experts],
        };
        if bytes.len() != per * experts {
            return Err(GgufRepackError::ShapeMismatch {
                tensor: s.name.to_string(),
                detail: format!("read {} bytes, expected {}", bytes.len(), per * experts),
            });
        }

        let parts = s.roles.len();
        if per % parts != 0 {
            return Err(GgufRepackError::ShapeMismatch {
                tensor: s.name.to_string(),
                detail: format!("{per} bytes per expert does not split into {parts} roles"),
            });
        }
        let part_bytes = per / parts;
        // The OUTPUT dim is the slowest-varying one of the per-expert body,
        // which is `dims[1]` for a rank-3 weight and `dims[0]` for a rank-2
        // bias. Indexing `dims[1]` unconditionally read the EXPERT COUNT on a
        // bias, which is a plausible number and would have produced a
        // correctly-sized blob with a nonsense recorded shape.
        let body = routed_body_dims(info, s, arch)?;
        let out_total = body[body.len() - 1];
        if out_total % parts as u64 != 0 {
            return Err(GgufRepackError::ShapeMismatch {
                tensor: s.name.to_string(),
                detail: format!("output dim {out_total} does not split into {parts} roles"),
            });
        }
        // Logical shape, i.e. GGUF's reversed: `[out, in]` for a weight and
        // `[out]` for a bias. Only Gemma's fused gate/up ever has `parts > 1`
        // and it is rank 3, so the division always lands on the output dim.
        let mut part_shape = vec![out_total / parts as u64];
        part_shape.extend(body[..body.len() - 1].iter().rev().copied());
        let dtype = ggml_scheme_name(info.ggml_type).to_lowercase();

        for (e, blob) in blobs.iter_mut().enumerate() {
            let expert = &bytes[e * per..(e + 1) * per];
            for (p, role) in s.roles.iter().enumerate() {
                blob.sub_tensors.push(SubTensor {
                    role: (*role).to_string(),
                    bytes: expert[p * part_bytes..(p + 1) * part_bytes].to_vec(),
                    dtype: dtype.clone(),
                    shape: part_shape.clone(),
                });
            }
        }
        used += per as u64;
    }

    Ok((
        LayerBlobs {
            layer,
            experts: blobs,
        },
        used,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_header::GgufTensorInfo;

    /// A header-only routed layer whose tensors each fit u64 on their own.
    /// The sizes come straight off an untrusted header, so a sum or a
    /// stride-times-experts product can still pass u64::MAX; release builds
    /// have no overflow checks and would wrap to a small, wrong stride.
    fn routed_layer(hidden: u64, inter: u64, experts: u64) -> (GgufHeader, ArchConfig) {
        let mut arch = crate::tiny_deepseek2_arch(16, 1);
        arch.hidden_size = hidden as i64;
        arch.moe_intermediate_size = inter as i64;
        arch.num_experts = experts as i64;
        let f16 = |dims: Vec<u64>| GgufTensorInfo {
            ggml_type: 1,
            dims,
            offset: 0,
        };
        let mut tensors = BTreeMap::new();
        tensors.insert("g".to_string(), f16(vec![hidden, inter, experts]));
        tensors.insert("u".to_string(), f16(vec![hidden, inter, experts]));
        tensors.insert("d".to_string(), f16(vec![inter, hidden, experts]));
        let header = GgufHeader {
            version: 3,
            metadata: BTreeMap::new(),
            tensors,
            alignment: 32,
            data_region_start: 0,
        };
        (header, arch)
    }

    fn plan_of(header: &GgufHeader) -> Plan<'_> {
        let src = |name: &str, role: &'static str| RoutedSource {
            name: header.tensors.get_key_value(name).unwrap().0.as_str(),
            roles: vec![role],
        };
        let mut routed = BTreeMap::new();
        routed.insert(0, vec![src("g", "gate"), src("u", "up"), src("d", "down")]);
        Plan {
            resident: Vec::new(),
            ngram: None,
            routed,
            ignored: Vec::new(),
            rope_freqs: None,
            muse_qk_norms: Vec::new(),
            mtp_routed: Vec::new(),
        }
    }

    fn is_overflow(r: Result<u64, GgufRepackError>) -> bool {
        matches!(r, Err(GgufRepackError::ShapeMismatch { ref detail, .. }) if detail.contains("overflow"))
    }

    #[test]
    fn per_expert_sum_overflow_is_refused() {
        // One expert, three 2^63-byte F16 tensors: each fits, the sum does not.
        let (header, arch) = routed_layer(1 << 31, 1 << 31, 1);
        let plan = plan_of(&header);
        assert!(is_overflow(expert_stride(&header, &arch, &plan)));
        assert!(is_overflow(layer_file_bytes(
            &header,
            &arch,
            &plan,
            0,
            u64::MAX
        )));
    }

    #[test]
    fn layer_file_product_overflow_is_refused() {
        // Four experts: the per-expert sum (3 * 2^61) fits, times four does not.
        let (header, arch) = routed_layer(1 << 30, 1 << 30, 4);
        let plan = plan_of(&header);
        let stride = expert_stride(&header, &arch, &plan).expect("per-expert sum fits");
        assert!(is_overflow(layer_file_bytes(
            &header, &arch, &plan, 0, stride
        )));
    }

    /// The fifteen `blk.<n>.` suffixes llama.cpp writes for a dense `qwen35`
    /// head (`conversion/qwen.py`, `_QwenMtpMixin`).
    const HEAD_SUFFIXES: [&str; 15] = [
        "nextn.eh_proj.weight",
        "nextn.enorm.weight",
        "nextn.hnorm.weight",
        "nextn.shared_head_norm.weight",
        "attn_norm.weight",
        "post_attention_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    ];

    /// A header with one trunk tensor on block 0 and the given suffixes on
    /// each head block in `head_blocks`. Shapes and types are irrelevant to
    /// `classify`.
    fn header_with_head(head_blocks: &[usize], suffixes: &[&str]) -> GgufHeader {
        let info = || GgufTensorInfo {
            ggml_type: 0,
            dims: vec![4],
            offset: 0,
        };
        let mut tensors = BTreeMap::new();
        tensors.insert("blk.0.attn_norm.weight".to_string(), info());
        for &b in head_blocks {
            for s in suffixes {
                tensors.insert(format!("blk.{b}.{s}"), info());
            }
        }
        GgufHeader {
            version: 3,
            metadata: BTreeMap::new(),
            tensors,
            alignment: 32,
            data_region_start: 0,
        }
    }

    #[test]
    fn a_complete_qwen35_dense_head_is_ingested_under_mtp_names() {
        let header = header_with_head(&[1], &HEAD_SUFFIXES);
        let plan = classify(&header, ModelFamily::QwenGdnDense, 1).unwrap();
        let head: Vec<_> = plan
            .resident
            .iter()
            .filter(|n| n.starts_with("blk.1."))
            .collect();
        assert_eq!(head.len(), 15, "{:?}", plan.ignored);
        assert!(plan.ignored.is_empty(), "{:?}", plan.ignored);
        let canonical: std::collections::BTreeSet<String> = head
            .iter()
            .map(|n| {
                match crate::gguf_names::map_gguf_name_with_head(n, ModelFamily::QwenGdnDense, 1)
                    .unwrap()
                {
                    GgufMapping::Resident(c) => c,
                    other => panic!("{n}: {other:?}"),
                }
            })
            .collect();
        assert!(
            canonical.iter().all(|c| c.starts_with("mtp.")),
            "{canonical:?}"
        );
        assert!(canonical.contains("mtp.fc.weight"));
        assert!(canonical.contains("mtp.layers.0.self_attn.q_proj.weight"));
        assert_eq!(canonical.len(), 15);
    }

    /// A head missing one tensor, or carrying one this port does not map, is
    /// skipped whole and the trunk installs as before.
    #[test]
    fn an_incomplete_or_unknown_head_is_ignored_whole() {
        let missing = header_with_head(&[1], &HEAD_SUFFIXES[..14]);
        let mut extra: Vec<&str> = HEAD_SUFFIXES.to_vec();
        extra.push("nextn.embed_tokens.weight");
        let extra = header_with_head(&[1], &extra);
        for header in [&missing, &extra] {
            let plan = classify(header, ModelFamily::QwenGdnDense, 1).unwrap();
            assert!(
                plan.resident.iter().all(|n| !n.starts_with("blk.1.")),
                "{:?}",
                plan.resident
            );
            assert_eq!(plan.ignored.len(), header.tensors.len() - 1);
        }
    }

    /// Only the first head block of the dense family is a candidate. A
    /// second block, and every other family's head, keep the old ignore.
    #[test]
    fn deeper_blocks_and_other_families_still_ignore_the_head() {
        let header = header_with_head(&[1, 2], &HEAD_SUFFIXES);
        let plan = classify(&header, ModelFamily::QwenGdnDense, 1).unwrap();
        assert_eq!(
            plan.resident
                .iter()
                .filter(|n| n.starts_with("blk.1."))
                .count(),
            15
        );
        assert!(plan.resident.iter().all(|n| !n.starts_with("blk.2.")));
        assert_eq!(plan.ignored.len(), 15);

        let header = header_with_head(&[1], &HEAD_SUFFIXES);
        let plan = classify(&header, ModelFamily::QwenGdnMoe, 1).unwrap();
        assert!(plan.resident.iter().all(|n| !n.starts_with("blk.1.")));
    }
}
