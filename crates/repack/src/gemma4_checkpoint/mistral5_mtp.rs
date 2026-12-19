//! `mistral_large5`'s multi-token-prediction head: one single-stream layer
//! under `language_model.mtp.` (NoPE attention with its own key indexer, then
//! a shortcut latent MoE with 512 experts of its own), fed by
//! `eagle_linear(concat[norm_e(embed), norm_h(hidden)])`.
//!
//! Unlike [`super::mtp`]'s head this one ships inside the trunk's repository
//! and already quantized, so its residents take the trunk's own reader. Its
//! experts become one more blob file at the position after the trunk's last,
//! listed under `mtpLayers` in `layout.json`; the trunk's files and layout
//! entries do not change.
//!
//! A head is whole or refused. Half of one would open and draft badly, which
//! reads as a poor acceptance rate and not as a missing tensor.

use std::collections::BTreeSet;

use model_io::{ArchConfig, ModelFamily};

use super::classify::{Gemma4Bucket, MISTRAL5_MTP_PREFIX};
use super::config::{Gemma4Error, Gemma4Quant};
use super::expert_blobs::plan_one_expert_layer;
use super::orchestrate::{read_resident_entries_from_shards, ClassifiedNames, ResidentRead};
use super::shards::{Gemma4Shards, GTURBO_PAGE_BYTES};
use crate::gturbo_writer::LayerBlobs;

const EXPERTS: &str = "layers.0.mlp.switch_mlp.";

/// Every resident tensor of the head, without [`MISTRAL5_MTP_PREFIX`].
const RESIDENTS: [&str; 23] = [
    "eagle_linear.weight",
    "norm.weight",
    "norm_e.weight",
    "norm_h.weight",
    "layers.0.input_layernorm.weight",
    "layers.0.post_attention_layernorm.weight",
    "layers.0.self_attn.qkv_proj.weight",
    "layers.0.self_attn.o_proj.weight",
    "layers.0.self_attn.indexer.wq_b.weight",
    "layers.0.self_attn.indexer.wk.weight",
    "layers.0.self_attn.indexer.weights_proj.weight",
    "layers.0.self_attn.indexer.q_input_norm.weight",
    "layers.0.self_attn.indexer.q_input_norm.bias",
    "layers.0.self_attn.indexer.k_norm.weight",
    "layers.0.self_attn.indexer.k_norm.bias",
    "layers.0.mlp.gate.weight",
    "layers.0.mlp.router_biases",
    "layers.0.mlp.shortcut_norm.weight",
    "layers.0.mlp.routed_expert_down_proj.weight",
    "layers.0.mlp.routed_expert_norm.weight",
    "layers.0.mlp.routed_expert_up_proj.weight",
    "layers.0.mlp.shared_experts.w1.weight",
    "layers.0.mlp.shared_experts.w2.weight",
];

/// Where one `language_model.mtp.*` tensor goes; `tail` is the name without
/// the prefix. The experts are filed as layer `num_layers`, past the trunk's
/// last, because their own `layers.0` would be trunk layer 0.
pub(super) fn classify(tail: &str, num_layers: usize) -> Gemma4Bucket {
    match tail.strip_prefix(EXPERTS) {
        Some("w1.weight") => Gemma4Bucket::RoutedExpert {
            role: "up",
            layer: num_layers,
        },
        Some("w2.weight") => Gemma4Bucket::RoutedExpert {
            role: "down",
            layer: num_layers,
        },
        Some(_) => Gemma4Bucket::Unknown,
        None => Gemma4Bucket::MtpHead,
    }
}

/// A head ready to write.
pub struct Mistral5Head {
    pub resident: ResidentRead,
    pub experts: LayerBlobs,
    /// The head's own page-rounded expert stride.
    pub stride: u64,
}

/// Reads the head's tensors, or `None` for a checkpoint (or family) without
/// one. Refuses a head whose tensor set is not exactly the published one.
pub(super) fn read_head(
    shards: &Gemma4Shards<'_>,
    plan: &ClassifiedNames<'_>,
    quant: &Gemma4Quant,
    arch: &ArchConfig,
) -> Result<Option<Mistral5Head>, Gemma4Error> {
    let layer = arch.num_layers as usize;
    let has_experts = plan.routed.contains_key(&layer);
    if arch.family != ModelFamily::MistralLarge5 || (plan.mtp_bases.is_empty() && !has_experts) {
        return Ok(None);
    }
    let found: BTreeSet<&str> = plan
        .mtp_bases
        .iter()
        .map(|n| n.strip_prefix(MISTRAL5_MTP_PREFIX).unwrap_or(n))
        .collect();
    let want: BTreeSet<&str> = RESIDENTS.into_iter().collect();
    if let Some(missing) = want.difference(&found).next() {
        return Err(Gemma4Error::MissingTensor(format!(
            "{MISTRAL5_MTP_PREFIX}{missing} (the MTP head is incomplete)"
        )));
    }
    if let Some(extra) = found.difference(&want).next() {
        return Err(Gemma4Error::UnknownTensor(format!(
            "{MISTRAL5_MTP_PREFIX}{extra}"
        )));
    }
    let resident = read_resident_entries_from_shards(shards, &plan.mtp_bases, quant, arch)?;
    let (experts, used) = plan_one_expert_layer(shards, arch, quant, &plan.routed, layer)?;
    Ok(Some(Mistral5Head {
        resident,
        experts,
        stride: used.div_ceil(GTURBO_PAGE_BYTES) * GTURBO_PAGE_BYTES,
    }))
}
