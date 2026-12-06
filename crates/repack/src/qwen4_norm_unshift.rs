//! Undoes the `+1` mlx-lm bakes into `qwen4_exp`'s zero-centred norms.
//!
//! The qwen4 runtime applies `1 + w` itself, matching the raw weights the
//! GGUF and the oQ MLX conversions ship. mlx-lm's own conversions
//! (mlx-community's plain and `-text` repos, unsloth's MLX repo) store
//! `w + 1` instead, so reading them verbatim applies the offset twice and the
//! model emits noise (perplexity about 1e6 on the 35B-A3B gate). Measured on
//! every 1-D BF16 tensor of both plain repos against oQ4e: exactly +1.0 on
//! [`takes_unshift`]'s set, exactly 0 on `linear_attn.norm` (a plain `x * w`
//! norm) and everything else.
//!
//! This is a byte view over the source, like `quantize_on_install`'s shift
//! for the qwen35 families, but in the other direction: those families'
//! runtime reads the MLX `+1` form, this one does not.

use crate::gemma4_checkpoint::Gemma4Error;
use crate::ranged_download::{DownloadError, RangeSource};
use crate::safetensors_header::SafetensorsHeader;

/// The zero-centred norms mlx-lm shifts, matched on the canonical
/// (`language_model.*`) name.
pub fn takes_unshift(name: &str) -> bool {
    name.starts_with("language_model.model.")
        && [
            ".hc_norm.weight",
            ".self_attn.q_norm.weight",
            ".self_attn.k_norm.weight",
            ".self_attn.indexer.q_layernorm.weight",
            ".self_attn.indexer.k_layernorm.weight",
            ".ple.norm_conv.weight",
            ".ple.norm_key.weight",
            ".ple.norm_query.weight",
        ]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

/// A source whose [`takes_unshift`] tensors read back with 1.0 subtracted.
pub struct Qwen4NormUnshift<'a> {
    inner: &'a dyn RangeSource,
    /// Absolute byte ranges of the BF16 tensors to unshift, sorted.
    ranges: Vec<(u64, u64)>,
}

impl<'a> Qwen4NormUnshift<'a> {
    /// Wraps `inner`, whose layout `header` describes. Refuses a matching
    /// tensor that is not BF16: every published conversion writes these as
    /// BF16, and another width would need its own arithmetic.
    pub fn new(
        header: &SafetensorsHeader,
        inner: &'a dyn RangeSource,
    ) -> Result<Self, Gemma4Error> {
        let mut ranges = Vec::new();
        for (name, info) in &header.tensors {
            if !takes_unshift(name) {
                continue;
            }
            if info.dtype != "BF16" {
                return Err(Gemma4Error::UnsupportedDtype {
                    tensor: name.clone(),
                    dtype: format!("{} norm (the +1 unshift reads BF16 only)", info.dtype),
                });
            }
            let range = header
                .absolute_range(name)
                .ok_or_else(|| Gemma4Error::MissingTensor(name.clone()))?;
            ranges.push(range);
        }
        ranges.sort_unstable();
        Ok(Self { inner, ranges })
    }

    /// How many tensors this view rewrites.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Whether this view rewrites nothing.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Widens `[start, end)` so it never splits a BF16 element of a rewritten
    /// tensor. Elements sit at even offsets from their tensor's start.
    fn widen(&self, start: u64, end: u64) -> (u64, u64) {
        let (mut s, mut e) = (start, end);
        for &(a, b) in &self.ranges {
            if a < s && s < b && (s - a) % 2 == 1 {
                s -= 1;
            }
            if a < e && e < b && (e - a) % 2 == 1 {
                e += 1;
            }
        }
        (s, e)
    }

    /// Subtracts 1.0 from every rewritten element inside `bytes`, which
    /// holds the source's `[at, at + bytes.len())`.
    fn unshift(&self, at: u64, bytes: &mut [u8]) {
        let end = at + bytes.len() as u64;
        for &(a, b) in &self.ranges {
            let lo = a.max(at);
            let hi = b.min(end);
            let mut p = lo;
            while p + 2 <= hi {
                let i = (p - at) as usize;
                let v = compute::bf16_to_f32(u16::from_le_bytes([bytes[i], bytes[i + 1]])) - 1.0;
                bytes[i..i + 2].copy_from_slice(&compute::f32_to_bf16(v).to_le_bytes());
                p += 2;
            }
        }
    }
}

impl RangeSource for Qwen4NormUnshift<'_> {
    fn read_range(&self, start: u64, end_exclusive: u64) -> Result<Vec<u8>, DownloadError> {
        let (s, e) = self.widen(start, end_exclusive);
        let mut bytes = self.inner.read_range(s, e)?;
        self.unshift(s, &mut bytes);
        let from = (start - s) as usize;
        Ok(bytes[from..from + (end_exclusive - start) as usize].to_vec())
    }

    fn read_ranges(&self, ranges: &[(u64, u64)]) -> Result<Vec<Vec<u8>>, DownloadError> {
        let widened: Vec<(u64, u64)> = ranges.iter().map(|&(s, e)| self.widen(s, e)).collect();
        let reads = self.inner.read_ranges(&widened)?;
        Ok(reads
            .into_iter()
            .zip(ranges.iter().zip(&widened))
            .map(|(mut bytes, (&(start, end), &(s, _)))| {
                self.unshift(s, &mut bytes);
                let from = (start - s) as usize;
                bytes[from..from + (end - start) as usize].to_vec()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ranged_download::MemoryRangeSource;
    use crate::safetensors_header::parse_header;
    use crate::synthetic_tensors::{assemble_safetensors, Tensor};

    fn bf16s(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| compute::f32_to_bf16(*v).to_le_bytes())
            .collect()
    }

    fn values(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(2)
            .map(|c| compute::bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    }

    const Q: &str = "language_model.model.layers.3.self_attn.q_norm.weight";
    const GDN: &str = "language_model.model.layers.0.linear_attn.norm.weight";

    fn blob() -> Vec<u8> {
        assemble_safetensors(&[
            Tensor {
                name: Q.into(),
                dtype: "BF16",
                shape: vec![4],
                bytes: bf16s(&[1.25, 1.5, 0.75, 2.0]),
            },
            Tensor {
                name: GDN.into(),
                dtype: "BF16",
                shape: vec![4],
                bytes: bf16s(&[1.25, 1.5, 0.75, 2.0]),
            },
        ])
    }

    #[test]
    fn shifted_norms_read_back_raw_and_others_verbatim() {
        let blob = blob();
        let header = parse_header(&blob, crate::safetensors_header::DEFAULT_MAX_HEADER_BYTES)
            .expect("header");
        let inner = MemoryRangeSource::new(&blob);
        let view = Qwen4NormUnshift::new(&header, &inner).expect("view");
        assert_eq!(view.len(), 1);
        let (a, b) = header.absolute_range(Q).unwrap();
        assert_eq!(
            values(&view.read_range(a, b).unwrap()),
            [0.25, 0.5, -0.25, 1.0]
        );
        let (a, b) = header.absolute_range(GDN).unwrap();
        assert_eq!(
            values(&view.read_range(a, b).unwrap()),
            [1.25, 1.5, 0.75, 2.0]
        );
    }

    /// A read that starts or ends mid-element still rewrites whole elements,
    /// and a batched read agrees with single reads byte for byte.
    #[test]
    fn unaligned_and_batched_reads_agree_with_whole_reads() {
        let blob = blob();
        let header = parse_header(&blob, crate::safetensors_header::DEFAULT_MAX_HEADER_BYTES)
            .expect("header");
        let inner = MemoryRangeSource::new(&blob);
        let view = Qwen4NormUnshift::new(&header, &inner).expect("view");
        let whole = view.read_range(0, blob.len() as u64).unwrap();
        let (a, b) = header.absolute_range(Q).unwrap();
        for (s, e) in [
            (a + 1, b - 1),
            (a + 3, a + 6),
            (0, a + 5),
            (a + 7, blob.len() as u64),
        ] {
            assert_eq!(
                view.read_range(s, e).unwrap(),
                whole[s as usize..e as usize],
                "[{s}, {e})"
            );
        }
        let batch = view.read_ranges(&[(a + 1, b - 1), (a + 3, a + 6)]).unwrap();
        assert_eq!(batch[0], whole[(a + 1) as usize..(b - 1) as usize]);
        assert_eq!(batch[1], whole[(a + 3) as usize..(a + 6) as usize]);
    }

    #[test]
    fn the_unshift_set_matches_the_measured_one() {
        for name in [
            "language_model.model.hyper_connection_mixer.hc_norm.weight",
            "language_model.model.layers.0.attn_hyper_connection.hc_norm.weight",
            "language_model.model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "language_model.model.layers.1.ple.norm_conv.weight",
            "language_model.model.layers.1.ple.norm_key.weight",
            "language_model.model.layers.1.ple.norm_query.weight",
            "language_model.model.layers.3.self_attn.indexer.k_layernorm.weight",
            "language_model.model.layers.3.self_attn.indexer.q_layernorm.weight",
            "language_model.model.layers.3.self_attn.k_norm.weight",
            "language_model.model.layers.3.self_attn.q_norm.weight",
        ] {
            assert!(takes_unshift(name), "{name}");
        }
        for name in [
            GDN,
            "language_model.model.layers.0.linear_attn.A_log",
            "language_model.model.layers.0.mlp.gate.weight",
            "vision_tower.blocks.0.norm1.weight",
        ] {
            assert!(!takes_unshift(name), "{name}");
        }
    }
}
