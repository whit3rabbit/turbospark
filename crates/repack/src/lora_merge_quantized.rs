//! LoRA merge into a base that is ALREADY MLX-quantized, as the base streams.
//!
//! **Why this exists beside [`crate::lora_merge`].** That module adds the
//! delta to float weights and lets quantize-on-install do the rounding, which
//! needs a full-precision base. Some publishers ship only a quantized base
//! with the adapter beside it (`pewdsiepie/Ajax-9B-MLX-4bit` and `-8bit`).
//!
//! **Two recipes, chosen by measurement** (`docs/LORA_MERGE.md`):
//!
//! - An 8-bit group-64 matrix is dequantized, summed in f32 and quantized
//!   again. The fresh rounding costs less than the delta it captures.
//! - Any other matrix keeps the publisher's scales and biases, and a code
//!   moves only where the delta is over half a step. Deriving new scales for a
//!   4-bit matrix throws away the publisher's calibrated rounding, which
//!   measured ten times worse than not merging at all. A delta under half a
//!   4-bit step is therefore dropped; the width cannot hold it.
//!
//! Neither changes a tensor's dtype, shape or offset, so the base's own
//! headers still describe the merged bytes.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::gemma4_checkpoint::{Gemma4Quant, QuantMode};
use crate::lora_merge::LoraAdapter;
use crate::quantize_on_install::{quantize_matrix, Quantized};
use crate::ranged_download::{DownloadError, RangeSource};
use crate::safetensors_header::SafetensorsHeader;

/// Where one plane lives: shard index and absolute byte range. A shard split
/// can fall inside a triple, so the three planes need not share a file.
type PlaneAt = (usize, u64, u64);

#[derive(Debug, Clone)]
struct Target {
    rows: usize,
    cols: usize,
    bits: u32,
    group: usize,
    planes: [PlaneAt; 3],
}

const SUFFIXES: [&str; 3] = ["weight", "scales", "biases"];

/// State every shard's view shares: the targets, their sources, and the last
/// merged matrix (the walk reads a triple's planes back to back).
struct Merge<'a> {
    sources: Vec<&'a dyn RangeSource>,
    adapter: &'a LoraAdapter,
    targets: BTreeMap<String, Target>,
    last: RefCell<Option<(String, Rc<Quantized>)>>,
}

impl Merge<'_> {
    fn merged(&self, base: &str) -> Result<Rc<Quantized>, DownloadError> {
        if let Some((b, q)) = self.last.borrow().as_ref() {
            if b == base {
                return Ok(q.clone());
            }
        }
        let t = &self.targets[base];
        let read = |(shard, s, e): PlaneAt| self.sources[shard].read_range(s, e);
        let mut q = Quantized {
            weight: read(t.planes[0])?,
            scales: read(t.planes[1])?,
            biases: read(t.planes[2])?,
        };
        let add = |w: &mut [f32]| {
            self.adapter
                .add_delta(&format!("{base}.weight"), w)
                .map_err(DownloadError::Request)
        };
        if t.bits == 8 && t.group == 64 {
            let mut f = dequantize(t, &q);
            add(&mut f)?;
            let raw: Vec<u8> = f.iter().flat_map(|v| v.to_le_bytes()).collect();
            drop(f);
            q = quantize_matrix("F32", &raw, t.rows, t.cols, 8);
        } else {
            let mut delta = vec![0f32; t.rows * t.cols];
            add(&mut delta)?;
            move_codes(t, &mut q, &delta);
        }
        let q = Rc::new(q);
        *self.last.borrow_mut() = Some((base.to_string(), q.clone()));
        Ok(q)
    }
}

fn bf16_at(raw: &[u8], i: usize) -> f32 {
    compute::bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]))
}

/// Element `i`'s code, low nibble first at 4 bits.
fn code_at(weight: &[u8], bits: u32, i: usize) -> u8 {
    if bits == 8 {
        weight[i]
    } else {
        (weight[i / 2] >> (4 * (i % 2))) & 15
    }
}

/// `w = code * scale + bias` for a 4- or 8-bit MLX affine matrix.
fn dequantize(t: &Target, q: &Quantized) -> Vec<f32> {
    (0..t.rows * t.cols)
        .map(|i| {
            let g = i / t.group;
            f32::from(code_at(&q.weight, t.bits, i)) * bf16_at(&q.scales, g) + bf16_at(&q.biases, g)
        })
        .collect()
}

/// Move each code by the delta in whole steps of its group's own scale,
/// stopping at the ends of the code range.
fn move_codes(t: &Target, q: &mut Quantized, delta: &[f32]) {
    let top = ((1u32 << t.bits) - 1) as f32;
    for (g, d) in delta.chunks_exact(t.group).enumerate() {
        let scale = bf16_at(&q.scales, g);
        if scale == 0.0 {
            continue;
        }
        for (i, d) in (g * t.group..).zip(d) {
            let steps = (d / scale).round();
            if steps == 0.0 {
                continue;
            }
            let code = (f32::from(code_at(&q.weight, t.bits, i)) + steps).clamp(0.0, top) as u8;
            if t.bits == 8 {
                q.weight[i] = code;
            } else {
                let shift = 4 * (i % 2);
                q.weight[i / 2] = (q.weight[i / 2] & !(15 << shift)) | (code << shift);
            }
        }
    }
}

/// One shard of the quantized base with the adapter merged in. The shard's own
/// header describes it.
pub struct QuantizedMergeShard<'a> {
    inner: &'a dyn RangeSource,
    /// Merged planes of this shard by absolute range, in file order.
    planes: Vec<(u64, u64, String, usize)>,
    merge: Rc<Merge<'a>>,
}

impl RangeSource for QuantizedMergeShard<'_> {
    fn read_range(&self, start: u64, end_exclusive: u64) -> Result<Vec<u8>, DownloadError> {
        let at = self.planes.partition_point(|p| p.1 <= start);
        match self.planes.get(at) {
            Some((s, e, base, plane)) if *s < end_exclusive => {
                // A read that only partly covers a merged plane would mix base
                // and merged bytes. The walk reads one tensor at a time.
                if start < *s || end_exclusive > *e {
                    return Err(DownloadError::InvalidRange {
                        start,
                        end_exclusive,
                    });
                }
                let q = self.merge.merged(base)?;
                let bytes = [&q.weight, &q.scales, &q.biases][*plane];
                Ok(bytes[(start - s) as usize..(end_exclusive - s) as usize].to_vec())
            }
            _ => self.inner.read_range(start, end_exclusive),
        }
    }
}

/// Build the merged view of every shard, in `headers` order.
///
/// Every adapter module must match a quantized base matrix of its own shape;
/// one that does not is an error, because the install would be silently
/// under-merged.
pub fn merge_into_quantized_shards<'a>(
    headers: &[SafetensorsHeader],
    sources: &[&'a dyn RangeSource],
    adapter: &'a LoraAdapter,
    quant: &Gemma4Quant,
) -> Result<Vec<QuantizedMergeShard<'a>>, String> {
    if quant.mode != QuantMode::Affine {
        return Err("an adapter merges into an affine-quantized base only".to_string());
    }
    let mut targets = BTreeMap::new();
    for name in adapter.targets() {
        let base = name
            .strip_suffix(".weight")
            .ok_or_else(|| format!("{name}: not a weight"))?;
        let (bits, group) = (quant.bits_for(base), quant.group_for(base) as usize);
        let (rows, cols) = adapter.shape_of(name).expect("a target has a shape");
        if !matches!(bits, 4 | 8) {
            return Err(format!(
                "{base}: merging into a {bits}-bit matrix is not supported"
            ));
        }
        // An even group also keeps every 4-bit row on a whole byte.
        if group == 0 || group % 2 != 0 || cols % group != 0 {
            return Err(format!(
                "{base}: {cols} columns are not whole groups of {group}"
            ));
        }
        let companion = vec![rows as u64, (cols / group) as u64];
        let want = [
            ("U32", vec![rows as u64, (cols * bits as usize / 32) as u64]),
            ("BF16", companion.clone()),
            ("BF16", companion),
        ];
        let mut planes = [(0, 0, 0); 3];
        for (i, (dtype, shape)) in want.iter().enumerate() {
            let n = format!("{base}.{}", SUFFIXES[i]);
            let (at, info) = headers
                .iter()
                .enumerate()
                .find_map(|(h, header)| {
                    let (s, e) = header.absolute_range(&n)?;
                    Some(((h, s, e), header.tensors.get(&n)?))
                })
                .ok_or_else(|| format!("adapter targets {n}, which the base does not have"))?;
            let bytes: u64 = shape.iter().product::<u64>() * if i == 0 { 4 } else { 2 };
            if info.dtype != *dtype || info.shape != *shape || at.2 - at.1 != bytes {
                return Err(format!(
                    "{n}: {} {:?} does not match the adapter's {rows}x{cols} at {bits}-bit \
                     group {group} ({dtype} {shape:?})",
                    info.dtype, info.shape
                ));
            }
            planes[i] = at;
        }
        targets.insert(
            base.to_string(),
            Target {
                rows,
                cols,
                bits,
                group,
                planes,
            },
        );
    }
    let merge = Rc::new(Merge {
        sources: sources.to_vec(),
        adapter,
        targets,
        last: RefCell::new(None),
    });
    Ok(sources
        .iter()
        .enumerate()
        .map(|(shard, &inner)| {
            let mut planes: Vec<_> = merge
                .targets
                .iter()
                .flat_map(|(base, t)| {
                    t.planes
                        .iter()
                        .enumerate()
                        .filter(|(_, at)| at.0 == shard)
                        .map(|(i, at)| (at.1, at.2, base.clone(), i))
                })
                .collect();
            planes.sort();
            QuantizedMergeShard {
                inner,
                planes,
                merge: merge.clone(),
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lora_merge::{parse_any_adapter_config, AdapterFormat};
    use crate::ranged_download::MemoryRangeSource;
    use crate::safetensors_header::TensorInfo;

    const ROWS: usize = 3;
    const COLS: usize = 128;
    const NAME: &str = "language_model.model.layers.0.mlp.up_proj";

    type Blob = (SafetensorsHeader, Vec<u8>);

    fn blob(tensors: &[(String, &str, Vec<u64>, Vec<u8>)]) -> Blob {
        let mut map = BTreeMap::new();
        let mut file = vec![0u8; 8];
        for (n, d, s, b) in tensors {
            let start = file.len() as u64 - 8;
            file.extend_from_slice(b);
            map.insert(
                n.clone(),
                TensorInfo {
                    dtype: d.to_string(),
                    shape: s.clone(),
                    data_offsets: (start, file.len() as u64 - 8),
                },
            );
        }
        (
            SafetensorsHeader {
                tensors: map,
                metadata: None,
                header_len: 0,
            },
            file,
        )
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn base_weight() -> Vec<f32> {
        (0..ROWS * COLS)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 100.0)
            .collect()
    }

    /// Rank 1: `a [COLS, 1]`, `b [1, ROWS]`, multiplier 2. No row of the delta
    /// is the same, so a transposed factor cannot pass.
    fn adapter() -> (LoraAdapter, Vec<f32>) {
        let a: Vec<f32> = (0..COLS).map(|i| (i as f32 * 0.3).sin() * 0.2).collect();
        let b = [0.5f32, -0.25, 1.0];
        let (h, file) = blob(&[
            (
                format!("{NAME}.lora_a"),
                "F32",
                vec![COLS as u64, 1],
                f32s(&a),
            ),
            (
                format!("{NAME}.lora_b"),
                "F32",
                vec![1, ROWS as u64],
                f32s(&b),
            ),
        ]);
        let (format, cfg) = parse_any_adapter_config(
            r#"{"fine_tune_type":"lora","lora_parameters":{"rank":1,"scale":2.0}}"#,
        )
        .unwrap();
        assert_eq!(format, AdapterFormat::Mlx);
        let ad = LoraAdapter::load_any(format, &cfg, &h, &MemoryRangeSource::new(&file)).unwrap();
        let delta = b
            .iter()
            .flat_map(|bv| a.iter().map(move |av| 2.0 * av * bv))
            .collect();
        (ad, delta)
    }

    /// The base triple at `bits`, groups of 64 joined into one of 128 when
    /// `group` asks for it, plus an untouched norm. The companions go in the
    /// second blob when `split`.
    fn base(bits: u32, group: usize, split: bool) -> (Vec<Blob>, Vec<f32>) {
        let w = base_weight();
        let (mut pack, mut s, mut b) = (Vec::new(), Vec::new(), Vec::new());
        // One scale and bias per `group`, chosen so every code is in range.
        let levels = ((1u32 << bits) - 1) as f32;
        let (scale, bias) = (1.0 / levels, -0.5f32);
        let (s16, b16) = (compute::f32_to_bf16(scale), compute::f32_to_bf16(bias));
        let codes: Vec<u8> = w
            .iter()
            .map(|v| ((v - bias) / scale).round().clamp(0.0, levels) as u8)
            .collect();
        if bits == 8 {
            pack.extend_from_slice(&codes);
        } else {
            pack.extend(codes.chunks_exact(2).map(|c| c[0] | (c[1] << 4)));
        }
        for _ in 0..ROWS * COLS / group {
            s.extend_from_slice(&s16.to_le_bytes());
            b.extend_from_slice(&b16.to_le_bytes());
        }
        let held: Vec<f32> = codes
            .iter()
            .map(|&c| f32::from(c) * compute::bf16_to_f32(s16) + compute::bf16_to_f32(b16))
            .collect();
        let groups = (COLS / group) as u64;
        let weight = (
            format!("{NAME}.weight"),
            "U32",
            vec![ROWS as u64, (COLS * bits as usize / 32) as u64],
            pack,
        );
        let rest = [
            (
                format!("{NAME}.scales"),
                "BF16",
                vec![ROWS as u64, groups],
                s,
            ),
            (
                format!("{NAME}.biases"),
                "BF16",
                vec![ROWS as u64, groups],
                b,
            ),
            (
                "language_model.model.norm.weight".to_string(),
                "BF16",
                vec![2],
                vec![1, 2, 3, 4],
            ),
        ];
        let blobs = if split {
            vec![blob(&[weight]), blob(&rest)]
        } else {
            let mut all = vec![weight];
            all.extend(rest);
            vec![blob(&all)]
        };
        (blobs, held)
    }

    fn quant(bits: u32, group: u32) -> Gemma4Quant {
        let mut q = Gemma4Quant {
            default_bits: 8,
            ..Default::default()
        };
        q.bits_overrides.insert(NAME.to_string(), bits);
        if group != 64 {
            q.group_overrides.insert(NAME.to_string(), group);
        }
        q
    }

    /// Merge, read the planes back through the view, and return them with the
    /// base's own, the base values and the delta.
    fn merged(bits: u32, group: usize, split: bool) -> (Quantized, Quantized, Vec<f32>, Vec<f32>) {
        let (blobs, held) = base(bits, group, split);
        let (ad, delta) = adapter();
        let headers: Vec<_> = blobs.iter().map(|b| b.0.clone()).collect();
        let mem: Vec<_> = blobs.iter().map(|b| MemoryRangeSource::new(&b.1)).collect();
        let srcs: Vec<&dyn RangeSource> = mem.iter().map(|m| m as &dyn RangeSource).collect();
        let v =
            merge_into_quantized_shards(&headers, &srcs, &ad, &quant(bits, group as u32)).unwrap();
        let views: Vec<&dyn RangeSource> = v.iter().map(|s| s as &dyn RangeSource).collect();
        let read = |from: &[&dyn RangeSource], n: &str| {
            let found = headers
                .iter()
                .zip(from)
                .find_map(|(h, s)| Some((h.absolute_range(n)?, s)));
            let ((a, b), s) = found.unwrap();
            s.read_range(a, b).unwrap()
        };
        let triple = |from: &[&dyn RangeSource]| Quantized {
            weight: read(from, &format!("{NAME}.weight")),
            scales: read(from, &format!("{NAME}.scales")),
            biases: read(from, &format!("{NAME}.biases")),
        };
        // The tensor no module targets is served byte for byte.
        assert_eq!(
            read(&views, "language_model.model.norm.weight"),
            [1, 2, 3, 4]
        );
        (triple(&views), triple(&srcs), held, delta)
    }

    fn target(bits: u32, group: usize) -> Target {
        Target {
            rows: ROWS,
            cols: COLS,
            bits,
            group,
            planes: [(0, 0, 0); 3],
        }
    }

    #[test]
    fn an_8_bit_matrix_becomes_base_plus_delta_within_a_step() {
        // The merged values span under 2, so a step is under 2/255. The delta
        // reaches 0.4, so a merge that did nothing is far outside it.
        for split in [false, true] {
            let (got, _, held, delta) = merged(8, 64, split);
            let got = dequantize(&target(8, 64), &got);
            for ((g, h), d) in got.iter().zip(&held).zip(&delta) {
                assert!((g - h - d).abs() < 2.0 / 255.0, "{g} vs {h} + {d}");
            }
        }
    }

    #[test]
    fn other_matrices_keep_their_grid_and_move_whole_steps() {
        for (bits, group) in [(4, 64), (4, 128), (8, 128)] {
            let (got, was, held, delta) = merged(bits, group, true);
            assert_eq!((&got.scales, &got.biases), (&was.scales, &was.biases));
            let t = target(bits, group);
            let (scale, bias) = (bf16_at(&was.scales, 0), bf16_at(&was.biases, 0));
            let top = bias + scale * ((1u32 << bits) - 1) as f32;
            let (mut moved, mut still) = (0, 0);
            for (i, g) in dequantize(&t, &got).iter().enumerate() {
                let want = (held[i] + delta[i]).clamp(bias, top);
                assert!((g - want).abs() <= scale * 0.501, "{bits} g{group} {i}");
                if code_at(&got.weight, bits, i) == code_at(&was.weight, bits, i) {
                    still += 1;
                } else {
                    moved += 1;
                }
            }
            assert!(moved > 0 && still > 0, "{moved} moved, {still} still");
        }
    }

    #[test]
    fn a_read_across_a_merged_plane_is_refused() {
        let (blobs, _) = base(8, 64, false);
        let (ad, _) = adapter();
        let mem = MemoryRangeSource::new(&blobs[0].1);
        let headers = [blobs[0].0.clone()];
        let v = merge_into_quantized_shards(&headers, &[&mem], &ad, &quant(8, 64)).unwrap();
        let (s, e) = headers[0]
            .absolute_range(&format!("{NAME}.weight"))
            .unwrap();
        let whole = v[0].read_range(s, e).unwrap();
        assert_eq!(
            v[0].read_range(s + 5, e - 3).unwrap(),
            whole[5..whole.len() - 3]
        );
        assert!(v[0].read_range(s, e + 1).is_err());
        assert!(v[0].read_range(s - 1, e).is_err());
    }

    #[test]
    fn a_base_that_does_not_match_the_adapter_is_refused() {
        let (ad, _) = adapter();
        let run = |blobs: &[Blob], q: &Gemma4Quant| {
            let headers: Vec<_> = blobs.iter().map(|b| b.0.clone()).collect();
            let mem: Vec<_> = blobs.iter().map(|b| MemoryRangeSource::new(&b.1)).collect();
            let srcs: Vec<&dyn RangeSource> = mem.iter().map(|m| m as &dyn RangeSource).collect();
            merge_into_quantized_shards(&headers, &srcs, &ad, q)
                .map(|_| ())
                .unwrap_err()
        };
        // Declared at a width the bytes do not have.
        let e = run(&base(4, 64, false).0, &quant(8, 64));
        assert!(e.contains("does not match the adapter's"), "{e}");
        // A width with no merge.
        let e = run(&base(8, 64, false).0, &quant(6, 64));
        assert!(e.contains("6-bit"), "{e}");
        // No such module in the base.
        let e = run(
            &[blob(&[(
                "x.weight".to_string(),
                "BF16",
                vec![1],
                vec![0, 0],
            )])],
            &quant(8, 64),
        );
        assert!(e.contains("does not have"), "{e}");
    }
}
