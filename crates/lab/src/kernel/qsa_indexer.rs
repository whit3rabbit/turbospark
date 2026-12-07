//! QSA block top-k selection microbench (KERN-25): current `O(N^2)` rank +
//! single-thread position compaction against single-TG radix select and a
//! 2048-bin coarse histogram + boundary refine, at 1 and 8 query rows.
//!
//! Shapes (`layers`, `block_topk`, `compress_ratio`, `index_budget`) come from
//! the install's `ArchConfig.compressed_attention` and
//! `full_attention_layer_mask`. Distinct score buffers per `(layer, row)`
//! rotate across the timed dispatches in each pass so caches do not hide the
//! score scan.

use std::collections::BTreeMap;

use gpu::{
    autorelease_pool, encode_qsa_topk_positions, encode_qsa_topk_positions_histogram,
    encode_qsa_topk_positions_radix, read_buffer_bytes, write_buffer_bytes, MetalBuffer,
    MetalContext, QSA_TOPK_HIST2048_SCRATCH_U32S,
};
use serde_json::json;

use super::support::median;
use super::{parse_list, BenchOpts, Case, KernelBench, Subject};
use crate::bench::{fnv_hex, ArmCurve, Axis, BenchResult, Point};

pub const NAME: &str = "qsa_indexer";
/// Fixed arm order matching [`super::arm_labels`].
pub const ARMS: [&str; 3] = ["rank", "radix", "histogram"];
/// Default block counts (KERN-25): ~2.4K, ~16.4K, ~131K tokens at compress 4.
const DEFAULT_BLOCKS: [u32; 3] = [600, 4096, 32768];

pub struct QsaIndexer;

impl KernelBench for QsaIndexer {
    fn name(&self) -> &'static str {
        NAME
    }

    fn describe(&self) -> &'static str {
        "QSA block top-k selection (KERN-25): rank vs single-TG radix vs 2048-bin histogram at 1 and 8 query rows"
    }

    fn flags(&self) -> &'static [&'static str] {
        &["blocks"]
    }

    fn cases(&self, subject: &Subject, _opts: &BenchOpts) -> Result<Vec<Case>, String> {
        let arch = subject.arch()?;
        let ca = &arch.compressed_attention;
        if ca.index_budget <= 0 || ca.index_top_k <= 0 || ca.csa_compress_rate <= 0 {
            return Err("install has no QSA compressed attention indexer".into());
        }
        let layers = arch
            .full_attention_layer_mask
            .iter()
            .filter(|&&m| m == 1)
            .count();
        if layers == 0 {
            return Err("install has no full-attention QSA layers".into());
        }
        Ok([1u32, 8]
            .into_iter()
            .map(|query_rows| Case {
                label: format!("select_q{query_rows}"),
                params: json!({
                    "query_rows": query_rows,
                    "layers": layers,
                    "block_topk": ca.index_top_k,
                    "compress_ratio": ca.csa_compress_rate,
                    "index_budget": ca.index_budget,
                }),
            })
            .collect())
    }

    fn run(
        &self,
        context: &mut MetalContext,
        _subject: &Subject,
        case: &Case,
        opts: &BenchOpts,
    ) -> Result<BenchResult, String> {
        let u = |k: &str| case.params[k].as_u64().unwrap_or(0) as u32;
        let query_rows = u("query_rows").max(1);
        let layers = u("layers").max(1);
        let block_topk = u("block_topk").max(1);
        let compress_ratio = u("compress_ratio").max(1);

        let blocks: Vec<u32> = match case.params.get("blocks").and_then(|v| v.as_str()) {
            Some(raw) => parse_list(raw, "blocks")?,
            None => DEFAULT_BLOCKS.to_vec(),
        };
        if blocks.is_empty() || blocks.contains(&0) {
            return Err("blocks must be non-empty and positive".into());
        }

        let max_blocks = *blocks.iter().max().unwrap() as usize;
        let dispatches = (layers * query_rows) as usize;
        // Distinct deterministic score buffers per (layer, row), with periodic
        // ties so tie-breaking is exercised alongside normal score spread.
        let score_buffers: Vec<MetalBuffer> = (0..dispatches)
            .map(|d| {
                let phase = d as f32 * 0.29;
                let scores: Vec<f32> = (0..max_blocks)
                    .map(|b| {
                        let base = ((b as f32) * 0.073 + phase).sin() * 8.0
                            + ((b as f32) * 0.017 - phase).cos() * 3.0;
                        // Quantize every 8th score slightly to force boundary ties.
                        if b % 8 == 0 {
                            (base * 4.0).round() * 0.25
                        } else {
                            base
                        }
                    })
                    .collect();
                context.new_buffer_with_data(&scores)
            })
            .collect();

        let ranks_buf = context.new_output_buffer((max_blocks * 4) as u64);
        let hist_buf = context.new_output_buffer((QSA_TOPK_HIST2048_SCRATCH_U32S * 4) as u64);
        let max_positions = (block_topk as usize).min(max_blocks) * compress_ratio as usize
            + compress_ratio as usize;
        let positions_buf = context.new_output_buffer((max_positions * 4) as u64);
        let count_buf = context.new_output_buffer(4);
        let status_buf = context.new_output_buffer(4);

        let mut curves: [Vec<Point>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for &num_blocks in &blocks {
            let tail = (compress_ratio - 1).min(3);
            let visible = num_blocks * compress_ratio + tail;
            let mut samples: [Vec<f64>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            let mut hashes: [Option<String>; 3] = [None, None, None];

            for rep in 0..=opts.reps {
                for offset in 0..3 {
                    let arm_idx = (rep + offset) % 3;
                    write_buffer_bytes(&status_buf, 0, &[0; 4]);
                    let t = autorelease_pool(|| -> Result<f64, String> {
                        let pass = context.begin_pass();
                        for scores_buf in &score_buffers {
                            match arm_idx {
                                0 => encode_qsa_topk_positions(
                                    context,
                                    &pass,
                                    scores_buf,
                                    &ranks_buf,
                                    &positions_buf,
                                    &count_buf,
                                    &status_buf,
                                    num_blocks,
                                    visible,
                                    block_topk,
                                    compress_ratio,
                                ),
                                1 => encode_qsa_topk_positions_radix(
                                    context,
                                    &pass,
                                    scores_buf,
                                    &positions_buf,
                                    &count_buf,
                                    &status_buf,
                                    num_blocks,
                                    visible,
                                    block_topk,
                                    compress_ratio,
                                ),
                                _ => encode_qsa_topk_positions_histogram(
                                    context,
                                    &pass,
                                    scores_buf,
                                    &hist_buf,
                                    &positions_buf,
                                    &count_buf,
                                    &status_buf,
                                    num_blocks,
                                    visible,
                                    block_topk,
                                    compress_ratio,
                                ),
                            }
                            .map_err(|e| e.to_string())?;
                        }
                        Ok(pass.commit_and_wait_with_gpu_time())
                    })?;
                    if rep > 0 {
                        samples[arm_idx].push(t * 1e3);
                    }
                    if rep == opts.reps {
                        let st_bytes = read_buffer_bytes(&status_buf, 0, 4);
                        let st = u32::from_le_bytes(st_bytes.try_into().expect("4-byte status"));
                        if st != 0 {
                            return Err(format!(
                                "qsa_indexer arm {} set NaN status {st}",
                                ARMS[arm_idx]
                            ));
                        }
                        if opts.hash {
                            let c_bytes = read_buffer_bytes(&count_buf, 0, 4);
                            let cnt = u32::from_le_bytes(
                                c_bytes.clone().try_into().expect("4-byte count"),
                            ) as usize;
                            let mut payload = c_bytes;
                            payload.extend_from_slice(&read_buffer_bytes(
                                &positions_buf,
                                0,
                                cnt * 4,
                            ));
                            hashes[arm_idx] = Some(fnv_hex(&payload));
                        }
                    }
                }
            }

            let bytes_scanned = (dispatches * num_blocks as usize * 4) as f64;
            for (arm_idx, sm) in samples.iter_mut().enumerate() {
                let ms = median(sm);
                let mut p = Point::new(num_blocks as f64, ms);
                p.gb_s = Some(bytes_scanned / (ms * 1e-3) / 1e9);
                p.out_fnv = hashes[arm_idx].take();
                curves[arm_idx].push(p);
            }
        }

        let arms = ARMS
            .iter()
            .zip(curves)
            .map(|(&label, points)| ArmCurve {
                label: label.to_string(),
                points,
                fit: None,
                unsupported: None,
            })
            .collect();

        let mut subject = BTreeMap::new();
        for (k, v) in [
            ("query_rows", json!(query_rows)),
            ("layers", json!(layers)),
            ("dispatches_per_pass", json!(dispatches)),
            ("block_topk", json!(block_topk)),
            ("compress_ratio", json!(compress_ratio)),
        ] {
            subject.insert(k.to_string(), v);
        }

        Ok(BenchResult {
            bench: NAME.into(),
            case: case.label.clone(),
            subject,
            x: Axis::new("blocks", "blocks", "log2"),
            layout: "fp32_scores_linear".into(),
            arms,
            break_even: Vec::new(),
            notes: vec![format!(
                "ms covers {dispatches} selections ({layers} QSA layers x {query_rows} query rows) per pass"
            )],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn subject(arch: model_io::ArchConfig) -> Subject {
        Subject {
            dir: std::env::temp_dir().join("tslab-qsa-indexer-test"),
            family: arch.family.as_str().to_string(),
            arch: Some(arch),
            audio_config: None,
            inventory: Err("synthetic".into()),
        }
    }

    #[test]
    fn cases_reject_non_qsa_and_emit_q1_q8_for_qsa() {
        let non_qsa = repack::tiny_dense_llama_arch(512, 4);
        let err = QsaIndexer
            .cases(&subject(non_qsa), &BenchOpts::default())
            .expect_err("non-QSA family must be rejected");
        assert!(err.contains("no QSA"), "{err}");

        let qsa_arch = model_io::known_architecture(model_io::ModelFamily::Qwen4Exp);
        let cases = QsaIndexer
            .cases(&subject(qsa_arch), &BenchOpts::default())
            .expect("Qwen4Exp must emit select_q1 and select_q8");
        let labels: Vec<&str> = cases.iter().map(|c| c.label.as_str()).collect();
        assert_eq!(labels, ["select_q1", "select_q8"]);
        assert_eq!(cases[0].params["query_rows"], 1);
        assert_eq!(cases[1].params["query_rows"], 8);
    }

    #[test]
    fn all_three_arms_match_hashes_on_metal() {
        let mut context = MetalContext::new().expect("Metal device");
        let qsa_arch = model_io::known_architecture(model_io::ModelFamily::Qwen4Exp);
        let subj = subject(qsa_arch);
        let mut case = QsaIndexer
            .cases(&subj, &BenchOpts::default())
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        case.params["blocks"] = json!("600");
        let opts = BenchOpts {
            reps: 1,
            hash: true,
            ..BenchOpts::default()
        };
        let res = QsaIndexer
            .run(&mut context, &subj, &case, &opts)
            .expect("qsa_indexer run");
        assert_eq!(res.arms.len(), 3);
        let h0 = res.arms[0].points[0].out_fnv.as_ref().expect("rank hash");
        let h1 = res.arms[1].points[0].out_fnv.as_ref().expect("radix hash");
        let h2 = res.arms[2].points[0].out_fnv.as_ref().expect("hist hash");
        assert_eq!(h0, h1, "radix hash differs from rank");
        assert_eq!(h0, h2, "histogram hash differs from rank");
    }
}
