//! Where an install's matrix time goes, by stored width: every text matrix
//! through the kernel its dtype dispatches, one pass per dtype, at one row
//! (decode) and at 64 rows (the Steel prefill micro-batch).
//!
//! ```sh
//! TURBOSPARK_PROBE_INSTALL=~/.turbospark/models/text/museglimmer-1.5-optiq.gturbo \
//!   cargo test -p turbospark-gpu --test install_width_cost_probe --release -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;

use half::f16;
use model_io::{load_resident_index, ResidentBuffer, ResidentIndex, ResidentIndexEntry};
use turbospark_gpu as gpu;
use turbospark_gpu::{MetalBuffer, MetalContext, PassEncoder, ResidentGpuWeights};

const ROUNDS: usize = 7;

struct Model {
    index: ResidentIndex,
    weights: ResidentGpuWeights,
    x: MetalBuffer,
    y: MetalBuffer,
}

/// One matrix at `batch` rows, as the runtime dispatches it. `steel` picks
/// the matrix-unit prefill tile.
fn encode(
    c: &mut MetalContext,
    p: &PassEncoder,
    m: &Model,
    e: &ResidentIndexEntry,
    batch: usize,
    steel: bool,
) {
    let base = m.index.header.index_size;
    let at = |o: u64| m.weights.gpu_offset(o - base);
    let (rows, cols) = (e.shape.0 as usize, e.shape.1 as usize);
    let buffer = m.weights.buffer();
    macro_rules! affine {
        ($t:ident) => {
            gpu::$t {
                buffer,
                weights_offset: at(e.file_offset),
                scales_offset: at(e.scale_offset),
                biases_offset: at(e.bias_offset),
                rows,
                cols,
            }
        };
    }
    if steel && e.dtype == 4 {
        let w = affine!(Int4ResidentMatrix);
        gpu::encode_dequant_int4_gemm_steel(
            c,
            p,
            &w,
            (&m.x, 0),
            (&m.y, 0),
            batch,
            gpu::SteelTile::M32K32N32,
        )
        .unwrap();
        return;
    }
    if steel {
        let codes = if e.dtype == 27 {
            gpu::AffineSteelCodes::Q4_1
        } else {
            gpu::AffineSteelCodes::Mlx {
                bits: if e.dtype == 5 {
                    8
                } else {
                    u32::from(e.dtype) - 32
                },
                group_size: cols / (e.scale_size as usize / 2 / rows),
                scales_offset: at(e.scale_offset),
                biases_offset: at(e.bias_offset),
            }
        };
        let w = gpu::AffineSteelMatrix {
            buffer,
            weights_offset: at(e.file_offset),
            rows,
            cols,
            codes,
        };
        gpu::encode_dequant_affine_steel(c, p, &w, (&m.x, 0), (&m.y, 0), batch).unwrap();
        return;
    }
    let mut done = 0;
    while done < batch {
        let take = (batch - done).min(16);
        let x = (&m.x as &MetalBuffer, (done * cols * 2) as u64);
        let y = (&m.y as &MetalBuffer, (done * rows * 2) as u64);
        match (e.dtype, batch) {
            (4, 1) => {
                gpu::encode_dequant_int4_gemv_resident(c, p, &affine!(Int4ResidentMatrix), x, y)
            }
            (4, _) => gpu::encode_dequant_int4_gemm_resident(
                c,
                p,
                &affine!(Int4ResidentMatrix),
                x,
                y,
                take,
            ),
            (5, 1) => {
                gpu::encode_dequant_int8_gemv_resident(c, p, &affine!(Int8ResidentMatrix), x, y)
            }
            (5, _) => gpu::encode_dequant_int8_gemm_resident(
                c,
                p,
                &affine!(Int8ResidentMatrix),
                x,
                y,
                take,
            ),
            (27, 1) => {
                let w = gpu::LegacyResidentMatrix {
                    buffer,
                    weights_offset: at(e.file_offset),
                    rows,
                    cols,
                    kind: gpu::LegacyBlockType::Q4_1,
                };
                gpu::encode_dequant_legacy_gemv_resident(c, p, &w, x, y)
            }
            (27, _) => {
                let w = gpu::KQuantResidentMatrix {
                    buffer,
                    weights_offset: at(e.file_offset),
                    rows,
                    cols,
                    kind: gpu::KQuantBatchType::Q4_1,
                };
                gpu::encode_dequant_kquant_gemm_resident(c, p, &w, x, y, take)
            }
            (37 | 38, _) => {
                let w = gpu::AffineBitsMatrix {
                    buffer,
                    weights_offset: at(e.file_offset),
                    scales_offset: at(e.scale_offset),
                    biases_offset: at(e.bias_offset),
                    rows,
                    cols,
                    bits: u32::from(e.dtype) - 32,
                    group_size: cols / (e.scale_size as usize / 2 / rows),
                };
                gpu::encode_dequant_affine_bits_resident(c, p, &w, x, y, take)
            }
            other => panic!("{}: dtype {other:?}", e.name),
        }
        .unwrap();
        done += take;
    }
}

#[test]
#[ignore = "needs a real text install via TURBOSPARK_PROBE_INSTALL and a release build"]
fn matrix_time_by_stored_width() {
    let dir = std::env::var_os("TURBOSPARK_PROBE_INSTALL").expect("TURBOSPARK_PROBE_INSTALL");
    let path = std::path::Path::new(&dir).join("model_weights.bin");
    let index = load_resident_index(&path).expect("index");
    let mut context = MetalContext::new().expect("Metal device");
    let resident = ResidentBuffer::map(&path, index.header.index_size, index.header.resident_size)
        .expect("resident");
    let weights = ResidentGpuWeights::wrap(context.device(), resident).expect("wrap");
    let mut classes: BTreeMap<u8, Vec<ResidentIndexEntry>> = BTreeMap::new();
    let mut names: Vec<_> = index.entries.keys().cloned().collect();
    names.sort();
    for n in names {
        let e = &index.entries[&n];
        if n.starts_with("language_model.") && e.dtype != 1 && !n.contains("embed_tokens") {
            classes.entry(e.dtype).or_default().push(e.clone());
        }
    }
    let widest = classes
        .values()
        .flatten()
        .map(|e| e.shape.0.max(e.shape.1))
        .max()
        .unwrap();
    let n = widest as usize * 64;
    let x: Vec<u8> = (0..n)
        .flat_map(|i| {
            f16::from_f32((i * 7919 % 2000) as f32 / 1000.0 - 1.0)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let model = Model {
        index,
        weights,
        x: context.new_buffer_with_data(&x),
        y: context.new_output_buffer((n * 2) as u64),
    };
    for (batch, steel) in [(1, false), (64, false), (64, true)] {
        let mut total = 0.0;
        println!("batch {batch}{}", if steel { " on Steel" } else { "" });
        for (dtype, list) in &classes {
            // The head runs on the last prefill row only.
            let list: Vec<_> = list
                .iter()
                .filter(|e| batch == 1 || !e.name.contains("lm_head"))
                .collect();
            let mut ms = Vec::new();
            for round in 0..=ROUNDS {
                let t = gpu::autorelease_pool(|| {
                    let primer = context.begin_pass();
                    for e in list.iter().cycle().take(if batch == 1 { 60 } else { 3 }) {
                        encode(&mut context, &primer, &model, e, batch, steel);
                    }
                    let primer = primer.commit();
                    let pass = context.begin_pass();
                    for e in &list {
                        encode(&mut context, &pass, &model, e, batch, steel);
                    }
                    let t = pass.commit_and_wait_with_gpu_time() * 1e3;
                    primer.wait();
                    t
                });
                if round > 0 {
                    ms.push(t);
                }
            }
            ms.sort_by(f64::total_cmp);
            let bytes: u64 = list
                .iter()
                .map(|e| e.size_bytes + e.scale_size + e.bias_size)
                .sum();
            let values: f64 = list
                .iter()
                .map(|e| f64::from(e.shape.0) * f64::from(e.shape.1))
                .sum();
            let t = ms[ROUNDS / 2];
            total += t;
            println!(
                "  dtype {dtype:>2}: {:>3} matrices {:>6.2} GB {t:>8.2} ms [{:.2}, {:.2}]  {:>6.0} GB/s  {:.2} ms per G weights",
                list.len(), bytes as f64 / 1e9, ms[0], ms[ROUNDS - 1],
                bytes as f64 / 1e6 / t, t / (values / 1e9)
            );
        }
        println!(
            "  sum {total:.2} ms, {:.3} ms per row",
            total / batch as f64
        );
    }
}
