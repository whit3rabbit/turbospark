//! Times the ACE Music V1 Flash DiT's GPU work at its real shapes, old path
//! against new: each backbone projection (dense BF16 weights, F32
//! activations) on the tiled kernel and on the Steel GEMM, and one attention
//! layer on the per-query F32 kernel and as two Steel GEMMs. `device` is
//! ten projections in one command buffer; `sync` is one call with its upload,
//! wait and readback, as the DiT runs today. Best of three, each after about
//! 50 ms of primer work (a cold device runs a whole pass slow).
//!
//! cargo run --release -p turbospark-gpu --example ace_flash_dit_bench [rows]

#[cfg(target_os = "macos")]
fn main() {
    use std::time::Instant;
    use turbospark_gpu::{Music3DType, Music3Device, Music3Encoding};

    let device = Music3Device::new().unwrap();
    let rows: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let f32 = Music3DType::F32;
    // (name, input, output): the backbone's projections, hidden 2048.
    let shapes = [
        ("gdn qkv", 2048usize, 6144usize),
        ("gdn z / out / attn o", 2048, 2048),
        ("attn q+gate", 2048, 4096),
        ("attn k or v", 2048, 512),
        ("mlp gate or up", 2048, 6144),
        ("mlp down", 6144, 2048),
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut unit = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let bf16 = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect()
    };
    let primer = {
        let w = device
            .load_weight(
                &[2048, 2048],
                &bf16(&vec![0.01; 2048 * 2048]),
                Music3Encoding::Bf16,
                &[],
                &[],
                &[],
            )
            .unwrap()
            .tiled_for_f32();
        (w, vec![0.1f32; 1024 * 2048])
    };
    let primer = || {
        let (w, x) = &primer;
        let mut s = device.sequence("ace-flash-bench");
        let i = s.upload(x).unwrap();
        for _ in 0..6 {
            s.linear(i, w, None, 1024, 2048, 2048, f32).unwrap();
        }
        s.finish(&[]).unwrap();
    };
    let best = |run: &dyn Fn()| {
        run();
        let mut best = f64::MAX;
        for _ in 0..3 {
            primer();
            let t = Instant::now();
            run();
            best = best.min(t.elapsed().as_secs_f64() * 1e3);
        }
        best
    };

    for (name, input, output) in shapes {
        let w: Vec<f32> = (0..input * output).map(|_| unit() * 0.05).collect();
        let x: Vec<f32> = (0..rows * input).map(|_| unit()).collect();
        let flops = 2.0 * (rows * input * output) as f64;
        let load = || {
            device
                .load_weight(
                    &[output, input],
                    &bf16(&w),
                    Music3Encoding::Bf16,
                    &[],
                    &[],
                    &[],
                )
                .unwrap()
                .tiled_for_f32()
        };
        for weight in [load(), load().steel_for_f32()] {
            let device_ms = best(&|| {
                let mut s = device.sequence("ace-flash-bench");
                let i = s.upload(&x).unwrap();
                for _ in 0..10 {
                    s.linear(i, &weight, None, rows, input, output, f32)
                        .unwrap();
                }
                s.finish(&[]).unwrap();
            }) / 10.0;
            let sync_ms = best(&|| {
                weight
                    .linear_typed(&x, None, rows, input, output, f32)
                    .unwrap();
            });
            let kernel = weight.linear_kernel(rows, input, output, f32).unwrap();
            println!(
                "{name:22} {input:5}x{output:5} rows={rows}: device {device_ms:7.3} ms \
                 ({:5.2} TFLOP/s), sync {sync_ms:7.3} ms, {kernel}",
                flops / (device_ms / 1e3) / 1e12
            );
        }
    }

    // One backbone attention layer: 8 query heads over 2 KV heads of 256.
    let (heads, kv, dim) = (8, 2, 256);
    let q: Vec<f32> = (0..rows * heads * dim).map(|_| unit()).collect();
    let k: Vec<f32> = (0..rows * kv * dim).map(|_| unit()).collect();
    let v: Vec<f32> = (0..rows * kv * dim).map(|_| unit()).collect();
    let flops = 4.0 * (heads * rows * rows * dim) as f64;
    let old = best(&|| {
        device
            .attention_typed(
                &q, &k, &v, 1, rows, rows, heads, kv, dim, false, false, 0, f32,
            )
            .unwrap();
    });
    let new = best(&|| {
        device
            .attention_gemm_f32(&q, &k, &v, rows, rows, heads, kv, dim, false)
            .unwrap();
    });
    for (what, ms) in [("per-query kernel", old), ("Steel GEMMs", new)] {
        println!(
            "attention h{heads}/{kv} d{dim} rows={rows}: {what:16} sync {ms:8.3} ms ({:5.2} TFLOP/s)",
            flops / (ms / 1e3) / 1e12
        );
    }
}

#[cfg(not(target_os = "macos"))]
fn main() {}
