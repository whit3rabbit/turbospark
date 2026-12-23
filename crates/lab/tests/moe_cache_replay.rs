//! Tests for `moe_cache_replay`: SLRU scan resistance, cross-layer skew
//! redistribution, optimistic GPU-routing hit rates, capture parsing,
//! verify-block 4-way coalescing arithmetic, and CLI/JSON contracts.

use serde_json::{json, Value};
use turbospark_lab::moe_cache_replay::{
    parse_capture_json, replay_policy, verify_sharing, CachePolicy, Phase, ReplayPass, ReplayTrace,
};

#[test]
fn slru_resists_one_pass_prefill_scan_unlike_lru() {
    // Budget 8 across 1 layer (top-1): SLRU protected cap = 8 - 2 = 6.
    // Warm hot set {0,1,2,3,4,5} twice so all 6 enter the protected segment.
    let mut passes = Vec::new();
    for _ in 0..2 {
        for e in 0..6 {
            passes.push(ReplayPass {
                phase: Phase::Decode,
                layer: 0,
                tokens: vec![vec![e]],
            });
        }
    }
    // One-pass prefill scan over 16 cold experts {10..26}.
    passes.push(ReplayPass {
        phase: Phase::Prefill,
        layer: 0,
        tokens: (10..26).map(|e| vec![e]).collect(),
    });
    // Return to hot set {0..6} once more.
    for e in 0..6 {
        passes.push(ReplayPass {
            phase: Phase::Decode,
            layer: 0,
            tokens: vec![vec![e]],
        });
    }
    let trace = ReplayTrace {
        num_layers: 1,
        num_experts: 32,
        top_k: 1,
        expert_bytes: None,
        source: "test:scan".into(),
        passes,
    };

    let lru = replay_policy(&trace, CachePolicy::GlobalLru, 8);
    let plru = replay_policy(&trace, CachePolicy::PerLayerLru, 8);
    let slru = replay_policy(&trace, CachePolicy::GlobalSlru, 8);
    let slru_scan = replay_policy(&trace, CachePolicy::GlobalSlruScan, 8);

    // Hot warmup: 6 misses, 6 hits. Post-scan: SLRU keeps all 6 hot experts
    // (12/18 decode hits), while LRU evicts all 6 (6/18 decode hits).
    assert_eq!(lru.decode.hits, 6, "LRU must lose hot set to scan");
    assert_eq!(plru.decode.hits, 6, "per-layer LRU must lose hot set");
    assert_eq!(slru.decode.hits, 12, "SLRU must preserve all 6 hot experts");
    assert_eq!(
        slru_scan.decode.hits, 12,
        "SLRU-scan must preserve all 6 hot experts"
    );
    assert!(slru.decode.hit_rate > lru.decode.hit_rate);
    assert!(slru_scan.decode.hit_rate > lru.decode.hit_rate);
    assert!(slru.optimistic_layer_hit_rate > lru.optimistic_layer_hit_rate);
    assert!(slru_scan.optimistic_layer_hit_rate > lru.optimistic_layer_hit_rate);
}

#[test]
fn global_pool_redistributes_capacity_across_skewed_layers() {
    // Layer 0 actively rotates through 6 experts; layer 1 uses only 2 experts.
    // Total budget = 8 (4 slots/layer equivalent). Per-layer caps at 4 each,
    // thrashing layer 0 and wasting 2 slots in layer 1. Global pools hold all 8.
    let mut passes = Vec::new();
    for round in 0..8 {
        let e0 = round % 6;
        let e1 = round % 2;
        passes.push(ReplayPass {
            phase: Phase::Decode,
            layer: 0,
            tokens: vec![vec![e0]],
        });
        passes.push(ReplayPass {
            phase: Phase::Decode,
            layer: 1,
            tokens: vec![vec![e1]],
        });
    }
    let trace = ReplayTrace {
        num_layers: 2,
        num_experts: 8,
        top_k: 1,
        expert_bytes: Some(1024),
        source: "test:skew".into(),
        passes,
    };

    let plru = replay_policy(&trace, CachePolicy::PerLayerLru, 8);
    let plfu = replay_policy(&trace, CachePolicy::PerLayerLfu, 8);
    let glru = replay_policy(&trace, CachePolicy::GlobalLru, 8);
    let gslru = replay_policy(&trace, CachePolicy::GlobalSlru, 8);

    // After 6+2=8 cold misses, global pools hit every remaining step (8/16 = 0.5).
    assert_eq!(glru.decode.hits, 8);
    assert_eq!(gslru.decode.hits, 8);
    assert!(glru.decode.hit_rate > plru.decode.hit_rate);
    assert!(gslru.decode.hit_rate > plfu.decode.hit_rate);
    assert!(glru.optimistic_layer_hit_rate > plru.optimistic_layer_hit_rate);
    assert_eq!(plru.layer_residency.min, 2);
    assert_eq!(plru.layer_residency.max, 4);
    assert_eq!(glru.layer_residency.min, 2);
    assert_eq!(glru.layer_residency.max, 6);
    assert!(glru.layer_residency.max > glru.layer_residency.min);
    assert_eq!(glru.budget_bytes, Some(8192));
}

#[test]
fn optimistic_layer_and_token_hit_rates_hit_exact_bounds() {
    // 2 layers, top-2. Every token selects {0, 1} on both layers.
    let mut passes = Vec::new();
    for _ in 0..4 {
        for layer in 0..2 {
            passes.push(ReplayPass {
                phase: Phase::Decode,
                layer,
                tokens: vec![vec![0, 1]],
            });
        }
    }
    let trace = ReplayTrace {
        num_layers: 2,
        num_experts: 8,
        top_k: 2,
        expert_bytes: None,
        source: "test:bounds".into(),
        passes,
    };

    // Budget covers all 4 (layer, expert) pairs: token 0 misses, tokens 1..4 all hit.
    let full = replay_policy(&trace, CachePolicy::GlobalSlru, 4);
    assert_eq!(full.decode_layer_calls, 8);
    assert_eq!(full.decode_layer_all_hits, 6);
    assert!((full.optimistic_layer_hit_rate - 0.75).abs() < 1e-12);
    assert_eq!(full.decode_tokens, 4);
    assert_eq!(full.decode_tokens_all_hits, 3);
    assert!((full.optimistic_token_hit_rate - 0.75).abs() < 1e-12);

    // Every step selects completely fresh experts -> 0 optimistic hits.
    let cold_passes: Vec<ReplayPass> = (0..4)
        .flat_map(|t| {
            [0, 1].into_iter().map(move |layer| ReplayPass {
                phase: Phase::Decode,
                layer,
                tokens: vec![vec![t * 2, t * 2 + 1]],
            })
        })
        .collect();
    let cold_trace = ReplayTrace {
        num_layers: 2,
        num_experts: 16,
        top_k: 2,
        expert_bytes: None,
        source: "test:cold".into(),
        passes: cold_passes,
    };
    let cold = replay_policy(&cold_trace, CachePolicy::GlobalSlru, 4);
    assert_eq!(cold.optimistic_layer_hit_rate, 0.0);
    assert_eq!(cold.optimistic_token_hit_rate, 0.0);

    // Budget smaller than top_k returns skipped.
    let tiny = replay_policy(&trace, CachePolicy::GlobalSlru, 1);
    assert!(tiny.skipped.is_some());
}

#[test]
fn parses_batches_v1_and_flat_trace_and_rejects_bad_ids() {
    let batches = json!({
        "num_layers": 2, "num_experts": 8, "top_k": 2,
        "batches": {"version": 1, "truncated": false, "rows": [
            {"phase": "prefill", "layer": 0, "token_count": 2, "completed": true, "routes": [[0, 1], [1, 2]]},
            {"phase": "decode", "layer": 0, "token_count": 1, "completed": true, "routes": [[0, 2]]},
            {"phase": "decode", "layer": 1, "token_count": 2, "completed": false, "routes": [[3, 4]]}
        ]}
    });
    let parsed = parse_capture_json(&batches).unwrap();
    assert_eq!(parsed.source, "capture:batches_v1");
    assert_eq!(parsed.passes.len(), 2, "incomplete row must be dropped");
    assert_eq!(parsed.passes[0].phase, Phase::Prefill);
    assert_eq!(parsed.passes[1].phase, Phase::Decode);

    // Flat trace with dense empty layer 0 skipped and layers 1,2 interleaved.
    let flat = json!({
        "num_layers": 3, "num_experts": 6, "top_k": 2,
        "trace": [[], [0, 1, 2, 3], [4, 5, 1, 2]]
    });
    let t = parse_capture_json(&flat).unwrap();
    assert_eq!(t.source, "capture:trace");
    assert_eq!(t.passes.len(), 4);
    assert_eq!(
        t.passes.iter().map(|p| p.layer).collect::<Vec<_>>(),
        vec![1, 2, 1, 2]
    );

    // Duplicate and out-of-range expert IDs must fail.
    let dup = json!({
        "num_layers": 1, "num_experts": 4, "top_k": 2,
        "trace": [[1, 1]]
    });
    assert!(parse_capture_json(&dup).is_err());

    let oob = json!({
        "num_layers": 1, "num_experts": 4, "top_k": 2,
        "trace": [[0, 4]]
    });
    assert!(parse_capture_json(&oob).is_err());
}

#[test]
fn verify_sharing_computes_exact_4way_coalesced_groups() {
    // One 5-token window where every token picks expert 0, and token 0..4 also pick 1..5.
    // Expert 0 has count 5 -> ceil(5/4) = 2 groups; experts 1..5 each have count 1 -> 1 group each.
    // Total unique experts = 6, total 4-way groups = 2 + 5 = 7 (out of 10 slots).
    let tokens = vec![vec![0, 1], vec![0, 2], vec![0, 3], vec![0, 4], vec![0, 5]];
    let trace = ReplayTrace {
        num_layers: 1,
        num_experts: 8,
        top_k: 2,
        expert_bytes: None,
        source: "test:verify".into(),
        passes: vec![ReplayPass {
            phase: Phase::Decode,
            layer: 0,
            tokens,
        }],
    };
    let rows = verify_sharing(&trace, &[4, 5]);
    assert_eq!(rows.len(), 2);

    // Width 4 window: {0:4, 1:1, 2:1, 3:1, 4:1} -> 5 unique, 1+1+1+1+1 = 5 4-way groups.
    assert_eq!(rows[0].width, 4);
    assert_eq!(rows[0].slots_per_window, 8);
    assert_eq!(rows[0].unique_experts_mean, 5.0);
    assert_eq!(rows[0].coalesced_4way_groups_mean, 5.0);
    assert!((rows[0].coalesced_4way_ratio - 5.0 / 8.0).abs() < 1e-12);

    // Width 5 window: expert 0 appears 5 times -> ceil(5/4) = 2, NOT 1!
    assert_eq!(rows[1].width, 5);
    assert_eq!(rows[1].slots_per_window, 10);
    assert_eq!(rows[1].unique_experts_mean, 6.0);
    assert_eq!(rows[1].coalesced_4way_groups_mean, 7.0);
    assert!((rows[1].coalesced_4way_ratio - 7.0 / 10.0).abs() < 1e-12);
}

#[cfg(target_os = "macos")]
fn tslab(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_tslab"))
        .args(args)
        .env(
            "TURBOSPARK_LAB_DIR",
            std::env::temp_dir().join("tslab-moe-cache-replay-test"),
        )
        .output()
        .expect("run tslab")
}

#[cfg(target_os = "macos")]
#[test]
fn cli_json_contract_for_inferrax_pinned_workflow_and_replay() {
    let pin = tslab(&["pinned", "--repo", "inferrax", "--json"]);
    assert!(
        pin.status.success(),
        "{}",
        String::from_utf8_lossy(&pin.stderr)
    );
    let pv: Value = serde_json::from_slice(&pin.stdout).unwrap();
    assert_eq!(pv["ok"], true);
    assert_eq!(pv["result"]["pinned"].as_array().unwrap().len(), 4);

    let wf = tslab(&["workflow", "--print", "moe-survey", "--json"]);
    assert!(
        wf.status.success(),
        "{}",
        String::from_utf8_lossy(&wf.stderr)
    );
    let wv: Value = serde_json::from_slice(&wf.stdout).unwrap();
    assert_eq!(wv["ok"], true);
    assert_eq!(wv["result"]["name"], "moe-survey");

    for model in ["shape:mistral_large5", "shape:qwen4exp"] {
        let out = tslab(&[
            "moe-cache-replay",
            "--model",
            model,
            "--routes",
            "zipf:1.1",
            "--prefill-tokens",
            "32",
            "--decode-tokens",
            "16",
            "--slots",
            "16,32",
            "--json",
        ]);
        assert!(
            out.status.success(),
            "{model}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        assert_eq!(
            stdout.lines().count(),
            1,
            "{model} printed multiple lines: {stdout}"
        );
        let v: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(v["schema"], "tslab/1");
        assert_eq!(v["ok"], true);
        assert_eq!(v["result"]["results"].as_array().unwrap().len(), 12);
        assert!(!v["result"]["verify_sharing"].as_array().unwrap().is_empty());
        assert_eq!(v["records"][0]["kind"], "moe_cache_replay");
    }
}
