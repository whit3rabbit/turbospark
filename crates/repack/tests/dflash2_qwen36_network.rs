//! Network-gated proof that the Qwen3.6-35B-A3B DFlash2 drafter streams into
//! a `qwen36` (MoE) install beside the mlx trunk. The MoE sibling of
//! `dflash2_checkpoint_network.rs`; not run by default:
//!
//! ```sh
//! TURBOSPARK_QWEN36_DFLASH2_INSTALL_DIR=~/models/qwen36-35b-a3b-dflash2.gturbo \
//!   cargo test -p turbospark-repack --test dflash2_qwen36_network --release -- --ignored --nocapture
//! ```
//!
//! The trunk is `mlx-community/Qwen3.6-35B-A3B-4bit` at the pins
//! `qwen36_checkpoint_network.rs` asserts. The drafter is
//! `incoai/Qwen3.6-35B-A3B-DFlash2` (Apache-2.0) at a revision. Its tensor
//! layout is the 27B drafter's; its taps, mask id and depth are not, and no
//! tensor records them, so the test writes the drafter's `config.json` to
//! `dflash2/config.json` in the install, where the runtime reads them
//! (`DflashConfig::for_install`).

use std::collections::BTreeSet;
use std::path::PathBuf;

use turbospark_repack::{
    fetch_safetensors_header, parse_gemma4_quantization, parse_qwen_gdn_moe_config,
    write_qwen_gdn_moe_install_streamed, Gemma4Shards, HttpRangeSource, RangeSource,
    SafetensorsHeader, DFLASH_PREFIX,
};

const REPO_BASE: &str = "https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit/resolve/38740b847e4cb78f352aba30aa41c76e08e6eb46";
const MODEL_ID: &str = "mlx-community/Qwen3.6-35B-A3B-4bit";
const PINNED_INDEX_SHA256: &str =
    "0b28df60e33753a14e816d3b31577ae2c93884c58430a4a6de6ae9ea483842ea";

const DFLASH_BASE: &str = "https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2/resolve/51ef7b6923ad6c14cb1bb41c37a9041446496ab6";
/// One file, asserted so a re-upload fails before the 20 GB trunk stream.
const DFLASH_FILE_BYTES: u64 = 1_052_513_456;
/// 6 top-level tensors plus 15 per layer over 6 layers.
const DFLASH_TENSORS: usize = 96;
/// Trunk hidden 2048 times 8 taps.
const FC_COLS: u32 = 2048 * 8;

const DTYPE_INT4_AFFINE: u8 = 4;
const DTYPE_BF16: u8 = 1;

fn fetch(url: &str) -> Vec<u8> {
    let response = reqwest::blocking::Client::builder()
        .timeout(None)
        .build()
        .expect("client")
        .get(url)
        .send()
        .unwrap_or_else(|e| panic!("GET {url}: {e}"));
    assert!(
        response.status().is_success(),
        "GET {url}: HTTP {}",
        response.status()
    );
    response.bytes().expect("body").to_vec()
}

fn get(path: &str) -> Vec<u8> {
    fetch(&format!("{REPO_BASE}/{path}"))
}

fn install_dir() -> PathBuf {
    match std::env::var_os("TURBOSPARK_QWEN36_DFLASH2_INSTALL_DIR") {
        Some(dir) => {
            let dir = PathBuf::from(dir);
            std::fs::create_dir_all(&dir).expect("create install dir");
            dir
        }
        None => {
            let dir = std::env::temp_dir()
                .join(format!("turbospark-qwen36-dflash2-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            dir
        }
    }
}

#[test]
#[ignore = "streams the ~20 GB mlx MoE trunk plus the 1 GB DFlash2 drafter"]
fn repacks_the_qwen36_trunk_with_the_dflash2_drafter() {
    // 1. The trunk, at the headless test's pins.
    let index_bytes = get("model.safetensors.index.json");
    assert_eq!(
        model_io::hash_data(&index_bytes),
        PINNED_INDEX_SHA256,
        "model.safetensors.index.json does not match the pinned fingerprint"
    );
    let index: serde_json::Value = serde_json::from_slice(&index_bytes).expect("index json");
    let shard_names: BTreeSet<String> = index["weight_map"]
        .as_object()
        .expect("weight_map")
        .values()
        .map(|v| v.as_str().expect("shard name").to_string())
        .collect();
    assert_eq!(shard_names.len(), 4, "expected a four-shard checkpoint");
    let config = String::from_utf8(get("config.json")).expect("config utf8");
    let arch = parse_qwen_gdn_moe_config(&config).expect("config parses");
    assert_eq!(arch, model_io::qwen_gdn_moe_35b_a3b());
    let quant = parse_gemma4_quantization(&config).expect("quant parses");

    // 2. The drafter's config: the fields the runtime reads, and the conv
    //    and selector constants this port's kernels hardcode. Fails in KB.
    let dconfig_bytes = fetch(&format!("{DFLASH_BASE}/config.json"));
    let dconfig: serde_json::Value =
        serde_json::from_slice(&dconfig_bytes).expect("drafter config json");
    let d = &dconfig["dflash_config"];
    assert_eq!(d["conv_kernel_size"], 2, "conv_kernel_size moved");
    assert_eq!(d["conv_group_size"], 16, "conv_group_size moved");
    assert_eq!(d["selector_top_k"], 16, "selector_top_k moved");
    assert_eq!(d["selector_rank"], 256, "selector_rank moved");
    assert_eq!(
        d["target_layer_ids"],
        serde_json::json!([1, 6, 11, 16, 22, 27, 32, 37]),
        "target_layer_ids moved"
    );
    assert_eq!(d["mask_token_id"], 248_077, "mask_token_id moved");
    assert_eq!(dconfig["is_causal"], false, "the drafter became causal");
    assert_eq!(dconfig["num_hidden_layers"], 6);
    assert_eq!(dconfig["num_target_layers"], arch.num_layers);
    assert_eq!(dconfig["vocab_size"], arch.vocab_size);

    // 3. Sources: the trunk shards, then the drafter's single file, renamed
    //    onto `dflash.` (renaming the map moves no byte offset).
    let mut sources: Vec<HttpRangeSource> = shard_names
        .iter()
        .map(|name| HttpRangeSource::new(format!("{REPO_BASE}/{name}")))
        .collect();
    sources.push(HttpRangeSource::new(format!(
        "{DFLASH_BASE}/model.safetensors"
    )));
    let mut headers: Vec<SafetensorsHeader> = sources
        .iter()
        .map(|s| fetch_safetensors_header(s).expect("shard header"))
        .collect();
    let mut dheader = headers.pop().expect("drafter header");
    let declared: u64 = dheader
        .tensors
        .values()
        .map(|t| t.data_offsets.1)
        .max()
        .expect("tensors")
        + dheader.data_region_start();
    assert_eq!(declared, DFLASH_FILE_BYTES, "the drafter's file size moved");
    assert_eq!(dheader.tensors.len(), DFLASH_TENSORS, "inventory moved");
    let renamed = std::mem::take(&mut dheader.tensors)
        .into_iter()
        .map(|(name, info)| (format!("{DFLASH_PREFIX}{name}"), info))
        .collect();
    dheader.tensors = renamed;
    headers.push(dheader);

    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(sources.iter())
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .expect("no tensor name collides across shards");

    // 4. The install, then its sidecars: tokenizer files from the trunk, the
    //    drafter's config where the runtime looks for it.
    let dir = install_dir();
    eprintln!("installing to {}", dir.display());
    write_qwen_gdn_moe_install_streamed(&dir, &arch, MODEL_ID, &shards, &quant, |stage| {
        eprintln!("[repack] {stage}");
    })
    .expect("streamed install");
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ] {
        std::fs::write(dir.join(name), get(name)).expect("tokenizer sidecar");
    }
    std::fs::create_dir_all(dir.join("dflash2")).expect("dflash2 dir");
    std::fs::write(dir.join("dflash2/config.json"), &dconfig_bytes).expect("drafter config");

    // 5. Read it back.
    model_io::load_manifest(&dir, &arch, model_io::DEFAULT_MAX_BYTES)
        .expect("manifest validates against the production baseline");
    let resident_index =
        model_io::load_resident_index(&dir.join("model_weights.bin")).expect("resident index");
    let dflash = resident_index
        .entries
        .keys()
        .filter(|k| k.starts_with("dflash."))
        .count();
    assert_eq!(
        dflash, DFLASH_TENSORS,
        "the install does not carry exactly the drafter"
    );
    for name in [
        "dflash.candidate_selector.predecessor_codebook",
        "dflash.candidate_selector.successor_codebook",
        "dflash.layers.5.mlp_conv.base_kernel",
    ] {
        assert_eq!(resident_index.entries[name].dtype, DTYPE_BF16, "{name}");
    }
    for name in [
        "dflash.fc.weight",
        "dflash.layers.0.self_attn.q_proj.weight",
        "dflash.layers.5.mlp.down_proj.weight",
    ] {
        assert_eq!(
            resident_index.entries[name].dtype, DTYPE_INT4_AFFINE,
            "{name}"
        );
    }
    let fc = &resident_index.entries["dflash.fc.weight"];
    assert_eq!(
        (fc.shape.0, fc.shape.1),
        (2048, FC_COLS),
        "fc's shape moved"
    );
    // q is wider than hidden on this drafter (32 x 128 over 2048).
    let q = &resident_index.entries["dflash.layers.0.self_attn.q_proj.weight"];
    assert_eq!((q.shape.0, q.shape.1), (4096, 2048), "q_proj's shape moved");

    eprintln!(
        "SUCCESS: Qwen3.6-35B-A3B + DFlash2 drafter repacked into {}",
        dir.display()
    );
}
