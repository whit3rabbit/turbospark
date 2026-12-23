//! Builds a Muse Glimmer 1.5 install that carries Meta's DFlash2 drafter,
//! from two checkpoints already on disk. `#[ignore]`d: it reads 25 GB and
//! writes about 21 GB.
//!
//! ```sh
//! TURBOSPARK_MUSE15_CHECKPOINT=~/models/src-muse15-mlx4 \
//! TURBOSPARK_MUSE15_DFLASH2=~/models/src-muse15-dflash2 \
//! TURBOSPARK_MUSE15_DFLASH2_INSTALL_DIR=~/models/muse15-dflash2.gturbo \
//!   cargo test -p turbospark-repack --release --test muse_dflash2_local -- --ignored --nocapture
//! ```
//!
//! The trunk is `mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit` at `1ede117a`,
//! the drafter `meta-models/Muse-Glimmer-1.5-30B-assistant` at `f8417c12`.
//! The drafter's bare names are moved onto `dflash.` in its header, as
//! `dflash2_checkpoint_network.rs` does and for its reason. The install is
//! text only: the vision tower is left out.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Mutex;

use turbospark_repack::{
    fetch_safetensors_header, parse_gemma4_quantization, parse_muse_glimmer_config,
    write_muse_glimmer_install_streamed, DownloadError, Gemma4Shards, RangeSource, DFLASH_PREFIX,
};

/// 6 top-level tensors plus 15 per layer over 5 layers.
const DFLASH_TENSORS: usize = 81;
const DTYPE_INT4_AFFINE: u8 = 4;

struct FileSource(Mutex<std::fs::File>);

impl RangeSource for FileSource {
    fn read_range(&self, start: u64, end_exclusive: u64) -> Result<Vec<u8>, DownloadError> {
        let mut file = self.0.lock().unwrap();
        let mut bytes = vec![0u8; (end_exclusive - start) as usize];
        file.seek(SeekFrom::Start(start)).unwrap();
        file.read_exact(&mut bytes).unwrap();
        Ok(bytes)
    }
}

fn env_dir(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

#[test]
#[ignore = "needs both real checkpoints on disk (TURBOSPARK_MUSE15_CHECKPOINT, TURBOSPARK_MUSE15_DFLASH2)"]
fn repacks_muse15_with_its_drafter() {
    let trunk = env_dir("TURBOSPARK_MUSE15_CHECKPOINT");
    let drafter = env_dir("TURBOSPARK_MUSE15_DFLASH2");
    let out = env_dir("TURBOSPARK_MUSE15_DFLASH2_INSTALL_DIR");

    let config = std::fs::read_to_string(trunk.join("config.json")).unwrap();
    let arch = parse_muse_glimmer_config(&config).unwrap();
    let quant = parse_gemma4_quantization(&config).unwrap();

    let mut paths: Vec<PathBuf> = std::fs::read_dir(&trunk)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    paths.sort();
    assert_eq!(paths.len(), 4, "the trunk is a four-shard checkpoint");
    paths.push(drafter.join("model.safetensors"));

    let sources: Vec<FileSource> = paths
        .iter()
        .map(|p| FileSource(Mutex::new(std::fs::File::open(p).unwrap())))
        .collect();
    let mut headers: Vec<_> = sources
        .iter()
        .map(|s| fetch_safetensors_header(s).unwrap())
        .collect();
    let bare = std::mem::take(&mut headers.last_mut().unwrap().tensors);
    assert_eq!(bare.len(), DFLASH_TENSORS, "the drafter's inventory moved");
    headers.last_mut().unwrap().tensors = bare
        .into_iter()
        .map(|(name, info)| (format!("{DFLASH_PREFIX}{name}"), info))
        .collect();
    let shards = Gemma4Shards::new(
        headers
            .iter()
            .zip(&sources)
            .map(|(h, s)| (h, s as &dyn RangeSource))
            .collect(),
    )
    .unwrap();

    write_muse_glimmer_install_streamed(
        &out,
        &arch,
        "mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit",
        &shards,
        &quant,
        |line| eprintln!("{line}"),
    )
    .unwrap();
    for name in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
    ] {
        std::fs::copy(trunk.join(name), out.join(name)).unwrap();
    }
    // After the writer, which replaces the output directory.
    std::fs::create_dir_all(out.join("dflash2")).unwrap();
    std::fs::copy(drafter.join("config.json"), out.join("dflash2/config.json")).unwrap();

    model_io::load_manifest(&out, &arch, model_io::DEFAULT_MAX_BYTES).unwrap();
    let index = model_io::load_resident_index(&out.join("model_weights.bin")).unwrap();
    let carried = index
        .entries
        .keys()
        .filter(|k| k.starts_with(DFLASH_PREFIX));
    assert_eq!(carried.count(), DFLASH_TENSORS);
    let fc = &index.entries["dflash.fc.weight"];
    assert_eq!((fc.shape.0, fc.shape.1), (6656, 5 * 6656));
    assert_eq!(fc.dtype, DTYPE_INT4_AFFINE);
}
