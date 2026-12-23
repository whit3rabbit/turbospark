use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::*;
use crate::ranged_download::{DownloadError, RangeSource};
use crate::safetensors_header::{parse_header, DEFAULT_MAX_HEADER_BYTES};
use crate::synthetic_tensors::{
    assemble_safetensors, deterministic_row, int4_triple, int8_triple, u16_le, Tensor,
};
use crate::synthetic_unlimited_ocr2::{install_checkpoint, trunk_tensors};

const VOCAB: i64 = 128;
const INT4: &str = r#"{"quantization": {"bits": 4, "group_size": 64}}"#;
/// How a selective conversion declares one 8-bit module.
const INT8_PROJECTOR: &str = r#"{"quantization": {"bits": 4, "group_size": 64,
    "projector.layers": {"bits": 8, "group_size": 64}}}"#;
const PROJECTOR: &str = "projector.layers.weight";
const ROWS: usize = 2;
const COLS: usize = 128;

struct Tmp(PathBuf);

impl Tmp {
    fn new(label: &str) -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "turbospark-uocr2-tower-{label}-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Counts tensor reads and fails any that touches one of `broken`.
struct Flaky<'a> {
    bytes: &'a [u8],
    broken: Vec<(u64, u64)>,
    reads: AtomicUsize,
}

impl<'a> Flaky<'a> {
    fn new(bytes: &'a [u8], broken: &[&str]) -> Self {
        let header = parse_header(bytes, DEFAULT_MAX_HEADER_BYTES).unwrap();
        Self {
            bytes,
            broken: broken
                .iter()
                .map(|name| header.absolute_range(name).unwrap())
                .collect(),
            reads: AtomicUsize::new(0),
        }
    }
}

impl RangeSource for Flaky<'_> {
    fn read_range(&self, start: u64, end: u64) -> Result<Vec<u8>, DownloadError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if self.broken.iter().any(|&(s, e)| start < e && s < end) {
            return Err(DownloadError::Cancelled);
        }
        Ok(self.bytes[start as usize..end as usize].to_vec())
    }
}

fn bf16(name: &str, shape: &[u64], seed: u64) -> Tensor {
    let count = shape.iter().product::<u64>() as usize;
    let values: Vec<u16> = deterministic_row(seed, count)
        .into_iter()
        .map(compute::f32_to_bf16)
        .collect();
    Tensor {
        name: name.to_string(),
        dtype: "BF16",
        shape: shape.to_vec(),
        bytes: u16_le(&values),
    }
}

/// The trunk, two small tower tensors and the given projector.
fn checkpoint(projector: Vec<Tensor>) -> Vec<u8> {
    let mut ts = trunk_tensors(VOCAB as usize);
    ts.push(bf16("sam_model.net_2.weight", &[4, 4], 71));
    ts.push(bf16("view_separator", &[8], 72));
    ts.extend(projector);
    assemble_safetensors(&ts)
}

fn int4_projector() -> Vec<Tensor> {
    int4_triple(PROJECTOR, ROWS, COLS, 73)
}

/// Every file below `dir`, by relative path.
fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, at: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(at).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let bytes = std::fs::read(&path).unwrap();
                out.insert(path.strip_prefix(root).unwrap().to_path_buf(), bytes);
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(dir, dir, &mut out);
    out
}

/// The projector as the runtime reads it: its indexed shape and FP16 bits.
fn written_projector(dir: &Path) -> (serde_json::Value, Vec<u16>) {
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(UOCR2_TOWER_INDEX)).unwrap()).unwrap();
    let entry = &index["projector.weight"];
    let start = entry["offset"].as_u64().unwrap() as usize;
    let bin = std::fs::read(dir.join(UOCR2_TOWER_BIN)).unwrap();
    let bits = bf16_bits(&bin[start..start + ROWS * COLS * 2]).collect();
    (entry["shape"].clone(), bits)
}

/// A cancel or a network error in the tower, on a first pull: nothing that
/// looks like an install, and the ranges already fetched are still there.
#[test]
fn a_failed_tower_leaves_a_first_install_unpublished() {
    let tmp = Tmp::new("first");
    let dir = tmp.0.join("model");
    std::fs::create_dir_all(dir.join(".download-cache")).unwrap();
    std::fs::write(dir.join(".download-cache/x"), "range").unwrap();
    std::fs::write(dir.join("tokenizer.json"), "{}").unwrap();
    let before = files(&tmp.0);

    let bytes = checkpoint(int4_projector());
    let source = Flaky::new(&bytes, &["view_separator"]);
    install_checkpoint(&dir, VOCAB, &bytes, &source, INT4).expect_err("the tower read fails");

    assert!(!dir.join("manifest.json").exists());
    assert_eq!(files(&tmp.0), before, "nothing added beside or inside it");
}

#[test]
fn a_failed_tower_keeps_the_install_it_was_to_replace() {
    let tmp = Tmp::new("replace");
    let dir = tmp.0.join("model");
    let bytes = checkpoint(int4_projector());
    install_checkpoint(&dir, VOCAB, &bytes, &Flaky::new(&bytes, &[]), INT4).unwrap();
    for name in ["manifest.json", UOCR2_TOWER_BIN, UOCR2_TOWER_INDEX] {
        assert!(dir.join(name).is_file(), "{name}");
    }
    assert!(model_io::DashConfig::load(&dir, 3, 32).is_ok());
    std::fs::create_dir_all(dir.join(".download-cache")).unwrap();
    std::fs::write(dir.join(".download-cache/x"), "range").unwrap();
    let before = files(&tmp.0);

    let source = Flaky::new(&bytes, &["sam_model.net_2.weight"]);
    install_checkpoint(&dir, VOCAB, &bytes, &source, INT4).expect_err("the tower read fails");
    assert!(files(&tmp.0) == before, "the old install changed");
}

#[test]
fn an_int4_projector_is_written_as_its_dequantized_values() {
    let tmp = Tmp::new("int4");
    let dir = tmp.0.join("model");
    let bytes = checkpoint(int4_projector());
    install_checkpoint(&dir, VOCAB, &bytes, &Flaky::new(&bytes, &[]), INT4).unwrap();
    let (shape, bits) = written_projector(&dir);
    assert_eq!(shape, serde_json::json!([ROWS, COLS]));
    for (r, row) in bits.chunks(COLS).enumerate() {
        // `int4_triple`'s row seed.
        let source = deterministic_row(73 + r as u64 * 97 + 1, COLS);
        for (c, (got, want)) in row.iter().zip(source).enumerate() {
            // Values span 2.0, so half a 15-step code is 0.067.
            let got = compute::f16_to_f32(*got);
            assert!((got - want).abs() < 0.08, "[{r},{c}] {got} against {want}");
        }
    }
}

#[test]
fn a_raw_projector_is_converted_like_any_other_tower_tensor() {
    let tmp = Tmp::new("raw");
    let dir = tmp.0.join("model");
    let raw = bf16(PROJECTOR, &[ROWS as u64, COLS as u64], 74);
    let want: Vec<u16> = bf16_bits(&raw.bytes)
        .map(|b| compute::f32_to_f16(compute::bf16_to_f32(b)))
        .collect();
    let bytes = checkpoint(vec![raw]);
    install_checkpoint(&dir, VOCAB, &bytes, &Flaky::new(&bytes, &[]), INT4).unwrap();
    let (shape, bits) = written_projector(&dir);
    assert_eq!(shape, serde_json::json!([ROWS, COLS]));
    assert_eq!(bits, want);
}

/// Refused by name off the header alone: the trunk is gigabytes.
#[test]
fn a_projector_layout_with_no_reader_is_refused_before_anything_is_read() {
    let int8 = || int8_triple(PROJECTOR, ROWS, COLS, 75);
    let mut no_biases = int4_projector();
    no_biases.pop();
    let mut half_quantized = int4_projector();
    half_quantized[0] = bf16(PROJECTOR, &[ROWS as u64, COLS as u64], 76);
    let mut short = int4_projector();
    short[0].bytes.truncate(4);
    for (label, projector, quant) in [
        ("declared 8-bit", int8(), INT8_PROJECTOR),
        ("undeclared 8-bit", int8(), INT4),
        (
            "4-bit planes declared 8-bit",
            int4_projector(),
            INT8_PROJECTOR,
        ),
        ("no biases", no_biases, INT4),
        ("raw weight with companions", half_quantized, INT4),
        ("fewer bytes than its shape", short, INT4),
    ] {
        let tmp = Tmp::new("layout");
        let dir = tmp.0.join("model");
        let bytes = checkpoint(projector);
        let source = Flaky::new(&bytes, &[]);
        let error = install_checkpoint(&dir, VOCAB, &bytes, &source, quant)
            .map(|_| ())
            .expect_err(label)
            .to_string();
        assert!(error.contains("projector"), "{label}: {error}");
        assert_eq!(source.reads.load(Ordering::Relaxed), 0, "{label}");
        assert!(files(&tmp.0).is_empty(), "{label}");
    }
}
