//! 5- and 6-bit matrices stored at their own width
//! (`Gemma4Quant::native_widths`): the source's planes reach the resident
//! index unchanged, only for a quant that asked, and never for the embedding
//! table. Offline, milliseconds.

use turbospark_repack::{
    build_resident_weights_bin_mixed, parse_header, parse_muse_glimmer_quantization,
    pass_through_packed, Gemma4Shards, MemoryRangeSource, ResidentEntrySpec, DTYPE_INT5_AFFINE,
    DTYPE_INT6_AFFINE,
};

const ROWS: usize = 4;
const COLS: usize = 256;

/// A one-tensor checkpoint: the blob and its three planes.
fn checkpoint(name: &str, bits: u32, group: usize) -> (Vec<u8>, [Vec<u8>; 3]) {
    let base = name.strip_suffix(".weight").unwrap();
    let plane =
        |seed: usize, n: usize| -> Vec<u8> { (0..n).map(|i| (i * 37 + seed) as u8).collect() };
    let packed = plane(1, ROWS * COLS * bits as usize / 8);
    let companions = ROWS * COLS / group * 2;
    let planes = [packed, plane(2, companions), plane(3, companions)];
    let shapes = [
        ("weight", "U32", COLS * bits as usize / 32),
        ("scales", "BF16", COLS / group),
        ("biases", "BF16", COLS / group),
    ];
    let mut header = serde_json::Map::new();
    let mut at = 0;
    for ((suffix, dtype, width), bytes) in shapes.iter().zip(&planes) {
        header.insert(
            format!("{base}.{suffix}"),
            serde_json::json!({"dtype": dtype, "shape": [ROWS, width],
                               "data_offsets": [at, at + bytes.len()]}),
        );
        at += bytes.len();
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut blob = (header.len() as u64).to_le_bytes().to_vec();
    blob.extend(header);
    blob.extend(planes.iter().flatten());
    (blob, planes)
}

fn stored(name: &str, bits: u32, group: usize, native: bool) -> (ResidentEntrySpec, [Vec<u8>; 3]) {
    let (blob, planes) = checkpoint(name, bits, group);
    let header = parse_header(&blob, 1 << 20).unwrap();
    let source = MemoryRangeSource::new(&blob);
    let config = serde_json::json!({"quantization": {"bits": bits, "group_size": group}});
    let mut quant = parse_muse_glimmer_quantization(&config.to_string(), false).unwrap();
    assert!(
        quant.native_widths,
        "the Muse parser asks for native widths"
    );
    quant.native_widths = native;
    let shards = Gemma4Shards::single(&header, &source);
    (pass_through_packed(&shards, name, &quant).unwrap(), planes)
}

const PROJECTION: &str = "language_model.model.layers.0.mlp.up_proj.weight";

#[test]
fn the_source_planes_are_stored_unchanged_and_load() {
    for (bits, tag) in [(5, DTYPE_INT5_AFFINE), (6, DTYPE_INT6_AFFINE)] {
        for group in [64, 128] {
            let (spec, planes) = stored(PROJECTION, bits, group, true);
            let bytes = build_resident_weights_bin_mixed(&[spec]);
            let dir = std::env::temp_dir().join(format!(
                "turbospark-native-width-{bits}-{group}-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join("model_weights.bin");
            std::fs::write(&path, &bytes).unwrap();
            let index = model_io::load_resident_index(&path).expect("the index validates");
            let e = &index.entries[PROJECTION];
            assert_eq!((e.dtype, e.shape.0, e.shape.1), (tag, 4, 256));
            for (at, want) in [e.file_offset, e.scale_offset, e.bias_offset]
                .iter()
                .zip(&planes)
            {
                let at = *at as usize;
                assert_eq!(&bytes[at..at + want.len()], &want[..]);
            }

            // Planes that fit neither group are refused, not read.
            let (spec, _) = stored(PROJECTION, bits, group, true);
            let (ResidentEntrySpec::Int5(mut t) | ResidentEntrySpec::Int6(mut t)) = spec else {
                panic!("{bits}-bit is not stored natively");
            };
            t.scales.pop();
            t.biases.pop();
            let short = if bits == 5 {
                ResidentEntrySpec::Int5(t)
            } else {
                ResidentEntrySpec::Int6(t)
            };
            std::fs::write(&path, build_resident_weights_bin_mixed(&[short])).unwrap();
            let err = model_io::load_resident_index(&path).unwrap_err();
            assert!(err.to_string().contains("affine planes"), "{err}");
            let _ = std::fs::remove_dir_all(dir);
        }
    }
}

/// Every other family's reader leaves the flag off and still widens, and the
/// embedding table widens even with it on: no lookup reads these widths.
#[test]
fn without_the_flag_or_for_the_embedding_the_tensor_widens_to_int8() {
    let embed = "language_model.model.embed_tokens.weight";
    for bits in [5, 6] {
        for (name, native) in [(PROJECTION, false), (embed, true)] {
            let (spec, _) = stored(name, bits, 64, native);
            assert!(matches!(spec, ResidentEntrySpec::Int8(_)), "{name} {bits}");
        }
    }
}
