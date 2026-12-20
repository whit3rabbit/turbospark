//! Test helpers shared by the ACE Flash parity tests.

use std::path::{Path, PathBuf};

pub fn testdata(folder: &str, name: &str) -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata");
    root.join(folder).join(name)
}

/// Shape and values of a C-ordered little-endian f32 or i32 `.npy`.
pub fn read_npy(path: &Path) -> (Vec<usize>, Vec<f32>) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
    let end = 10 + u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..end]).unwrap();
    assert!(header.contains("'fortran_order': False"), "{header}");
    let value: fn([u8; 4]) -> f32 = if header.contains("'<f4'") {
        f32::from_le_bytes
    } else {
        assert!(header.contains("'<i4'"), "{header}");
        |b| i32::from_le_bytes(b) as f32
    };
    let shape = header.split_once('(').unwrap().1.split_once(')').unwrap().0;
    let shape = shape.split(',').filter_map(|p| p.trim().parse().ok());
    let values = bytes[end..].chunks_exact(4);
    (
        shape.collect(),
        values.map(|c| value(c.try_into().unwrap())).collect(),
    )
}

/// Max absolute difference over the reference peak.
pub fn peak_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    // `max` drops NaN, so a non-finite result has to fail on its own.
    assert!(got.iter().all(|v| v.is_finite()), "non-finite output");
    let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let worst = got.iter().zip(want).map(|(a, b)| (a - b).abs());
    worst.fold(0.0f32, f32::max) / peak
}
