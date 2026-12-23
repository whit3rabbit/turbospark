//! Tiny synthetic checkpoints for tests that compare a real loader and
//! forward pass with the pinned mlx-audio modules. `ramp` must stay equal to
//! `ramp` in `scripts/generate_stt_tiny_parity.py`, which prints the goldens.

use std::sync::atomic::{AtomicUsize, Ordering};

use turbospark_model_io::safetensors::SafetensorsFile;

use crate::stt::voxtral_realtime::tests_support::write_safetensors;

/// `0.5 * sin(phase + 0.37 * index)`, with the phase taken from the name so
/// no two tensors are equal.
pub(crate) fn ramp(name: &str, len: usize) -> Vec<f32> {
    let phase = name.bytes().map(u32::from).sum::<u32>() % 101;
    (0..len)
        .map(|index| (0.5 * (f64::from(phase) + 0.37 * index as f64).sin()) as f32)
        .collect()
}

/// Writes one F32 ramp per `(name, shape)` and opens the file.
pub(crate) fn ramp_checkpoint(tensors: &[(String, Vec<usize>)]) -> SafetensorsFile {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "turbospark_stt_ramp_{}_{}.safetensors",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let tensors: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(name, shape)| {
            let bytes = ramp(name, shape.iter().product())
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            (name.as_str(), "F32", shape.clone(), bytes)
        })
        .collect();
    write_safetensors(&path, &tensors);
    let file = SafetensorsFile::open(&path).expect("tiny checkpoint opens");
    // The mapping outlives the directory entry.
    let _ = std::fs::remove_file(&path);
    file
}

pub(crate) fn assert_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "{label}[{index}]: {a} vs {e}, row {actual:?}"
        );
    }
}
