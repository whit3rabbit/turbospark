//! Parakeet TDT end-to-end run: `cargo run -p turbospark-audio --example
//! parakeet_transcribe -- <model_dir> <wav> [<wav> ...] [--clean]`. Input
//! audio is converted to mono 16 kHz PCM before inference. `--clean` selects
//! Fluid Speech Pro's clean transcript style and is refused by other
//! checkpoints.
//!
//! The model loads once for every WAV given: Redux expands its ternary
//! checkpoint at each load, which costs more than a short clip's decode.
//! With more than one WAV, a `WAV: <path>` line precedes each `TEXT: ` line.

use turbospark_audio::models::stt::{ParakeetTdt, TranscriptStyle};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let model_dir = std::path::PathBuf::from(args.next().expect("model dir"));
    let mut style = TranscriptStyle::Verbatim;
    let mut wavs: Vec<String> = Vec::new();
    for arg in args {
        match arg.as_str() {
            "--clean" => style = TranscriptStyle::Clean,
            other if other.starts_with("--") => {
                return Err(format!("unknown argument {other}").into())
            }
            _ => wavs.push(arg),
        }
    }
    if wavs.is_empty() {
        return Err("wav path".into());
    }
    let model = ParakeetTdt::open_with_style(&model_dir, style)?;
    for wav in &wavs {
        let input = turbospark_audio::read_wav_f32(std::path::Path::new(wav))?;
        let samples = turbospark_audio::to_mono_resampled(
            &input,
            16_000,
            &turbospark_audio::MonoResampleStrategy::SincHann(Default::default()),
        )?;
        if wavs.len() > 1 {
            println!("WAV: {wav}");
        }
        println!("TEXT: {}", model.transcribe(&samples, 16_000)?);
    }
    Ok(())
}
