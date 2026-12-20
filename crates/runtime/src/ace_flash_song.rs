//! ACE Music V1 Flash on the native audio worker: one request to one song.
//!
//! The language model writes a plan and the song's music tokens, then the
//! transformer and the decoder render them window by window. The transformer
//! and the decoder stay loaded with the session. The language model is opened
//! for each song at the length that song needs and closed before rendering,
//! so its attention cache is never in memory beside a window's activations.
//!
//! Metal only: the language model has no host path.

use std::cell::Cell;
use std::path::{Path, PathBuf};

use audio::music::ace_flash::dit::{window_noise, DEFAULT_STEPS};
use audio::music::ace_flash::plan::{self, MAX_SECONDS};
use audio::music::ace_flash::prompt::TextTokenizer;
use audio::music::ace_flash::stages::{write, LmTokenizer, Progress, Sampling, Scores, Song};
use audio::music::ace_flash::timeline::{CONTEXT, DEFAULT_REDO, HOP, SAMPLE_RATE};
use audio::music::ace_flash::{
    encode_text, Decoder, DecoderConfig, Dit, FlashConfig, Placement, Text, Timeline,
};
use audio::music::ace_step15::transformer::Loader;
use audio::{Result as AudioResult, SpeechError};
use model_io::safetensors::SafetensorsFile;

use crate::ace_flash::{load_decoder, placement};
use crate::ace_flash_lm::AceFlashLm;
pub use crate::ace_step15::Rendered;

/// The persisted family string of the whole song engine. Its language model
/// is the chat-engine family `ace_flash_loop`.
pub const FAMILY: &str = "ace_flash";
/// Sampler intervals per window. The model was distilled for this schedule
/// and upstream offers no other.
pub const STEPS: usize = DEFAULT_STEPS;
/// Longest song in seconds.
pub const MAX_DURATION_SECONDS: f64 = MAX_SECONDS;

/// Files an install holds, relative to its root.
const LM: &str = "lm";
const FILES: [&str; 7] = [
    "lm/manifest.json",
    "lm/ace_flash_loop.json",
    "lm/tokenizer.json",
    "dit/config.json",
    "dit/weights.safetensors",
    "dit/tokenizer/tokenizer.json",
    "decoder/weights.safetensors",
];

/// The plan stage writes at most 1,024 tokens, and a given field may be put
/// back after the last of them.
const PLAN_ROOM: usize = 1024 + 128;

/// Whether `path` is an ACE Music V1 Flash install root, as the catalog
/// lays one out (`catalog::ace_flash_install`).
pub fn detect(path: &Path) -> bool {
    FILES.iter().all(|f| path.join(f).is_file())
}

/// Where a song is. Each is reported before its work starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Music tokens written out of the most this song may take; zero while
    /// the plan is being written.
    Write { written: usize, limit: usize },
    /// Encoding the description and lyrics for the transformer.
    Text,
    /// Transformer evaluations done, over every window of the song.
    Step { index: usize, total: usize },
    /// Decoding the last window. Earlier ones are decoded between steps.
    Decode,
}

/// Windows a song of `tokens` is rendered in: one of [`CONTEXT`] frames, then
/// one per [`HOP`] frames.
fn window_count(tokens: usize) -> usize {
    1 + tokens.saturating_sub(CONTEXT).div_ceil(HOP)
}

fn stopped() -> SpeechError {
    SpeechError::Unsupported {
        why: "ACE Music Flash: stopped".into(),
    }
}

/// The language model, asking `go_on` before every token: the plan stage has
/// no progress of its own, and may take several thousand tokens.
struct Watched<'a> {
    lm: AceFlashLm,
    go_on: &'a dyn Fn() -> bool,
}

impl Watched<'_> {
    fn check(&self) -> AudioResult<()> {
        (self.go_on)().then_some(()).ok_or_else(stopped)
    }
}

impl Scores for Watched<'_> {
    fn restart(&mut self, tokens: &[i32]) -> AudioResult<&[f32]> {
        self.check()?;
        self.lm.restart(tokens)
    }
    fn next(&mut self, token: i32) -> AudioResult<&[f32]> {
        self.check()?;
        self.lm.next(token)
    }
}

pub struct AceFlashRunner {
    root: PathBuf,
    at: Placement,
    dit: Dit,
    decoder: Decoder,
    lm_tokenizer: LmTokenizer,
    text_tokenizer: TextTokenizer,
}

fn json(path: &Path) -> AudioResult<serde_json::Value> {
    let bad = |why: String| SpeechError::BadConfig {
        field: path.display().to_string(),
        why,
    };
    let bytes = std::fs::read(path).map_err(|e| bad(e.to_string()))?;
    serde_json::from_slice(&bytes).map_err(|e| bad(e.to_string()))
}

fn weights(path: &Path) -> AudioResult<SafetensorsFile> {
    SafetensorsFile::open(path).map_err(|e| SpeechError::BadConfig {
        field: path.display().to_string(),
        why: e.to_string(),
    })
}

impl AceFlashRunner {
    /// Loads the transformer and the decoder of the install at `root`.
    pub fn open(root: &Path) -> AudioResult<Self> {
        if !detect(root) {
            return Err(SpeechError::BadConfig {
                field: root.display().to_string(),
                why: "not an ACE Music V1 Flash install (lm/, dit/, decoder/)".into(),
            });
        }
        let at = placement()?;
        let config = FlashConfig::from_json(&json(&root.join("dit/config.json"))?)?;
        let file = weights(&root.join("dit/weights.safetensors"))?;
        let dit = Dit::load(&loader(&file, &at), config, &at)?;
        let config = DecoderConfig::from_json(&json(&root.join("decoder/config.json"))?)?;
        let file = weights(&root.join("decoder/weights.safetensors"))?;
        Ok(Self {
            lm_tokenizer: LmTokenizer::load(&root.join(LM))?,
            text_tokenizer: TextTokenizer::load(&root.join("dit/tokenizer"))?,
            decoder: load_decoder(config, &file)?,
            root: root.into(),
            at,
            dit,
        })
    }

    /// Renders one request, peak at most 1. `progress` sees each stage first
    /// and cancels by returning false (`Ok(None)`).
    pub fn generate(
        &self,
        request: &plan::Request,
        progress: impl FnMut(Stage) -> bool,
    ) -> AudioResult<Option<Rendered>> {
        // Asked from inside the sampler's and the language model's loops, so
        // the answer is kept here rather than read out of their errors.
        let progress = std::cell::RefCell::new(progress);
        let cancelled = Cell::new(false);
        let report = |stage: Stage| -> AudioResult<()> {
            if !cancelled.get() && !(progress.borrow_mut())(stage) {
                cancelled.set(true);
            }
            if cancelled.get() {
                return Err(stopped());
            }
            Ok(())
        };
        match self.render(request, &report) {
            Ok(song) => Ok(Some(song)),
            Err(_) if cancelled.get() => Ok(None),
            Err(error) => Err(error),
        }
    }

    fn render(
        &self,
        request: &plan::Request,
        report: &dyn Fn(Stage) -> AudioResult<()>,
    ) -> AudioResult<Rendered> {
        let song = self.write(request, report)?;

        report(Stage::Text)?;
        let (caption, lyrics) = self.text_tokenizer.encode(&song.condition)?;
        let condition = {
            let file = weights(&self.root.join("dit/weights.safetensors"))?;
            let l = loader(&file, &self.at);
            let encode = |kind, ids: &[i32]| encode_text(&l, &self.dit.config, &self.at, kind, ids);
            self.dit.condition(
                &encode(Text::Caption, &caption.ids)?,
                &encode(Text::Lyrics, &lyrics.ids)?,
            )?
        };

        let tokens = &song.tokens;
        let total = window_count(tokens.len()) * 2 * STEPS;
        let mut done = 0;
        let noise = window_noise(request.seed);
        let mut timeline = Timeline::new(DEFAULT_REDO)?;
        let mut interleaved = Vec::new();
        while let Some(span) = timeline.next(tokens.len(), true) {
            let window = self.dit.window(&condition, &tokens[span.start..span.end])?;
            let latent = self.dit.sample(
                &window,
                timeline.reference(&span),
                span.redo,
                &noise,
                STEPS,
                |index, _| {
                    report(Stage::Step {
                        index: done + index,
                        total,
                    })
                },
            )?;
            done += 2 * STEPS;
            report(if span.last {
                Stage::Decode
            } else {
                Stage::Step { index: done, total }
            })?;
            let mut pcm = Vec::new();
            self.decoder
                .decode_from(&latent, timeline.decode_from(&span), |part| {
                    pcm.extend_from_slice(part);
                    Ok(())
                })?;
            interleaved.extend(timeline.accept(&span, &latent, pcm)?);
        }
        interleaved.extend(timeline.finish());
        limit_peak(&mut interleaved);
        Ok(Rendered {
            interleaved,
            sample_rate: SAMPLE_RATE,
            caption_truncated: caption.truncated,
            lyrics_truncated: lyrics.truncated,
        })
    }

    /// The plan and the music tokens, with the language model open only here.
    fn write(
        &self,
        request: &plan::Request,
        report: &dyn Fn(Stage) -> AudioResult<()>,
    ) -> AudioResult<Song> {
        let limit = request.token_limit()?;
        report(Stage::Write { written: 0, limit })?;
        let prompt = self.lm_tokenizer.encode(&request.prompt()?)?.len();
        let lm = AceFlashLm::open(
            &self.root.join(LM),
            model_io::ace_flash_lm(),
            None,
            prompt + PLAN_ROOM + limit,
        )
        .map_err(|e| SpeechError::Unsupported {
            why: format!("ACE Music Flash language model: {e}"),
        })?;
        let written = Cell::new(0);
        let go_on = || {
            report(Stage::Write {
                written: written.get(),
                limit,
            })
            .is_ok()
        };
        let mut lm = Watched { lm, go_on: &go_on };
        write(
            &mut lm,
            &self.lm_tokenizer,
            request,
            [Sampling::PLAN, Sampling::MUSIC],
            &mut |progress| {
                if let Progress::Tokens(tokens) = progress {
                    written.set(written.get() + tokens.len());
                }
                Ok(())
            },
        )
    }
}

/// Memory opening the session takes, for admission: the size of the two weight
/// files. On an M4 Max the footprint rose to 4.5 GiB while loading the pinned
/// files (6.1 GiB), and the open session then held 3.8 GiB.
pub fn open_bytes(root: &Path) -> Result<u64, String> {
    let mut total = 0u64;
    for file in ["dit/weights.safetensors", "decoder/weights.safetensors"] {
        let path = root.join(file);
        let meta = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        total = total.saturating_add(meta.len());
    }
    Ok(total)
}

/// Memory a song adds to the open session, for admission. The decoder sets the
/// peak: whole-process footprints of 6.4, 6.2 and 6.4 GiB for songs of 12, 31
/// and 89 s on an M4 Max, so at most 2.6 GiB over the open session. Two copies
/// of the samples take under 1 MiB a second. Longer songs were not measured.
pub fn run_bytes(duration_seconds: Option<f64>) -> u64 {
    let seconds = duration_seconds.unwrap_or(MAX_DURATION_SECONDS).max(0.0);
    (3u64 << 30).saturating_add(seconds.ceil() as u64 * (2 << 20))
}

fn loader<'a>(file: &'a SafetensorsFile, at: &Placement) -> Loader<'a> {
    match &at.compute {
        Some(compute) => Loader::with_backend(file, compute.clone()),
        None => Loader::cpu(file),
    }
}

/// Divides a song by its peak when that exceeds 1, as ACE-Step 1.5 does. The
/// raw decoder output can pass 1, and would clip in a 16-bit file. Upstream's
/// export sets a loudness instead; the app has its own loudness control.
fn limit_peak(pcm: &mut [f32]) {
    let peak = pcm.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 1.0 {
        pcm.iter_mut().for_each(|v| *v /= peak);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The progress total has to be the number of windows the timeline hands
    /// out, or the bar stops short or runs past its end.
    #[test]
    fn the_window_count_is_the_timelines() {
        for tokens in [2, 255, 256, 257, 750, 768, 769, 1280, 1281, 15_000] {
            let mut timeline = Timeline::new(DEFAULT_REDO).unwrap();
            let mut windows = 0;
            while let Some(span) = timeline.next(tokens, true) {
                windows += 1;
                let frames = span.end - span.start;
                let latent = vec![0.0; frames * 128];
                let samples = frames * 1920 - timeline.decode_from(&span);
                timeline
                    .accept(&span, &latent, vec![0.0; samples * 2])
                    .unwrap();
                assert!(windows <= 64, "{tokens} tokens never finish");
            }
            assert_eq!(windows, window_count(tokens), "{tokens} tokens");
        }
    }

    /// What a song of each measured length took has to fit its estimate on top
    /// of what the open session held.
    #[test]
    fn the_estimate_covers_every_measured_song() {
        let held = 3_871u64 << 20;
        for (seconds, peak) in [
            (12.0, 6_839_292_416u64),
            (30.64, 6_614_716_784),
            (89.36, 6_872_322_440),
        ] {
            assert!(held + run_bytes(Some(seconds)) >= peak, "{seconds} s");
        }
        assert_eq!(run_bytes(None), run_bytes(Some(600.0)));
        assert!(run_bytes(Some(600.0)) > run_bytes(Some(10.0)));
    }

    #[test]
    fn only_a_song_over_full_scale_is_turned_down() {
        let mut loud = vec![0.5, -1.25, 1.0];
        limit_peak(&mut loud);
        assert_eq!(loud, [0.4, -1.0, 0.8]);
        let mut quiet = vec![0.5, -0.75];
        limit_peak(&mut quiet);
        assert_eq!(quiet, [0.5, -0.75]);
    }

    #[test]
    fn an_install_needs_all_three_models() {
        let root = std::env::temp_dir().join(format!("ace-flash-detect-{}", std::process::id()));
        for (i, file) in FILES.iter().enumerate() {
            assert!(!detect(&root), "complete after {i} files");
            let path = root.join(file);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"x").unwrap();
        }
        assert!(detect(&root));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
