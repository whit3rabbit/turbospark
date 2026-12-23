//! `turbospark-music`: the music generation command (MiniMax Music 3,
//! ACE-Step 1.5 Turbo and ACE Music V1 Flash, chosen by what the model
//! directory holds).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use audio::music::minimax_music3::{
    is_tiny_fixture_dims, FlowGuidance, FlowProfile, FlowSolver, Generation, Model,
    Music3Precision, StageTimings, TextGenerateRequest,
};
use audio::Waveform;
use catalog::Store;

#[path = "../out_path.rs"]
mod out_path;

const USAGE: &str = "\
turbospark-music: generate music (ACE-Step 1.5, ACE Music V1 Flash or
MiniMax Music 3)

USAGE:
    turbospark-music generate --model ALIAS_OR_DIR --caption TEXT \\
        (--lyrics TEXT | --lyrics-file PATH) --output WAV \\
        [--duration SECONDS] [--steps N] [--seed N] [--precision checkpoint|float32] \\
        [--wav-format pcm16|float32] [--timings] [--language CODE] \\
        [--flow-profile fast|exact|turbo] [--flow-uncond-interval N] \\
        [--flow-uncond-warmup N] [--flow-solver euler|ab2] \\
        [--source WAV [--cover-strength S] [--cover-noise-strength S]] \\
        [--variation-seed N --variation-strength S] \\
        [--source WAV --repaint-start S --repaint-end S [--repaint-strength S]] \\
        [--vae ALIAS_OR_DIR] \\
        [--dit ALIAS_OR_DIR [--guidance S] [--guidance-start T] [--guidance-end T]] \\
        [--planner ALIAS_OR_DIR] [--lora DIR [--lora-strength S]]

The model must be a pinned music profile installed by
`turbospark-model pull-audio` (minimax-music3-*, ace-step15-turbo,
ace-music-v1-flash-4bit), or a local model directory.

ACE Music V1 Flash (48 kHz stereo, Metal; by ACE Music, https://acemusic.ai):
a language model plans the song and writes it, then a transformer renders it.
It takes --caption, the lyrics (`[instrumental]` for none), --duration (up to
600 s; the model picks the length when unset), --language and --seed. Every
other option below is refused for it. Its license has terms of its own:
`turbospark-model pull-audio ace-music-v1-flash-4bit` prints them.

ACE-Step 1.5 Turbo (48 kHz stereo, Metal): --duration is required (up to
600 s) unless --source is given, --language sets the vocal language code
(default en), and the schedule is fixed at 8 steps with upstream's DCW
correction. The Music 3 options (--precision, --flow-*, --steps other than
8) are refused for it.
--source restyles a song: the new take keeps its melody, rhythm, structure
and length (so --duration is refused). The WAV is 5.12 to 300 s; mono is
duplicated, the first two channels are kept, other rates are resampled to
48 kHz. --cover-strength (0 to 1, default 0.5) is the share of the steps
that follow the source; --cover-noise-strength (0 to 1, default 0) starts
nearer the source's sound and runs fewer steps.
--variation-seed N with --variation-strength S (0 to 1) blends that seed's
noise into --seed's (upstream's retake variance): 0 is the --seed take, 1 is
the --variation-seed take, small values give a close variation of it.
--repaint-start S and --repaint-end S (seconds) with --source regenerate that
region of the song and keep the rest; an end past the song's end extends it
(up to 600 s). --repaint-strength (0 to 1, default 0.5) sets how much of the
source the region's edges keep: 0 the most, 1 the least. The cover strengths
do not apply to a repaint.
--vae ALIAS_OR_DIR replaces the checkpoint's VAE, which encodes --source and
decodes the song: ace-step15-scragvae (installed by `turbospark-model
pull-audio`) or a folder with config.json and diffusion_pytorch_model.safetensors.
--dit ALIAS_OR_DIR replaces the turbo DiT: ace-step15-sft, ace-step15-base,
ace-step15-xl-turbo, ace-step15-xl-sft or a folder with config.json,
model.safetensors (or shards listed in model.safetensors.index.json) and
silence_latent.pt. The SFT and base DiTs (2B or XL) run classifier-free
guidance (APG), two DiT forwards a step: --steps is 1 to 200 (default 32;
upstream's SFT preset uses 50), --guidance 1 to 15 (default 7, 1 is off),
applied at timesteps --guidance-start to --guidance-end (0 to 1, default 0
and 1; 1 is the noisy end), and DCW is off. Turbo and XL turbo run the fixed
8 steps and refuse the guidance flags.
--planner ALIAS_OR_DIR plans the song with the 5 Hz LM first:
ace-step15-lm-06b or a folder with config.json, model.safetensors and
tokenizer.json. It writes 5 audio codes a second from the caption, lyrics
and duration (upstream's LM settings: CFG 2, temperature 0.85, top-p 0.9,
seeded by --seed), and the song follows them on every step. It runs on the
CPU and is refused with --source.
--lora DIR runs a PEFT LoRA for the DiT beside it, as upstream does: a folder
with adapter_config.json and adapter_model.safetensors. --lora-strength (0 to
1, default 1) scales it; 0 is the DiT alone. Only plain LoRA loads; DoRA,
LoKr, rank or alpha patterns, trained biases or extra modules, unknown keys
and an adapter named for the other kind of DiT (turbo against SFT or base)
are refused.
The rest of this text describes MiniMax Music 3 (44.1 kHz stereo).
Lyrics are required. Use `[instrumental]` explicitly for instrumental output.
--wav-format pcm16 (default) rounds to 16-bit integers; float32 writes the
generated samples unrounded. --timings prints per-stage wall time and the
real-time factor to stderr.
With no --flow-profile, the checkpoint's declared profile is used. Ordinary
checkpoints default to fast. The marked Turbo candidate defaults to 8-step
Euler with both guidance branches on every step. --flow-profile fast integrates
the flow with second-order Adams-Bashforth, reuses the unconditional guidance
branch (interval 3, warmup 2), and runs 21 steps when --steps is not given: 30
DiT forwards instead of 60, about half the DiT time. It changes the audio and
does not follow MLX's trajectory. --flow-profile exact restores the reference:
Euler, both guidance branches every step, 30 steps by default.
--flow-uncond-interval N, --flow-uncond-warmup N and --flow-solver euler|ab2
override that part of the chosen profile. An explicit --steps is always used.
";

#[derive(Debug, Clone, PartialEq)]
struct GenerateOptions {
    model: String,
    caption: String,
    lyrics: String,
    duration: Option<f64>,
    steps: Option<usize>,
    seed: Option<u64>,
    output: PathBuf,
    precision: Music3Precision,
    wav_format: WavFormat,
    timings: bool,
    flow_profile: Option<FlowProfile>,
    flow_uncond_interval: Option<usize>,
    flow_uncond_warmup: Option<usize>,
    flow_solver: Option<FlowSolver>,
    /// Whether --precision was given (ACE-Step refuses it).
    precision_explicit: bool,
    /// ACE-Step vocal language code; Music 3 refuses it.
    language: Option<String>,
    /// ACE-Step restyle: the source song and its two strengths.
    source: Option<PathBuf>,
    cover_strength: Option<f32>,
    cover_noise_strength: Option<f32>,
    /// ACE-Step seed variation: the second seed and how much of it.
    variation_seed: Option<u64>,
    variation_strength: Option<f32>,
    /// ACE-Step repaint of the --source song: region and strength.
    repaint_start: Option<f64>,
    repaint_end: Option<f64>,
    repaint_strength: Option<f64>,
    /// ACE-Step VAE replacing the checkpoint's: an alias or a folder.
    vae: Option<String>,
    /// ACE-Step DiT replacing turbo (SFT or base): an alias or a folder.
    dit: Option<String>,
    /// ACE-Step 5 Hz LM planner: an alias or a folder.
    planner: Option<String>,
    /// ACE-Step DiT LoRA: a PEFT adapter folder, and its strength.
    lora: Option<String>,
    lora_strength: Option<f64>,
    /// ACE-Step SFT and base guidance scale and interval.
    guidance: Option<f32>,
    guidance_start: Option<f32>,
    guidance_end: Option<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WavFormat {
    Pcm16,
    Float32,
}

#[derive(Debug)]
enum Error {
    Usage(String),
    Failed(String),
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(Error::Usage(message)) => {
            eprintln!("{message}\n\n{USAGE}");
            ExitCode::from(2)
        }
        Err(Error::Failed(message)) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), Error> {
    let options = parse_args(args)?;
    let store = Store::default_store().map_err(Error::Failed)?;
    generate_to_file(&store, &options)
}

fn parse_args(args: &[String]) -> Result<GenerateOptions, Error> {
    if args.is_empty() || (args.len() == 1 && (args[0] == "--help" || args[0] == "-h")) {
        return Err(Error::Usage(USAGE.to_string()));
    }
    if args[0] != "generate" {
        return Err(Error::Usage(format!("unknown command {:?}", args[0])));
    }

    let mut model = None;
    let mut caption = None;
    let mut lyrics = None;
    let mut lyrics_file = None;
    let mut duration = None;
    let mut steps = None;
    let mut seed = None;
    let mut output = None;
    let mut precision = None;
    let mut wav_format = None;
    let mut timings = false;
    let mut flow_profile = None;
    let mut uncond_interval = None;
    let mut uncond_warmup = None;
    let mut flow_solver = None;
    let mut language = None;
    let mut source = None;
    let mut cover_strength = None;
    let mut cover_noise_strength = None;
    let mut variation_seed = None;
    let mut variation_strength = None;
    let mut repaint_start = None;
    let mut repaint_end = None;
    let mut repaint_strength = None;
    let mut vae = None;
    let mut dit = None;
    let mut planner = None;
    let mut lora = None;
    let mut lora_strength = None;
    let mut guidance = None;
    let mut guidance_start = None;
    let mut guidance_end = None;
    let mut index = 1usize;
    while index < args.len() {
        let flag = args[index].as_str();
        if flag == "--timings" {
            if timings {
                return Err(Error::Usage(
                    "--timings may be specified only once".to_string(),
                ));
            }
            timings = true;
            index += 1;
            continue;
        }
        let value = || -> Result<&str, Error> {
            args.get(index + 1)
                .map(String::as_str)
                .ok_or_else(|| Error::Usage(format!("{flag} requires a value")))
        };
        match flag {
            "--model" => set_once(&mut model, value()?.to_string(), flag)?,
            "--caption" => set_once(&mut caption, value()?.to_string(), flag)?,
            "--lyrics" => set_once(&mut lyrics, value()?.to_string(), flag)?,
            "--lyrics-file" => set_once(&mut lyrics_file, value()?.to_string(), flag)?,
            "--duration" => {
                let text = value()?;
                let parsed = text
                    .parse::<f64>()
                    .map_err(|_| Error::Usage(format!("--duration {text:?} is not a number")))?;
                set_once(&mut duration, parsed, flag)?;
            }
            "--steps" => {
                let text = value()?;
                let parsed = text.parse::<usize>().map_err(|_| {
                    Error::Usage(format!("--steps {text:?} is not a positive integer"))
                })?;
                set_once(&mut steps, parsed, flag)?;
            }
            "--seed" | "--variation-seed" => {
                let text = value()?;
                let parsed = text.parse::<u64>().map_err(|_| {
                    Error::Usage(format!("{flag} {text:?} is not an unsigned integer"))
                })?;
                if flag == "--seed" {
                    set_once(&mut seed, parsed, flag)?;
                } else {
                    set_once(&mut variation_seed, parsed, flag)?;
                }
            }
            "--precision" => {
                let selected = match value()? {
                    "checkpoint" => Music3Precision::Checkpoint,
                    "float32" => Music3Precision::Float32,
                    other => {
                        return Err(Error::Usage(format!(
                            "unknown precision {other:?}; expected checkpoint or float32"
                        )))
                    }
                };
                set_once(&mut precision, selected, flag)?;
            }
            "--wav-format" => {
                let selected = match value()? {
                    "pcm16" => WavFormat::Pcm16,
                    "float32" => WavFormat::Float32,
                    other => {
                        return Err(Error::Usage(format!(
                            "unknown WAV format {other:?}; expected pcm16 or float32"
                        )))
                    }
                };
                set_once(&mut wav_format, selected, flag)?;
            }
            "--flow-uncond-interval" | "--flow-uncond-warmup" => {
                let text = value()?;
                let parsed = text.parse::<usize>().map_err(|_| {
                    Error::Usage(format!("{flag} {text:?} is not a non-negative integer"))
                })?;
                if flag == "--flow-uncond-interval" {
                    set_once(&mut uncond_interval, parsed, flag)?;
                } else {
                    set_once(&mut uncond_warmup, parsed, flag)?;
                }
            }
            "--flow-profile" => {
                let selected = match value()? {
                    "fast" => FlowProfile::Fast,
                    "exact" => FlowProfile::Exact,
                    "turbo" => FlowProfile::Turbo,
                    other => {
                        return Err(Error::Usage(format!(
                            "unknown flow profile {other:?}; expected fast, exact or turbo"
                        )))
                    }
                };
                set_once(&mut flow_profile, selected, flag)?;
            }
            "--flow-solver" => {
                let selected = match value()? {
                    "euler" => FlowSolver::Euler,
                    "ab2" => FlowSolver::AdamsBashforth2,
                    other => {
                        return Err(Error::Usage(format!(
                            "unknown flow solver {other:?}; expected euler or ab2"
                        )))
                    }
                };
                set_once(&mut flow_solver, selected, flag)?;
            }
            "--output" => set_once(&mut output, PathBuf::from(value()?), flag)?,
            "--language" => set_once(&mut language, value()?.to_string(), flag)?,
            "--source" => set_once(&mut source, PathBuf::from(value()?), flag)?,
            "--vae" => set_once(&mut vae, value()?.to_string(), flag)?,
            "--dit" => set_once(&mut dit, value()?.to_string(), flag)?,
            "--planner" => set_once(&mut planner, value()?.to_string(), flag)?,
            "--lora" => set_once(&mut lora, value()?.to_string(), flag)?,
            "--guidance" => {
                let text = value()?;
                let parsed = text
                    .parse::<f32>()
                    .ok()
                    .filter(|v| (1.0..=15.0).contains(v))
                    .ok_or_else(|| {
                        Error::Usage(format!("{flag} {text:?} is not a number from 1 to 15"))
                    })?;
                set_once(&mut guidance, parsed, flag)?;
            }
            "--cover-strength"
            | "--cover-noise-strength"
            | "--variation-strength"
            | "--guidance-start"
            | "--guidance-end" => {
                let text = value()?;
                let parsed = text
                    .parse::<f32>()
                    .ok()
                    .filter(|v| (0.0..=1.0).contains(v))
                    .ok_or_else(|| {
                        Error::Usage(format!("{flag} {text:?} is not a number from 0 to 1"))
                    })?;
                match flag {
                    "--cover-strength" => set_once(&mut cover_strength, parsed, flag)?,
                    "--cover-noise-strength" => set_once(&mut cover_noise_strength, parsed, flag)?,
                    "--guidance-start" => set_once(&mut guidance_start, parsed, flag)?,
                    "--guidance-end" => set_once(&mut guidance_end, parsed, flag)?,
                    _ => set_once(&mut variation_strength, parsed, flag)?,
                }
            }
            "--lora-strength" => {
                let text = value()?;
                let parsed = text
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (0.0..=1.0).contains(v))
                    .ok_or_else(|| Error::Usage(format!("{flag} {text:?} is not 0 to 1")))?;
                set_once(&mut lora_strength, parsed, flag)?;
            }
            "--repaint-start" | "--repaint-end" | "--repaint-strength" => {
                let text = value()?;
                let parsed = text
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v >= 0.0)
                    .ok_or_else(|| {
                        Error::Usage(format!("{flag} {text:?} is not a number of 0 or more"))
                    })?;
                match flag {
                    "--repaint-start" => set_once(&mut repaint_start, parsed, flag)?,
                    "--repaint-end" => set_once(&mut repaint_end, parsed, flag)?,
                    _ => set_once(&mut repaint_strength, parsed, flag)?,
                }
            }
            "--help" | "-h" => return Err(Error::Usage(USAGE.to_string())),
            other if other.starts_with('-') => {
                return Err(Error::Usage(format!("unknown option {other:?}")))
            }
            other => return Err(Error::Usage(format!("unexpected argument {other:?}"))),
        }
        index += 2;
    }

    if lyrics.is_some() == lyrics_file.is_some() {
        return Err(Error::Usage(
            "provide exactly one of --lyrics or --lyrics-file".to_string(),
        ));
    }
    let lyrics = if let Some(lyrics) = lyrics {
        lyrics
    } else {
        let path = lyrics_file.expect("exactly one lyrics source was checked");
        std::fs::read_to_string(&path)
            .map_err(|error| Error::Usage(format!("reading lyrics file {path}: {error}")))?
    };
    // Explicit flags override the profile's solver and guidance schedule.
    let options = GenerateOptions {
        model: required(model, "--model")?,
        caption: required(caption, "--caption")?,
        lyrics,
        duration,
        steps,
        seed,
        output: required(output, "--output")?,
        precision: precision.unwrap_or(Music3Precision::Checkpoint),
        wav_format: wav_format.unwrap_or(WavFormat::Pcm16),
        timings,
        flow_profile,
        flow_uncond_interval: uncond_interval,
        flow_uncond_warmup: uncond_warmup,
        flow_solver,
        precision_explicit: precision.is_some(),
        language,
        source,
        cover_strength,
        cover_noise_strength,
        variation_seed,
        variation_strength,
        repaint_start,
        repaint_end,
        repaint_strength,
        vae,
        dit,
        planner,
        lora,
        lora_strength,
        guidance,
        guidance_start,
        guidance_end,
    };
    if options.variation_seed.is_some() != options.variation_strength.is_some() {
        return Err(Error::Usage(
            "--variation-seed and --variation-strength go together".to_string(),
        ));
    }
    let repaint_set = options.repaint_start.is_some()
        || options.repaint_end.is_some()
        || options.repaint_strength.is_some();
    if repaint_set {
        if options.repaint_start.is_none() || options.repaint_end.is_none() {
            return Err(Error::Usage(
                "--repaint-start and --repaint-end go together".to_string(),
            ));
        }
        if options.source.is_none() {
            return Err(Error::Usage(
                "--repaint-start and --repaint-end need --source".to_string(),
            ));
        }
        if options.cover_strength.is_some() || options.cover_noise_strength.is_some() {
            return Err(Error::Usage(
                "--cover-strength and --cover-noise-strength do not apply to a repaint".to_string(),
            ));
        }
    }
    if options.source.is_none()
        && (options.cover_strength.is_some() || options.cover_noise_strength.is_some())
    {
        return Err(Error::Usage(
            "--cover-strength and --cover-noise-strength need --source".to_string(),
        ));
    }
    if options.source.is_some() && options.duration.is_some() {
        return Err(Error::Usage(
            "--duration does not apply with --source; the source sets the length".to_string(),
        ));
    }
    if options.flow_uncond_interval == Some(0) {
        return Err(Error::Usage(
            "--flow-uncond-interval must be at least 1".to_string(),
        ));
    }
    // Family-specific bounds are checked once the model is known; these
    // hold for every music model.
    if options
        .duration
        .is_some_and(|d| !(d.is_finite() && d > 0.0))
    {
        return Err(Error::Usage(
            "--duration must be a positive number".to_string(),
        ));
    }
    if options.steps == Some(0) {
        return Err(Error::Usage("--steps must be at least 1".to_string()));
    }
    if options.output.as_os_str().is_empty() {
        return Err(Error::Usage("--output cannot be empty".to_string()));
    }
    Ok(options)
}

fn set_once<T>(slot: &mut Option<T>, value: T, flag: &str) -> Result<(), Error> {
    if slot.is_some() {
        return Err(Error::Usage(format!("{flag} may be specified only once")));
    }
    *slot = Some(value);
    Ok(())
}

fn required<T>(slot: Option<T>, flag: &str) -> Result<T, Error> {
    slot.ok_or_else(|| Error::Usage(format!("{flag} is required")))
}

fn text_request(options: &GenerateOptions) -> TextGenerateRequest {
    TextGenerateRequest {
        caption: options.caption.clone(),
        lyrics: options.lyrics.clone(),
        duration_seconds: options.duration,
        max_frames: None,
        context_size: None,
        steps: options.steps,
        seed: options.seed,
    }
}

fn resolve_audio_model(store: &Store, model: &str) -> Result<PathBuf, Error> {
    // An alias on a drive that is not plugged in says which drive (10.7)
    // rather than that no such model is installed.
    if let Some(message) = catalog::not_connected_message(model, catalog::ModelModality::Audio) {
        return Err(Error::Failed(message));
    }
    store.resolve_audio(model).ok_or_else(|| {
        Error::Failed(format!(
            "{model:?} is neither a directory nor an installed audio alias; run `turbospark-model list-audio`"
        ))
    })
}

fn is_tiny_fixture(path: &Path) -> Result<bool, Error> {
    let config_path = path.join("config.json");
    let bytes = std::fs::read(&config_path)
        .map_err(|error| Error::Failed(format!("reading {}: {error}", config_path.display())))?;
    let config: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|error| Error::Failed(format!("parsing {}: {error}", config_path.display())))?;
    let dimension = |key: &str| {
        config
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .and_then(|value| usize::try_from(value).ok())
    };
    Ok(match (dimension("hidden_size"), dimension("vocab_size")) {
        (Some(hidden), Some(vocab)) => is_tiny_fixture_dims(hidden, vocab),
        _ => false,
    })
}

fn generate_to_file(store: &Store, options: &GenerateOptions) -> Result<(), Error> {
    // Writing over the source would lose the only copy of the song.
    let source = options.source.as_deref();
    if source.is_some_and(|path| out_path::same_file(&options.output, path)) {
        return Err(Error::Usage("--output must differ from --source".into()));
    }
    out_path::check(&options.output).map_err(Error::Failed)?;
    let model_path = resolve_audio_model(store, &options.model)?;
    #[cfg(target_os = "macos")]
    if runtime::ace_step15::detect(&model_path) {
        let vae = options
            .vae
            .as_deref()
            .map(|vae| resolve_audio_model(store, vae))
            .transpose()?;
        let dit = options
            .dit
            .as_deref()
            .map(|dit| resolve_audio_model(store, dit))
            .transpose()?;
        let planner = options
            .planner
            .as_deref()
            .map(|planner| resolve_audio_model(store, planner))
            .transpose()?;
        return generate_ace(
            &model_path,
            vae.as_deref(),
            dit.as_deref(),
            planner.as_deref(),
            options,
        );
    }
    #[cfg(target_os = "macos")]
    if runtime::ace_flash_song::detect(&model_path) {
        return generate_flash(&model_path, options);
    }
    if options.language.is_some() {
        return Err(Error::Usage(
            "--language is an ACE-Step setting; MiniMax Music 3 does not take it".to_string(),
        ));
    }
    if options.source.is_some() {
        return Err(Error::Usage(
            "--source is an ACE-Step setting; MiniMax Music 3 does not take it".to_string(),
        ));
    }
    if options.variation_seed.is_some() {
        return Err(Error::Usage(
            "--variation-seed is an ACE-Step setting; MiniMax Music 3 does not take it".to_string(),
        ));
    }
    if options.repaint_start.is_some() {
        return Err(Error::Usage(
            "--repaint-start is an ACE-Step setting; MiniMax Music 3 does not take it".to_string(),
        ));
    }
    if options.vae.is_some() {
        return Err(Error::Usage(
            "--vae is an ACE-Step setting; MiniMax Music 3 does not take it".to_string(),
        ));
    }
    if options.dit.is_some() || guidance_set(options) {
        return Err(Error::Usage(
            "--dit and the guidance flags are ACE-Step settings; MiniMax Music 3 does not take them"
                .to_string(),
        ));
    }
    if options.planner.is_some() {
        return Err(Error::Usage(
            "--planner is an ACE-Step setting; MiniMax Music 3 does not take it".to_string(),
        ));
    }
    if options.lora.is_some() || options.lora_strength.is_some() {
        return Err(Error::Usage(
            "--lora and --lora-strength are ACE-Step settings; MiniMax Music 3 does not take them"
                .to_string(),
        ));
    }
    let request = text_request(options);
    request
        .validate()
        .map_err(|error| Error::Usage(error.to_string()))?;
    let (generated, timings) = if is_tiny_fixture(&model_path)? {
        Model::load_converted_with_precision(&model_path, options.precision)
            .and_then(|model| {
                let profile = options
                    .flow_profile
                    .unwrap_or_else(|| model.preferred_runner_profile());
                model.set_flow_profile(profile);
                if let Some(guidance) = guidance_override(options, profile) {
                    model.set_flow_guidance(guidance)?;
                }
                if let Some(solver) = options.flow_solver {
                    model.set_flow_solver(solver);
                }
                model.generate_text_timed(&request)
            })
            .map_err(|error| Error::Failed(error.to_string()))?
    } else {
        generate_metal(&model_path, &request, options.precision, options)?
    };
    let waveform = Waveform::new(generated.sample_rate, 2, generated.waveform)
        .map_err(|error| Error::Failed(error.to_string()))?;
    let encoded = match options.wav_format {
        WavFormat::Pcm16 => audio::write_wav_i16(&waveform),
        WavFormat::Float32 => audio::write_wav_f32(&waveform),
    };
    std::fs::write(&options.output, encoded)
        .map_err(|error| Error::Failed(format!("writing {}: {error}", options.output.display())))?;
    if options.timings {
        print_timings(&timings, generated.samples, generated.sample_rate);
    }
    println!(
        "wrote {} samples at {} Hz, stereo, to {}",
        generated.samples,
        generated.sample_rate,
        options.output.display()
    );
    Ok(())
}

/// Whether any ACE-Step SFT and base guidance flag was given.
fn guidance_set(options: &GenerateOptions) -> bool {
    options.guidance.is_some() || options.guidance_start.is_some() || options.guidance_end.is_some()
}

/// The Music 3 flags ACE-Step would otherwise ignore, which would look
/// like they worked, and the turbo DiT's own limits.
/// `guided`: the chosen DiT samples with guidance (SFT or base, 2B or XL).
/// Turbo and XL turbo do not, whether or not --dit names them.
fn ace_refusals(options: &GenerateOptions, guided: bool) -> Result<(), Error> {
    let music3_only = [
        (options.precision_explicit, "--precision"),
        (options.flow_profile.is_some(), "--flow-profile"),
        (
            options.flow_uncond_interval.is_some(),
            "--flow-uncond-interval",
        ),
        (options.flow_uncond_warmup.is_some(), "--flow-uncond-warmup"),
        (options.flow_solver.is_some(), "--flow-solver"),
    ];
    if let Some((_, flag)) = music3_only.iter().find(|(set, _)| *set) {
        return Err(Error::Usage(format!(
            "{flag} is a MiniMax Music 3 option; ACE-Step does not take it"
        )));
    }
    if options.lora_strength.is_some() && options.lora.is_none() {
        return Err(Error::Usage("--lora-strength needs --lora".to_string()));
    }
    if options.planner.is_some() && options.source.is_some() {
        return Err(Error::Usage(
            "--planner is for text2music; a restyle or repaint follows its --source".to_string(),
        ));
    }
    if guided {
        let max = audio::music::ace_step15::guidance::MAX_STEPS;
        if options.steps.is_some_and(|s| s > max) {
            return Err(Error::Usage(format!(
                "ACE-Step SFT and base take --steps 1 to {max}"
            )));
        }
        return Ok(());
    }
    if options.steps.is_some_and(|s| s != 8) {
        return Err(Error::Usage(
            "ACE-Step Turbo runs a fixed 8-step schedule; leave --steps unset or 8".to_string(),
        ));
    }
    if guidance_set(options) {
        return Err(Error::Usage(
            "the guidance flags need an SFT or base DiT (--dit); ACE-Step Turbo and XL turbo run \
             unguided"
                .to_string(),
        ));
    }
    Ok(())
}

/// A guided run's guidance, upstream's default for each unset flag;
/// `None` for turbo and XL turbo.
fn ace_guidance(
    options: &GenerateOptions,
    guided: bool,
) -> Option<audio::music::ace_step15::guidance::Guidance> {
    if !guided {
        return None;
    }
    let defaults = audio::music::ace_step15::guidance::Guidance::default();
    Some(audio::music::ace_step15::guidance::Guidance {
        scale: options.guidance.unwrap_or(defaults.scale),
        start: options.guidance_start.unwrap_or(defaults.start),
        end: options.guidance_end.unwrap_or(defaults.end),
    })
}

/// Whether the DiT folder samples with guidance, from its own config, as
/// the session decides it: SFT and base do, turbo and XL turbo do not.
fn dit_is_guided(dir: &Path) -> Result<bool, Error> {
    let path = dir.join("config.json");
    let text = std::fs::read_to_string(&path)
        .map_err(|error| Error::Usage(format!("{}: {error}", path.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| Error::Usage(format!("{}: {error}", path.display())))?;
    let config = audio::music::ace_step15::AceConfig::from_json(&value)
        .map_err(|error| Error::Usage(format!("{}: {error}", path.display())))?;
    Ok(!config.is_turbo)
}

#[cfg(target_os = "macos")]
fn generate_ace(
    path: &Path,
    vae: Option<&Path>,
    dit: Option<&Path>,
    planner: Option<&Path>,
    options: &GenerateOptions,
) -> Result<(), Error> {
    use audio::music::ace_step15::Stage;
    let guided = dit.map(dit_is_guided).transpose()?.unwrap_or(false);
    ace_refusals(options, guided)?;
    let guidance = ace_guidance(options, guided);
    if let Some(g) = guidance {
        g.check().map_err(|error| Error::Usage(error.to_string()))?;
    }
    // Read and check the source before the long model load.
    let source = options.source.as_deref().map(read_source).transpose()?;
    let duration = match (&source, options.duration) {
        (Some(_), _) => 0.0,
        (None, Some(duration)) => duration,
        (None, None) => {
            return Err(Error::Usage(
                "ACE-Step needs --duration SECONDS (up to 600)".to_string(),
            ))
        }
    };
    if duration > audio::music::ace_step15::pipeline::MAX_DURATION_SECONDS {
        return Err(Error::Usage(format!(
            "--duration {duration} exceeds ACE-Step's {} s",
            audio::music::ace_step15::pipeline::MAX_DURATION_SECONDS
        )));
    }
    let language = options.language.as_deref().unwrap_or("en");
    if language.is_empty()
        || language.len() > 16
        || !language
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(Error::Usage(
            "--language must be a short code such as en, zh or ja".to_string(),
        ));
    }
    let started = std::time::Instant::now();
    let mut runner = runtime::ace_step15::AceStep15Runner::open_with_lora(
        path,
        vae,
        dit,
        options.lora.as_deref().map(Path::new),
        runtime::ace_step15::Device::Metal,
    )
    .and_then(|runner| match planner {
        Some(dir) => runner.with_planner(dir),
        None => Ok(runner),
    })
    .map_err(|error| Error::Failed(error.to_string()))?;
    let loaded = started.elapsed();
    let request = runtime::ace_step15::Request {
        caption: &options.caption,
        lyrics: &options.lyrics,
        language,
        duration_seconds: duration,
        seed: options.seed.unwrap_or(0),
        bpm: None,
        key_scale: "",
        time_signature: "",
        shift: runtime::ace_step15::SHIFT,
        steps: guidance.and(options.steps),
        guidance,
        // Upstream runs DCW for turbo and not for the SFT and base DiTs.
        dcw: guidance.is_none(),
        source: source.as_ref().map(|wave| runtime::ace_step15::Source {
            pcm: &wave.samples,
            sample_rate: wave.sample_rate,
            channels: usize::from(wave.channels),
            // A repaint follows the source outside its region and takes
            // neither strength.
            cover_strength: if options.repaint_start.is_some() {
                1.0
            } else {
                options
                    .cover_strength
                    .unwrap_or(runtime::ace_step15::COVER_STRENGTH)
            },
            noise_strength: if options.repaint_start.is_some() {
                0.0
            } else {
                options
                    .cover_noise_strength
                    .unwrap_or(runtime::ace_step15::COVER_NOISE_STRENGTH)
            },
            vae_noise: None,
        }),
        variation: options
            .variation_seed
            .zip(options.variation_strength)
            .map(|(seed, strength)| runtime::ace_step15::Variation { seed, strength }),
        repaint: options.repaint_start.zip(options.repaint_end).map(
            |(start_seconds, end_seconds)| runtime::ace_step15::Repaint {
                start_seconds,
                end_seconds,
                strength: options
                    .repaint_strength
                    .unwrap_or(audio::music::ace_step15::repaint::DEFAULT_STRENGTH),
            },
        ),
        plan_with_lm: planner.is_some(),
        lora_strength: options.lora_strength,
    };
    let started = std::time::Instant::now();
    let rendered = runner
        .generate(&request, |stage| {
            match stage {
                Stage::Plan { index, total } if index % 25 == 0 || index == total => {
                    eprintln!("[ace-step] plan {index}/{total} codes");
                }
                Stage::Source { index, total } => {
                    eprintln!("[ace-step] source {}/{total}", index + 1);
                }
                Stage::Step { index, total } => {
                    eprintln!("[ace-step] step {}/{total}", index + 1);
                }
                _ => {}
            }
            true
        })
        .map_err(|error| Error::Failed(error.to_string()))?
        .ok_or_else(|| Error::Failed("ACE-Step generation stopped".to_string()))?;
    let elapsed = started.elapsed();
    if rendered.caption_truncated || rendered.lyrics_truncated {
        eprintln!(
            "note: the {} was cut to ACE-Step's token limit (256 caption, 2048 lyric tokens)",
            if rendered.caption_truncated {
                "caption"
            } else {
                "lyrics"
            }
        );
    }
    write_song(rendered, options, loaded, elapsed)
}

/// The first flag given that ACE Music V1 Flash has no use for. Taken
/// silently, it would look like it worked.
fn flash_refusal(options: &GenerateOptions) -> Option<&'static str> {
    let given = [
        (options.precision_explicit, "--precision"),
        (options.steps.is_some(), "--steps"),
        (options.flow_profile.is_some(), "--flow-profile"),
        (
            options.flow_uncond_interval.is_some(),
            "--flow-uncond-interval",
        ),
        (options.flow_uncond_warmup.is_some(), "--flow-uncond-warmup"),
        (options.flow_solver.is_some(), "--flow-solver"),
        (options.source.is_some(), "--source"),
        (options.variation_seed.is_some(), "--variation-seed"),
        (options.repaint_start.is_some(), "--repaint-start"),
        (options.vae.is_some(), "--vae"),
        (options.dit.is_some(), "--dit"),
        (guidance_set(options), "the guidance flags"),
        (options.planner.is_some(), "--planner"),
        (
            options.lora.is_some() || options.lora_strength.is_some(),
            "--lora",
        ),
    ];
    given.iter().find(|(set, _)| *set).map(|(_, flag)| *flag)
}

#[cfg(target_os = "macos")]
fn generate_flash(path: &Path, options: &GenerateOptions) -> Result<(), Error> {
    use runtime::ace_flash_song::{AceFlashRunner, Stage};
    use runtime::native_audio::{ace_flash_request, AudioRequest, AudioTask};
    if let Some(flag) = flash_refusal(options) {
        return Err(Error::Usage(format!(
            "ACE Music V1 Flash does not take {flag}"
        )));
    }
    let request = ace_flash_request(&AudioRequest {
        task: AudioTask::Music,
        caption: options.caption.clone(),
        lyrics: options.lyrics.clone(),
        duration_seconds: options.duration,
        language: options.language.clone(),
        steps: None,
        seed: options.seed,
        ..AudioRequest::default()
    })
    .map_err(Error::Usage)?;
    let started = std::time::Instant::now();
    let runner = AceFlashRunner::open(path).map_err(|error| Error::Failed(error.to_string()))?;
    let loaded = started.elapsed();
    let started = std::time::Instant::now();
    let mut reported = 0;
    let rendered = runner
        .generate(&request, |stage| {
            match stage {
                Stage::Write { written, .. } if written >= reported + 250 => {
                    reported = written;
                    eprintln!("[ace-flash] wrote {} s of music", written / 25);
                }
                Stage::Step { index, total } if index % 8 == 0 => {
                    eprintln!("[ace-flash] step {index}/{total}");
                }
                _ => {}
            }
            true
        })
        .map_err(|error| Error::Failed(error.to_string()))?
        .ok_or_else(|| Error::Failed("ACE Music Flash generation stopped".to_string()))?;
    let elapsed = started.elapsed();
    if rendered.caption_truncated || rendered.lyrics_truncated {
        eprintln!(
            "note: the {} was cut to ACE Music Flash's token limit (512 caption, 2048 lyric tokens)",
            if rendered.caption_truncated {
                "caption"
            } else {
                "lyrics"
            }
        );
    }
    write_song(rendered, options, loaded, elapsed)
}

/// Writes a finished ACE-Step or ACE Music Flash song, and its timings when
/// asked for.
#[cfg(target_os = "macos")]
fn write_song(
    rendered: runtime::ace_step15::Rendered,
    options: &GenerateOptions,
    loaded: std::time::Duration,
    elapsed: std::time::Duration,
) -> Result<(), Error> {
    let samples = rendered.interleaved.len() / 2;
    let waveform = Waveform::new(rendered.sample_rate, 2, rendered.interleaved)
        .map_err(|error| Error::Failed(error.to_string()))?;
    let encoded = match options.wav_format {
        WavFormat::Pcm16 => audio::write_wav_i16(&waveform),
        WavFormat::Float32 => audio::write_wav_f32(&waveform),
    };
    std::fs::write(&options.output, encoded)
        .map_err(|error| Error::Failed(format!("writing {}: {error}", options.output.display())))?;
    if options.timings {
        let audio_seconds = samples as f64 / f64::from(rendered.sample_rate);
        eprintln!(
            "timings: load {:.1} s, generate {:.1} s for {audio_seconds:.2} s of audio (RTF {:.2})",
            loaded.as_secs_f64(),
            elapsed.as_secs_f64(),
            elapsed.as_secs_f64() / audio_seconds
        );
    }
    println!(
        "wrote {samples} samples at {} Hz, stereo, to {}",
        rendered.sample_rate,
        options.output.display()
    );
    Ok(())
}

/// The restyle source: a WAV within ACE-Step's source limits.
#[cfg(target_os = "macos")]
fn read_source(path: &Path) -> Result<Waveform, Error> {
    let wave = audio::read_wav_f32(path)
        .map_err(|error| Error::Failed(format!("reading {}: {error}", path.display())))?;
    audio::music::ace_step15::source::check_source(
        wave.samples.len(),
        wave.sample_rate,
        usize::from(wave.channels),
    )
    .map_err(|error| Error::Usage(format!("--source: {error}")))?;
    Ok(wave)
}

fn print_timings(timings: &StageTimings, samples: usize, sample_rate: u32) {
    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
    let audio_seconds = samples as f64 / f64::from(sample_rate);
    eprintln!(
        "timings: total {:.0} ms for {audio_seconds:.2} s of audio (RTF {:.2}), {} AR frames, {} flow chunks",
        ms(timings.total),
        timings.total.as_secs_f64() / audio_seconds,
        timings.frames,
        timings.chunks
    );
    eprintln!(
        "  ar {:.0} ms: prefill {:.0}, lm_head {:.0}, sampling {:.0}, depth {:.0}, lm_decode {:.0}",
        ms(timings.autoregressive()),
        ms(timings.prefill),
        ms(timings.lm_head),
        ms(timings.sampling),
        ms(timings.depth),
        ms(timings.lm_decode)
    );
    eprintln!(
        "  flow {:.0} ms: condition {:.0}, dit {:.0}, vocoder {:.0}; stitch {:.0}; tokenize {:.0}",
        ms(timings.flow()),
        ms(timings.condition),
        ms(timings.dit),
        ms(timings.vocoder),
        ms(timings.stitch),
        ms(timings.tokenize)
    );
}

#[cfg(target_os = "macos")]
fn generate_metal(
    path: &Path,
    request: &TextGenerateRequest,
    precision: Music3Precision,
    options: &GenerateOptions,
) -> Result<(Generation, StageTimings), Error> {
    let runner = runtime::Music3Runner::open_with_precision(path, precision)
        .map_err(|error| Error::Failed(error.to_string()))?;
    let profile = options
        .flow_profile
        .unwrap_or_else(|| runner.preferred_runner_profile());
    if options.flow_profile.is_some() {
        runner.set_flow_profile(profile);
    }
    if let Some(guidance) = guidance_override(options, profile) {
        runner
            .set_flow_guidance(guidance)
            .map_err(|error| Error::Failed(error.to_string()))?;
    }
    if let Some(solver) = options.flow_solver {
        runner.set_flow_solver(solver);
    }
    eprintln!(
        "Music 3 Metal: {:.2} GiB resident weights",
        runner.resident_weight_bytes() as f64 / 1073741824.0
    );
    runner
        .generate_text_timed(request)
        .map_err(|error| Error::Failed(error.to_string()))
}

#[cfg(not(target_os = "macos"))]
fn generate_metal(
    _path: &Path,
    _request: &TextGenerateRequest,
    _precision: Music3Precision,
    _options: &GenerateOptions,
) -> Result<(Generation, StageTimings), Error> {
    Err(Error::Failed(
        "full-size Music 3 generation requires macOS and a Metal device".into(),
    ))
}

fn guidance_override(options: &GenerateOptions, profile: FlowProfile) -> Option<FlowGuidance> {
    if options.flow_uncond_interval.is_none() && options.flow_uncond_warmup.is_none() {
        return None;
    }
    let mut guidance = profile.guidance();
    guidance.uncond_interval = options
        .flow_uncond_interval
        .unwrap_or(guidance.uncond_interval);
    guidance.uncond_warmup = options.flow_uncond_warmup.unwrap_or(guidance.uncond_warmup);
    Some(guidance)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_args(model: String) -> Vec<String> {
        [
            "generate".to_string(),
            "--model".to_string(),
            model,
            "--caption".to_string(),
            "soft piano".to_string(),
            "--lyrics".to_string(),
            "[instrumental]".to_string(),
            "--duration".to_string(),
            "0.04".to_string(),
            "--steps".to_string(),
            "1".to_string(),
            "--seed".to_string(),
            "7".to_string(),
            "--output".to_string(),
            "song.wav".to_string(),
        ]
        .to_vec()
    }

    #[test]
    fn parser_leaves_checkpoint_profile_intact_and_accepts_named_overrides() {
        let args = base_args("tiny-model".to_string());
        let default = parse_args(&args).unwrap();
        assert_eq!(default.flow_profile, None);
        assert_eq!(default.flow_solver, None);
        assert_eq!(guidance_override(&default, FlowProfile::Fast), None);
        let mut exact = args.clone();
        exact.extend(["--flow-profile", "exact"].map(String::from));
        let exact = parse_args(&exact).unwrap();
        assert_eq!(exact.flow_profile, Some(FlowProfile::Exact));
        assert_eq!(exact.flow_solver, None);
        let mut turbo_args = args.clone();
        turbo_args.extend(["--flow-profile", "turbo"].map(String::from));
        let turbo = parse_args(&turbo_args).unwrap();
        assert_eq!(turbo.flow_profile, Some(FlowProfile::Turbo));
        assert_eq!(turbo.flow_profile.unwrap().solver(), FlowSolver::Euler);
        assert_eq!(guidance_override(&turbo, FlowProfile::Turbo), None);
        for bad in [["--flow-profile", "wrong"], ["--flow-profile", ""]] {
            let mut invalid = args.clone();
            invalid.extend(bad.map(String::from));
            assert!(parse_args(&invalid).is_err(), "{bad:?}");
        }
        let mut twice = args.clone();
        twice.extend(["--flow-profile", "fast", "--flow-profile", "exact"].map(String::from));
        assert!(parse_args(&twice).is_err());
    }

    #[test]
    fn explicit_flow_flags_override_the_profile_in_either_order() {
        let args = base_args("tiny-model".to_string());
        let mut reuse = args.clone();
        reuse.extend(["--flow-uncond-interval", "1", "--flow-solver", "euler"].map(String::from));
        let parsed = parse_args(&reuse).unwrap();
        assert_eq!(parsed.flow_profile, None);
        assert_eq!(parsed.flow_solver, Some(FlowSolver::Euler));
        assert_eq!(
            (
                guidance_override(&parsed, FlowProfile::Fast)
                    .unwrap()
                    .uncond_interval,
                guidance_override(&parsed, FlowProfile::Fast)
                    .unwrap()
                    .uncond_warmup
            ),
            (1, 2)
        );
        // An override given before --flow-profile exact still applies on top of it.
        let mut before = args.clone();
        before.extend(
            [
                "--flow-solver",
                "ab2",
                "--flow-uncond-warmup",
                "4",
                "--flow-profile",
                "exact",
            ]
            .map(String::from),
        );
        let parsed = parse_args(&before).unwrap();
        assert_eq!(parsed.flow_solver, Some(FlowSolver::AdamsBashforth2));
        assert_eq!(
            (
                guidance_override(&parsed, FlowProfile::Exact)
                    .unwrap()
                    .uncond_interval,
                guidance_override(&parsed, FlowProfile::Exact)
                    .unwrap()
                    .uncond_warmup
            ),
            (1, 4)
        );
        for bad in [
            ["--flow-uncond-interval", "0"],
            ["--flow-uncond-warmup", "x"],
            ["--flow-solver", "rk4"],
        ] {
            let mut invalid = args.clone();
            invalid.extend(bad.map(String::from));
            assert!(parse_args(&invalid).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn variation_flags_come_as_a_pair_with_a_strength_from_0_to_1() {
        let args = base_args("ace".to_string());
        let with = |extra: &[&str]| {
            let mut all = args.clone();
            all.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&all)
        };
        let plain = with(&[]).unwrap();
        assert_eq!(
            (plain.variation_seed, plain.variation_strength),
            (None, None)
        );
        let parsed = with(&["--variation-seed", "42", "--variation-strength", "0.25"]).unwrap();
        assert_eq!(
            (parsed.variation_seed, parsed.variation_strength),
            (Some(42), Some(0.25))
        );
        for bad in [
            &["--variation-seed", "42"][..],
            &["--variation-strength", "0.5"][..],
            &["--variation-seed", "-1", "--variation-strength", "0.5"][..],
            &["--variation-seed", "1", "--variation-strength", "1.5"][..],
        ] {
            assert!(with(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn restyle_flags_need_a_source_and_a_source_sets_the_length() {
        let mut args = base_args("ace".to_string());
        // base_args carries --duration, which a source replaces.
        let at = args.iter().position(|a| a == "--duration").unwrap();
        args.drain(at..at + 2);
        let with = |extra: &[&str]| {
            let mut all = args.clone();
            all.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&all)
        };
        let parsed = with(&["--source", "in.wav"]).unwrap();
        assert_eq!(parsed.source, Some(PathBuf::from("in.wav")));
        assert_eq!(
            (parsed.cover_strength, parsed.cover_noise_strength),
            (None, None)
        );
        let parsed = with(&[
            "--source",
            "in.wav",
            "--cover-strength",
            "1",
            "--cover-noise-strength",
            "0.25",
        ])
        .unwrap();
        assert_eq!(
            (parsed.cover_strength, parsed.cover_noise_strength),
            (Some(1.0), Some(0.25))
        );
        for bad in [
            &["--cover-strength", "0.5"][..],
            &["--cover-noise-strength", "0.5"],
            &["--source", "in.wav", "--cover-strength", "1.5"],
            &["--source", "in.wav", "--cover-noise-strength", "-0.1"],
            &["--source", "in.wav", "--cover-strength", "nan"],
            &["--source", "in.wav", "--duration", "10"],
        ] {
            assert!(with(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn repaint_flags_need_a_source_and_both_ends() {
        let mut args = base_args("ace".to_string());
        let at = args.iter().position(|a| a == "--duration").unwrap();
        args.drain(at..at + 2);
        let with = |extra: &[&str]| {
            let mut all = args.clone();
            all.extend(extra.iter().map(|s| s.to_string()));
            parse_args(&all)
        };
        let region = [
            "--source",
            "in.wav",
            "--repaint-start",
            "4",
            "--repaint-end",
            "40.5",
        ];
        let parsed = with(&region).unwrap();
        assert_eq!(
            (
                parsed.repaint_start,
                parsed.repaint_end,
                parsed.repaint_strength
            ),
            (Some(4.0), Some(40.5), None)
        );
        let mut strong = region.to_vec();
        strong.extend(["--repaint-strength", "0.3"]);
        assert_eq!(with(&strong).unwrap().repaint_strength, Some(0.3));
        for bad in [
            &["--repaint-start", "4", "--repaint-end", "8"][..],
            &["--source", "in.wav", "--repaint-start", "4"],
            &["--source", "in.wav", "--repaint-end", "8"],
            &["--source", "in.wav", "--repaint-strength", "0.5"],
            &[
                "--source",
                "in.wav",
                "--repaint-start",
                "-1",
                "--repaint-end",
                "8",
            ],
            &[
                "--source",
                "in.wav",
                "--repaint-start",
                "nan",
                "--repaint-end",
                "8",
            ],
            &[
                "--source",
                "in.wav",
                "--repaint-start",
                "1",
                "--repaint-end",
                "8",
                "--cover-strength",
                "1",
            ],
        ] {
            assert!(with(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn parser_requires_exactly_one_lyrics_source_and_valid_options() {
        let args = base_args("tiny-model".to_string());
        assert_eq!(parse_args(&args).unwrap().seed, Some(7));
        for lyrics_args in [
            Vec::<String>::new(),
            vec!["--lyrics-file".to_string(), "lyrics.txt".to_string()],
            vec![
                "--lyrics-file".to_string(),
                "lyrics.txt".to_string(),
                "--lyrics".to_string(),
                "[instrumental]".to_string(),
            ],
        ] {
            let mut invalid = args.clone();
            invalid.retain(|arg| arg != "--lyrics" && arg != "[instrumental]");
            invalid.extend(lyrics_args);
            assert!(parse_args(&invalid).is_err());
        }
        for (flag, value) in [("--steps", "0"), ("--duration", "NaN"), ("--seed", "-1")] {
            let mut invalid = args.clone();
            let index = invalid.iter().position(|arg| arg == flag).unwrap();
            invalid[index + 1] = value.to_string();
            assert!(parse_args(&invalid).is_err(), "{flag} {value}");
        }
    }

    #[test]
    fn precision_defaults_and_rejects_ambiguous_selection() {
        let args = base_args("tiny-model".to_string());
        assert_eq!(
            parse_args(&args).unwrap().precision,
            Music3Precision::Checkpoint
        );
        for (value, expected) in [
            ("checkpoint", Music3Precision::Checkpoint),
            ("float32", Music3Precision::Float32),
        ] {
            let mut selected = args.clone();
            selected.extend(["--precision".into(), value.into()]);
            assert_eq!(parse_args(&selected).unwrap().precision, expected);
            selected.extend(["--precision".into(), value.into()]);
            assert!(parse_args(&selected).is_err());
        }
        let mut invalid = args;
        invalid.extend(["--precision".into(), "bf16".into()]);
        assert!(parse_args(&invalid).is_err());
    }

    #[test]
    fn wav_format_and_timings_flags_parse_once() {
        let args = base_args("tiny-model".to_string());
        let defaults = parse_args(&args).unwrap();
        assert_eq!(defaults.wav_format, WavFormat::Pcm16);
        assert!(!defaults.timings);
        let mut selected = args.clone();
        selected.extend(["--wav-format".into(), "float32".into(), "--timings".into()]);
        let options = parse_args(&selected).unwrap();
        assert_eq!(options.wav_format, WavFormat::Float32);
        assert!(options.timings);
        let mut duplicate = selected.clone();
        duplicate.push("--timings".into());
        assert!(parse_args(&duplicate).is_err());
        let mut invalid = args;
        invalid.extend(["--wav-format".into(), "mp3".into()]);
        assert!(parse_args(&invalid).is_err());
    }

    #[test]
    fn float32_wav_keeps_samples_that_pcm16_rounds() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/testdata/minimax_music3/converted_plain");
        let mut decoded = vec![];
        for format in ["pcm16", "float32"] {
            let output = std::env::temp_dir()
                .join(format!("music3-format-{}-{format}.wav", std::process::id()));
            let mut args = base_args(model.to_string_lossy().into_owned());
            let index = args.iter().position(|s| s == "song.wav").unwrap();
            args[index] = output.to_string_lossy().into_owned();
            args.extend(["--wav-format".into(), format.into()]);
            generate_to_file(
                &Store::new(std::env::temp_dir()),
                &parse_args(&args).unwrap(),
            )
            .unwrap();
            decoded.push(audio::read_wav_f32_bytes(&std::fs::read(&output).unwrap()).unwrap());
            std::fs::remove_file(output).unwrap();
        }
        assert_eq!(decoded[0].samples.len(), decoded[1].samples.len());
        // PCM16 lands on multiples of 1/32768; the float file does not.
        let on_grid = |v: f32| (v * 32768.0 - (v * 32768.0).round()).abs() < 1e-3;
        assert!(decoded[0].samples.iter().copied().all(on_grid));
        assert!(!decoded[1].samples.iter().copied().all(on_grid));
        let worst = decoded[0]
            .samples
            .iter()
            .zip(&decoded[1].samples)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(worst <= 0.5 / 32768.0 + 1e-7, "pcm16 error {worst}");
    }

    /// --vae parses once and is an ACE-Step flag: MiniMax refuses it
    /// before generating instead of ignoring it.
    #[test]
    fn vae_flag_parses_once_and_music3_refuses_it() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/testdata/minimax_music3/converted_plain");
        let mut args = base_args(model.to_string_lossy().into_owned());
        args.extend(["--vae".into(), "ace-step15-scragvae".into()]);
        let options = parse_args(&args).unwrap();
        assert_eq!(options.vae.as_deref(), Some("ace-step15-scragvae"));
        let mut twice = args.clone();
        twice.extend(["--vae".into(), "other".into()]);
        assert!(parse_args(&twice).is_err());
        let Err(Error::Usage(message)) =
            generate_to_file(&Store::new(std::env::temp_dir()), &options)
        else {
            panic!("MiniMax must refuse --vae");
        };
        assert!(message.contains("--vae"), "{message}");
    }

    #[test]
    fn model_resolution_accepts_audio_aliases_and_explicit_directories() {
        let root =
            std::env::temp_dir().join(format!("turbospark-music-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let store = Store::new(&root);
        let alias_path = store.audio_install_path("minimax-music3-test");
        std::fs::create_dir_all(&alias_path).unwrap();
        let explicit = root.join("explicit-model");
        std::fs::create_dir_all(&explicit).unwrap();
        assert_eq!(
            resolve_audio_model(&store, "minimax-music3-test").unwrap(),
            alias_path
        );
        assert_eq!(
            resolve_audio_model(&store, explicit.to_str().unwrap()).unwrap(),
            explicit
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tiny_generation_routes_selected_precision() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/testdata/minimax_music3/precision/bf16");
        let mut outputs = vec![];
        for precision in ["checkpoint", "float32"] {
            let output = std::env::temp_dir().join(format!(
                "music3-precision-{}-{precision}.wav",
                std::process::id()
            ));
            let mut args = base_args(model.to_string_lossy().into_owned());
            let index = args.iter().position(|s| s == "song.wav").unwrap();
            args[index] = output.to_string_lossy().into_owned();
            args.extend(["--precision".into(), precision.into()]);
            generate_to_file(
                &Store::new(std::env::temp_dir()),
                &parse_args(&args).unwrap(),
            )
            .unwrap();
            outputs.push(std::fs::read(&output).unwrap());
            std::fs::remove_file(output).unwrap();
        }
        assert_ne!(
            outputs[0], outputs[1],
            "precision option must change the execution route"
        );
    }

    #[test]
    fn tiny_generation_writes_a_stereo_44100_wav() {
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/testdata/minimax_music3/converted_plain");
        let output = std::env::temp_dir().join(format!(
            "turbospark-music-output-{}.wav",
            std::process::id()
        ));
        let mut args = base_args(model.to_string_lossy().into_owned());
        let output_index = args.iter().position(|arg| arg == "song.wav").unwrap();
        args[output_index] = output.to_string_lossy().into_owned();
        let options = parse_args(&args).unwrap();
        generate_to_file(&Store::new(std::env::temp_dir()), &options).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        let decoded = audio::read_wav_f32_bytes(&bytes).unwrap();
        assert_eq!(decoded.sample_rate, 44_100);
        assert_eq!(decoded.channels, 2);
        assert!(!decoded.samples.is_empty());
        std::fs::remove_file(output).unwrap();
    }

    #[test]
    fn flash_refuses_every_option_it_would_ignore() {
        let args = |extra: &[&str]| -> Vec<String> {
            let base = [
                "generate",
                "--model",
                "ace-music-v1-flash-4bit",
                "--caption",
                "folk",
                "--lyrics",
                "[instrumental]",
                "--output",
                "song.wav",
            ];
            base.iter().chain(extra).map(|s| s.to_string()).collect()
        };
        for taken in [
            &[][..],
            &["--duration", "30", "--language", "ja", "--seed", "4"],
            &["--wav-format", "float32", "--timings"],
        ] {
            let options = parse_args(&args(taken)).unwrap();
            assert_eq!(flash_refusal(&options), None, "{taken:?}");
        }
        for refused in [
            &["--precision", "float32"][..],
            &["--steps", "16"],
            &["--flow-profile", "fast"],
            &["--flow-uncond-interval", "2"],
            &["--flow-uncond-warmup", "2"],
            &["--flow-solver", "euler"],
            &["--source", "a.wav"],
            &["--variation-seed", "1", "--variation-strength", "0.5"],
            &["--vae", "v"],
            &["--dit", "d"],
            &["--guidance", "3"],
            &["--planner", "p"],
            &["--lora", "l"],
        ] {
            let options = parse_args(&args(refused)).unwrap();
            assert!(flash_refusal(&options).is_some(), "{refused:?}");
        }
    }

    #[test]
    fn language_parses_and_ace_refuses_music3_options() {
        let mut args = base_args("ace".to_string());
        // base_args carries --steps 1, a Music 3 value; ACE needs 8 or none.
        let at = args.iter().position(|a| a == "--steps").unwrap();
        args.drain(at..at + 2);
        args.extend(["--language".to_string(), "zh".to_string()]);
        let options = parse_args(&args).unwrap();
        assert_eq!(options.language.as_deref(), Some("zh"));
        assert!(!options.precision_explicit);
        assert!(ace_refusals(&options, false).is_ok());
        for extra in [
            vec!["--precision", "float32"],
            vec!["--flow-profile", "exact"],
            vec!["--flow-uncond-interval", "2"],
            vec!["--flow-uncond-warmup", "1"],
            vec!["--flow-solver", "ab2"],
            vec!["--steps", "30"],
        ] {
            let mut with = args.clone();
            with.extend(extra.iter().map(|v| v.to_string()));
            let parsed = parse_args(&with).unwrap();
            assert!(
                ace_refusals(&parsed, false).is_err(),
                "{extra:?} should be refused for ACE"
            );
        }
        let mut eight = args.clone();
        eight.extend(["--steps".to_string(), "8".to_string()]);
        assert!(ace_refusals(&parse_args(&eight).unwrap(), false).is_ok());
        let mut twice = args.clone();
        twice.extend(["--language".to_string(), "en".to_string()]);
        assert!(parse_args(&twice).is_err());
    }

    /// Guidance follows the DiT's own config: XL turbo is turbo though it
    /// comes through --dit, XL SFT is guided.
    #[test]
    fn dit_guidance_comes_from_its_config() {
        let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/testdata/ace_step15_dit_xl/tiny_config.json");
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(tiny).unwrap()).unwrap();
        let dir = std::env::temp_dir().join(format!("ts-music-dit-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (turbo, guided) in [(true, false), (false, true)] {
            config["is_turbo"] = serde_json::json!(turbo);
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            assert_eq!(dit_is_guided(&dir).unwrap(), guided);
        }
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert!(dit_is_guided(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(dit_is_guided(&dir).is_err());
    }

    /// --dit lifts turbo's fixed steps and takes the guidance flags, which
    /// turbo and MiniMax refuse; unset flags fall back to upstream's.
    #[test]
    fn dit_takes_steps_and_guidance_that_turbo_refuses() {
        let mut args = base_args("ace".to_string());
        let at = args.iter().position(|a| a == "--steps").unwrap();
        args.drain(at..at + 2);
        let with = |extra: &[&str]| {
            let mut all = args.clone();
            all.extend(extra.iter().map(|v| v.to_string()));
            parse_args(&all)
        };
        for extra in [
            &["--guidance", "5"][..],
            &["--guidance-start", "0.2"],
            &["--guidance-end", "0.8"],
        ] {
            let turbo = with(extra).unwrap();
            assert!(ace_refusals(&turbo, false).is_err(), "{extra:?}");
            assert!(ace_guidance(&turbo, false).is_none());
            // XL turbo comes through --dit but is still turbo.
            let mut xl = extra.to_vec();
            xl.extend(["--dit", "ace-step15-xl-turbo"]);
            let xl = with(&xl).unwrap();
            assert!(
                matches!(ace_refusals(&xl, false), Err(Error::Usage(m)) if m.contains("XL turbo")),
                "{extra:?}"
            );
            assert!(ace_guidance(&xl, false).is_none());
        }
        let xl_steps = with(&["--dit", "ace-step15-xl-turbo", "--steps", "50"]).unwrap();
        assert!(ace_refusals(&xl_steps, false).is_err());
        let sft = with(&["--dit", "ace-step15-sft", "--steps", "50"]).unwrap();
        assert!(ace_refusals(&sft, true).is_ok());
        assert_eq!(
            ace_guidance(&sft, true),
            Some(audio::music::ace_step15::guidance::Guidance::default())
        );
        let set = with(&[
            "--dit",
            "ace-step15-base",
            "--guidance",
            "5.5",
            "--guidance-start",
            "0.2",
            "--guidance-end",
            "0.85",
        ])
        .unwrap();
        assert_eq!(
            ace_guidance(&set, true),
            Some(audio::music::ace_step15::guidance::Guidance {
                scale: 5.5,
                start: 0.2,
                end: 0.85
            })
        );
        let too_many = with(&["--dit", "ace-step15-sft", "--steps", "201"]).unwrap();
        assert!(ace_refusals(&too_many, true).is_err());
        for bad in [
            &["--guidance", "0.5"][..],
            &["--guidance", "16"],
            &["--guidance-start", "-0.1"],
            &["--guidance-end", "1.5"],
            &["--dit", "a", "--dit", "b"],
            &["--planner", "a", "--planner", "b"],
            &["--lora", "a", "--lora", "b"],
            &["--lora-strength", "1.5"],
            &["--lora-strength", "-0.1"],
            &["--lora-strength", "x"],
        ] {
            assert!(with(bad).is_err(), "{bad:?}");
        }
        // A LoRA and its strength; the strength alone is refused.
        let adapted = with(&["--lora", "my-lora", "--lora-strength", "0.4"]).unwrap();
        assert!(ace_refusals(&adapted, false).is_ok());
        assert_eq!(adapted.lora.as_deref(), Some("my-lora"));
        assert_eq!(adapted.lora_strength, Some(0.4));
        let alone = with(&["--lora-strength", "0.4"]).unwrap();
        assert!(
            matches!(ace_refusals(&alone, false), Err(Error::Usage(m)) if m.contains("--lora"))
        );
        // The planner is for text2music only.
        let planned = with(&["--planner", "ace-step15-lm-06b"]).unwrap();
        assert!(ace_refusals(&planned, false).is_ok());
        assert_eq!(planned.planner.as_deref(), Some("ace-step15-lm-06b"));
        let mut restyle = args.clone();
        let at = restyle.iter().position(|a| a == "--duration").unwrap();
        restyle.drain(at..at + 2);
        restyle.extend(["--planner", "x", "--source", "song.wav"].map(String::from));
        let restyle = parse_args(&restyle).unwrap();
        assert!(
            matches!(ace_refusals(&restyle, false), Err(Error::Usage(m)) if m.contains("--planner"))
        );
        assert!(parse_args(&{
            let mut music3 = base_args("minimax".to_string());
            music3.extend(["--dit".to_string(), "x".to_string()]);
            music3
        })
        .is_ok());
    }
}
