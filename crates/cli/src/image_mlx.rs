//! Runs the image models and options that only MLX can draw, through the
//! `turbospark-image-mlx` helper the macOS app ships.

use std::ffi::OsString;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use image::install::{retained_source_path, ImageFamily};
use image::{ImageManifest, ImageProgress, ImageStage};

/// Names a helper to run in place of the installed app's, for development.
const HELPER_ENV: &str = "TURBOSPARK_IMAGE_MLX_BIN";
const HELPER: &str = "turbospark-image-mlx";

/// One `--lora`, checked as far as it can be without reading the file, which
/// the helper does.
#[derive(Debug)]
pub struct Lora {
    path: PathBuf,
    strength: f32,
}

/// The engine's limits (`LoRAInput` in swift/TurboSparkApp/Vendor/ImageLoRA).
const MAX_LORAS: usize = 8;
const MAX_LORA_STRENGTH: f32 = 4.0;

impl Lora {
    /// Reads `PATH[:STRENGTH]`. A file name may itself hold a colon, so a
    /// value that names a file is only a path.
    pub fn parse(value: &str) -> Result<Self, String> {
        let (path, strength) = match value.rsplit_once(':') {
            Some((path, strength)) if !Path::new(value).is_file() => {
                let strength = strength
                    .parse()
                    .map_err(|_| format!("--lora strength is not a number: {strength:?}"))?;
                (path, strength)
            }
            _ => (value, 1.0),
        };
        // Written so that NaN fails too.
        if !(-MAX_LORA_STRENGTH..=MAX_LORA_STRENGTH).contains(&strength) {
            return Err(format!(
                "--lora strength must be between -{MAX_LORA_STRENGTH} and {MAX_LORA_STRENGTH}, got {strength}"
            ));
        }
        if !Path::new(path).is_file() {
            return Err(format!("no LoRA file at {path}"));
        }
        Ok(Self {
            path: PathBuf::from(path),
            strength,
        })
    }

    pub fn check_count(loras: &[Self]) -> Result<(), String> {
        if loras.len() > MAX_LORAS {
            return Err(format!("at most {MAX_LORAS} LoRAs can be used at once"));
        }
        Ok(())
    }
}

/// What to draw. The model fixes everything else.
pub struct Drawing<'a> {
    pub prompt: &'a str,
    pub size: (u32, u32),
    pub seed: u64,
    pub loras: &'a [Lora],
}

/// An installed model the helper can draw.
pub struct MlxModel {
    pub family: ImageFamily,
    pub steps: u32,
    install: PathBuf,
    revision: String,
}

impl MlxModel {
    /// `None` for any other model, and for one that cannot be read, which the
    /// native path then reports. Z-Image runs natively unless a LoRA is asked
    /// for, which only the MLX engine applies.
    pub fn find(model_arg: &str, loras: &[Lora]) -> Option<Self> {
        let install = catalog::resolve_image_arg(model_arg);
        let manifest = ImageManifest::load(&install).ok()?;
        let family = manifest.family();
        match family {
            ImageFamily::AnimaTurbo | ImageFamily::QwenImage21Turbo => {}
            ImageFamily::ZImage if !loras.is_empty() => {}
            _ => return None,
        }
        Some(Self {
            family,
            steps: family.supported().scheduler_steps,
            install,
            revision: manifest.source.get("model_revision")?.as_str()?.to_string(),
        })
    }

    /// What each side must be a multiple of.
    pub fn side_multiple(&self) -> u32 {
        match self.family {
            ImageFamily::QwenImage21Turbo => 32,
            _ => 16,
        }
    }

    /// Draws one image into `png`. The helper is stopped once
    /// `interrupted` is set.
    pub fn generate(
        &self,
        drawing: &Drawing,
        png: &Path,
        interrupted: &AtomicBool,
        on_progress: impl Fn(ImageProgress),
    ) -> Result<(), String> {
        let source = retained_source_path(&self.install, &self.revision)
            .filter(|source| source.is_dir())
            .ok_or_else(|| {
                // `turbospark pull` keeps only the native form of Z-Image.
                let fix = match self.family {
                    ImageFamily::ZImage => "delete it and install it in the TurboSpark app",
                    _ => "delete that folder and pull the model again",
                };
                format!(
                    "{} has no source weights, which drawing {} on MLX needs; {fix}",
                    self.install.display(),
                    self.family
                )
            })?;
        let helper = helper_path()?;
        let mut command = Command::new(&helper);
        for lora in drawing.loras {
            // Strength first: a path can hold a colon, a number cannot.
            let mut value = OsString::from(format!("{}:", lora.strength));
            value.push(&lora.path);
            command.arg("--lora").arg(value);
        }
        let mut child = command
            .args(["--family", &self.family.to_string()])
            .arg("--source")
            .arg(&source)
            .args(["--prompt", drawing.prompt])
            .args(["--width", &drawing.size.0.to_string()])
            .args(["--height", &drawing.size.1.to_string()])
            .args(["--steps", &self.steps.to_string()])
            .args(["--seed", &drawing.seed.to_string()])
            .arg("--output")
            .arg(png)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("starting {}: {e}", helper.display()))?;
        let lines = BufReader::new(child.stdout.take().expect("stdout is piped")).lines();
        let child = Mutex::new(child);
        let done = AtomicBool::new(false);
        let status = thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    if interrupted.load(Ordering::Acquire) {
                        let _ = child.lock().unwrap().kill();
                        break;
                    }
                    thread::sleep(Duration::from_millis(20));
                }
            });
            for line in lines.map_while(Result::ok) {
                match parse_progress(&line) {
                    Some(progress) => on_progress(progress),
                    // MLX prints its own fatal errors here.
                    None => eprintln!("{line}"),
                }
            }
            // stdout has closed, so the helper is exiting and the lock is
            // not held long. The watcher can still need it until then.
            let status = child.lock().unwrap().wait();
            done.store(true, Ordering::Release);
            status
        })
        .map_err(|e| format!("waiting for {}: {e}", helper.display()))?;
        if interrupted.load(Ordering::Acquire) {
            return Err("image generation was cancelled".to_string());
        }
        if !status.success() {
            return Err(format!("{HELPER} failed ({status})"));
        }
        Ok(())
    }
}

fn parse_progress(line: &str) -> Option<ImageProgress> {
    let mut fields = line.strip_prefix("progress ")?.split(' ');
    let stage = match fields.next()? {
        "load" | "text_encoder" => ImageStage::TextEncoder,
        "transformer" => ImageStage::Transformer,
        "vae_decoder" => ImageStage::VaeDecoder,
        "png_encode" => ImageStage::PngEncode,
        _ => return None,
    };
    Some(ImageProgress {
        stage,
        completed: fields.next()?.parse().ok()?,
        total: fields.next()?.parse().ok()?,
    })
}

/// The helper in the app this command belongs to, or in the installed app.
fn helper_path() -> Result<PathBuf, String> {
    if let Some(path) = std::env::var_os(HELPER_ENV) {
        return Ok(PathBuf::from(path));
    }
    // Resolved first: Homebrew puts a link to this command on the PATH.
    let own = std::env::current_exe().and_then(|exe| exe.canonicalize());
    let contents = own
        .ok()
        .and_then(|exe| Some(exe.parent()?.parent()?.to_path_buf()));
    let installed = Path::new("/Applications/TurboSpark.app/Contents").to_path_buf();
    contents
        .into_iter()
        .chain([installed])
        .map(|contents| contents.join("Helpers").join(HELPER))
        .find(|helper| helper.is_file())
        .ok_or_else(|| {
            "this needs the TurboSpark app in /Applications, in the same version as this command"
                .to_string()
        })
}
