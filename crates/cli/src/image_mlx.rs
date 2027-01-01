//! Runs image models that only MLX can draw, through the
//! `turbospark-image-mlx` helper the macOS app ships.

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

/// An installed model the helper can draw.
pub struct MlxModel {
    pub family: ImageFamily,
    pub steps: u32,
    install: PathBuf,
    revision: String,
}

impl MlxModel {
    /// `None` for any other model, and for one that cannot be read, which the
    /// native path then reports.
    pub fn find(model_arg: &str) -> Option<Self> {
        let install = catalog::resolve_image_arg(model_arg);
        let manifest = ImageManifest::load(&install).ok()?;
        let family = manifest.family();
        if family != ImageFamily::AnimaTurbo {
            return None;
        }
        Some(Self {
            family,
            steps: family.supported().scheduler_steps,
            install,
            revision: manifest.source.get("model_revision")?.as_str()?.to_string(),
        })
    }

    /// Draws one image into `png`. The helper is stopped once
    /// `interrupted` is set.
    pub fn generate(
        &self,
        prompt: &str,
        (width, height): (u32, u32),
        seed: u64,
        png: &Path,
        interrupted: &AtomicBool,
        on_progress: impl Fn(ImageProgress),
    ) -> Result<(), String> {
        let source = retained_source_path(&self.install, &self.revision)
            .filter(|source| source.is_dir())
            .ok_or_else(|| {
                format!(
                    "{} has no source weights, which {} runs from; delete that folder and pull the model again",
                    self.install.display(),
                    self.family
                )
            })?;
        let helper = helper_path()?;
        let mut child = Command::new(&helper)
            .args(["--family", &self.family.to_string()])
            .arg("--source")
            .arg(&source)
            .args(["--prompt", prompt])
            .args(["--width", &width.to_string()])
            .args(["--height", &height.to_string()])
            .args(["--steps", &self.steps.to_string()])
            .args(["--seed", &seed.to_string()])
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
            "this model needs the TurboSpark app (0.21 or newer) in /Applications".to_string()
        })
}
