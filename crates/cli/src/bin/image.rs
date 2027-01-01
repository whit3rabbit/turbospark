//! Image generation CLI for the frozen IG2 envelope.

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use image::{
    build_image_install, generate, CancellationToken, CpuReferenceBackend, ImageBackend,
    ImageInstallSpec, ImageManifest, ImageProgress, ImageRequest, IMAGE_HEIGHT, IMAGE_QUANTIZATION,
    IMAGE_STEPS, IMAGE_WIDTH,
};
use indicatif::{ProgressBar, ProgressStyle};

#[path = "../image_mlx.rs"]
mod image_mlx;
#[path = "../out_path.rs"]
mod out_path;

const USAGE: &str = "\
usage: turbospark-image generate --model MODEL --prompt TEXT --output PNG [OPTIONS]
       turbospark-image pack --source ROOT --output INSTALL --model-id ID --model-revision REV

Generates one PNG using native Metal on macOS. The default is 1024x1024; sizes
from 512 to 1024 pixels per side are supported in multiples of 16, up to
1024x1024 total pixels. The CPU reference backend is diagnostic-only.
Anima Turbo, Qwen-Image 2.1 Turbo and every --lora run on MLX through the
TurboSpark app, which must be installed.

Required:
    --model PATH|ALIAS        complete image install, or its local-store alias
    --prompt TEXT             prompt to condition
    --output PATH             new PNG path, never overwritten

Options:
    --seed U64                explicit seed, generated when omitted
    --width PIXELS            output width (512..=1024, multiple of 16)
    --height PIXELS           output height (512..=1024, multiple of 16)
    --steps N                 only the model's own count is supported: 9 for
                              Z-Image Turbo, 8 for the others (the default)
    --lora PATH[:STRENGTH]    draw with a LoRA, a .safetensors file made for
                              the model: Anima Turbo, Z-Image Turbo or
                              Qwen-Image 2.1 Turbo (strength 1 when omitted;
                              repeat it for up to 8)
    --backend native|reference
                              native Metal (default), or explicit CPU reference
                              (reference backend supports 1024x1024 only)
    --help                    print this help

Pack source components into a complete checked image install:
    --source ROOT             Diffusers export with tokenizer/, text_encoder/,
                              transformer/, scheduler/, and vae/ components
    --output INSTALL          new install directory, never overwritten
    --model-id ID             source model identifier
    --model-revision REV      immutable source revision
";

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|arg| arg == "--help" || arg == "-h") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let result = match args.first().map(String::as_str) {
        Some("generate") => run_generate(&args[1..]),
        Some("pack") => run_pack(&args[1..]),
        _ => Err(format!(
            "expected the generate or pack subcommand\n\n{USAGE}"
        )),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run_pack(args: &[String]) -> Result<(), String> {
    let mut source = None;
    let mut output = None;
    let mut model_id = None;
    let mut model_revision = None;
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = |index: &mut usize| -> Result<String, String> {
            *index += 1;
            args.get(*index)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--source" => source = Some(PathBuf::from(value(&mut index)?)),
            "--output" => output = Some(PathBuf::from(value(&mut index)?)),
            "--model-id" => model_id = Some(value(&mut index)?),
            "--model-revision" => model_revision = Some(value(&mut index)?),
            other => return Err(format!("unknown option {other}")),
        }
        index += 1;
    }
    let spec = ImageInstallSpec {
        source_root: source.ok_or_else(|| "--source is required".to_string())?,
        // The packer checks `output_root.parent()`, which a bare name has as "".
        output_root: out_path::with_parent(
            &output.ok_or_else(|| "--output is required".to_string())?,
        ),
        model_id: model_id.ok_or_else(|| "--model-id is required".to_string())?,
        model_revision: model_revision.ok_or_else(|| "--model-revision is required".to_string())?,
    };
    // An install of one runs from the source tree only a pull keeps.
    if !image::install::image_family_for_model_id(&spec.model_id).has_native_runtime() {
        return Err(format!(
            "{} cannot be packed from a folder; use `turbospark pull` with its catalog name",
            spec.model_id
        ));
    }
    let report = build_image_install(&spec)?;
    println!(
        "packed {} files ({} bytes) to {}",
        report.file_count,
        report.total_bytes,
        report.output_root.display()
    );
    Ok(())
}

fn run_generate(args: &[String]) -> Result<(), String> {
    let mut model = None;
    let mut prompt = None;
    let mut output = None;
    let mut seed = None;
    let mut width = IMAGE_WIDTH;
    let mut height = IMAGE_HEIGHT;
    let mut steps = None;
    let mut backend_name = "native".to_string();
    let mut loras = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        let value = |index: &mut usize| -> Result<String, String> {
            *index += 1;
            args.get(*index)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--model" => model = Some(value(&mut index)?),
            "--prompt" => prompt = Some(value(&mut index)?),
            "--output" => output = Some(PathBuf::from(value(&mut index)?)),
            "--seed" => seed = Some(parse_u64("--seed", &value(&mut index)?)?),
            "--width" => width = parse_u32("--width", &value(&mut index)?)?,
            "--height" => height = parse_u32("--height", &value(&mut index)?)?,
            "--steps" => steps = Some(parse_u32("--steps", &value(&mut index)?)?),
            "--backend" => backend_name = value(&mut index)?,
            "--lora" => loras.push(image_mlx::Lora::parse(&value(&mut index)?)?),
            other => return Err(format!("unknown option {other}")),
        }
        index += 1;
    }

    let model_arg = model.ok_or_else(|| "--model is required".to_string())?;
    let prompt = prompt.ok_or_else(|| "--prompt is required".to_string())?;
    let output = output.ok_or_else(|| "--output is required".to_string())?;
    if backend_name == "native" {
        #[cfg(not(target_os = "macos"))]
        {
            return Err(
                "native image generation requires macOS Metal; pass --backend reference for diagnostics"
                    .to_string(),
            );
        }
    }
    let noise_provenance = match backend_name.as_str() {
        "native" => "zimage_metal_xorshift_box_muller_v1".to_string(),
        "reference" => "zimage_cpu_xorshift_box_muller_v1".to_string(),
        other => {
            return Err(format!(
                "--backend expects native or reference, got {other:?}"
            ))
        }
    };
    image_mlx::Lora::check_count(&loras)?;
    let seed = seed.unwrap_or_else(random_seed);
    if backend_name == "native" {
        if let Some(model) = image_mlx::MlxModel::find(&model_arg, &loras) {
            let drawing = image_mlx::Drawing {
                prompt: &prompt,
                size: (width, height),
                seed,
                loras: &loras,
            };
            return run_mlx(&model, &drawing, &output, steps);
        }
    }
    if !loras.is_empty() {
        return Err(format!(
            "--lora needs an installed Anima Turbo, Z-Image Turbo or Qwen-Image 2.1 Turbo and the native backend, not {model_arg} on {backend_name}"
        ));
    }
    let steps = steps.unwrap_or(IMAGE_STEPS);
    // Validate the user-controlled envelope before resolving the model. A
    // malformed request should not touch a manifest or a large install.
    let preflight = ImageRequest {
        model_id: model_arg.clone(),
        model_revision: "preflight".to_string(),
        component_revisions: BTreeMap::new(),
        prompt: prompt.clone(),
        width,
        height,
        batch: 1,
        scheduler_steps: steps,
        guidance_scale: 0.0,
        seed,
        quantization: IMAGE_QUANTIZATION.to_string(),
        noise_provenance: noise_provenance.clone(),
    };
    preflight.validate()?;
    if backend_name == "reference" && (width, height) != (IMAGE_WIDTH, IMAGE_HEIGHT) {
        return Err(format!(
            "reference image backend only supports {}x{}",
            IMAGE_WIDTH, IMAGE_HEIGHT
        ));
    }
    if output.exists() {
        return Err(format!(
            "refusing to overwrite existing output {}",
            output.display()
        ));
    }
    // Again when the PNG is written; here so a wrong path costs no generation.
    out_path::check(&output)?;
    let model_path = catalog::resolve_image_arg(&model_arg);
    let manifest = ImageManifest::load(&model_path)?;
    if !manifest.family().has_native_runtime() {
        return Err(format!(
            "{model_arg} ({}) cannot run on this backend; use the TurboSpark app",
            manifest.family()
        ));
    }
    let model_revision = manifest
        .source
        .get("model_revision")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("installed")
        .to_string();
    let component_revisions = manifest
        .components
        .iter()
        .filter_map(|(name, component)| {
            component
                .metadata
                .get("canonical_revision")
                .and_then(serde_json::Value::as_str)
                .map(|revision| (name.clone(), revision.to_string()))
        })
        .collect::<BTreeMap<_, _>>();
    let quantization = image::image_quantization_label(&manifest)?;

    let request = ImageRequest {
        model_id: model_arg,
        model_revision,
        component_revisions,
        prompt,
        width,
        height,
        batch: 1,
        scheduler_steps: steps,
        guidance_scale: 0.0,
        seed,
        quantization,
        noise_provenance,
    };
    request.validate()?;

    let cancellation = CancellationToken::new();
    install_sigint_handler();
    let mut backend: Box<dyn ImageBackend> = match backend_name.as_str() {
        "reference" => Box::new(CpuReferenceBackend::open(&model_path)?),
        "native" => {
            #[cfg(target_os = "macos")]
            {
                Box::new(image::MetalImageBackend::open(&model_path)?)
            }
            #[cfg(not(target_os = "macos"))]
            {
                return Err(
                    "native image generation requires macOS Metal; pass --backend reference for diagnostics"
                        .to_string(),
                );
            }
        }
        _ => unreachable!("backend name was validated while building the request"),
    };
    if INTERRUPTED.load(Ordering::Acquire) {
        cancellation.cancel();
    }
    let done = Arc::new(AtomicBool::new(false));
    let watcher_done = Arc::clone(&done);
    let watcher_cancel = cancellation.clone();
    let watcher = thread::spawn(move || {
        while !watcher_done.load(Ordering::Acquire) {
            if INTERRUPTED.load(Ordering::Acquire) {
                watcher_cancel.cancel();
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    });

    let progress_bar = ImageProgressBar::new();
    let result = generate(backend.as_mut(), &request, &cancellation, |progress| {
        progress_bar.update(progress)
    });
    done.store(true, Ordering::Release);
    watcher
        .join()
        .map_err(|_| "cancellation watcher thread failed".to_string())?;
    let result = match result {
        Ok(result) => result,
        Err(error) => {
            progress_bar.finish(false);
            return Err(error);
        }
    };
    if let Err(error) = write_new_file(&output, &result.png) {
        progress_bar.finish(false);
        return Err(error);
    }
    progress_bar.finish(true);
    println!("{}", output.display());
    Ok(())
}

/// The `generate` path for a model the MLX helper draws.
fn run_mlx(
    model: &image_mlx::MlxModel,
    drawing: &image_mlx::Drawing,
    output: &Path,
    steps: Option<u32>,
) -> Result<(), String> {
    let (width, height) = drawing.size;
    if drawing.prompt.trim().is_empty() {
        return Err("image request prompt cannot be empty".to_string());
    }
    if !image::is_supported_image_dimensions(width, height) {
        return Err(format!(
            "image dimensions {width}x{height} must use sides from 512 to 1024 pixels, multiples of 16"
        ));
    }
    let multiple = model.side_multiple();
    if width % multiple != 0 || height % multiple != 0 {
        return Err(format!(
            "{} needs sides that are multiples of {multiple}, not {width}x{height}",
            model.family
        ));
    }
    if steps.is_some_and(|steps| steps != model.steps) {
        return Err(format!(
            "{} supports only {} steps",
            model.family, model.steps
        ));
    }
    if output.exists() {
        return Err(format!(
            "refusing to overwrite existing output {}",
            output.display()
        ));
    }
    out_path::check(output)?;
    install_sigint_handler();
    // Beside the output, where there is known to be a writable folder.
    let drawn =
        out_path::parent(output).join(format!(".turbospark-mlx-{}.png", std::process::id()));
    let progress_bar = ImageProgressBar::new();
    let result = model
        .generate(drawing, &drawn, &INTERRUPTED, |progress| {
            progress_bar.update(progress)
        })
        .and_then(|()| fs::read(&drawn).map_err(|e| format!("the MLX helper wrote no image: {e}")))
        .and_then(|png| write_new_file(output, &png));
    let _ = fs::remove_file(&drawn);
    progress_bar.finish(result.is_ok());
    result?;
    println!("{}", output.display());
    Ok(())
}

struct ImageProgressBar {
    bar: ProgressBar,
}

impl ImageProgressBar {
    fn new() -> Self {
        let bar = ProgressBar::new(1000);
        let style = ProgressStyle::with_template(
            "[{elapsed_precise}] [{bar:40.cyan/blue}] {percent:>3}% {msg}",
        )
        .unwrap_or_else(|_| ProgressStyle::default_bar());
        bar.set_style(style);
        Self { bar }
    }

    fn update(&self, progress: ImageProgress) {
        self.bar.set_position(progress_position(progress));
        self.bar.set_message(progress_message(progress));
    }

    fn finish(&self, succeeded: bool) {
        if succeeded {
            self.bar.finish_with_message("Image generated");
        } else {
            self.bar.abandon_with_message("Image generation stopped");
        }
    }
}

fn progress_position(progress: ImageProgress) -> u64 {
    let (start, span) = match progress.stage {
        image::ImageStage::TextEncoder => (0, 50),
        image::ImageStage::Transformer => (50, 900),
        image::ImageStage::VaeDecoder => (950, 40),
        image::ImageStage::PngEncode => (990, 10),
    };
    let total = u64::from(progress.total.max(1));
    let completed = u64::from(progress.completed.min(progress.total));
    start + span * completed / total
}

fn progress_message(progress: ImageProgress) -> String {
    let stage = match progress.stage {
        image::ImageStage::TextEncoder => "Encoding prompt",
        image::ImageStage::Transformer => "Denoising",
        image::ImageStage::VaeDecoder => "Decoding image",
        image::ImageStage::PngEncode => "Saving image",
    };
    format!("{stage} {}/{}", progress.completed, progress.total)
}

fn write_new_file(path: &Path, bytes: &[u8]) -> Result<(), String> {
    out_path::check(path)?;
    let parent = out_path::parent(path);
    if path.exists() {
        return Err(format!(
            "refusing to overwrite existing output {}",
            path.display()
        ));
    }
    let file_name = path
        .file_name()
        .ok_or_else(|| "output path has no file name".to_string())?
        .to_string_lossy();
    let temporary = parent.join(format!(
        ".{file_name}.turbospark-partial-{}",
        std::process::id()
    ));
    let write_result = (|| -> Result<(), String> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
            .map_err(|e| format!("failed to create temporary PNG: {e}"))?;
        file.write_all(bytes)
            .map_err(|e| format!("failed to write PNG: {e}"))?;
        file.sync_all()
            .map_err(|e| format!("failed to sync PNG: {e}"))?;
        drop(file);
        if path.exists() {
            return Err(format!(
                "output appeared while generating: {}",
                path.display()
            ));
        }
        fs::hard_link(&temporary, path)
            .map_err(|e| format!("failed to publish PNG {}: {e}", path.display()))?;
        fs::remove_file(&temporary)
            .map_err(|e| format!("failed to finalize PNG {}: {e}", path.display()))
    })();
    if write_result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    write_result
}

fn parse_u32(flag: &str, value: &str) -> Result<u32, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} expects an unsigned integer, got {value:?}"))
}

fn parse_u64(flag: &str, value: &str) -> Result<u64, String> {
    value
        .parse()
        .map_err(|_| format!("{flag} expects an unsigned 64-bit integer, got {value:?}"))
}

fn random_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos() as u64)
        .unwrap_or(0)
}

fn install_sigint_handler() {
    // libc is already a CLI dependency. The handler only flips an atomic flag,
    // which is async-signal-safe; all cleanup stays in the generation thread.
    #[cfg(unix)]
    unsafe {
        libc::signal(
            libc::SIGINT,
            handle_sigint as *const () as libc::sighandler_t,
        );
    }
}

extern "C" fn handle_sigint(_: libc::c_int) {
    INTERRUPTED.store(true, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn progress(stage: image::ImageStage, completed: u32, total: u32) -> ImageProgress {
        ImageProgress {
            stage,
            completed,
            total,
        }
    }

    #[test]
    fn progress_bar_advances_through_each_generation_stage() {
        assert_eq!(
            progress_position(progress(image::ImageStage::TextEncoder, 1, 1)),
            50
        );
        assert_eq!(
            progress_position(progress(image::ImageStage::Transformer, 1, 9)),
            150
        );
        assert_eq!(
            progress_position(progress(image::ImageStage::Transformer, 9, 9)),
            950
        );
        assert_eq!(
            progress_position(progress(image::ImageStage::VaeDecoder, 1, 1)),
            990
        );
        assert_eq!(
            progress_position(progress(image::ImageStage::PngEncode, 1, 1)),
            1000
        );
    }

    #[test]
    fn progress_message_names_the_current_stage_and_count() {
        assert_eq!(
            progress_message(progress(image::ImageStage::Transformer, 3, 9)),
            "Denoising 3/9"
        );
    }

    fn test_root(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("turbospark-image-{name}-{}", std::process::id()))
    }

    #[test]
    fn output_is_published_only_after_the_complete_file_is_written() {
        let root = test_root("output");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create output test directory");
        let output = root.join("image.png");
        write_new_file(&output, b"complete png").expect("publish output");
        assert_eq!(fs::read(&output).expect("read output"), b"complete png");
        assert_eq!(
            fs::read_dir(&root).expect("read output directory").count(),
            1,
            "the temporary publication file must not remain"
        );
        fs::remove_dir_all(root).expect("remove output test directory");
    }

    /// The documented command names the output with no directory at all.
    #[test]
    fn a_bare_output_name_is_written_to_the_working_directory() {
        let output = PathBuf::from(format!("bare-image-{}.png", std::process::id()));
        let written = write_new_file(&output, b"png");
        let bytes = fs::read(&output);
        let _ = fs::remove_file(&output);
        written.expect("publish a bare output name");
        assert_eq!(bytes.expect("read output"), b"png");
    }

    #[test]
    fn output_refuses_to_overwrite_a_completed_file() {
        let root = test_root("overwrite");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).expect("create overwrite test directory");
        let output = root.join("image.png");
        fs::write(&output, b"original").expect("write sentinel");
        let error = write_new_file(&output, b"replacement").expect_err("overwrite must fail");
        assert!(error.contains("refusing to overwrite"), "{error}");
        assert_eq!(fs::read(&output).expect("read sentinel"), b"original");
        fs::remove_dir_all(root).expect("remove overwrite test directory");
    }
}
