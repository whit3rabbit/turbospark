//! Native image-generation session shared by the C ABI and Swift wrapper.

use std::collections::BTreeMap;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use crate::heavy::HeavyWorkGuard;

#[derive(Debug, Clone, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ImageGenerateOptions {
    pub prompt: String,
    pub seed: u64,
    pub width: u32,
    pub height: u32,
    pub steps: u32,
}

impl Default for ImageGenerateOptions {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            seed: 0,
            width: image::IMAGE_WIDTH,
            height: image::IMAGE_HEIGHT,
            steps: image::IMAGE_STEPS,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImageGenerationInfo {
    pub status: String,
    pub error: Option<String>,
    pub metadata: Option<image::ImageMetadata>,
}

#[derive(Debug)]
pub struct ImageGenerationOutput {
    pub png: Vec<u8>,
    pub info: ImageGenerationInfo,
}

#[derive(Debug)]
pub struct ImageSession {
    #[cfg(target_os = "macos")]
    backend: Mutex<image::MetalImageBackend>,
    cancellation: JobCancellation,
    model_id: String,
    model_revision: String,
    component_revisions: BTreeMap<String, String>,
    quantization: String,
    #[cfg(target_os = "macos")]
    _model_path: PathBuf,
}

/// Which job of a session a cancel stops: the running one, or with none
/// running the one that has waited longest. A job can wait a long time behind
/// chat or audio work, so a cancel must reach it there. It must not take the
/// place of the running one, which could then no longer be cancelled.
#[derive(Debug, Default)]
struct JobCancellation(Mutex<Jobs>);

#[derive(Debug, Default)]
struct Jobs {
    /// In arrival order.
    waiting: VecDeque<Arc<image::CancellationToken>>,
    running: Option<Arc<image::CancellationToken>>,
}

/// A job that has not reached the backend, or has. Dropping it forgets it.
#[cfg(any(target_os = "macos", test))]
struct Job<'a> {
    owner: &'a JobCancellation,
    token: Arc<image::CancellationToken>,
}

impl JobCancellation {
    fn jobs(&self) -> MutexGuard<'_, Jobs> {
        // Nothing runs under this lock that could leave it half changed.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    #[cfg(any(target_os = "macos", test))]
    fn arrive(&self) -> Job<'_> {
        let token = Arc::new(image::CancellationToken::new());
        self.jobs().waiting.push_back(Arc::clone(&token));
        Job { owner: self, token }
    }

    fn cancel(&self) {
        let jobs = self.jobs();
        // A waiting job that is cancelled already must not absorb this one.
        let waiting = || jobs.waiting.iter().find(|token| !token.is_cancelled());
        if let Some(token) = jobs.running.as_ref().or_else(waiting) {
            token.cancel();
        }
    }
}

#[cfg(any(target_os = "macos", test))]
impl Job<'_> {
    /// Makes this the running job. The caller holds the backend.
    fn start(self) -> Self {
        let mut jobs = self.owner.jobs();
        jobs.waiting
            .retain(|token| !Arc::ptr_eq(token, &self.token));
        jobs.running = Some(Arc::clone(&self.token));
        drop(jobs);
        self
    }
}

#[cfg(any(target_os = "macos", test))]
impl Drop for Job<'_> {
    fn drop(&mut self) {
        let mut jobs = self.owner.jobs();
        jobs.waiting
            .retain(|token| !Arc::ptr_eq(token, &self.token));
        if jobs
            .running
            .as_ref()
            .is_some_and(|token| Arc::ptr_eq(token, &self.token))
        {
            jobs.running = None;
        }
    }
}

#[cfg(any(target_os = "macos", test))]
impl Job<'_> {
    /// Waits for the device, or `None` once this job is cancelled: the work in
    /// front of it can be a long chat or audio run.
    fn device(&self) -> Option<HeavyWorkGuard> {
        HeavyWorkGuard::acquire_cancellable(|| self.token.is_cancelled())
    }
}

#[cfg(target_os = "macos")]
fn cancelled_output(error: String) -> ImageGenerationOutput {
    ImageGenerationOutput {
        png: Vec::new(),
        info: ImageGenerationInfo {
            status: "cancelled".to_string(),
            error: Some(error),
            metadata: None,
        },
    }
}

impl ImageSession {
    #[cfg(target_os = "macos")]
    pub fn open(model_arg: &str) -> Result<Self, String> {
        let model_path = catalog::resolve_image_arg(model_arg);
        let manifest = image::ImageManifest::load(&model_path)?;
        manifest.validate()?;
        manifest.verify_files(&model_path)?;
        let model_id = manifest
            .source
            .get("model_id")
            .and_then(serde_json::Value::as_str)
            .unwrap_or(model_arg)
            .to_string();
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
            .collect();
        let quantization = image::image_quantization_label(&manifest)?;
        let backend = image::MetalImageBackend::open(&model_path)?;
        Ok(Self {
            backend: Mutex::new(backend),
            cancellation: JobCancellation::default(),
            model_id,
            model_revision,
            component_revisions,
            quantization,
            _model_path: model_path,
        })
    }

    #[cfg(not(target_os = "macos"))]
    pub fn open(_model_arg: &str) -> Result<Self, String> {
        Err("native image generation requires macOS Metal".to_string())
    }

    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    #[cfg(target_os = "macos")]
    pub fn generate<F: FnMut(image::ImageProgress)>(
        &self,
        options: ImageGenerateOptions,
        mut on_progress: F,
    ) -> Result<ImageGenerationOutput, String> {
        let waiting = self.cancellation.arrive();
        let Some(_gate) = waiting.device() else {
            return Ok(cancelled_output(image::IMAGE_CANCELLED.to_string()));
        };
        let mut backend = self
            .backend
            .lock()
            .map_err(|_| "image session backend is poisoned".to_string())?;
        // Declared after the backend guard, so the next job cannot start
        // before this one stops being the running one.
        let job = waiting.start();
        let request = image::ImageRequest {
            model_id: self.model_id.clone(),
            model_revision: self.model_revision.clone(),
            component_revisions: self.component_revisions.clone(),
            prompt: options.prompt,
            width: options.width,
            height: options.height,
            batch: image::IMAGE_BATCH,
            scheduler_steps: options.steps,
            guidance_scale: image::IMAGE_GUIDANCE,
            seed: options.seed,
            quantization: self.quantization.clone(),
            noise_provenance: "zimage_metal_xorshift_box_muller_v1".to_string(),
        };
        match image::generate(&mut *backend, &request, &job.token, |progress| {
            on_progress(progress)
        }) {
            Ok(result) => Ok(ImageGenerationOutput {
                png: result.png,
                info: ImageGenerationInfo {
                    status: "completed".to_string(),
                    error: None,
                    metadata: Some(result.metadata),
                },
            }),
            Err(error) if error == image::IMAGE_CANCELLED => Ok(cancelled_output(error)),
            Err(error) => Err(error),
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn generate<F: FnMut(image::ImageProgress)>(
        &self,
        _options: ImageGenerateOptions,
        _on_progress: F,
    ) -> Result<ImageGenerationOutput, String> {
        Err("native image generation requires macOS Metal".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::JobCancellation;

    #[test]
    fn a_waiting_job_does_not_take_the_cancel_of_the_running_one() {
        let session = JobCancellation::default();
        let running = session.arrive().start();
        let waiting = session.arrive();
        session.cancel();
        assert!(running.token.is_cancelled(), "the running job");
        assert!(!waiting.token.is_cancelled(), "the job behind it");
        drop(running);
        let running = waiting.start();
        assert!(!running.token.is_cancelled());
        session.cancel();
        assert!(running.token.is_cancelled(), "its own turn");
    }

    #[test]
    fn a_job_cancelled_behind_other_heavy_work_stops_waiting() {
        let _serial = crate::heavy::serial_test_lock();
        let gate = crate::heavy::HeavyWorkGuard::acquire();
        let (done, answer) = std::sync::mpsc::channel();
        let job = std::thread::spawn(move || {
            let session = JobCancellation::default();
            let waiting = session.arrive();
            session.cancel();
            let _ = done.send(waiting.device().is_none());
        });
        let stopped = answer.recv_timeout(std::time::Duration::from_secs(5));
        drop(gate);
        job.join().unwrap();
        assert_eq!(stopped, Ok(true), "the cancel waited for the other job");
    }

    /// A lone job can wait a long time behind chat or audio work.
    #[test]
    fn a_cancel_reaches_a_job_that_waits_with_none_running() {
        let session = JobCancellation::default();
        let first = session.arrive();
        let second = session.arrive();
        session.cancel();
        assert!(first.token.is_cancelled());
        assert!(!second.token.is_cancelled(), "one cancel stops one job");
        // A cancelled job that still waits must not absorb the next cancel.
        session.cancel();
        assert!(second.token.is_cancelled());
    }

    #[test]
    fn a_finished_or_failed_job_leaves_nothing_to_cancel() {
        let session = JobCancellation::default();
        drop(session.arrive());
        drop(session.arrive().start());
        session.cancel();
        let next = session.arrive().start();
        assert!(!next.token.is_cancelled(), "a cancel between jobs is lost");
        let jobs = session.jobs();
        assert!(jobs.waiting.is_empty() && jobs.running.is_some());
    }
}
