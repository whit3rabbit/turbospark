//! Shared native audio execution. Model state never leaves its owning worker.
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc::{self, Receiver, SyncSender},
    Arc, Mutex,
};
use std::thread::JoinHandle;

pub const MAX_PCM_CHUNK: usize = 32_000;
pub const MAX_INPUT_SAMPLES: usize = 16_000 * 1800;
mod multitalker_stream;
mod stream;
pub use multitalker_stream::{MultitalkerStreamSession, SpeakerSegment, SpeakerStreamUpdate};
pub use stream::AudioStreamSession;

/// A VAE choice swaps an ACE-Step 1.5 checkpoint's decoder; no other model
/// has one to swap.
pub const VAE_IS_ACE_STEP_ONLY: &str = "a VAE choice applies only to ACE-Step 1.5";
pub const DIT_IS_ACE_STEP_ONLY: &str = "a DiT choice applies only to ACE-Step 1.5";
pub const PLANNER_IS_ACE_STEP_ONLY: &str = "a planner applies only to ACE-Step 1.5";
pub const LORA_IS_ACE_STEP_ONLY: &str = "a LoRA applies only to ACE-Step 1.5";
/// `lora_strength` on a session opened without a LoRA.
pub const LORA_STRENGTH_NEEDS_LORA: &str =
    "ACE-Step lora_strength needs a session opened with a LoRA";
/// `plan_with_lm` on a session opened without a planner.
pub const PLAN_NEEDS_PLANNER: &str =
    "ACE-Step plan_with_lm needs a session opened with the 5 Hz LM planner";
/// Parakeet Unified's encoder is a streaming-only export: a batch job would
/// have nothing to window it, so it is refused rather than run wrong.
pub const UNIFIED_IS_STREAMING_ONLY: &str =
    "Parakeet Unified is a streaming speech model; open it with ts_audio_stream_open";
pub const MAX_OUTPUT_SAMPLES: usize = 44_100 * 2 * 360;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioTask {
    SpeechToText,
    TextToSpeech,
    Music,
    /// Who spoke when: speaker turns as transcript segments with empty text.
    Diarization,
    /// Speech enhancement: the job's PCM at `input_sample_rate` in, the
    /// cleaned voice out as PCM at the model's rate. The removed part is
    /// `input - voice` at that rate, which a host computes when it wants it.
    Enhancement,
    /// Vocal separation: the job's PCM at `input_sample_rate` with
    /// `input_channels` (1 or 2, interleaved) in, the vocal stem out as
    /// interleaved stereo at 44.1 kHz. The instrumental is `input - vocals`
    /// at that rate and layout ([`separation_pcm`]), which a host computes.
    Separation,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AudioRequest {
    pub task: AudioTask,
    pub language: Option<String>,
    pub text: String,
    pub voice: String,
    pub speed: f32,
    pub caption: String,
    pub lyrics: String,
    pub duration_seconds: Option<f64>,
    /// A missing key means the engine's own default, not `Default`'s 30:
    /// Swift omits nil keys, and the container default made every app music
    /// run 30 steps instead of the checkpoint's profile (Turbo 8, Fast 21).
    #[serde(default)]
    pub steps: Option<usize>,
    pub seed: Option<u64>,
    pub instruction: Option<String>,
    pub reference_text: Option<String>,
    /// Voice cloning (MegaTTS3): intelligibility guidance weight.
    pub p_w: Option<f32>,
    /// Voice cloning (MegaTTS3): similarity guidance weight.
    pub t_w: Option<f32>,
    /// Drama 3 sampler settings. Unset keeps the reference recipe.
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    /// Drama 3: an upper bound on one chunk's frames, 1 through 1024.
    /// Music: frame cap of the request, 1 through 9000.
    pub max_frames: Option<usize>,
    /// Context size (in tokens) for music models.
    pub context_size: Option<usize>,
    /// Rate of the reference audio carried as the job's PCM when cloning.
    pub reference_sample_rate: Option<u32>,
    /// Enhancement: rate of the job's mono PCM. The runtime resamples it to
    /// the model's rate, so a host sends a take at its own rate. Separation
    /// and an ACE-Step restyle: rate of the job's interleaved PCM.
    pub input_sample_rate: Option<u32>,
    /// Separation: channels of the job's PCM, 1 or 2 (interleaved). Mono
    /// is duplicated to both model channels. ACE-Step restyle: 1 through 8,
    /// of which the first two are kept.
    pub input_channels: Option<u8>,
    /// The caller states it has the right to use the reference voice.
    /// Required for every cloning request.
    pub consent: bool,
    /// Fluid Speech Pro on the CPU: `verbatim` (unset) or `clean`, which
    /// drops fillers and repeated words. Every other family refuses it.
    pub transcript_style: Option<String>,
    /// ACE-Step 1.5 and ACE Music V1 Flash: tempo, 30 through 300. Unset
    /// renders as `N/A` in ACE-Step; Flash picks one. This and the two
    /// settings below are refused by every other family, and the ones after
    /// them by every family but ACE-Step.
    pub bpm: Option<u32>,
    /// ACE-Step 1.5 and ACE Music V1 Flash: key and mode, such as `C major`,
    /// at most 32 bytes.
    pub key_scale: Option<String>,
    /// ACE-Step 1.5 and ACE Music V1 Flash: beats per bar, `2`, `3`, `4` or
    /// `6`.
    pub time_signature: Option<String>,
    /// ACE-Step 1.5: schedule shift (unset: 3). Turbo takes 1, 2 or 3,
    /// the SFT and base DiTs 1 through 5.
    pub shift: Option<f32>,
    /// ACE-Step 1.5: the DCW sampler correction (unset: on for turbo, off
    /// for the SFT and base DiTs).
    pub dcw: Option<bool>,
    /// ACE-Step 1.5 SFT and base: classifier-free guidance scale, 1
    /// through 15 (unset: 7; 1 turns guidance off). Turbo refuses it and
    /// the interval below.
    pub guidance_scale: Option<f32>,
    /// ACE-Step 1.5 SFT and base: guidance applies at timesteps from this
    /// one (0 is the clean end of the schedule) through
    /// `guidance_interval_end`, each 0 through 1 (unset: 0 and 1).
    pub guidance_interval_start: Option<f32>,
    pub guidance_interval_end: Option<f32>,
    /// ACE-Step 1.5 restyle: share of the steps that follow the source
    /// song, 0 through 1 (unset: 0.5). Needs the source as the job's PCM,
    /// as does `cover_noise_strength`.
    pub cover_strength: Option<f32>,
    /// ACE-Step 1.5 restyle: 0 starts from noise (unset); higher starts
    /// nearer the source and runs fewer steps, up to 1.
    pub cover_noise_strength: Option<f32>,
    /// ACE-Step 1.5 seed variation (upstream `retake_variance`): a second
    /// seed whose noise is blended into `seed`'s. Needs
    /// `variation_strength`, and the other way round.
    pub variation_seed: Option<u64>,
    /// ACE-Step 1.5 seed variation: 0 is the `seed` take, 1 the
    /// `variation_seed` take, 0 through 1.
    pub variation_strength: Option<f32>,
    /// ACE-Step 1.5 repaint: regenerate the job's PCM (the source song)
    /// from this second on and keep the rest. Needs `repaint_end_seconds`
    /// and refuses the two cover strengths.
    pub repaint_start_seconds: Option<f64>,
    /// ACE-Step 1.5 repaint: where the region ends. Past the source's end
    /// extends the song with new music, up to 600 s.
    pub repaint_end_seconds: Option<f64>,
    /// ACE-Step 1.5 repaint: 0 keeps the most of the source at the region's
    /// edges, 1 the least, 0 through 1 (unset: 0.5, upstream's balanced
    /// default).
    pub repaint_strength: Option<f64>,
    /// ACE-Step 1.5 text2music: write audio codes with the session's 5 Hz
    /// LM planner first, from the caption, lyrics and the metadata set
    /// here; the song then follows them. Needs a session opened with a
    /// planner, and no source.
    pub plan_with_lm: Option<bool>,
    /// ACE-Step 1.5: the strength of the session's DiT LoRA, 0 (the DiT
    /// alone) through 1 (unset: 1). Needs a session opened with a LoRA.
    pub lora_strength: Option<f64>,
}
impl Default for AudioRequest {
    fn default() -> Self {
        Self {
            task: AudioTask::SpeechToText,
            language: None,
            text: String::new(),
            voice: "af_heart".into(),
            speed: 1.0,
            caption: String::new(),
            lyrics: String::new(),
            duration_seconds: Some(10.0),
            steps: Some(30),
            seed: Some(0),
            instruction: None,
            reference_text: None,
            p_w: None,
            t_w: None,
            temperature: None,
            top_p: None,
            top_k: None,
            max_frames: None,
            context_size: None,
            reference_sample_rate: None,
            input_sample_rate: None,
            input_channels: None,
            consent: false,
            transcript_style: None,
            bpm: None,
            key_scale: None,
            time_signature: None,
            shift: None,
            dcw: None,
            guidance_scale: None,
            guidance_interval_start: None,
            guidance_interval_end: None,
            cover_strength: None,
            cover_noise_strength: None,
            variation_seed: None,
            variation_strength: None,
            repaint_start_seconds: None,
            repaint_end_seconds: None,
            repaint_strength: None,
            plan_with_lm: None,
            lora_strength: None,
        }
    }
}
impl AudioRequest {
    /// The request's Drama 3 sampler overrides.
    fn drama3_sampling(&self) -> crate::fish_drama3::Drama3Sampling {
        crate::fish_drama3::Drama3Sampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k,
            max_frames: self.max_frames,
        }
    }

    /// Whether the caller set a Drama 3 sampler field that `family` does not
    /// take. Music 3 owns `max_frames` as its own frame cap, which its request
    /// validation bounds, so only the other three count against it.
    fn sampling_set(&self, family: &str) -> bool {
        let mut set = self.drama3_sampling();
        if family == MUSIC3_FAMILY {
            set.max_frames = None;
        }
        set != crate::fish_drama3::Drama3Sampling::default()
    }

    /// Whether the caller set the tempo, key or meter, which ACE-Step 1.5 and
    /// ACE Music V1 Flash take.
    fn song_metadata_set(&self) -> bool {
        self.bpm.is_some() || self.key_scale.is_some() || self.time_signature.is_some()
    }

    /// Whether the caller set anything only ACE-Step 1.5 takes.
    fn ace_step15_set(&self) -> bool {
        self.shift.is_some()
            || self.dcw.is_some()
            || self.guidance_set()
            || self.cover_strength.is_some()
            || self.cover_noise_strength.is_some()
            || self.variation_seed.is_some()
            || self.variation_strength.is_some()
            || self.repaint_set()
            || self.plan_with_lm.is_some()
            || self.lora_strength.is_some()
    }

    /// Whether the caller set any ACE-Step 1.5 guidance setting.
    fn guidance_set(&self) -> bool {
        self.guidance_scale.is_some()
            || self.guidance_interval_start.is_some()
            || self.guidance_interval_end.is_some()
    }

    /// Whether the caller set any ACE-Step 1.5 repaint setting.
    fn repaint_set(&self) -> bool {
        self.repaint_start_seconds.is_some()
            || self.repaint_end_seconds.is_some()
            || self.repaint_strength.is_some()
    }
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioSegment {
    pub start_seconds: Option<f64>,
    pub end_seconds: Option<f64>,
    pub text: String,
    pub timing: String,
    pub speaker: Option<String>,
    pub words: Option<Vec<AudioWord>>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioWord {
    pub text: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioTranscript {
    pub text: String,
    pub language: Option<String>,
    pub segments: Vec<AudioSegment>,
    pub tags: Option<Vec<String>>,
    pub token_logprobs: Option<Vec<f32>>,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioPcmFormat {
    pub sample_rate: u32,
    pub channels: u32,
    pub interleaved: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioResult {
    pub transcript: Option<AudioTranscript>,
    pub pcm_format: Option<AudioPcmFormat>,
    pub sample_count: usize,
    pub seed: Option<u64>,
    /// Drama 3: the take likely stopped speaking before its text ended (a
    /// chunk ran to its frame cap without EOS, or the audio held a silence no
    /// completed take has). The words were never generated, so a host can
    /// retake with another seed. False for every other model.
    #[serde(default)]
    pub stopped_early: bool,
    /// ACE-Step 1.5: the caption was cut to the model's token limit, so the
    /// song does not reflect all of it. False for every other model.
    #[serde(default)]
    pub caption_truncated: bool,
    /// ACE-Step 1.5: the lyrics were cut to the model's token limit, so the
    /// end of them is never sung. False for every other model.
    #[serde(default)]
    pub lyrics_truncated: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AudioProgress {
    pub stage: String,
    pub completed: usize,
    pub total: Option<usize>,
}
pub enum AudioEvent {
    Progress(AudioProgress),
    Pcm(Vec<f32>),
}

/// A job's cancel flag is independent of both the worker and result receiver.
#[derive(Clone, Default)]
pub struct AudioCancel(Arc<AtomicBool>);
impl AudioCancel {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    pub fn checkpoint(&self) -> Result<(), String> {
        if self.is_cancelled() {
            Err("audio job cancelled".into())
        } else {
            Ok(())
        }
    }
}

pub fn validate_pcm(samples: &[f32], accumulated: usize) -> Result<(), String> {
    if samples.is_empty() || samples.len() > MAX_PCM_CHUNK {
        return Err("PCM chunks must contain 1 through 32000 samples".into());
    }
    if accumulated
        .checked_add(samples.len())
        .is_none_or(|n| n > MAX_INPUT_SAMPLES)
    {
        return Err("audio exceeds the 30-minute input limit".into());
    }
    if samples.iter().any(|v| !v.is_finite()) {
        return Err("PCM samples must be finite".into());
    }
    Ok(())
}

enum Message {
    Run {
        request: AudioRequest,
        samples: Vec<f32>,
        cancel: AudioCancel,
        events: SyncSender<AudioEvent>,
        reply: SyncSender<Result<AudioResult, String>>,
    },
}
/// Sendable commands only. The !Send engine is constructed and destroyed inside `worker`.
pub struct AudioSession {
    tx: Option<SyncSender<Message>>,
    worker: Option<JoinHandle<()>>,
    active: Mutex<Option<AudioCancel>>,
    task: AudioTask,
    family: String,
    /// An ACE-Step session with the SFT or base DiT, whose requests take
    /// steps and guidance.
    ace_guided: bool,
    /// An ACE-Step session holding the planner.
    ace_planner: bool,
    /// An ACE-Step session whose DiT runs a LoRA.
    ace_lora: bool,
}

/// Parts that replace or extend an ACE-Step 1.5 checkpoint's own: a VAE
/// folder (ScragVAE), a DiT folder (the SFT or base DiT), the 5 Hz LM
/// planner folder and a PEFT LoRA folder for the DiT. Every other model
/// refuses each.
#[derive(Debug, Clone, Default)]
pub struct AceStepParts {
    pub vae: Option<PathBuf>,
    pub dit: Option<PathBuf>,
    pub planner: Option<PathBuf>,
    pub lora: Option<PathBuf>,
}

impl AudioSession {
    pub fn open(path: PathBuf, task: AudioTask, allow_portable: bool) -> Result<Self, String> {
        Self::open_with_options(path, task, allow_portable, false)
    }
    pub fn open_with_options(
        path: PathBuf,
        task: AudioTask,
        allow_portable: bool,
        allow_experimental_metal: bool,
    ) -> Result<Self, String> {
        Self::open_with_vae(path, task, allow_portable, allow_experimental_metal, None)
    }
    /// [`Self::open_with_options`] with `vae`, a VAE folder that replaces
    /// an ACE-Step 1.5 checkpoint's own (ScragVAE). Every other model
    /// refuses one.
    pub fn open_with_vae(
        path: PathBuf,
        task: AudioTask,
        allow_portable: bool,
        allow_experimental_metal: bool,
        vae: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::open_with_parts(
            path,
            task,
            allow_portable,
            allow_experimental_metal,
            AceStepParts {
                vae,
                ..AceStepParts::default()
            },
        )
    }
    /// [`Self::open_with_options`] with [`AceStepParts`].
    pub fn open_with_parts(
        path: PathBuf,
        task: AudioTask,
        allow_portable: bool,
        allow_experimental_metal: bool,
        parts: AceStepParts,
    ) -> Result<Self, String> {
        let (tx, rx) = mpsc::sync_channel(1);
        let (ready, opened) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("native-audio".into())
            .spawn(move || {
                let engine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // No session handle exists yet to signal cancellation during teardown.
                    let _permit = crate::heavy::HeavyWorkGuard::try_acquire().ok_or(
                        "audio device is busy; retry opening the model after the current job finishes",
                    )?;
                    admit_memory(estimate_open_bytes(&path, task, &parts)?)?;
                    Engine::open(&path, task, allow_portable, allow_experimental_metal, &parts)
                }))
                .unwrap_or_else(|_| Err("audio model opening panicked".into()));
                match engine {
                    Ok(engine) => {
                        let opened = (
                            engine.family().to_string(),
                            engine.ace_guided(),
                            engine.ace_planner(),
                            engine.ace_lora(),
                        );
                        if ready.send(Ok(opened)).is_ok() {
                            run_worker(engine, rx);
                        }
                    }
                    Err(e) => {
                        let _ = ready.send(Err(e));
                    }
                }
            })
            .map_err(|e| e.to_string())?;
        let (family, ace_guided, ace_planner, ace_lora) = match opened
            .recv()
            .map_err(|_| "audio worker stopped while opening".to_string())?
        {
            Ok(opened) => opened,
            Err(e) => {
                let _ = worker.join();
                return Err(e);
            }
        };
        Ok(Self {
            tx: Some(tx),
            worker: Some(worker),
            active: Mutex::new(None),
            task,
            family,
            ace_guided,
            ace_planner,
            ace_lora,
        })
    }
    pub fn family(&self) -> &str {
        &self.family
    }
    pub fn cancel(&self) {
        if let Some(c) = self
            .active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            c.cancel();
        }
    }
    /// Blocks until work stops, draining bounded events on this calling thread.
    pub fn execute(
        &self,
        request: AudioRequest,
        samples: Vec<f32>,
        cancel: AudioCancel,
        mut emit: impl FnMut(AudioEvent),
    ) -> Result<AudioResult, String> {
        if request.task != self.task {
            return Err("request task does not match the loaded model".into());
        }
        validate(
            &self.family,
            self.ace_guided,
            self.ace_planner,
            &request,
            &samples,
        )?;
        if request.lora_strength.is_some() && !self.ace_lora {
            return Err(LORA_STRENGTH_NEEDS_LORA.into());
        }
        cancel.checkpoint()?;
        {
            let mut active = self.active.lock().unwrap_or_else(|p| p.into_inner());
            if active.is_some() {
                return Err("audio session is busy".into());
            }
            *active = Some(cancel.clone());
        }
        let (events, rx) = mpsc::sync_channel(2);
        let (reply, result) = mpsc::sync_channel(1);
        let outcome = match self
            .tx
            .as_ref()
            .ok_or("audio session is closed")
            .and_then(|tx| {
                tx.send(Message::Run {
                    request,
                    samples,
                    cancel,
                    events,
                    reply,
                })
                .map_err(|_| "audio worker stopped")
            }) {
            Ok(()) => {
                let mut callback_failed = false;
                while let Ok(event) = rx.recv() {
                    if !callback_failed
                        && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| emit(event)))
                            .is_err()
                    {
                        self.cancel();
                        callback_failed = true;
                    }
                }
                let finished = result
                    .recv()
                    .unwrap_or_else(|_| Err("audio worker stopped without a result".into()));
                if callback_failed {
                    Err("audio event callback panicked".into())
                } else {
                    finished
                }
            }
            Err(e) => Err(e.into()),
        };
        *self.active.lock().unwrap_or_else(|p| p.into_inner()) = None;
        outcome
    }
}
impl Drop for AudioSession {
    fn drop(&mut self) {
        self.cancel();
        self.tx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
fn run_worker(engine: Engine, rx: Receiver<Message>) {
    while let Ok(Message::Run {
        request,
        samples,
        cancel,
        events,
        reply,
    }) = rx.recv()
    {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _permit =
                crate::heavy::HeavyWorkGuard::acquire_cancellable(|| cancel.is_cancelled())
                    .ok_or("audio job cancelled")?;
            cancel.checkpoint()?;
            let _ = events.send(AudioEvent::Progress(AudioProgress {
                stage: "running".into(),
                completed: 0,
                total: None,
            }));
            admit_memory(engine.estimate_run_bytes(&request, &samples)?)?;
            let outcome = engine.execute(&request, &samples, &cancel, &events);
            // Cancel discards unfinished output only after the backend actually stops.
            cancel.checkpoint()?;
            outcome
        }))
        .unwrap_or_else(|_| Err("audio inference panicked".into()));
        drop(events);
        let _ = reply.send(outcome);
    }
}
/// Speaker turns as a transcript: one segment per turn, no text, speakers
/// `S1`, `S2`, ... in order of first appearance. Hosts localize the label.
fn diarization_transcript(d: &crate::coreml::Diarization) -> AudioTranscript {
    AudioTranscript {
        text: String::new(),
        language: None,
        segments: d
            .turns
            .iter()
            .map(|t| AudioSegment {
                start_seconds: Some(t.start),
                end_seconds: Some(t.end),
                text: String::new(),
                // Frame-grid turn boundaries (16.875 ms), not word alignment.
                timing: "segment".into(),
                speaker: Some(format!("S{}", t.speaker + 1)),
                words: None,
            })
            .collect(),
        tags: None,
        token_logprobs: None,
    }
}
/// Persisted family string of the MegaTTS3 voice-cloning engine.
pub const MEGATTS3_FAMILY: &str = "megatts3";
/// Persisted family string of the Fish Audio Drama 3 engine.
pub const FISH_DRAMA3_FAMILY: &str = "fish_drama3";
/// Persisted family string of the OmniVoice engine (the checkpoint
/// config's `model_type`).
pub const OMNIVOICE_FAMILY: &str = "omnivoice";
/// Persisted family string of the MiniMax Music 3 engine.
pub const MUSIC3_FAMILY: &str = "minimax_music3";
/// Persisted family string of the ACE-Step 1.5 turbo music engine.
pub const ACE_STEP15_FAMILY: &str = crate::ace_step15::FAMILY;
/// Persisted family string of the ACE Music V1 Flash engine.
pub const ACE_FLASH_FAMILY: &str = crate::ace_flash_song::FAMILY;
/// Persisted family string of the MossFormer2 SE 48 kHz enhancement engine.
pub const MOSSFORMER2_SE_FAMILY: &str = "mossformer2_se";
/// Persisted family string of the inworld Voice Isolator engine.
pub const VOICE_ISOLATOR_FAMILY: &str = "voice_isolator";
/// Persisted family string of the Mel-Band RoFormer separation engine.
pub const MEL_ROFORMER_FAMILY: &str = "mel_roformer";
/// The rate every separation engine runs and returns at.
const SEPARATION_RATE: u32 = 44_100;
/// Input rates an enhancement job accepts, as for cloning references.
const ENHANCEMENT_INPUT_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;
/// A Parakeet TDT transcript (Core ML or the Fluid CPU port) as segments
/// with word times.
fn parakeet_transcript(aligned: &audio::stt::nemo::AlignedResult) -> AudioTranscript {
    AudioTranscript {
        text: aligned.text.clone(),
        // Parakeet v3 identifies no language; it is reported as unknown
        // rather than guessed.
        language: None,
        segments: aligned
            .sentences
            .iter()
            .map(|s| AudioSegment {
                start_seconds: Some(f64::from(s.start)),
                end_seconds: Some(f64::from(s.end)),
                text: s.text.trim().to_string(),
                // Decoder-frame alignment (80 ms grid), not a window or clip
                // extent.
                timing: "token".into(),
                speaker: None,
                words: Some(
                    crate::coreml::parakeet::words(&s.tokens)
                        .into_iter()
                        .map(|(text, start, end)| AudioWord {
                            text,
                            start_seconds: f64::from(start),
                            end_seconds: f64::from(end),
                        })
                        .collect(),
                ),
            })
            .collect(),
        tags: None,
        token_logprobs: None,
    }
}

/// Reference audio bounds for cloning: shorter clips align poorly, and the
/// pipeline uses at most 28 s.
const CLONE_REFERENCE_SECONDS: std::ops::RangeInclusive<f64> = 1.0..=30.0;
const CLONE_REFERENCE_RATES: std::ops::RangeInclusive<u32> = 8_000..=192_000;

/// The checks a session runs before queueing a job, for hosts that refuse a
/// request as the caller's mistake before submitting it. `family` is the
/// loaded engine's ([`AudioSession::family`]).
pub fn validate_request(
    family: &str,
    request: &AudioRequest,
    samples: &[f32],
) -> Result<(), String> {
    validate(family, false, false, request, samples)
}

/// [`validate_request`] for a session whose ACE-Step DiT is `ace_guided`
/// (SFT or base) or turbo, and that holds the planner or not.
fn validate(
    family: &str,
    ace_guided: bool,
    ace_planner: bool,
    request: &AudioRequest,
    samples: &[f32],
) -> Result<(), String> {
    // A transcript style is a Fluid Speech Pro CPU setting; elsewhere it
    // would be ignored and look like it worked.
    if let Some(style) = request.transcript_style.as_deref() {
        if family != crate::fluid_speech::FAMILY || request.task != AudioTask::SpeechToText {
            return Err("transcript_style is a Fluid Speech Pro transcription setting; this model does not take it".into());
        }
        crate::fluid_speech::parse_style(Some(style))?;
    }
    // Up here so the TTS families that return early are covered too.
    if family == ACE_FLASH_FAMILY && request.ace_step15_set() {
        return Err("shift, dcw, the guidance settings, cover_strength, cover_noise_strength, variation_seed, variation_strength, the repaint settings, plan_with_lm and lora_strength are ACE-Step 1.5 settings; ACE Music V1 Flash does not take them".into());
    }
    if family != ACE_STEP15_FAMILY
        && (request.ace_step15_set() || family != ACE_FLASH_FAMILY && request.song_metadata_set())
    {
        return Err("bpm, key_scale, time_signature, shift, dcw, the guidance settings, cover_strength, cover_noise_strength, variation_seed, variation_strength, the repaint settings, plan_with_lm and lora_strength are ACE-Step settings; this model does not take them".into());
    }
    // One guard for every other engine: a setting a model ignores would look
    // like it worked.
    if family != FISH_DRAMA3_FAMILY && request.sampling_set(family) {
        // Music 3 takes max_frames, so its refusal names only the other three.
        return Err(if family == MUSIC3_FAMILY {
            "temperature, top_p and top_k are Drama 3 sampler settings; this model does not take them"
        } else {
            "temperature, top_p, top_k and max_frames are Drama 3 sampler settings; this model does not take them"
        }
        .into());
    }
    if request.task == AudioTask::TextToSpeech && family == MEGATTS3_FAMILY {
        return megatts3_request(request, samples).map(|_| ());
    }
    if request.task == AudioTask::TextToSpeech && family == FISH_DRAMA3_FAMILY {
        return fish_drama3_request(request, samples).map(|_| ());
    }
    if request.task == AudioTask::TextToSpeech && family == OMNIVOICE_FAMILY {
        return omnivoice_request(request, samples).map(|_| ());
    }
    match request.task {
        AudioTask::SpeechToText => {
            if samples.is_empty()
                || samples.len() > MAX_INPUT_SAMPLES
                || samples.iter().any(|v| !v.is_finite())
            {
                return Err(
                    "transcription needs finite 16 kHz mono PCM, at most 30 minutes".into(),
                );
            }
        }
        AudioTask::TextToSpeech => {
            if !samples.is_empty()
                || request.text.trim().is_empty()
                || request.text.len() > 32_768
                || !request.speed.is_finite()
                || !(0.5..=2.0).contains(&request.speed)
            {
                return Err(
                    "speech needs 1 through 32768 text bytes and speed 0.5 through 2.0".into(),
                );
            }
            kokoro_request(request)?
                .validate()
                .map_err(|e| e.to_string())?;
        }
        AudioTask::Diarization => {
            if samples.is_empty()
                || samples.len() > MAX_INPUT_SAMPLES
                || samples.iter().any(|v| !v.is_finite())
            {
                return Err(
                    "speaker diarization needs finite 16 kHz mono PCM, at most 30 minutes".into(),
                );
            }
        }
        AudioTask::Enhancement => {
            enhancement_input(request, samples)?;
        }
        AudioTask::Separation => {
            separation_input(request, samples)?;
        }
        AudioTask::Music => {
            // ACE-Step reads PCM as the song to restyle; no other music
            // engine takes any.
            if family == ACE_STEP15_FAMILY {
                let ace = ace_step15_request(request, samples, ace_guided)?;
                if ace.plan_with_lm && !ace_planner {
                    return Err(PLAN_NEEDS_PLANNER.into());
                }
            } else if !samples.is_empty() {
                return Err("this music model does not accept PCM".into());
            } else if family == ACE_FLASH_FAMILY {
                ace_flash_request(request)?;
            } else {
                music_request(request)
                    .validate()
                    .map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}
/// Checks an enhancement job and returns its input rate. Output is the input
/// resampled to 48 kHz (every enhancement family runs there), so its length
/// is bounded by the output limit as well as the input limit.
fn enhancement_input(r: &AudioRequest, samples: &[f32]) -> Result<u32, String> {
    let rate = r
        .input_sample_rate
        .ok_or("enhancement needs input_sample_rate for the job's PCM")?;
    if !ENHANCEMENT_INPUT_RATES.contains(&rate) {
        return Err(format!(
            "input_sample_rate must be {} through {} Hz",
            ENHANCEMENT_INPUT_RATES.start(),
            ENHANCEMENT_INPUT_RATES.end()
        ));
    }
    let resampled = (samples.len() as u64 * u64::from(ENHANCEMENT_RATE)).div_ceil(u64::from(rate));
    if samples.is_empty()
        || samples.len() > MAX_INPUT_SAMPLES
        || resampled > MAX_OUTPUT_SAMPLES as u64
        || samples.iter().any(|v| !v.is_finite())
    {
        return Err(format!(
            "enhancement needs finite mono PCM, at most {} seconds at 48 kHz",
            MAX_OUTPUT_SAMPLES / ENHANCEMENT_RATE as usize
        ));
    }
    Ok(rate)
}
/// The rate every enhancement engine runs and returns at.
const ENHANCEMENT_RATE: u32 = 48_000;
/// Checks a separation job and returns its input rate and channel count.
/// The output is stereo at 44.1 kHz, so the resampled frame count is
/// bounded by the output limit (6 minutes) as well as the input limit.
fn separation_input(r: &AudioRequest, samples: &[f32]) -> Result<(u32, usize), String> {
    let rate = r
        .input_sample_rate
        .ok_or("separation needs input_sample_rate for the job's PCM")?;
    if !ENHANCEMENT_INPUT_RATES.contains(&rate) {
        return Err(format!(
            "input_sample_rate must be {} through {} Hz",
            ENHANCEMENT_INPUT_RATES.start(),
            ENHANCEMENT_INPUT_RATES.end()
        ));
    }
    let channels = match r.input_channels {
        Some(1) => 1usize,
        Some(2) => 2,
        Some(other) => return Err(format!("input_channels must be 1 or 2, got {other}")),
        None => return Err("separation needs input_channels (1 or 2) for the job's PCM".into()),
    };
    let frames = samples.len() / channels;
    let resampled = (frames as u64 * u64::from(SEPARATION_RATE)).div_ceil(u64::from(rate));
    if samples.is_empty()
        || samples.len() % channels != 0
        || samples.len() > MAX_INPUT_SAMPLES
        || resampled.saturating_mul(2) > MAX_OUTPUT_SAMPLES as u64
        || samples.iter().any(|v| !v.is_finite())
    {
        return Err(format!(
            "separation needs finite whole-frame PCM, at most {} seconds at 44.1 kHz",
            MAX_OUTPUT_SAMPLES / (2 * SEPARATION_RATE as usize)
        ));
    }
    Ok((rate, channels))
}
/// Validates a cloning request and maps it onto the pipeline's parameters.
/// `voice` is ignored: the voice comes from the reference audio.
fn megatts3_request<'a>(
    r: &'a AudioRequest,
    samples: &'a [f32],
) -> Result<crate::megatts3::CloneRequest<'a>, String> {
    use audio::tts::megatts3::SynthParams;
    if !r.consent {
        return Err("voice cloning needs consent: set consent to true to confirm you have the right to use the reference voice".into());
    }
    let rate = r
        .reference_sample_rate
        .ok_or("voice cloning needs reference_sample_rate for the reference audio")?;
    if !CLONE_REFERENCE_RATES.contains(&rate) {
        return Err(format!(
            "reference_sample_rate {rate} is outside 8000 through 192000 Hz"
        ));
    }
    let seconds = samples.len() as f64 / f64::from(rate);
    if !CLONE_REFERENCE_SECONDS.contains(&seconds) || samples.iter().any(|v| !v.is_finite()) {
        return Err(format!(
            "voice cloning needs 1 through 30 seconds of finite reference audio, got {seconds:.2} s"
        ));
    }
    if r.text.trim().is_empty() || r.text.len() > 32_768 {
        return Err("speech needs 1 through 32768 text bytes".into());
    }
    if !r.speed.is_finite() || !(0.5..=2.0).contains(&r.speed) {
        return Err("speed must be 0.5 through 2.0".into());
    }
    if r.language
        .as_deref()
        .is_some_and(|l| !l.is_empty() && !l.to_ascii_lowercase().starts_with("en"))
    {
        return Err("MegaTTS3 speaks English only".into());
    }
    if r.instruction
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err("MegaTTS3 does not take an instruction".into());
    }
    if r.reference_text
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err("MegaTTS3 aligns the reference itself and does not take reference_text".into());
    }
    let defaults = SynthParams::default();
    let steps = r.steps.unwrap_or(defaults.steps);
    if !(1..=100).contains(&steps) {
        return Err(format!("steps {steps} is outside 1 through 100"));
    }
    let in_range = |name: &str, v: Option<f32>, default: f32, high: f32| -> Result<f32, String> {
        let v = v.unwrap_or(default);
        if v.is_finite() && (0.1..=high).contains(&v) {
            Ok(v)
        } else {
            Err(format!("{name} {v} is outside 0.1 through {high}"))
        }
    };
    let params = SynthParams {
        steps,
        p_w: in_range("p_w", r.p_w, defaults.p_w, 5.0)?,
        t_w: in_range("t_w", r.t_w, defaults.t_w, 10.0)?,
        // Durations scale with alpha, so a faster speed is a smaller alpha.
        dur_alpha: 1.0 / r.speed,
        ..defaults
    };
    audio::tts::megatts3::plan_chunks(&r.text, params.max_chunk_bytes)
        .map_err(|e| e.to_string())?;
    Ok(crate::megatts3::CloneRequest {
        text: &r.text,
        reference: samples,
        reference_rate: rate,
        seed: r.seed.unwrap_or(0),
        params,
    })
}

/// Validates a Drama 3 request. Speech without PCM speaks in a voice the model
/// picks; PCM makes it a clone, which needs consent and the reference's
/// transcript. `voice` and `language` are ignored (the voice comes from the
/// reference, and the model reads the language off the text).
fn fish_drama3_request<'a>(
    r: &'a AudioRequest,
    samples: &'a [f32],
) -> Result<crate::fish_drama3::Drama3Request<'a>, String> {
    use audio::tts::fish_drama3::chunking::validate_text;
    if r.text.trim().is_empty() || r.text.len() > 32_768 {
        return Err("speech needs 1 through 32768 text bytes".into());
    }
    validate_text(&r.text, "text").map_err(|e| e.to_string())?;
    if !r.speed.is_finite() || r.speed != 1.0 {
        return Err("Drama 3 has no speed control; leave speed at 1.0".into());
    }
    if r.instruction
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        return Err(
            "Drama 3 takes delivery cues inline, such as [whispers], not an instruction".into(),
        );
    }
    if r.p_w.is_some() || r.t_w.is_some() {
        return Err("p_w and t_w are MegaTTS3 guidance weights; Drama 3 does not take them".into());
    }
    let sampling = r.drama3_sampling();
    // Refused here as the caller's mistake, before a job queues.
    sampling.options(0)?;
    let transcript = r.reference_text.as_deref().map(str::trim).unwrap_or("");
    let reference = if samples.is_empty() {
        if !transcript.is_empty() {
            return Err("reference_text needs reference audio".into());
        }
        None
    } else {
        if !r.consent {
            return Err("voice cloning needs consent: set consent to true to confirm you have the right to use the reference voice".into());
        }
        let rate = r
            .reference_sample_rate
            .ok_or("voice cloning needs reference_sample_rate for the reference audio")?;
        if !CLONE_REFERENCE_RATES.contains(&rate) {
            return Err(format!(
                "reference_sample_rate {rate} is outside 8000 through 192000 Hz"
            ));
        }
        let seconds = samples.len() as f64 / f64::from(rate);
        if !CLONE_REFERENCE_SECONDS.contains(&seconds) || samples.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "voice cloning needs 1 through 30 seconds of finite reference audio, got {seconds:.2} s"
            ));
        }
        if transcript.is_empty() {
            return Err(
                "Drama 3 voice cloning needs reference_text, the reference audio's transcript"
                    .into(),
            );
        }
        validate_text(transcript, "reference_text").map_err(|e| e.to_string())?;
        Some((samples, rate, transcript))
    };
    Ok(crate::fish_drama3::Drama3Request {
        text: &r.text,
        reference,
        seed: r.seed.unwrap_or(0),
        sampling,
    })
}

/// Validates an OmniVoice request. Speech without PCM speaks with the
/// model's auto voice; PCM makes it a clone, which needs consent.
/// `voice` is ignored (the model has no named voices); `p_w`/`t_w` are
/// MegaTTS3 guidance weights and refuse.
fn omnivoice_request<'a>(
    r: &'a AudioRequest,
    samples: &'a [f32],
) -> Result<crate::omnivoice::OmniVoiceRequest<'a>, String> {
    if r.text.trim().is_empty() || r.text.len() > 32_768 {
        return Err("speech needs 1 through 32768 text bytes".into());
    }
    if !r.speed.is_finite() || !(0.5..=2.0).contains(&r.speed) {
        return Err("speed must be 0.5 through 2.0".into());
    }
    // The audio exists only after every step and the decode, so a text that
    // cannot fit the output limit is refused here.
    let frames = audio::tts::omnivoice::pipeline::target_frames(&r.text, r.speed);
    if frames.saturating_mul(audio::tts::omnivoice::pipeline::SAMPLES_PER_FRAME)
        > MAX_OUTPUT_SAMPLES
    {
        return Err(format!(
            "text is too long at speed {}: its speech would pass the {MAX_OUTPUT_SAMPLES}-sample output limit; shorten the text or raise the speed",
            r.speed
        ));
    }
    if r.p_w.is_some() || r.t_w.is_some() {
        return Err(
            "p_w and t_w are MegaTTS3 guidance weights; OmniVoice does not take them".into(),
        );
    }
    let instruction = r
        .instruction
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(instruction) = instruction {
        crate::omnivoice::validate_instruction(instruction)?;
    }
    let language = r
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "auto");
    let steps = r
        .steps
        .unwrap_or(audio::tts::omnivoice::pipeline::GenerateParams::default().steps);
    if !(1..=100).contains(&steps) {
        return Err(format!("steps {steps} is outside 1 through 100"));
    }
    let reference = if samples.is_empty() {
        if r.reference_text
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
        {
            return Err("reference_text needs reference audio".into());
        }
        None
    } else {
        if !r.consent {
            return Err("voice cloning needs consent: set consent to true to confirm you have the right to use the reference voice".into());
        }
        let rate = r
            .reference_sample_rate
            .ok_or("voice cloning needs reference_sample_rate for the reference audio")?;
        if !CLONE_REFERENCE_RATES.contains(&rate) {
            return Err(format!(
                "reference_sample_rate {rate} is outside 8000 through 192000 Hz"
            ));
        }
        let seconds = samples.len() as f64 / f64::from(rate);
        if !CLONE_REFERENCE_SECONDS.contains(&seconds) || samples.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "voice cloning needs 1 through 30 seconds of finite reference audio, got {seconds:.2} s"
            ));
        }
        Some(samples)
    };
    let reference_text = r
        .reference_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    Ok(crate::omnivoice::OmniVoiceRequest {
        text: &r.text,
        language,
        instruction,
        reference,
        reference_rate: r.reference_sample_rate.unwrap_or(0),
        reference_text,
        steps,
        speed: r.speed,
        seed: r.seed.unwrap_or(0),
    })
}

fn music_request(r: &AudioRequest) -> audio::music::minimax_music3::TextGenerateRequest {
    audio::music::minimax_music3::TextGenerateRequest {
        caption: r.caption.clone(),
        lyrics: r.lyrics.clone(),
        duration_seconds: r.duration_seconds,
        max_frames: r.max_frames,
        context_size: r.context_size,
        steps: r.steps,
        seed: r.seed,
    }
}

/// The song an ACE-Step job restyles: its PCM, interleaved at
/// `input_sample_rate` with `input_channels`. `None` without PCM, where
/// the two restyle settings are refused rather than ignored. Length,
/// rate and channel limits are the pipeline's
/// (`audio::music::ace_step15::source`).
fn ace_step15_source<'a>(
    r: &AudioRequest,
    samples: &'a [f32],
) -> Result<Option<crate::ace_step15::Source<'a>>, String> {
    if samples.is_empty() {
        if r.cover_strength.is_some() || r.cover_noise_strength.is_some() {
            return Err(
                "cover_strength and cover_noise_strength restyle a source song; send it as the job's PCM"
                    .into(),
            );
        }
        if r.repaint_set() {
            return Err(
                "the repaint settings repaint a source song; send it as the job's PCM".into(),
            );
        }
        return Ok(None);
    }
    // A repaint follows the source everywhere but its region; the cover
    // strengths would be ignored.
    if r.repaint_set() && (r.cover_strength.is_some() || r.cover_noise_strength.is_some()) {
        return Err(
            "a repaint takes no cover_strength or cover_noise_strength; they restyle the whole song"
                .into(),
        );
    }
    let sample_rate = r
        .input_sample_rate
        .ok_or("ACE-Step restyle needs input_sample_rate for the job's PCM")?;
    let channels = usize::from(
        r.input_channels
            .ok_or("ACE-Step restyle needs input_channels for the job's PCM")?,
    );
    if samples.len() > MAX_INPUT_SAMPLES {
        return Err("ACE-Step source exceeds the audio input limit".into());
    }
    audio::music::ace_step15::source::check_source(samples.len(), sample_rate, channels)
        .map_err(|e| e.to_string())?;
    if samples.iter().any(|v| !v.is_finite()) {
        return Err("ACE-Step source samples must be finite".into());
    }
    let strength = |name: &str, value: Option<f32>, default: f32| {
        let v = value.unwrap_or(default);
        if (0.0..=1.0).contains(&v) {
            Ok(v)
        } else {
            Err(format!("ACE-Step {name} must be 0 through 1"))
        }
    };
    let (cover_strength, noise_strength) = if r.repaint_set() {
        (1.0, 0.0)
    } else {
        (
            strength(
                "cover_strength",
                r.cover_strength,
                crate::ace_step15::COVER_STRENGTH,
            )?,
            strength(
                "cover_noise_strength",
                r.cover_noise_strength,
                crate::ace_step15::COVER_NOISE_STRENGTH,
            )?,
        )
    };
    Ok(Some(crate::ace_step15::Source {
        pcm: samples,
        sample_rate,
        channels,
        cover_strength,
        noise_strength,
        vae_noise: None,
    }))
}

/// A repaint of the job's source song, checked against its length. `None`
/// when no repaint setting is set.
fn ace_step15_repaint(
    r: &AudioRequest,
    source: Option<&crate::ace_step15::Source<'_>>,
) -> Result<Option<crate::ace_step15::Repaint>, String> {
    if !r.repaint_set() {
        return Ok(None);
    }
    let source =
        source.ok_or("the repaint settings repaint a source song; send it as the job's PCM")?;
    let (Some(start_seconds), Some(end_seconds)) = (r.repaint_start_seconds, r.repaint_end_seconds)
    else {
        return Err(
            "ACE-Step repaint_start_seconds and repaint_end_seconds must be set together".into(),
        );
    };
    let repaint = crate::ace_step15::Repaint {
        start_seconds,
        end_seconds,
        strength: r
            .repaint_strength
            .unwrap_or(audio::music::ace_step15::repaint::DEFAULT_STRENGTH),
    };
    let frames = audio::music::ace_step15::source::frames_at_48k(
        source.pcm.len() / source.channels,
        source.sample_rate,
    );
    repaint
        .check(frames as f64 / f64::from(audio::music::ace_step15::SAMPLE_RATE))
        .map_err(|e| format!("ACE-Step {e}"))?;
    Ok(Some(repaint))
}

/// An ACE-Step 1.5 turbo music request: text2music, or a restyle of the
/// job's PCM when it carries any. Turbo runs a fixed 8-step schedule and
/// sizes itself from the duration (or the source), so a different step
/// count or a context size is refused rather than ignored (`max_frames`
/// is refused by the shared sampler-field guard).
fn ace_step15_request<'a>(
    r: &'a AudioRequest,
    samples: &'a [f32],
    guided: bool,
) -> Result<crate::ace_step15::Request<'a>, String> {
    if r.caption.len() > 32_768 {
        return Err("ACE-Step caption must be at most 32768 bytes".into());
    }
    let source = ace_step15_source(r, samples)?;
    let repaint = ace_step15_repaint(r, source.as_ref())?;
    // A restyle takes its length from the source, so the duration (which a
    // missing key fills with the shared default) is not read.
    let duration = match source {
        Some(_) => 0.0,
        None => {
            let duration = r
                .duration_seconds
                .ok_or("ACE-Step needs duration_seconds")?;
            let max = audio::music::ace_step15::pipeline::MAX_DURATION_SECONDS;
            if !(duration.is_finite() && duration > 0.0 && duration <= max) {
                return Err(format!("ACE-Step duration_seconds must be in (0, {max}]"));
            }
            duration
        }
    };
    let (steps, guidance) = ace_step15_sampling(r, guided)?;
    let plan_with_lm = r.plan_with_lm.unwrap_or(false);
    if plan_with_lm && source.is_some() {
        return Err(
            "ACE-Step plan_with_lm is for text2music; a restyle or repaint follows its source"
                .into(),
        );
    }
    if r.context_size.is_some() {
        return Err("context_size is a MiniMax Music 3 setting; ACE-Step does not take it".into());
    }
    // Upstream's `set_lora_scale` range.
    if r.lora_strength
        .is_some_and(|s| !(0.0..=audio::music::ace_step15::lora::MAX_STRENGTH).contains(&s))
    {
        return Err("ACE-Step lora_strength must be 0 through 1".into());
    }
    let language = r.language.as_deref().unwrap_or("en");
    if language.is_empty()
        || language.len() > 16
        || !language
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("ACE-Step language must be a short code such as en, zh or ja".into());
    }
    if r.bpm.is_some_and(|b| !(30..=300).contains(&b)) {
        return Err("ACE-Step bpm must be 30 through 300".into());
    }
    // Both strings go into the prompt verbatim, so a newline would forge
    // another metadata line.
    let key_scale = match r.key_scale.as_deref() {
        None => "",
        Some(k) if !k.trim().is_empty() && k.len() <= 32 && !k.chars().any(char::is_control) => k,
        Some(_) => return Err(
            "ACE-Step key_scale must be non-blank, at most 32 bytes, with no control characters"
                .into(),
        ),
    };
    let time_signature = match r.time_signature.as_deref() {
        None => "",
        Some(t @ ("2" | "3" | "4" | "6")) => t,
        Some(_) => return Err("ACE-Step time_signature must be 2, 3, 4 or 6".into()),
    };
    // The turbo pipeline snaps any other value to the nearest trained
    // shift without saying so.
    let shift = r.shift.unwrap_or(crate::ace_step15::SHIFT);
    if guided && !crate::ace_step15::GUIDED_SHIFTS.contains(&shift) {
        return Err("ACE-Step SFT and base shift must be 1 through 5".into());
    }
    if !guided && ![1.0, 2.0, 3.0].contains(&shift) {
        return Err("ACE-Step turbo shift must be 1, 2 or 3".into());
    }
    let variation = match (r.variation_seed, r.variation_strength) {
        (None, None) => None,
        (Some(seed), Some(strength)) if (0.0..=1.0).contains(&strength) => {
            Some(crate::ace_step15::Variation { seed, strength })
        }
        (Some(_), Some(_)) => return Err("ACE-Step variation_strength must be 0 through 1".into()),
        _ => {
            return Err(
                "ACE-Step variation_seed and variation_strength must be set together".into(),
            )
        }
    };
    Ok(crate::ace_step15::Request {
        caption: &r.caption,
        lyrics: &r.lyrics,
        language,
        duration_seconds: duration,
        seed: r.seed.unwrap_or(0),
        bpm: r.bpm,
        key_scale,
        time_signature,
        shift,
        steps,
        guidance,
        // Upstream turns DCW on for turbo and off for the other DiTs.
        dcw: r.dcw.unwrap_or(!guided),
        plan_with_lm,
        lora_strength: r.lora_strength,
        source,
        variation,
        repaint,
    })
}

/// An ACE Music V1 Flash request: a description and lyrics, with any of
/// length, tempo, key, meter and language left to the model when unset. A
/// setting it has no use for is refused rather than ignored (`max_frames` by
/// the shared sampler-field guard).
pub fn ace_flash_request(
    r: &AudioRequest,
) -> Result<audio::music::ace_flash::plan::Request, String> {
    if r.context_size.is_some() {
        return Err(
            "context_size is a MiniMax Music 3 setting; ACE Music V1 Flash does not take it".into(),
        );
    }
    if r.steps.is_some_and(|s| s != crate::ace_flash_song::STEPS) {
        return Err(format!(
            "ACE Music V1 Flash runs a fixed {}-step schedule; leave steps unset",
            crate::ace_flash_song::STEPS
        ));
    }
    if r.bpm.is_some_and(|b| !(30..=300).contains(&b)) {
        return Err("ACE Music V1 Flash bpm must be 30 through 300".into());
    }
    // The model reads these three as YAML values of its own plan, so each is
    // held to characters that cannot end one or start another.
    let language = r.language.as_deref().map(str::trim);
    if language.is_some_and(|l| {
        !(2..=16).contains(&l.len()) || !l.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-')
    }) {
        return Err("ACE Music V1 Flash language must be a short code such as en, zh or ja".into());
    }
    let key = r.key_scale.as_deref().map(str::trim);
    if key.is_some_and(|k| {
        let letters = |c: char| c.is_ascii_alphabetic() || " #\u{266d}\u{266f}".contains(c);
        k.is_empty() || k.len() > 32 || !k.chars().all(letters) || k.contains(" #")
    }) {
        return Err("ACE Music V1 Flash key_scale must be a key and mode such as C major".into());
    }
    let meter = r.time_signature.as_deref();
    if meter.is_some_and(|t| !matches!(t, "2" | "3" | "4" | "6")) {
        return Err("ACE Music V1 Flash time_signature must be 2, 3, 4 or 6".into());
    }
    let request = audio::music::ace_flash::plan::Request {
        caption: r.caption.clone(),
        lyrics: r.lyrics.clone(),
        duration_seconds: r.duration_seconds,
        bpm: r.bpm.map(|b| b.to_string()),
        key_scale: key.map(str::to_owned),
        time_signature: meter.map(str::to_owned),
        language: language.map(str::to_owned),
        seed: r.seed.unwrap_or(0),
    };
    // Its own limits: a description, text that fits, and the length.
    request.prompt().map_err(|e| e.to_string())?;
    request.token_limit().map_err(|e| e.to_string())?;
    Ok(request)
}

/// Steps and guidance for the loaded DiT: turbo runs its fixed schedule
/// and refuses guidance; SFT and base take 1 through 200 steps (unset:
/// the pipeline's 32) and guidance (unset: upstream's 7 over the whole
/// schedule).
fn ace_step15_sampling(
    r: &AudioRequest,
    guided: bool,
) -> Result<(Option<usize>, Option<crate::ace_step15::Guidance>), String> {
    if !guided {
        if r.steps.is_some_and(|s| s != crate::ace_step15::STEPS) {
            return Err(format!(
                "ACE-Step turbo runs a fixed {}-step schedule; leave steps unset or {}",
                crate::ace_step15::STEPS,
                crate::ace_step15::STEPS
            ));
        }
        if r.guidance_set() {
            return Err("guidance_scale and the guidance interval are SFT and base settings; the turbo DiT does not take them".into());
        }
        return Ok((None, None));
    }
    let max = crate::ace_step15::MAX_STEPS;
    if r.steps.is_some_and(|s| !(1..=max).contains(&s)) {
        return Err(format!(
            "ACE-Step SFT and base steps must be 1 through {max}"
        ));
    }
    let defaults = crate::ace_step15::Guidance::default();
    let guidance = crate::ace_step15::Guidance {
        scale: r.guidance_scale.unwrap_or(defaults.scale),
        start: r.guidance_interval_start.unwrap_or(defaults.start),
        end: r.guidance_interval_end.unwrap_or(defaults.end),
    };
    guidance.check().map_err(|e| format!("ACE-Step {e}"))?;
    Ok((r.steps, Some(guidance)))
}
enum Engine {
    Whisper(Box<crate::WhisperRunner>),
    Qwen(Box<crate::Qwen3AsrRunner>),
    QwenMetal(std::cell::RefCell<Box<crate::qwen3_asr_metal::Qwen3AsrMetalEngine>>),
    ParakeetCoreMl(Box<crate::coreml::ParakeetCoreMl>),
    FluidSpeech(std::cell::RefCell<Box<crate::fluid_speech::FluidSpeechRunner>>),
    DiarizationCoreMl(Box<crate::coreml::DiarizationCoreMl>),
    Kokoro(Box<crate::KokoroRunner>),
    KokoroPortable(Box<audio::tts::kokoro::KokoroSynthesizer>),
    MegaTts3(std::cell::RefCell<Box<crate::megatts3::MegaTts3Runner>>),
    FishDrama3(std::cell::RefCell<Box<crate::fish_drama3::FishDrama3Runner>>),
    OmniVoice(std::cell::RefCell<Box<crate::omnivoice::OmniVoiceRunner>>),
    Music(Box<crate::Music3Runner>),
    AceStep15(std::cell::RefCell<Box<crate::ace_step15::AceStep15Runner>>),
    AceFlash(Box<crate::ace_flash_song::AceFlashRunner>),
    MossFormer2Se(Box<audio::sts::mossformer2_se::MossFormer2Se>),
    VoiceIsolator(Box<audio::sts::VoiceIsolator>),
    MelRoFormer(Box<audio::sts::mel_roformer::MelRoFormer>),
}
// The observer owns an event sender, so it must be removed even if a backend panics.
#[cfg(test)]
struct MusicTraceReset<'a>(&'a crate::Music3Runner);
#[cfg(test)]
impl Drop for MusicTraceReset<'_> {
    fn drop(&mut self) {
        self.0.clear_trace_observer();
    }
}
impl Engine {
    /// An ACE-Step engine on the SFT or base DiT.
    fn ace_guided(&self) -> bool {
        matches!(self, Self::AceStep15(m) if !m.borrow().is_turbo())
    }
    /// An ACE-Step engine holding the 5 Hz LM planner.
    fn ace_planner(&self) -> bool {
        matches!(self, Self::AceStep15(m) if m.borrow().has_planner())
    }
    /// An ACE-Step engine whose DiT runs a LoRA.
    fn ace_lora(&self) -> bool {
        matches!(self, Self::AceStep15(m) if m.borrow().has_lora())
    }
    fn family(&self) -> &'static str {
        match self {
            Self::Whisper(_) => "whisper",
            Self::Qwen(_) | Self::QwenMetal(_) => "qwen3_asr",
            Self::ParakeetCoreMl(_) => crate::coreml::CoreMlLayout::ParakeetTdt.family(),
            Self::FluidSpeech(_) => crate::fluid_speech::FAMILY,
            Self::DiarizationCoreMl(_) => crate::coreml::CoreMlLayout::SpeakerDiarization.family(),
            Self::Kokoro(_) | Self::KokoroPortable(_) => "kokoro",
            Self::MegaTts3(_) => MEGATTS3_FAMILY,
            Self::FishDrama3(_) => FISH_DRAMA3_FAMILY,
            Self::OmniVoice(_) => OMNIVOICE_FAMILY,
            Self::Music(_) => MUSIC3_FAMILY,
            Self::AceStep15(_) => ACE_STEP15_FAMILY,
            Self::AceFlash(_) => ACE_FLASH_FAMILY,
            Self::MossFormer2Se(_) => MOSSFORMER2_SE_FAMILY,
            Self::VoiceIsolator(_) => VOICE_ISOLATOR_FAMILY,
            Self::MelRoFormer(_) => MEL_ROFORMER_FAMILY,
        }
    }
    fn open(
        path: &Path,
        task: AudioTask,
        allow_portable: bool,
        allow_experimental_metal: bool,
        parts: &AceStepParts,
    ) -> Result<Self, String> {
        let ace_step = task == AudioTask::Music && crate::ace_step15::detect(path);
        if parts.vae.is_some() && !ace_step {
            return Err(VAE_IS_ACE_STEP_ONLY.into());
        }
        if parts.dit.is_some() && !ace_step {
            return Err(DIT_IS_ACE_STEP_ONLY.into());
        }
        if parts.planner.is_some() && !ace_step {
            return Err(PLANNER_IS_ACE_STEP_ONLY.into());
        }
        if parts.lora.is_some() && !ace_step {
            return Err(LORA_IS_ACE_STEP_ONLY.into());
        }
        match task {
            AudioTask::SpeechToText => {
                // Core ML exports ship no `model_type`, so recognize them by
                // layout before reading config.json.
                let layout = crate::coreml::detect_layout(path);
                if layout == Some(crate::coreml::CoreMlLayout::ParakeetUnified) {
                    return Err(UNIFIED_IS_STREAMING_ONLY.into());
                }
                if layout == Some(crate::coreml::CoreMlLayout::ParakeetTdt) {
                    let opts = crate::coreml::ParakeetCoreMlOptions::for_model(path)?;
                    return crate::coreml::ParakeetCoreMl::open(path, &opts)
                        .map(|m| Self::ParakeetCoreMl(Box::new(m)));
                }
                // The Fluid MLX export declares no `model_type`; its
                // `fluid_speech` block identifies it. It has no Metal path.
                if crate::fluid_speech::is_fluid_dir(path) {
                    if !allow_portable {
                        return Err("Fluid Speech Pro runs on the CPU; portable execution requires explicit opt-in".into());
                    }
                    return crate::fluid_speech::FluidSpeechRunner::open(path)
                        .map(|m| Self::FluidSpeech(std::cell::RefCell::new(Box::new(m))));
                }
                let config: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(path.join("config.json")).map_err(|e| e.to_string())?,
                )
                .map_err(|e| e.to_string())?;
                match config.get("model_type").and_then(|v|v.as_str()) {
                    Some("whisper") => {
                        let model = crate::WhisperRunner::open(path)?;
                        if !model.using_metal() && !allow_portable {
                            return Err("Whisper Metal initialization failed; CPU execution requires explicit opt-in".into());
                        }
                        Ok(Self::Whisper(Box::new(model)))
                    },
                    Some("qwen3_asr") if allow_experimental_metal => crate::qwen3_asr_metal::Qwen3AsrMetalEngine::open(path).map(|m|Self::QwenMetal(std::cell::RefCell::new(Box::new(m)))),
                    Some("qwen3_asr") if allow_portable => crate::Qwen3AsrRunner::open(path).map(|m|Self::Qwen(Box::new(m))),
                    Some("qwen3_asr") => Err("Qwen3-ASR native workspace Metal qualification is pending; portable execution requires explicit opt-in".into()),
                    family => Err(format!("unsupported transcription model_type {family:?}")),
                }
            }
            // Declared family first: a MegaTTS3 directory must never fall
            // through to the Kokoro loader.
            AudioTask::TextToSpeech if tts_model_type(path).as_deref() == Some(MEGATTS3_FAMILY) => {
                let mut failure = String::new();
                for &device in megatts3_devices(allow_portable) {
                    match crate::megatts3::MegaTts3Runner::open(path, device) {
                        Ok(m) => {
                            if !failure.is_empty() {
                                eprintln!("MegaTTS3 runs on the CPU because Metal failed to open: {failure}");
                            }
                            return Ok(Self::MegaTts3(std::cell::RefCell::new(Box::new(m))));
                        }
                        Err(e) => failure = e.to_string(),
                    }
                }
                Err(failure)
            }
            // Metal only: the trunk is a 35B MoE whose routed experts stream
            // from disk, which has no portable path.
            AudioTask::TextToSpeech
                if tts_model_type(path).as_deref() == Some(FISH_DRAMA3_FAMILY) =>
            {
                crate::fish_drama3::FishDrama3Runner::open(
                    path,
                    model_io::ExpertCacheSlots::Fixed(crate::fish_drama3::DEFAULT_EXPERT_SLOTS),
                    model_io::ExpertResidency::Auto,
                    crate::fish_drama3::MAX_CONTEXT,
                )
                .map(|m| Self::FishDrama3(std::cell::RefCell::new(Box::new(m))))
            }
            // Declared family first: OmniVoice tries Metal, falling back to
            // CPU only when allow_portable is true.
            AudioTask::TextToSpeech
                if tts_model_type(path).as_deref() == Some(OMNIVOICE_FAMILY) =>
            {
                let mut failure = String::new();
                for &device in omnivoice_devices(allow_portable) {
                    match crate::omnivoice::OmniVoiceRunner::open(path, device) {
                        Ok(m) => {
                            if !failure.is_empty() {
                                eprintln!("OmniVoice runs on the CPU because Metal failed to open: {failure}");
                            }
                            return Ok(Self::OmniVoice(std::cell::RefCell::new(Box::new(m))));
                        }
                        Err(e) => failure = e,
                    }
                }
                Err(failure)
            }
            AudioTask::TextToSpeech if allow_portable => {
                audio::tts::kokoro::KokoroSynthesizer::open(path)
                    .map(|m| Self::KokoroPortable(Box::new(m)))
                    .map_err(|e| e.to_string())
            }
            AudioTask::TextToSpeech => crate::KokoroRunner::open(path)
                .map(|m| Self::Kokoro(Box::new(m)))
                .map_err(|e| e.to_string()),
            AudioTask::Music if crate::ace_step15::detect(path) => {
                // Metal by default; the host path is correct but slow, so
                // it opens only when the caller allows a portable engine.
                let device = if gpu::Music3Device::new().is_ok() {
                    crate::ace_step15::Device::Metal
                } else if allow_portable {
                    crate::ace_step15::Device::Cpu
                } else {
                    return Err(
                        "ACE-Step needs a Metal device (or allow_portable for the slow CPU path)"
                            .into(),
                    );
                };
                crate::ace_step15::AceStep15Runner::open_with_lora(
                    path,
                    parts.vae.as_deref(),
                    parts.dit.as_deref(),
                    parts.lora.as_deref(),
                    device,
                )
                .and_then(|m| match parts.planner.as_deref() {
                    Some(dir) => m.with_planner(dir),
                    None => Ok(m),
                })
                .map(|m| Self::AceStep15(std::cell::RefCell::new(Box::new(m))))
                .map_err(|e| e.to_string())
            }
            AudioTask::Music if crate::ace_flash_song::detect(path) => {
                crate::ace_flash_song::AceFlashRunner::open(path)
                    .map(|m| Self::AceFlash(Box::new(m)))
                    .map_err(|e| e.to_string())
            }
            AudioTask::Music => crate::Music3Runner::open(path)
                .map(|m| Self::Music(Box::new(m)))
                .map_err(|e| e.to_string()),
            AudioTask::Diarization => {
                if crate::coreml::detect_layout(path)
                    != Some(crate::coreml::CoreMlLayout::SpeakerDiarization)
                {
                    return Err("unsupported speaker diarization model: expected the Core ML pyannote community-1 export".into());
                }
                let opts = crate::coreml::DiarizationOptions::from_env()?;
                crate::coreml::DiarizationCoreMl::open(path, &opts)
                    .map(|m| Self::DiarizationCoreMl(Box::new(m)))
            }
            AudioTask::Enhancement => {
                match enhancement_family(path)? {
                    // Portable f32 CPU is the only path; no Metal offload exists
                    // to prefer, so it needs no portable opt-in.
                    MOSSFORMER2_SE_FAMILY => audio::sts::mossformer2_se::MossFormer2Se::open(path)
                        .map(|m| Self::MossFormer2Se(Box::new(m)))
                        .map_err(|e| e.to_string()),
                    // Metal for the projections, attention and scan (parity with
                    // the host port is held by runtime::voice_isolator's tests);
                    // the CPU when Metal cannot open or the env asks for it.
                    VOICE_ISOLATOR_FAMILY => {
                        use crate::voice_isolator::{default_device, open, Device};
                        let device = default_device();
                        match open(path, device) {
                            Ok(m) => Ok(Self::VoiceIsolator(Box::new(m))),
                            Err(e) if device == Device::Metal => {
                                eprintln!("voice isolator runs on the CPU because Metal failed to open: {e}");
                                open(path, Device::Cpu).map(|m| Self::VoiceIsolator(Box::new(m)))
                            }
                            Err(e) => Err(e),
                        }
                    }
                    family => Err(format!("unsupported enhancement family {family:?}")),
                }
            }
            // Portable f32 CPU only.
            AudioTask::Separation => match tts_model_type(path).as_deref() {
                Some("mel_band_roformer" | MEL_ROFORMER_FAMILY) => {
                    let model = audio::sts::mel_roformer::MelRoFormer::open(path)
                        .map_err(|e| e.to_string())?;
                    if model.config.sample_rate != SEPARATION_RATE as usize {
                        return Err(format!(
                            "separation runs at 44.1 kHz; this checkpoint declares {} Hz",
                            model.config.sample_rate
                        ));
                    }
                    Ok(Self::MelRoFormer(Box::new(model)))
                }
                other => Err(format!(
                    "unsupported separation model: expected a config.json declaring model_type \"mel_band_roformer\", got {other:?}"
                )),
            },
        }
    }
    fn estimate_run_bytes(&self, r: &AudioRequest, samples: &[f32]) -> Result<u64, String> {
        match self {
            Self::MegaTts3(_) => {
                let c = megatts3_request(r, samples)?;
                let longest = audio::tts::megatts3::plan_chunks(c.text, c.params.max_chunk_bytes)
                    .map_err(|e| e.to_string())?
                    .iter()
                    .map(String::len)
                    .max()
                    .unwrap_or(0);
                let prompt_24k = (samples.len() as u64
                    * u64::from(audio::tts::megatts3::SAMPLE_RATE)
                    / u64::from(c.reference_rate)) as usize;
                // The Metal path peaked no higher than the CPU path (its device
                // weights are counted when it opens).
                Ok(audio::tts::megatts3::activation_reserve_bytes(
                    prompt_24k,
                    longest,
                    c.params.dur_alpha,
                ))
            }
            Self::Kokoro(model) => model
                .estimate_run_bytes(&kokoro_request(r)?)
                .map_err(|e| e.to_string()),
            Self::KokoroPortable(model) => model
                .activation_reserve_bytes(&kokoro_request(r)?)
                .map_err(|e| e.to_string()),
            // A restyle is sized by its source, not by duration_seconds; an
            // extend by the song it grows into.
            Self::AceStep15(_) if !samples.is_empty() => {
                let source =
                    ace_step15_source(r, samples)?.ok_or("ACE-Step restyle needs a source")?;
                let frames = audio::music::ace_step15::source::frames_at_48k(
                    source.pcm.len() / source.channels,
                    source.sample_rate,
                );
                let extended = ace_step15_repaint(r, Some(&source))?.map_or(0, |p| {
                    (p.end_seconds * f64::from(audio::music::ace_step15::SAMPLE_RATE)).ceil()
                        as usize
                });
                Ok(crate::ace_step15::restyle_run_bytes(frames.max(extended)))
            }
            Self::OmniVoice(_) => Ok(crate::omnivoice::run_bytes(&omnivoice_request(r, samples)?)),
            Self::AceFlash(_) => Ok(crate::ace_flash_song::run_bytes(r.duration_seconds)),
            Self::QwenMetal(model) => Ok(estimate_run_bytes(r)
                .saturating_add(model.borrow().clip_cache_bytes(samples.len()))),
            _ => Ok(estimate_run_bytes(r)),
        }
    }
    fn execute(
        &self,
        r: &AudioRequest,
        samples: &[f32],
        cancel: &AudioCancel,
        events: &SyncSender<AudioEvent>,
    ) -> Result<AudioResult, String> {
        let mut result = AudioResult {
            transcript: None,
            pcm_format: None,
            sample_count: 0,
            seed: None,
            stopped_early: false,
            caption_truncated: false,
            lyrics_truncated: false,
        };
        match self {
            Self::Whisper(model) => {
                let t = model.transcribe_with_progress(
                    samples,
                    r.language.as_deref(),
                    &|| cancel.is_cancelled(),
                    |progress| {
                        let progress = match progress {
                            crate::WhisperProgress::Window { index, total } => AudioProgress {
                                stage: "window".into(),
                                completed: index,
                                total: Some(total),
                            },
                            crate::WhisperProgress::Token {
                                emitted, budget, ..
                            } => AudioProgress {
                                stage: "decode".into(),
                                completed: emitted,
                                total: Some(budget),
                            },
                        };
                        events.send(AudioEvent::Progress(progress)).is_ok()
                            && !cancel.is_cancelled()
                    },
                )?;
                result.transcript = Some(AudioTranscript {
                    text: t
                        .segments
                        .iter()
                        .map(|s| s.text.trim())
                        .filter(|s| !s.is_empty())
                        .collect::<Vec<_>>()
                        .join(" "),
                    language: Some(t.language).filter(|s| !s.is_empty()),
                    segments: t
                        .segments
                        .into_iter()
                        .map(|s| AudioSegment {
                            start_seconds: Some(s.start_seconds),
                            end_seconds: Some(s.end_seconds),
                            text: s.text,
                            timing: "window".into(),
                            speaker: None,
                            words: None,
                        })
                        .collect(),
                    tags: None,
                    token_logprobs: None,
                });
            }
            Self::Qwen(model) => {
                let language = r
                    .language
                    .as_deref()
                    .filter(|s| !s.is_empty() && *s != "auto")
                    .map(qwen_language_name);
                let t = model.transcribe_with_details(samples, language.as_deref())?;
                if t.token_logprobs.iter().any(|value| !value.is_finite()) {
                    return Err("Qwen3-ASR returned non-finite token confidence; retry the request or use another model".into());
                }
                result.transcript = Some(AudioTranscript {
                    text: t.text.clone(),
                    language: t.reported_language,
                    segments: vec![AudioSegment {
                        start_seconds: Some(0.0),
                        end_seconds: Some(samples.len() as f64 / 16000.0),
                        text: t.text,
                        timing: "clip".into(),
                        speaker: None,
                        words: None,
                    }],
                    tags: None,
                    token_logprobs: Some(t.token_logprobs),
                });
            }
            Self::QwenMetal(model) => {
                let language = r
                    .language
                    .as_deref()
                    .filter(|s| !s.is_empty() && *s != "auto")
                    .map(qwen_language_name);
                let t =
                    model
                        .borrow_mut()
                        .transcribe_clip(samples, language.as_deref(), &|| cancel.is_cancelled())?;
                if t.token_logprobs.iter().any(|value| !value.is_finite()) {
                    return Err("Qwen3-ASR returned non-finite token confidence; retry the request or use another model".into());
                }
                result.transcript = Some(AudioTranscript {
                    text: t.text.clone(),
                    language: t.reported_language,
                    segments: vec![AudioSegment {
                        start_seconds: Some(0.0),
                        end_seconds: Some(samples.len() as f64 / 16000.0),
                        text: t.text,
                        timing: "clip".into(),
                        speaker: None,
                        words: None,
                    }],
                    tags: None,
                    token_logprobs: Some(t.token_logprobs),
                });
            }
            Self::ParakeetCoreMl(model) => {
                let aligned = model.decode(
                    samples,
                    model.sample_rate(),
                    &|| cancel.is_cancelled(),
                    |index, total| {
                        events
                            .send(AudioEvent::Progress(AudioProgress {
                                stage: "window".into(),
                                completed: index,
                                total: Some(total),
                            }))
                            .is_ok()
                            && !cancel.is_cancelled()
                    },
                )?;
                result.transcript = Some(parakeet_transcript(&aligned));
            }
            Self::FluidSpeech(runner) => {
                let style = crate::fluid_speech::parse_style(r.transcript_style.as_deref())?;
                let aligned = runner.borrow_mut().decode(
                    samples,
                    style,
                    &|| cancel.is_cancelled(),
                    |index, total| {
                        events
                            .send(AudioEvent::Progress(AudioProgress {
                                stage: "window".into(),
                                completed: index,
                                total: Some(total),
                            }))
                            .is_ok()
                            && !cancel.is_cancelled()
                    },
                )?;
                result.transcript = Some(parakeet_transcript(&aligned));
            }
            Self::DiarizationCoreMl(model) => {
                let d = model.diarize(
                    samples,
                    model.sample_rate(),
                    &|| cancel.is_cancelled(),
                    |done, total| {
                        events
                            .send(AudioEvent::Progress(AudioProgress {
                                stage: "window".into(),
                                completed: done,
                                total: Some(total),
                            }))
                            .is_ok()
                            && !cancel.is_cancelled()
                    },
                )?;
                result.transcript = Some(diarization_transcript(&d));
            }
            Self::Kokoro(model) => {
                synthesize_kokoro(
                    r,
                    cancel,
                    events,
                    &mut result,
                    |request, seed, checkpoint, emit| {
                        model.synthesize_controlled(request, seed, checkpoint, emit)
                    },
                )?;
            }
            Self::KokoroPortable(model) => {
                synthesize_kokoro(
                    r,
                    cancel,
                    events,
                    &mut result,
                    |request, seed, checkpoint, emit| {
                        model.synthesize_controlled(request, seed, checkpoint, emit)
                    },
                )?;
            }
            Self::FishDrama3(model) => {
                synthesize_fish_drama3(
                    r,
                    samples,
                    cancel,
                    events,
                    &mut result,
                    &mut model.borrow_mut(),
                )?;
            }
            Self::OmniVoice(model) => {
                synthesize_omnivoice(
                    r,
                    samples,
                    cancel,
                    events,
                    &mut result,
                    &mut model.borrow_mut(),
                )?;
            }
            Self::MegaTts3(model) => {
                synthesize_megatts3(
                    r,
                    samples,
                    cancel,
                    events,
                    &mut result,
                    &mut model.borrow_mut(),
                )?;
            }
            Self::Music(model) => {
                use audio::music::minimax_music3::{Control, Progress};
                let generated = model
                    .generate_text_controlled(&music_request(r), cancel.0.clone(), |progress| {
                        let (stage, completed, total) = match progress {
                            Progress::Tokenized { prompt_tokens } => {
                                ("tokenized", prompt_tokens, None)
                            }
                            Progress::ArFrame { emitted, target } => ("ar", emitted, Some(target)),
                            Progress::FlowChunk { index, total } => {
                                ("flow_chunk", index, Some(total))
                            }
                            Progress::DepthStep {
                                codebook, total, ..
                            } => ("depth", codebook - 1, Some(total)),
                            Progress::FlowStep { step, total, .. } => ("euler", step, Some(total)),
                            Progress::VocoderStage {
                                channel,
                                stage,
                                total,
                                ..
                            } => ("vocoder", channel * total + stage, Some(2 * total)),
                        };
                        if events
                            .send(AudioEvent::Progress(AudioProgress {
                                stage: stage.into(),
                                completed,
                                total,
                            }))
                            .is_ok()
                            && !cancel.is_cancelled()
                        {
                            Control::Continue
                        } else {
                            Control::Cancel
                        }
                    })
                    .map_err(|e| e.to_string())?;
                emit_pcm(
                    &generated.waveform,
                    cancel,
                    events,
                    &mut result.sample_count,
                )?;
                result.pcm_format = Some(AudioPcmFormat {
                    sample_rate: generated.sample_rate,
                    channels: 2,
                    interleaved: true,
                });
                result.seed = Some(r.seed.unwrap_or(0));
            }
            Self::AceStep15(model) => {
                let guided = !model.borrow().is_turbo();
                let request = ace_step15_request(r, samples, guided)?;
                let rendered = model
                    .borrow_mut()
                    .generate(&request, |stage| {
                        events
                            .send(AudioEvent::Progress(ace_step15_progress(stage)))
                            .is_ok()
                            && !cancel.is_cancelled()
                    })
                    .map_err(|e| e.to_string())?;
                let Some(rendered) = rendered else {
                    cancel.checkpoint()?;
                    return Err("ACE-Step generation stopped: the event receiver closed".into());
                };
                deliver_ace_step15(&rendered, request.seed, cancel, events, &mut result)?;
            }
            Self::AceFlash(model) => {
                let request = ace_flash_request(r)?;
                let rendered = model
                    .generate(&request, |stage| {
                        events
                            .send(AudioEvent::Progress(ace_flash_progress(stage)))
                            .is_ok()
                            && !cancel.is_cancelled()
                    })
                    .map_err(|e| e.to_string())?;
                let Some(rendered) = rendered else {
                    cancel.checkpoint()?;
                    return Err(
                        "ACE Music Flash generation stopped: the event receiver closed".into(),
                    );
                };
                deliver_ace_step15(&rendered, request.seed, cancel, events, &mut result)?;
            }
            Self::MossFormer2Se(_) | Self::VoiceIsolator(_) => {
                let input = enhancement_pcm(r, samples)?;
                let mut report = |done, total| {
                    events
                        .send(AudioEvent::Progress(AudioProgress {
                            stage: "enhance".into(),
                            completed: done,
                            total: Some(total),
                        }))
                        .is_ok()
                        && !cancel.is_cancelled()
                };
                let mut voice = match self {
                    Self::MossFormer2Se(model) => {
                        model.enhance_controlled(&input, None, &mut report)
                    }
                    Self::VoiceIsolator(model) => model.isolate_controlled(&input, &mut report),
                    _ => unreachable!("matched above"),
                }
                .map_err(|e| e.to_string())?;
                // The reference iSTFT stops at the last whole frame, up to one
                // hop short of the input. The voice is the input's length so
                // input minus voice lines up; the short tail is silence.
                if voice.len() > input.len() {
                    return Err("enhancement returned more samples than it was given".into());
                }
                voice.resize(input.len(), 0.0);
                emit_pcm(&voice, cancel, events, &mut result.sample_count)?;
                result.pcm_format = Some(AudioPcmFormat {
                    sample_rate: ENHANCEMENT_RATE,
                    channels: 1,
                    interleaved: true,
                });
            }
            Self::MelRoFormer(model) => {
                let input = separation_pcm(r, samples)?;
                let frames = input.len() / 2;
                let planar: Vec<f32> = (0..2)
                    .flat_map(|c| input.iter().skip(c).step_by(2).copied())
                    .collect();
                let vocals = model
                    .separate_controlled(&planar, &mut |done, total| {
                        events
                            .send(AudioEvent::Progress(AudioProgress {
                                stage: "separate".into(),
                                completed: done,
                                total: Some(total),
                            }))
                            .is_ok()
                            && !cancel.is_cancelled()
                    })
                    .map_err(|e| e.to_string())?;
                if vocals.len() != planar.len() {
                    return Err("separation returned a different length than its input".into());
                }
                let interleaved: Vec<f32> = (0..frames)
                    .flat_map(|i| [vocals[i], vocals[frames + i]])
                    .collect();
                emit_pcm(&interleaved, cancel, events, &mut result.sample_count)?;
                result.pcm_format = Some(AudioPcmFormat {
                    sample_rate: SEPARATION_RATE,
                    channels: 2,
                    interleaved: true,
                });
            }
        }
        Ok(result)
    }
}
/// An enhancement job's PCM at the engine rate, exactly as the engine sees
/// it, so a host can compute the removed part as this minus the voice.
pub fn enhancement_pcm(r: &AudioRequest, samples: &[f32]) -> Result<Vec<f32>, String> {
    let rate = enhancement_input(r, samples)?;
    if rate == ENHANCEMENT_RATE {
        return Ok(samples.to_vec());
    }
    audio::resample::resample_mono_sinc_hann(
        samples,
        rate,
        ENHANCEMENT_RATE,
        &audio::resample::SincHannOptions::default(),
    )
    .map_err(|e| e.to_string())
}
/// A separation job's PCM as interleaved stereo at 44.1 kHz, exactly as the
/// engine sees it, so a host can compute the instrumental as this minus the
/// vocals. Mono input is duplicated to both channels; each channel is
/// resampled on its own (sinc-Hann).
pub fn separation_pcm(r: &AudioRequest, samples: &[f32]) -> Result<Vec<f32>, String> {
    let (rate, channels) = separation_input(r, samples)?;
    let planes: Vec<Vec<f32>> = (0..channels)
        .map(|c| {
            let plane: Vec<f32> = samples.iter().skip(c).step_by(channels).copied().collect();
            if rate == SEPARATION_RATE {
                return Ok(plane);
            }
            audio::resample::resample_mono_sinc_hann(
                &plane,
                rate,
                SEPARATION_RATE,
                &audio::resample::SincHannOptions::default(),
            )
            .map_err(|e| e.to_string())
        })
        .collect::<Result<_, String>>()?;
    let right = &planes[channels - 1];
    Ok(planes[0]
        .iter()
        .zip(right)
        .flat_map(|(&l, &r)| [l, r])
        .collect())
}
/// The enhancement family of an install, from its declared `model_type`
/// or, for repositories that ship no config, from the weight files the
/// upstream repository publishes.
fn enhancement_family(path: &Path) -> Result<&'static str, String> {
    match tts_model_type(path).as_deref() {
        Some(MOSSFORMER2_SE_FAMILY) => return Ok(MOSSFORMER2_SE_FAMILY),
        Some(VOICE_ISOLATOR_FAMILY) => return Ok(VOICE_ISOLATOR_FAMILY),
        Some(other) => return Err(format!("unsupported enhancement model_type {other:?}")),
        None => {}
    }
    // The inworld release names; the architecture itself is then read from
    // the file's embedded config and refused if it is not one.
    if audio::sts::voice_isolator::WEIGHT_FILES[..2]
        .iter()
        .any(|name| path.join(name).is_file())
    {
        return Ok(VOICE_ISOLATOR_FAMILY);
    }
    if audio::sts::mossformer2_se::WEIGHT_FILES
        .iter()
        .skip(1)
        .any(|name| path.join(name).is_file())
    {
        return Ok(MOSSFORMER2_SE_FAMILY);
    }
    Err("unsupported enhancement model: expected a MossFormer2 SE 48K checkpoint (model_fp16.safetensors) or a config.json declaring model_type".into())
}
fn kokoro_request(r: &AudioRequest) -> Result<audio::tts::kokoro::SynthesisRequest, String> {
    let mut request = audio::tts::kokoro::SynthesisRequest::new(r.text.clone());
    request.speed = r.speed;
    request.voice = r
        .voice
        .parse()
        .map_err(|e: audio::SpeechError| e.to_string())?;
    if let Some(language) = &r.language {
        request.language = language.clone();
    }
    Ok(request)
}

type SegmentCheckpoint<'a> = &'a mut dyn FnMut(usize, usize) -> audio::Result<()>;
type SegmentEmit<'a> = &'a mut dyn FnMut(Vec<f32>) -> bool;
fn synthesize_kokoro(
    r: &AudioRequest,
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    result: &mut AudioResult,
    synthesize: impl FnOnce(
        &audio::tts::kokoro::SynthesisRequest,
        u64,
        SegmentCheckpoint<'_>,
        SegmentEmit<'_>,
    ) -> audio::Result<()>,
) -> Result<(), String> {
    let request = kokoro_request(r)?;
    let seed = r.seed.unwrap_or(0);
    let mut error = None;
    let mut checkpoint = |index, total| {
        cancel
            .checkpoint()
            .map_err(|why| audio::SpeechError::Input { why })?;
        events
            .send(AudioEvent::Progress(AudioProgress {
                stage: "synthesis".into(),
                completed: index,
                total: Some(total),
            }))
            .map_err(|_| audio::SpeechError::Input {
                why: "audio event receiver closed".into(),
            })
    };
    let mut emit = |pcm: Vec<f32>| match emit_pcm(&pcm, cancel, events, &mut result.sample_count) {
        Ok(()) => true,
        Err(e) => {
            error = Some(e);
            false
        }
    };
    synthesize(&request, seed, &mut checkpoint, &mut emit).map_err(|e| e.to_string())?;
    if let Some(e) = error {
        return Err(e);
    }
    result.pcm_format = Some(AudioPcmFormat {
        sample_rate: 24000,
        channels: 1,
        interleaved: true,
    });
    result.seed = Some(seed);
    Ok(())
}
fn synthesize_megatts3(
    r: &AudioRequest,
    samples: &[f32],
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    result: &mut AudioResult,
    runner: &mut crate::megatts3::MegaTts3Runner,
) -> Result<(), String> {
    use crate::megatts3::CloneProgress;
    let request = megatts3_request(r, samples)?;
    let mut error = None;
    let mut progress = |p: CloneProgress| {
        cancel
            .checkpoint()
            .map_err(|why| audio::SpeechError::Input { why })?;
        let (stage, completed, total) = match p {
            CloneProgress::Reference => ("reference", 0, Some(1)),
            CloneProgress::Diffusion { completed, total } => ("diffusion", completed, Some(total)),
        };
        events
            .send(AudioEvent::Progress(AudioProgress {
                stage: stage.into(),
                completed,
                total,
            }))
            .map_err(|_| audio::SpeechError::Input {
                why: "audio event receiver closed".into(),
            })
    };
    let mut emit = |pcm: Vec<f32>| match emit_pcm(&pcm, cancel, events, &mut result.sample_count) {
        Ok(()) => true,
        Err(e) => {
            error = Some(e);
            false
        }
    };
    runner
        .synthesize_controlled(&request, &mut progress, &mut emit)
        .map_err(|e| e.to_string())?;
    if let Some(e) = error {
        return Err(e);
    }
    result.pcm_format = Some(AudioPcmFormat {
        sample_rate: audio::tts::megatts3::SAMPLE_RATE,
        channels: 1,
        interleaved: true,
    });
    result.seed = Some(request.seed);
    Ok(())
}
fn synthesize_fish_drama3(
    r: &AudioRequest,
    samples: &[f32],
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    result: &mut AudioResult,
    runner: &mut crate::fish_drama3::FishDrama3Runner,
) -> Result<(), String> {
    let request = fish_drama3_request(r, samples)?;
    let mut error = None;
    let mut count = 0usize;
    let stop = || cancel.is_cancelled();
    let take = runner.synthesize(&request, &stop, |pcm| {
        match emit_pcm(&pcm, cancel, events, &mut count) {
            Ok(()) => true,
            Err(e) => {
                error = Some(e);
                false
            }
        }
    })?;
    if let Some(e) = error {
        return Err(e);
    }
    cancel.checkpoint()?;
    result.stopped_early = take.stopped_early();
    result.sample_count = count;
    result.pcm_format = Some(AudioPcmFormat {
        sample_rate: runner.sample_rate(),
        channels: 1,
        interleaved: true,
    });
    result.seed = Some(request.seed);
    Ok(())
}
/// OmniVoice generates the whole utterance before any audio exists; the
/// diffusion steps report progress and cancellation, then the waveform
/// streams out in chunks like every other engine.
fn synthesize_omnivoice(
    r: &AudioRequest,
    samples: &[f32],
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    result: &mut AudioResult,
    runner: &mut crate::omnivoice::OmniVoiceRunner,
) -> Result<(), String> {
    let request = omnivoice_request(r, samples)?;
    let mut count = 0usize;
    let stop = || cancel.is_cancelled();
    let (_, audio) = runner
        .synthesize(&request, &mut |step, total| {
            events
                .send(AudioEvent::Progress(AudioProgress {
                    stage: "diffusion_step".into(),
                    completed: step,
                    total: Some(total),
                }))
                .is_ok()
                && !stop()
        })
        .map_err(|e| {
            if stop() || e.contains("cancelled") {
                "audio job cancelled".to_string()
            } else {
                e
            }
        })?;
    emit_pcm(&audio, cancel, events, &mut count)?;
    cancel.checkpoint()?;
    result.sample_count = count;
    result.pcm_format = Some(AudioPcmFormat {
        sample_rate: runner.sample_rate(),
        channels: 1,
        interleaved: true,
    });
    result.seed = Some(request.seed);
    Ok(())
}

/// ACE-Step's own output bound: its longest request, in stereo. It renders at
/// 48 kHz for up to ten minutes, past [`MAX_OUTPUT_SAMPLES`], which would
/// refuse the song only after it was generated.
const ACE_STEP15_MAX_OUTPUT_SAMPLES: usize =
    audio::music::ace_step15::pipeline::MAX_DURATION_SECONDS as usize
        * audio::music::ace_step15::SAMPLE_RATE as usize
        * 2;

/// An ACE-Step pipeline stage as the progress event hosts read.
fn ace_step15_progress(stage: audio::music::ace_step15::Stage) -> AudioProgress {
    use audio::music::ace_step15::Stage;
    let (stage, completed, total) = match stage {
        Stage::Plan { index, total } => ("plan", index, Some(total)),
        Stage::Source { index, total } => ("source", index, Some(total)),
        Stage::Text => ("text", 0, None),
        Stage::Condition => ("condition", 0, None),
        Stage::Step { index, total } => ("dit_step", index, Some(total)),
        Stage::Decode => ("decode", 0, None),
    };
    AudioProgress {
        stage: stage.into(),
        completed,
        total,
    }
}

/// An ACE Music V1 Flash stage under the names ACE-Step's hosts already read.
fn ace_flash_progress(stage: crate::ace_flash_song::Stage) -> AudioProgress {
    use crate::ace_flash_song::Stage;
    let (stage, completed, total) = match stage {
        Stage::Write { written, limit } => ("plan", written, Some(limit)),
        Stage::Text => ("text", 0, None),
        Stage::Step { index, total } => ("dit_step", index, Some(total)),
        Stage::Decode => ("decode", 0, None),
    };
    AudioProgress {
        stage: stage.into(),
        completed,
        total,
    }
}

/// A finished ACE-Step or ACE Music Flash song as PCM events and result
/// fields. Both render 48 kHz stereo for up to ten minutes.
fn deliver_ace_step15(
    rendered: &crate::ace_step15::Rendered,
    seed: u64,
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    result: &mut AudioResult,
) -> Result<(), String> {
    emit_pcm_within(
        ACE_STEP15_MAX_OUTPUT_SAMPLES,
        &rendered.interleaved,
        cancel,
        events,
        &mut result.sample_count,
    )?;
    result.pcm_format = Some(AudioPcmFormat {
        sample_rate: rendered.sample_rate,
        channels: 2,
        interleaved: true,
    });
    result.seed = Some(seed);
    result.caption_truncated = rendered.caption_truncated;
    result.lyrics_truncated = rendered.lyrics_truncated;
    Ok(())
}

fn emit_pcm(
    pcm: &[f32],
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    count: &mut usize,
) -> Result<(), String> {
    emit_pcm_within(MAX_OUTPUT_SAMPLES, pcm, cancel, events, count)
}

/// [`emit_pcm`] bounded by `limit` total samples across the job.
fn emit_pcm_within(
    limit: usize,
    pcm: &[f32],
    cancel: &AudioCancel,
    events: &SyncSender<AudioEvent>,
    count: &mut usize,
) -> Result<(), String> {
    if pcm.iter().any(|v| !v.is_finite()) || count.checked_add(pcm.len()).is_none_or(|n| n > limit)
    {
        return Err(format!(
            "model output is non-finite or exceeds the {limit}-sample output limit"
        ));
    }
    for chunk in pcm.chunks(MAX_PCM_CHUNK) {
        cancel.checkpoint()?;
        events
            .send(AudioEvent::Pcm(chunk.to_vec()))
            .map_err(|_| "audio consumer stopped".to_string())?;
    }
    *count += pcm.len();
    Ok(())
}

/// Shared ISO-code adapter for native and existing HTTP transcription contracts.
pub fn qwen_language_name(code: &str) -> String {
    const NAMES: [(&str, &str); 30] = [
        ("zh", "Chinese"),
        ("en", "English"),
        ("yue", "Cantonese"),
        ("ar", "Arabic"),
        ("de", "German"),
        ("fr", "French"),
        ("es", "Spanish"),
        ("pt", "Portuguese"),
        ("id", "Indonesian"),
        ("it", "Italian"),
        ("ko", "Korean"),
        ("ru", "Russian"),
        ("th", "Thai"),
        ("vi", "Vietnamese"),
        ("ja", "Japanese"),
        ("tr", "Turkish"),
        ("hi", "Hindi"),
        ("ms", "Malay"),
        ("nl", "Dutch"),
        ("sv", "Swedish"),
        ("da", "Danish"),
        ("fi", "Finnish"),
        ("pl", "Polish"),
        ("cs", "Czech"),
        ("fil", "Filipino"),
        ("fa", "Persian"),
        ("el", "Greek"),
        ("ro", "Romanian"),
        ("hu", "Hungarian"),
        ("mk", "Macedonian"),
    ];
    NAMES
        .iter()
        .find(|(c, _)| c.eq_ignore_ascii_case(code))
        .map_or_else(|| code.to_string(), |(_, name)| name.to_string())
}

/// Devices MegaTTS3 tries, in order. Metal is the default: it reproduces the
/// CPU reference to float rounding and is several times faster (family
/// README, Metal). The CPU path runs only as the portable opt-in's fallback
/// when the Metal device cannot open, so it is never chosen silently.
fn megatts3_devices(allow_portable: bool) -> &'static [crate::megatts3::Device] {
    use crate::megatts3::Device;
    if allow_portable {
        &[Device::Metal, Device::Cpu]
    } else {
        &[Device::Metal]
    }
}

/// Devices OmniVoice tries, in order. Metal is the default for accelerated
/// voice cloning. The CPU path runs only as the portable opt-in's fallback
/// when the Metal device cannot open, so it is never chosen silently.
fn omnivoice_devices(allow_portable: bool) -> &'static [crate::omnivoice::Device] {
    use crate::omnivoice::Device;
    if allow_portable {
        &[Device::Metal, Device::Cpu]
    } else {
        &[Device::Metal]
    }
}

/// `model_type` of a model directory's root `config.json`, if it declares one.
pub fn tts_model_type(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path.join("config.json")).ok()?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    value.get("model_type")?.as_str().map(str::to_owned)
}
fn estimate_open_bytes(path: &Path, task: AudioTask, parts: &AceStepParts) -> Result<u64, String> {
    if task == AudioTask::Music && crate::ace_step15::detect(path) {
        // Weights live in subdirectories the flat scan below never sees.
        return crate::ace_step15::open_bytes(
            path,
            parts.vae.as_deref(),
            parts.dit.as_deref(),
            parts.planner.as_deref(),
            parts.lora.as_deref(),
        );
    }
    if task == AudioTask::Music && crate::ace_flash_song::detect(path) {
        return crate::ace_flash_song::open_bytes(path);
    }
    if task == AudioTask::TextToSpeech && tts_model_type(path).as_deref() == Some(MEGATTS3_FAMILY) {
        // Metal is tried first, and its device copies are the larger estimate.
        return megatts3_open_bytes(path, true);
    }
    if task == AudioTask::TextToSpeech
        && tts_model_type(path).as_deref() == Some(FISH_DRAMA3_FAMILY)
    {
        return crate::fish_drama3::open_bytes(path);
    }
    if task == AudioTask::TextToSpeech && tts_model_type(path).as_deref() == Some(OMNIVOICE_FAMILY)
    {
        return crate::omnivoice::open_bytes(path);
    }
    if crate::coreml::detect_layout(path).is_some() {
        return coreml_open_bytes(path, task);
    }
    fn weights(path: &Path) -> Result<u64, String> {
        let mut total = 0u64;
        for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let file = entry.path();
            if file.extension().is_some_and(|ext| ext == "safetensors") {
                total = total.saturating_add(entry.metadata().map_err(|e| e.to_string())?.len());
            }
        }
        Ok(total)
    }
    // Estimate CPU expansion during loading; packed Music weights stay packed.
    let multiplier = if task == AudioTask::Music { 2 } else { 4 };
    Ok(weights(path)?
        .saturating_mul(multiplier)
        .saturating_add(512 << 20))
}
/// Core ML exports keep their weights in `<program>.mlmodelc/weights/weight.bin`,
/// which the safetensors scan above never sees, so every export was admitted
/// at the 512 MiB floor. Same estimate as the catalog's `parakeet_tdt` row:
/// three times compiled weights, 30-minute PCM for speech, 256 MiB reserve.
fn coreml_open_bytes(path: &Path, task: AudioTask) -> Result<u64, String> {
    let pcm = if task == AudioTask::SpeechToText {
        (MAX_INPUT_SAMPLES as u64).saturating_mul(4)
    } else {
        0
    };
    Ok(coreml_weight_bytes(path)?
        .saturating_mul(3)
        .saturating_add(pcm)
        .saturating_add(256 << 20))
}
fn coreml_weight_bytes(path: &Path) -> Result<u64, String> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
        let program = entry.map_err(|e| e.to_string())?.path();
        if program.extension().is_some_and(|ext| ext == "mlmodelc") {
            if let Ok(meta) = std::fs::metadata(program.join("weights").join("weight.bin")) {
                total = total.saturating_add(meta.len());
            }
        }
    }
    Ok(total)
}
/// MegaTTS3 keeps each component in its own subdirectory, loaded as f32. The
/// G2P checkpoint is bf16 on disk and doubles when widened. Measured resident
/// size on the CPU path is about 5.8 GB for 4.4 GB of safetensors. On Metal
/// the DiT's projections and the WavVAE decoder are uploaded once more as
/// device buffers while the host copies stay (the WavVAE file also holds the
/// encoder, so counting all of it is an upper bound).
fn megatts3_open_bytes(path: &Path, metal: bool) -> Result<u64, String> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
        let dir = entry.map_err(|e| e.to_string())?.path();
        if !dir.is_dir() {
            continue;
        }
        for file in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
            let file = file.map_err(|e| e.to_string())?;
            if file
                .path()
                .extension()
                .is_some_and(|ext| ext == "safetensors")
            {
                let len = file.metadata().map_err(|e| e.to_string())?.len();
                let name = dir.file_name();
                let twice = name.is_some_and(|n| n == "g2p")
                    || (metal
                        && name.is_some_and(|n| n == "diffusion_transformer" || n == "wavvae"));
                let widen = if twice { 2 } else { 1 };
                total = total.saturating_add(len.saturating_mul(widen));
            }
        }
    }
    Ok(total.saturating_add(512 << 20))
}
fn estimate_run_bytes(request: &AudioRequest) -> u64 {
    match request.task {
        AudioTask::SpeechToText => (MAX_INPUT_SAMPLES as u64 * 4).saturating_add(512 << 20),
        AudioTask::TextToSpeech => 512 << 20,
        // Conservative duration-scaled reserve until full checkpoint peaks are qualified.
        AudioTask::Diarization => (MAX_INPUT_SAMPLES as u64 * 4).saturating_add(512 << 20),
        // The 48 kHz input, the output, and the STFT spectra and mask of
        // the longest admitted job. Not measured.
        AudioTask::Enhancement => (MAX_OUTPUT_SAMPLES as u64 * 4)
            .saturating_mul(6)
            .saturating_add(512 << 20),
        // The stereo input, its planar copy, the padded overlap-add sums and
        // the output for the longest admitted job, plus one chunk's
        // activations (8 s at dim 192 is under 1 GiB). Not measured.
        AudioTask::Separation => (MAX_OUTPUT_SAMPLES as u64 * 4)
            .saturating_mul(8)
            .saturating_add(1 << 30),
        AudioTask::Music => {
            // The engine's own precedence: max_frames wins over the duration,
            // which the container default always fills.
            let seconds = request
                .max_frames
                .map(|f| f as f64 / 25.0)
                .or(request.duration_seconds)
                .unwrap_or(60.0);
            (2u64 << 30).saturating_add((seconds.ceil() as u64).saturating_mul(64 << 20))
        }
    }
}
fn admit_memory(additional: u64) -> Result<(), String> {
    let resident = gpu::process_footprint()
        .ok_or("cannot measure resident process memory for audio admission")?;
    let budget = crate::physical_memory()
        .saturating_sub(2 << 30)
        .saturating_mul(3)
        / 4;
    if resident.saturating_add(additional) > budget {
        return Err(format!("audio memory admission refused: {resident} resident bytes plus {additional} estimated bytes exceeds {budget}; unload another model or shorten the request"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Music 3 generates `max_frames` when it is set and ignores the duration,
    /// so admission has to size the same job.
    #[test]
    fn music_admission_sizes_the_frames_the_engine_generates() {
        let job = |duration_seconds, max_frames| {
            estimate_run_bytes(&AudioRequest {
                task: AudioTask::Music,
                duration_seconds,
                max_frames,
                ..AudioRequest::default()
            })
        };
        let six_minutes = job(Some(360.0), None);
        assert_eq!(job(Some(10.0), Some(9000)), six_minutes);
        assert_eq!(job(None, Some(9000)), six_minutes);
        // The container default fills the duration a JSON job leaves out.
        let request: AudioRequest =
            serde_json::from_str(r#"{"task":"music","max_frames":9000}"#).unwrap();
        assert_eq!(request.duration_seconds, Some(10.0));
        assert_eq!(estimate_run_bytes(&request), six_minutes);
        assert!(job(Some(10.0), None) < six_minutes);
    }

    fn omnivoice_base() -> AudioRequest {
        AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "Hello from OmniVoice.".into(),
            speed: 1.0,
            ..AudioRequest::default()
        }
    }

    #[test]
    fn omnivoice_request_validates_consent_bounds_and_params() {
        // Plain synthesis needs no consent and no reference rate.
        let request = omnivoice_base();
        assert!(omnivoice_request(&request, &[]).is_ok());

        // PCM present without consent refuses.
        let mut clone = omnivoice_base();
        clone.consent = false;
        assert!(omnivoice_request(&clone, &[0.1f32; 24_000]).is_err());
        // Consent alone is not enough: the rate and length bounds bind.
        clone.consent = true;
        assert!(omnivoice_request(&clone, &[0.1f32; 24_000]).is_err());
        clone.reference_sample_rate = Some(24_000);
        let short = omnivoice_request(&clone, &[0.1f32; 12_000]).is_err();
        let ok = omnivoice_request(&clone, &[0.1f32; 24_000]).is_ok();
        assert!(short && ok);
        // A clone refuses MegaTTS3's guidance weights.
        let mut guided = omnivoice_base();
        guided.reference_sample_rate = Some(24_000);
        guided.consent = true;
        guided.p_w = Some(1.4);
        assert!(omnivoice_request(&guided, &[0.1f32; 24_000]).is_err());
        // Steps outside 1..=100 refuse.
        let mut fast = omnivoice_base();
        fast.steps = Some(0);
        assert!(omnivoice_request(&fast, &[]).is_err());
        let mut slow = omnivoice_base();
        slow.steps = Some(101);
        assert!(omnivoice_request(&slow, &[]).is_err());
        // reference_text without audio refuses.
        let mut transcript_only = omnivoice_base();
        transcript_only.reference_text = Some("a transcript".into());
        assert!(omnivoice_request(&transcript_only, &[]).is_err());
        // Speed bounds.
        let mut fast_spoken = omnivoice_base();
        fast_spoken.speed = 2.5;
        assert!(omnivoice_request(&fast_spoken, &[]).is_err());
        // The "auto" language maps to the reference's unset marker.
        let mut auto = omnivoice_base();
        auto.language = Some("auto".into());
        let mapped = omnivoice_request(&auto, &[]).unwrap();
        assert!(mapped.language.is_none());
    }

    /// The whole utterance is held in memory until it is emitted, so text
    /// whose audio cannot fit the output limit is refused before any step.
    #[test]
    fn omnivoice_refuses_text_past_the_output_limit() {
        let mut request = omnivoice_base();
        // 4096 characters is the HTTP limit; at half speed they estimate to
        // 50,110 frames of 960 samples.
        request.text = "\u{8bed}".repeat(4096);
        assert!(omnivoice_request(&request, &[]).is_ok());
        request.speed = 0.5;
        let error = omnivoice_request(&request, &[]).err().expect("refused");
        assert!(error.contains("too long"), "{error}");
        // Plain English within the byte limit reaches it too.
        request.speed = 1.0;
        request.text = "word ".repeat(6_500);
        let error = omnivoice_request(&request, &[]).err().expect("refused");
        assert!(error.contains("too long"), "{error}");
    }

    /// Admission sizes the job from its text, not from a flat reserve.
    #[test]
    fn omnivoice_run_reserve_follows_the_text() {
        let audio = Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata/tts_omnivoice");
        let dir = std::env::temp_dir().join(format!("omnivoice-reserve-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("audio_tokenizer")).unwrap();
        for (from, to) in [
            ("generate/config.json", "config.json"),
            ("generate/model.safetensors", "model.safetensors"),
            ("tiny_tokenizer.json", "tokenizer.json"),
            ("codec/config.json", "audio_tokenizer/config.json"),
            (
                "codec/model.safetensors",
                "audio_tokenizer/model.safetensors",
            ),
        ] {
            std::fs::copy(audio.join(from), dir.join(to)).unwrap();
        }
        let runner =
            crate::omnivoice::OmniVoiceRunner::open(&dir, crate::omnivoice::Device::Cpu).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let engine = Engine::OmniVoice(std::cell::RefCell::new(Box::new(runner)));
        let mut request = omnivoice_base();
        request.text = "hi".into();
        let short = engine.estimate_run_bytes(&request, &[]).unwrap();
        request.text = "\u{8bed}".repeat(4096);
        let long = engine.estimate_run_bytes(&request, &[]).unwrap();
        // 25,055 frames: the three logit grids alone are 2.4 GB.
        assert!(short < 1 << 30, "{short}");
        assert!(long > short + (2 << 30), "{long} against {short}");
        // A clone also encodes its whole reference: 750 frames of five
        // 64-channel buffers at the full rate.
        request.text = "hi".into();
        request.consent = true;
        request.reference_sample_rate = Some(24_000);
        let clone = engine
            .estimate_run_bytes(&request, &vec![0.1; 30 * 24_000])
            .unwrap();
        assert!(clone > short + (800 << 20), "{clone} against {short}");
    }

    /// Reads a little-endian f32 `.npy` (the fixture layout the reference
    /// tools record).
    fn read_npy_f32(path: &Path) -> (Vec<usize>, Vec<f32>) {
        let bytes = std::fs::read(path).expect("npy reads");
        assert_eq!(&bytes[..6], b"\x93NUMPY", "{} is not npy", path.display());
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).expect("npy header");
        assert!(header.contains("<f4"), "{} must be f32", path.display());
        let start = header.find('(').expect("shape") + 1;
        let end = header[start..].find(')').expect("shape") + start;
        let shape: Vec<usize> = header[start..end]
            .split(',')
            .filter_map(|piece| piece.trim().parse::<usize>().ok())
            .collect();
        let data = bytes[10 + header_len..]
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        (shape, data)
    }

    /// Reads a little-endian int32 `.npy` as frames-major rows `[T, books]`.
    fn read_npy_i32_rows(path: &Path) -> Vec<Vec<i32>> {
        let bytes = std::fs::read(path).expect("npy reads");
        assert_eq!(&bytes[..6], b"\x93NUMPY", "{} is not npy", path.display());
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).expect("npy header");
        assert!(header.contains("<i4"), "{} must be int32", path.display());
        let start = header.find('(').expect("shape") + 1;
        let end = header[start..].find(')').expect("shape") + start;
        let shape: Vec<usize> = header[start..end]
            .split(',')
            .filter_map(|piece| piece.trim().parse::<usize>().ok())
            .collect();
        assert_eq!(shape.len(), 2, "{} must be [T, books]", path.display());
        let (frames, books) = (shape[0], shape[1]);
        bytes[10 + header_len..]
            .chunks_exact(4)
            .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect::<Vec<_>>()
            .chunks(books)
            .map(|row| row.to_vec())
            .take(frames)
            .collect()
    }

    /// Cross-engine encode parity: the Rust Higgs encode of the recorded
    /// 24 kHz samples must reproduce the Python reference tokenizer's
    /// codes exactly (the encode path is deterministic, no sampling).
    /// Opt-in via TURBOSPARK_TEST_OMNIVOICE (install dir) and
    /// TURBOSPARK_TEST_OMNIVOICE_REF (directory with reference_24k.npy
    /// and reference_codes.npy from tools run against the Python
    /// reference). Skips when unset.
    #[test]
    #[ignore = "requires TURBOSPARK_TEST_OMNIVOICE and TURBOSPARK_TEST_OMNIVOICE_REF"]
    fn real_checkpoint_encode_matches_the_python_reference() {
        let Ok(dir) = std::env::var("TURBOSPARK_TEST_OMNIVOICE") else {
            eprintln!("skipping: TURBOSPARK_TEST_OMNIVOICE is unset");
            return;
        };
        let Ok(reference_dir) = std::env::var("TURBOSPARK_TEST_OMNIVOICE_REF") else {
            eprintln!("skipping: TURBOSPARK_TEST_OMNIVOICE_REF is unset");
            return;
        };
        let mut runner =
            crate::omnivoice::OmniVoiceRunner::open(Path::new(&dir), crate::omnivoice::Device::Cpu)
                .expect("real checkpoint opens");
        let (shape, samples) = read_npy_f32(&Path::new(&reference_dir).join("reference_24k.npy"));
        assert_eq!(shape.len(), 1);
        let codes = runner.encode_reference(&samples, 24_000).expect("encode");
        let golden = read_npy_i32_rows(&Path::new(&reference_dir).join("reference_codes.npy"));
        assert_eq!(codes.len(), golden.len(), "frame count");
        for (frame, (mine, golden)) in codes.iter().zip(&golden).enumerate() {
            assert_eq!(mine, golden, "frame {frame}");
        }
        eprintln!(
            "encode parity: {} frames x {} codebooks exact",
            codes.len(),
            codes.first().map_or(0, Vec::len)
        );
    }

    /// Real-checkpoint gate; opt-in via TURBOSPARK_TEST_OMNIVOICE pointing
    /// at an installed OmniVoice directory. Skips when unset.
    #[test]
    #[ignore = "requires TURBOSPARK_TEST_OMNIVOICE and a real checkpoint"]
    fn real_checkpoint_gate() {
        let Ok(dir) = std::env::var("TURBOSPARK_TEST_OMNIVOICE") else {
            eprintln!("skipping: TURBOSPARK_TEST_OMNIVOICE is unset");
            return;
        };
        let started = std::time::Instant::now();
        let mut runner = crate::omnivoice::OmniVoiceRunner::open(
            Path::new(&dir),
            crate::omnivoice::Device::Metal,
        )
        .expect("real checkpoint opens");
        let open_seconds = started.elapsed().as_secs_f64();
        eprintln!(
            "footprint after open: {:?}",
            gpu::process_footprint().map(|bytes| (bytes as f64 / (1u64 << 30) as f64, "GiB"))
        );
        let request = crate::omnivoice::OmniVoiceRequest {
            text: "The quick brown fox jumps over the lazy dog.",
            language: Some("en"),
            instruction: None,
            reference: None,
            reference_rate: 0,
            reference_text: None,
            steps: 32,
            speed: 1.0,
            seed: 7,
        };
        let generated = std::time::Instant::now();
        let (token_cells, audio) = runner
            .synthesize(&request, &mut |step, total| {
                eprintln!("step {step}/{total}");
                true
            })
            .expect("real generation");
        let seconds = generated.elapsed().as_secs_f64();
        let frames = token_cells / 8;
        let audio_seconds = frames as f64 * 960.0 / f64::from(runner.sample_rate());
        eprintln!(
            "open {open_seconds:.1} s, generate {seconds:.1} s, {frames} frames = {audio_seconds:.2} s audio, rtf {:.2}",
            seconds / audio_seconds
        );
        eprintln!(
            "footprint after generate: {:?}",
            gpu::process_footprint().map(|bytes| (bytes as f64 / (1u64 << 30) as f64, "GiB"))
        );
        assert!(!audio.is_empty());
        assert!(audio.iter().all(|v| v.is_finite()));
        // Determinism: a second seeded run must be bit-identical.
        let (tokens_again, audio_again) = runner
            .synthesize(&request, &mut |_, _| true)
            .expect("second generation");
        assert_eq!(token_cells, tokens_again);
        assert_eq!(
            audio.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            audio_again.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        // A real clone when the reference fixture is available: the same
        // samples the Python reference encoded, with a transcript.
        if let Ok(reference_dir) = std::env::var("TURBOSPARK_TEST_OMNIVOICE_REF") {
            let (_, reference_samples) =
                read_npy_f32(&Path::new(&reference_dir).join("reference_24k.npy"));
            let clone = crate::omnivoice::OmniVoiceRequest {
                text: "Cross-engine cloning check.",
                language: Some("en"),
                instruction: None,
                reference: Some(&reference_samples),
                reference_rate: 24_000,
                reference_text: Some("The reference transcript."),
                steps: 32,
                speed: 1.0,
                seed: 7,
            };
            let (clone_cells, clone_audio) = runner
                .synthesize(&clone, &mut |_, _| true)
                .expect("real clone");
            assert!(!clone_audio.is_empty());
            assert!(clone_audio.iter().all(|v| v.is_finite()));
            let (clone_cells_again, clone_audio_again) = runner
                .synthesize(&clone, &mut |_, _| true)
                .expect("second clone");
            assert_eq!(clone_cells, clone_cells_again);
            assert_eq!(
                clone_audio.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                clone_audio_again
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            );
            eprintln!("clone: {clone_cells} token cells, deterministic");
        }
        // Optional oracle dump for transcription checks.
        if let Ok(out) = std::env::var("TURBOSPARK_TEST_OMNIVOICE_OUT") {
            let wave = audio::Waveform {
                sample_rate: runner.sample_rate(),
                channels: 1,
                samples: audio,
            };
            let bytes = audio::wav::write_wav_f32(&wave);
            std::fs::write(std::path::Path::new(&out), bytes).expect("gate wav writes");
            eprintln!("wrote {}", out);
        }
    }
    #[test]
    fn pcm_boundaries_refuse_nan_overflow_and_oversized_chunks() {
        assert!(validate_pcm(&[0.0], 0).is_ok());
        assert!(validate_pcm(&[f32::NAN], 0).is_err());
        assert!(validate_pcm(&[f32::INFINITY], 0).is_err());
        assert!(validate_pcm(&[0.0], usize::MAX).is_err());
        assert!(validate_pcm(&vec![0.0; MAX_PCM_CHUNK + 1], 0).is_err());
        assert!(validate_pcm(&[0.0], MAX_INPUT_SAMPLES).is_err());
    }
    #[test]
    fn request_validation_rejects_wrong_media_and_nonfinite_speed() {
        let mut request = AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "test".into(),
            ..AudioRequest::default()
        };
        assert!(validate_request("kokoro", &request, &[]).is_ok());
        assert!(validate_request("kokoro", &request, &[0.0]).is_err());
        request.speed = f32::NAN;
        assert!(validate_request("kokoro", &request, &[]).is_err());
        request.speed = 1.0;
        request.voice = "missing".into();
        assert!(validate_request("kokoro", &request, &[]).is_err());
    }
    #[test]
    fn kokoro_request_retains_language_and_refuses_unsupported_locale() {
        let mut request = AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "Hello, world!".into(),
            ..Default::default()
        };
        assert!(validate_request("kokoro", &request, &[]).is_ok());
        request.language = Some("en-US".into());
        assert!(validate_request("kokoro", &request, &[]).is_ok());
        request.language = Some("fr-FR".into());
        assert!(validate_request("kokoro", &request, &[])
            .unwrap_err()
            .contains("en-US"));
    }
    fn clone_request() -> AudioRequest {
        AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "Hello, world!".into(),
            reference_sample_rate: Some(16_000),
            consent: true,
            steps: Some(32),
            ..Default::default()
        }
    }
    #[test]
    fn fish_drama3_validation_requires_consent_and_a_transcript_to_clone() {
        let two_seconds = vec![0.1f32; 32_000];
        let clone = || AudioRequest {
            reference_text: Some("Transcript of the reference clip.".into()),
            steps: None,
            ..clone_request()
        };
        assert!(validate_request(FISH_DRAMA3_FAMILY, &clone(), &two_seconds).is_ok());
        // Without PCM it speaks in a voice of its own; no consent is needed.
        let plain = AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "[sighs] Fine. If we miss it, it's on you.".into(),
            ..Default::default()
        };
        assert!(validate_request(FISH_DRAMA3_FAMILY, &plain, &[]).is_ok());

        let refused = |mutate: &dyn Fn(&mut AudioRequest), pcm: &[f32], needle: &str| {
            let mut r = clone();
            mutate(&mut r);
            let err = validate_request(FISH_DRAMA3_FAMILY, &r, pcm).unwrap_err();
            assert!(err.contains(needle), "{err:?} lacks {needle:?}");
        };
        refused(&|r| r.consent = false, &two_seconds, "consent");
        refused(&|r| r.reference_text = None, &two_seconds, "reference_text");
        refused(
            &|r| r.reference_text = Some("  ".into()),
            &two_seconds,
            "reference_text",
        );
        refused(&|_| {}, &[], "reference_text needs reference audio");
        refused(
            &|r| r.reference_sample_rate = None,
            &two_seconds,
            "reference_sample_rate",
        );
        refused(&|_| {}, &vec![0.1; 15_999], "1 through 30 seconds");
        refused(&|r| r.speed = 1.2, &two_seconds, "speed");
        refused(
            &|r| r.instruction = Some("whisper".into()),
            &two_seconds,
            "inline",
        );
        refused(&|r| r.p_w = Some(1.0), &two_seconds, "p_w");
        refused(
            &|r| r.text = "hi <|im_end|>".into(),
            &two_seconds,
            "<|im_end|>",
        );
        refused(
            &|r| r.reference_text = Some("<|speaker:16|> nope".into()),
            &two_seconds,
            "speaker",
        );
        refused(&|r| r.text = " ".into(), &two_seconds, "text bytes");
    }

    /// The four sampler fields reach Drama 3's request, out-of-range values
    /// are refused as the caller's mistake, and no other engine accepts them.
    #[test]
    fn fish_drama3_sampler_fields_validate_and_reach_the_request() {
        let speech = || AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "[sighs] Fine. If we miss it, it's on you.".into(),
            ..Default::default()
        };
        // Unset: the recipe, so a seed keeps its codes.
        let plain = speech();
        let unset = fish_drama3_request(&plain, &[]).unwrap();
        assert_eq!(
            unset.sampling,
            crate::fish_drama3::Drama3Sampling::default()
        );

        let set = AudioRequest {
            temperature: Some(0.9),
            top_p: Some(0.8),
            top_k: Some(12),
            max_frames: Some(300),
            ..speech()
        };
        assert!(validate_request(FISH_DRAMA3_FAMILY, &set, &[]).is_ok());
        let mapped = fish_drama3_request(&set, &[]).unwrap();
        assert_eq!(
            mapped.sampling,
            crate::fish_drama3::Drama3Sampling {
                temperature: Some(0.9),
                top_p: Some(0.8),
                top_k: Some(12),
                max_frames: Some(300),
            }
        );

        let refused = |mutate: &dyn Fn(&mut AudioRequest), needle: &str| {
            let mut r = speech();
            mutate(&mut r);
            let err = validate_request(FISH_DRAMA3_FAMILY, &r, &[]).unwrap_err();
            assert!(err.contains(needle), "{err:?} lacks {needle:?}");
        };
        refused(&|r| r.temperature = Some(-1.0), "temperature");
        refused(&|r| r.top_p = Some(0.0), "top_p");
        refused(&|r| r.top_k = Some(0), "top_k");
        refused(&|r| r.max_frames = Some(0), "max_frames");
        refused(&|r| r.max_frames = Some(1025), "max_frames");

        // Every other engine refuses them, even a clone request that is valid
        // without them.
        for field in [
            |r: &mut AudioRequest| r.temperature = Some(0.7),
            |r: &mut AudioRequest| r.top_p = Some(0.7),
            |r: &mut AudioRequest| r.top_k = Some(30),
            |r: &mut AudioRequest| r.max_frames = Some(100),
        ] {
            let mut r = clone_request();
            assert!(validate_request(MEGATTS3_FAMILY, &r, &vec![0.1f32; 32_000]).is_ok());
            field(&mut r);
            let err = validate_request(MEGATTS3_FAMILY, &r, &vec![0.1f32; 32_000]).unwrap_err();
            assert!(err.contains("Drama 3"), "{err:?}");
            let mut kokoro = AudioRequest {
                task: AudioTask::TextToSpeech,
                text: "Hello, world!".into(),
                ..Default::default()
            };
            assert!(validate_request("kokoro", &kokoro, &[]).is_ok());
            field(&mut kokoro);
            assert!(validate_request("kokoro", &kokoro, &[]).is_err());
        }
    }

    #[test]
    fn megatts3_validation_requires_consent_and_a_bounded_reference() {
        let two_seconds = vec![0.1f32; 32_000];
        let ok = clone_request();
        assert!(validate_request(MEGATTS3_FAMILY, &ok, &two_seconds).is_ok());
        // Kokoro still refuses PCM for the same request.
        assert!(validate_request("kokoro", &ok, &two_seconds).is_err());

        let refused = |mutate: &dyn Fn(&mut AudioRequest), pcm: &[f32], needle: &str| {
            let mut r = clone_request();
            mutate(&mut r);
            let err = validate_request(MEGATTS3_FAMILY, &r, pcm).unwrap_err();
            assert!(err.contains(needle), "{err:?} lacks {needle:?}");
        };
        refused(&|r| r.consent = false, &two_seconds, "consent");
        refused(
            &|r| r.reference_sample_rate = None,
            &two_seconds,
            "reference_sample_rate",
        );
        refused(
            &|r| r.reference_sample_rate = Some(4_000),
            &two_seconds,
            "8000",
        );
        refused(&|_| {}, &[], "1 through 30 seconds");
        refused(&|_| {}, &vec![0.1; 15_999], "1 through 30 seconds");
        refused(&|_| {}, &vec![0.1; 16_000 * 30 + 1], "1 through 30 seconds");
        let mut nan = two_seconds.clone();
        nan[7] = f32::NAN;
        refused(&|_| {}, &nan, "finite");
        refused(&|r| r.text = " ".into(), &two_seconds, "text bytes");
        refused(
            &|r| r.text = "\u{4f60}\u{597d}".into(),
            &two_seconds,
            "English",
        );
        refused(&|r| r.language = Some("fr".into()), &two_seconds, "English");
        refused(&|r| r.speed = 3.0, &two_seconds, "speed");
        refused(&|r| r.steps = Some(0), &two_seconds, "steps");
        refused(&|r| r.steps = Some(101), &two_seconds, "steps");
        refused(&|r| r.p_w = Some(0.0), &two_seconds, "p_w");
        refused(&|r| r.t_w = Some(f32::NAN), &two_seconds, "t_w");
        refused(
            &|r| r.instruction = Some("whisper".into()),
            &two_seconds,
            "instruction",
        );
        refused(
            &|r| r.reference_text = Some("hi".into()),
            &two_seconds,
            "reference_text",
        );
        // Exactly 1 s and 30 s are accepted.
        assert!(validate_request(MEGATTS3_FAMILY, &ok, &vec![0.1; 16_000]).is_ok());
        assert!(validate_request(MEGATTS3_FAMILY, &ok, &vec![0.1; 16_000 * 30]).is_ok());
    }
    #[test]
    fn megatts3_request_maps_defaults_and_speed() {
        let pcm = vec![0.1f32; 32_000];
        let mut r = clone_request();
        r.steps = None;
        r.seed = Some(9);
        r.speed = 2.0;
        let c = megatts3_request(&r, &pcm).unwrap();
        let d = audio::tts::megatts3::SynthParams::default();
        assert_eq!(
            (c.params.steps, c.params.p_w, c.params.t_w),
            (d.steps, d.p_w, d.t_w)
        );
        assert_eq!(c.params.dur_alpha, 0.5, "twice the speed halves durations");
        assert_eq!((c.seed, c.reference_rate), (9, 16_000));
    }
    #[test]
    fn coreml_admission_counts_compiled_weights() {
        let dir = std::env::temp_dir().join(format!(
            "ts-native-coreml-estimate-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        for program in crate::coreml::parakeet::REQUIRED_DIRS {
            std::fs::create_dir_all(dir.join(program).join("weights")).unwrap();
        }
        std::fs::write(dir.join(crate::coreml::parakeet::VOCAB_FILE), b"{}").unwrap();
        std::fs::write(
            dir.join("Encoder.mlmodelc/weights/weight.bin"),
            vec![0u8; 1000],
        )
        .unwrap();
        std::fs::write(
            dir.join("Decoder.mlmodelc/weights/weight.bin"),
            vec![0u8; 100],
        )
        .unwrap();
        // A stray safetensors file is not what a Core ML export loads.
        std::fs::write(dir.join("extra.safetensors"), vec![0u8; 7]).unwrap();
        let pcm = (MAX_INPUT_SAMPLES as u64) * 4;
        assert_eq!(
            estimate_open_bytes(&dir, AudioTask::SpeechToText, &AceStepParts::default()).unwrap(),
            3 * 1100 + pcm + (256 << 20)
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
    /// Only an ACE-Step checkpoint takes a VAE or DiT choice or a planner;
    /// every other model refuses one before it loads anything.
    #[test]
    fn a_vae_or_dit_choice_is_refused_off_ace_step() {
        let dir = std::env::temp_dir().join(format!("ts-vae-refusal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for task in [
            AudioTask::SpeechToText,
            AudioTask::TextToSpeech,
            AudioTask::Music,
            AudioTask::Enhancement,
        ] {
            let vae = AceStepParts {
                vae: Some(dir.clone()),
                ..AceStepParts::default()
            };
            let err = Engine::open(&dir, task, true, false, &vae).err().unwrap();
            assert_eq!(err, VAE_IS_ACE_STEP_ONLY, "{task:?}");
            let dit = AceStepParts {
                dit: Some(dir.clone()),
                ..AceStepParts::default()
            };
            let err = Engine::open(&dir, task, true, false, &dit).err().unwrap();
            assert_eq!(err, DIT_IS_ACE_STEP_ONLY, "{task:?}");
            let planner = AceStepParts {
                planner: Some(dir.clone()),
                ..AceStepParts::default()
            };
            let err = Engine::open(&dir, task, true, false, &planner)
                .err()
                .unwrap();
            assert_eq!(err, PLANNER_IS_ACE_STEP_ONLY, "{task:?}");
            let lora = AceStepParts {
                lora: Some(dir.clone()),
                ..AceStepParts::default()
            };
            let err = Engine::open(&dir, task, true, false, &lora).err().unwrap();
            assert_eq!(err, LORA_IS_ACE_STEP_ONLY, "{task:?}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn tts_family_sniff_and_megatts3_admission_estimate() {
        let dir = std::env::temp_dir().join(format!("ts-megatts3-sniff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("g2p")).unwrap();
        std::fs::create_dir_all(dir.join("diffusion_transformer")).unwrap();
        std::fs::create_dir_all(dir.join("wavvae")).unwrap();
        assert_eq!(tts_model_type(&dir), None);
        std::fs::write(dir.join("config.json"), r#"{"istftnet":{}}"#).unwrap();
        assert_eq!(
            tts_model_type(&dir),
            None,
            "a Kokoro-style config declares nothing"
        );
        std::fs::write(dir.join("config.json"), r#"{"model_type":"megatts3"}"#).unwrap();
        assert_eq!(tts_model_type(&dir).as_deref(), Some(MEGATTS3_FAMILY));
        std::fs::write(dir.join("g2p/model.safetensors"), vec![0u8; 1000]).unwrap();
        std::fs::write(
            dir.join("diffusion_transformer/model.safetensors"),
            vec![0u8; 300],
        )
        .unwrap();
        std::fs::write(dir.join("wavvae/model.safetensors"), vec![0u8; 50]).unwrap();
        // Subdirectory weights count, and the bf16 G2P doubles when widened.
        assert_eq!(
            megatts3_open_bytes(&dir, false).unwrap(),
            2 * 1000 + 300 + 50 + (512 << 20)
        );
        // Metal keeps the host DiT and WavVAE and uploads them again, and
        // admission sizes for it because Metal is tried first.
        let metal = 2 * 1000 + 2 * 300 + 2 * 50 + (512 << 20);
        assert_eq!(megatts3_open_bytes(&dir, true).unwrap(), metal);
        assert_eq!(
            estimate_open_bytes(&dir, AudioTask::TextToSpeech, &AceStepParts::default()).unwrap(),
            metal
        );
        // No opt-in is needed: the open gets as far as loading the (empty)
        // weights instead of refusing up front.
        let err = Engine::open(
            &dir,
            AudioTask::TextToSpeech,
            false,
            false,
            &AceStepParts::default(),
        )
        .err()
        .unwrap();
        assert!(!err.contains("opt-in"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
    #[test]
    fn megatts3_opens_on_metal_and_falls_back_to_the_cpu_only_when_allowed() {
        use crate::megatts3::Device;
        assert_eq!(megatts3_devices(false), [Device::Metal]);
        assert_eq!(megatts3_devices(true), [Device::Metal, Device::Cpu]);
    }
    #[test]
    fn omnivoice_opens_on_metal_and_falls_back_to_the_cpu_only_when_allowed() {
        use crate::omnivoice::Device;
        assert_eq!(omnivoice_devices(false), [Device::Metal]);
        assert_eq!(omnivoice_devices(true), [Device::Metal, Device::Cpu]);
    }
    #[test]
    fn output_buffers_are_bounded_and_backpressure_keeps_producer_alive() {
        let (tx, rx) = mpsc::sync_channel(2);
        let (done, saw_done) = mpsc::channel();
        let cancel = AudioCancel::default();
        let c = cancel.clone();
        let worker = std::thread::spawn(move || {
            let mut count = 0;
            let result = emit_pcm(&vec![0.0; MAX_PCM_CHUNK * 4], &c, &tx, &mut count);
            done.send(result).unwrap();
        });
        assert!(saw_done
            .recv_timeout(std::time::Duration::from_millis(50))
            .is_err());
        cancel.cancel();
        while let Ok(AudioEvent::Pcm(chunk)) = rx.recv() {
            assert!(chunk.len() <= MAX_PCM_CHUNK);
        }
        assert!(saw_done.recv().unwrap().unwrap_err().contains("cancelled"));
        worker.join().unwrap();
    }
    #[test]
    fn cancellation_is_visible_while_heavy_permit_is_owned() {
        let _serial = crate::heavy::serial_test_lock();
        let permit = crate::heavy::HeavyWorkGuard::acquire();
        let cancel = AudioCancel::default();
        let signal = cancel.clone();
        std::thread::spawn(move || signal.cancel()).join().unwrap();
        assert!(cancel.checkpoint().is_err());
        let (tx, rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let _permit = crate::heavy::HeavyWorkGuard::acquire();
            tx.send(()).unwrap();
        });
        assert!(rx
            .recv_timeout(std::time::Duration::from_millis(50))
            .is_err());
        drop(permit);
        rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        waiter.join().unwrap();
    }
    #[test]
    fn transcript_wire_preserves_unknown_metadata_and_timing_provenance() {
        let transcript = AudioTranscript {
            text: "hi".into(),
            language: Some("English".into()),
            segments: vec![AudioSegment {
                start_seconds: Some(0.0),
                end_seconds: Some(3.0),
                text: "hi".into(),
                timing: "clip".into(),
                speaker: None,
                words: None,
            }],
            tags: None,
            token_logprobs: Some(vec![-0.125]),
        };
        let json = serde_json::to_string(&transcript).unwrap();
        assert_eq!(
            serde_json::from_str::<AudioTranscript>(&json).unwrap(),
            transcript
        );
        assert!(json.contains("\"speaker\":null"));
        assert!(json.contains("\"timing\":\"clip\""));
    }
    #[test]
    #[ignore = "requires TURBOSPARK_AUDIO_WHISPER_DIR and TURBOSPARK_AUDIO_WAV"]
    fn real_whisper_worker_transcribes_and_cancels() {
        let path = std::env::var_os("TURBOSPARK_AUDIO_WHISPER_DIR").unwrap();
        let wav = std::env::var_os("TURBOSPARK_AUDIO_WAV").unwrap();
        let pcm = audio::read_wav_f32(Path::new(&wav)).unwrap();
        assert_eq!(pcm.sample_rate, 16000);
        assert_eq!(pcm.channels, 1);
        let _serial = crate::heavy::serial_test_lock();
        let session = AudioSession::open(path.into(), AudioTask::SpeechToText, false).unwrap();
        let result = session
            .execute(
                AudioRequest::default(),
                pcm.samples.clone(),
                AudioCancel::default(),
                |_| {},
            )
            .unwrap();
        assert!(!result.transcript.as_ref().unwrap().text.trim().is_empty());
        eprintln!("native transcript: {:?}", result.transcript);
        let cancel = AudioCancel::default();
        let signal = cancel.clone();
        let result = session.execute(AudioRequest::default(), pcm.samples, cancel, |event| {
            if matches!(event, AudioEvent::Progress(AudioProgress { ref stage, completed, .. }) if stage == "decode" && completed > 0) {
                signal.cancel();
            }
        });
        assert!(result.unwrap_err().contains("cancelled"));
    }
    #[test]
    #[ignore = "requires TURBOSPARK_AUDIO_QWEN_DIR and TURBOSPARK_AUDIO_WAV"]
    fn real_qwen_metal_worker_preserves_language_and_confidence() {
        let path = std::env::var_os("TURBOSPARK_AUDIO_QWEN_DIR").unwrap();
        let wav = std::env::var_os("TURBOSPARK_AUDIO_WAV").unwrap();
        let pcm = audio::read_wav_f32(Path::new(&wav)).unwrap();
        let _serial = crate::heavy::serial_test_lock();
        let session =
            AudioSession::open_with_options(path.into(), AudioTask::SpeechToText, false, true)
                .unwrap();
        assert_eq!(session.family(), "qwen3_asr");
        let result = session
            .execute(
                AudioRequest::default(),
                pcm.samples,
                AudioCancel::default(),
                |_| {},
            )
            .unwrap();
        let transcript = result.transcript.unwrap();
        eprintln!("Qwen native transcript: {:?}", transcript);
        assert_eq!(
            transcript.text.trim(),
            "The quick brown fox jumps over the lazy dog."
        );
        assert_eq!(transcript.language.as_deref(), Some("English"));
        let probabilities = transcript.token_logprobs.unwrap();
        assert!(!probabilities.is_empty());
        assert!(probabilities.iter().all(|v| v.is_finite() && *v <= 0.0));
        assert_eq!(transcript.segments[0].timing, "clip");
    }
    #[test]
    #[ignore = "requires TURBOSPARK_AUDIO_KOKORO_DIR"]
    fn real_kokoro_portable_worker_generates_bounded_pcm() {
        let path = std::env::var_os("TURBOSPARK_AUDIO_KOKORO_DIR").unwrap();
        let _serial = crate::heavy::serial_test_lock();
        let session = AudioSession::open(path.into(), AudioTask::TextToSpeech, true).unwrap();
        let request = AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "Hello.".into(),
            ..AudioRequest::default()
        };
        let mut pcm = Vec::new();
        let result = session
            .execute(request, vec![], AudioCancel::default(), |event| {
                if let AudioEvent::Pcm(chunk) = event {
                    assert!(chunk.len() <= MAX_PCM_CHUNK);
                    pcm.extend(chunk);
                }
            })
            .unwrap();
        assert_eq!(result.sample_count, pcm.len());
        assert!(pcm.iter().any(|v| v.abs() > 1e-6));
        assert!(pcm.iter().all(|v| v.is_finite()));
        assert_eq!(result.pcm_format.unwrap().sample_rate, 24000);
        eprintln!("Kokoro portable PCM: {} samples", pcm.len());
    }
    #[test]
    #[ignore = "requires TURBOSPARK_MEGATTS3_DIR and TURBOSPARK_MEGATTS3_REFERENCE"]
    fn real_megatts3_worker_clones_streams_and_cancels() {
        let path = std::env::var_os("TURBOSPARK_MEGATTS3_DIR").unwrap();
        let wav = std::env::var_os("TURBOSPARK_MEGATTS3_REFERENCE").unwrap();
        let wave = audio::read_wav_f32(Path::new(&wav)).unwrap();
        assert_eq!(wave.channels, 1);
        let _serial = crate::heavy::serial_test_lock();
        // Metal is the default: no portable or experimental opt-in.
        let session = AudioSession::open(path.into(), AudioTask::TextToSpeech, false).unwrap();
        assert_eq!(session.family(), MEGATTS3_FAMILY);
        let request = AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "Hello world.".into(),
            reference_sample_rate: Some(wave.sample_rate),
            consent: true,
            steps: Some(2),
            seed: Some(1),
            ..AudioRequest::default()
        };
        let (mut pcm, mut stages) = (Vec::new(), Vec::new());
        let result = session
            .execute(
                request.clone(),
                wave.samples.clone(),
                AudioCancel::default(),
                |event| match event {
                    AudioEvent::Pcm(chunk) => pcm.extend(chunk),
                    AudioEvent::Progress(p) => stages.push(p.stage),
                },
            )
            .unwrap();
        assert_eq!(result.sample_count, pcm.len());
        assert!(pcm.iter().all(|v| v.is_finite()) && pcm.iter().any(|v| v.abs() > 1e-4));
        assert_eq!(result.pcm_format.unwrap().sample_rate, 24000);
        assert_eq!(result.seed, Some(1));
        assert!(stages.iter().any(|s| s == "reference"));
        assert!(stages.iter().any(|s| s == "diffusion"));
        eprintln!("MegaTTS3 PCM: {} samples, stages {stages:?}", pcm.len());

        // Missing consent never reaches the worker.
        let mut refused = request.clone();
        refused.consent = false;
        let err = session
            .execute(
                refused,
                wave.samples.clone(),
                AudioCancel::default(),
                |_| {},
            )
            .unwrap_err();
        assert!(err.contains("consent"), "{err}");

        // Cancelling at the first diffusion step stops the job.
        let cancel = AudioCancel::default();
        let signal = cancel.clone();
        let err = session
            .execute(request, wave.samples, cancel, |event| {
                if matches!(event, AudioEvent::Progress(AudioProgress { ref stage, completed, .. }) if stage == "diffusion" && completed >= 1)
                {
                    signal.cancel();
                }
            })
            .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
    }
    #[test]
    fn music_trace_sender_is_released_on_backend_unwind() {
        let model = crate::Music3Runner::open(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../audio/testdata/minimax_music3/converted_plain"),
        )
        .unwrap();
        let (tx, rx) = mpsc::channel::<()>();
        model.set_trace_observer(move |_| {
            let _ = tx.send(());
        });
        let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _reset = MusicTraceReset(&model);
            panic!("forced backend unwind");
        }));
        assert!(failure.is_err());
        assert!(matches!(
            rx.recv_timeout(std::time::Duration::from_secs(1)),
            Err(mpsc::RecvTimeoutError::Disconnected)
        ));
    }

    #[test]
    fn cooperative_controls_worker_cancels_during_flow_and_replays_stereo() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../audio/testdata/minimax_music3/converted_plain");
        let _serial = crate::heavy::serial_test_lock();
        let session = AudioSession::open(path, AudioTask::Music, false).unwrap();
        let request = AudioRequest {
            task: AudioTask::Music,
            caption: "piano".into(),
            lyrics: "[instrumental]".into(),
            duration_seconds: Some(0.12),
            steps: Some(2),
            seed: Some(7),
            ..Default::default()
        };
        let mut expected_pcm = vec![];
        let expected = session
            .execute(request.clone(), vec![], AudioCancel::default(), |event| {
                if let AudioEvent::Pcm(samples) = event {
                    expected_pcm.extend(samples);
                }
            })
            .unwrap();
        assert!(expected.sample_count > 0 && expected.sample_count % 2 == 0);
        assert_eq!(
            expected.pcm_format,
            Some(AudioPcmFormat {
                sample_rate: 44100,
                channels: 2,
                interleaved: true
            })
        );
        let cancel = AudioCancel::default();
        let signal = cancel.clone();
        let mut reached = false;
        let error = session.execute(request.clone(), vec![], cancel, |event| {
            if matches!(event, AudioEvent::Progress(AudioProgress { ref stage, completed: 1, .. }) if stage == "euler") {
                reached = true;
                signal.cancel();
            }
        }).unwrap_err();
        assert!(reached && error.contains("cancelled"));
        let mut replay_pcm = vec![];
        let replay = session
            .execute(request, vec![], AudioCancel::default(), |event| {
                if let AudioEvent::Pcm(samples) = event {
                    replay_pcm.extend(samples);
                }
            })
            .unwrap();
        assert_eq!(replay, expected);
        assert_eq!(replay_pcm, expected_pcm);
    }
    #[test]
    fn opening_refuses_busy_device_instead_of_blocking_profile_teardown() {
        let _serial = crate::heavy::serial_test_lock();
        let permit = crate::heavy::HeavyWorkGuard::acquire();
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let error = AudioSession::open(
                PathBuf::from("/missing/audio/checkpoint"),
                AudioTask::SpeechToText,
                false,
            )
            .err()
            .unwrap();
            tx.send(error).unwrap();
        });
        let reply = rx.recv_timeout(std::time::Duration::from_secs(1));
        drop(permit);
        worker.join().unwrap();
        assert!(reply.unwrap().contains("busy"));
    }
    /// The app's Music page sends its frame cap as `max_frames`. Music 3 owns
    /// that field (1 through 9000), so the Drama 3 guard must not refuse it.
    #[test]
    fn music_takes_max_frames_but_refuses_the_drama3_sampler() {
        let music = AudioRequest {
            task: AudioTask::Music,
            caption: "upbeat synth pop".into(),
            lyrics: "[verse]\nla la la".into(),
            max_frames: Some(1500),
            ..AudioRequest::default()
        };
        assert_eq!(validate_request(MUSIC3_FAMILY, &music, &[]), Ok(()));
        let out_of_range = AudioRequest {
            max_frames: Some(9001),
            ..music.clone()
        };
        let err = validate_request(MUSIC3_FAMILY, &out_of_range, &[]).unwrap_err();
        assert!(err.contains("max_frames"), "{err:?}");
        for field in [
            |r: &mut AudioRequest| r.temperature = Some(0.7),
            |r: &mut AudioRequest| r.top_p = Some(0.7),
            |r: &mut AudioRequest| r.top_k = Some(30),
        ] {
            let mut r = music.clone();
            field(&mut r);
            let err = validate_request(MUSIC3_FAMILY, &r, &[]).unwrap_err();
            assert!(err.contains("Drama 3"), "{err:?}");
            // Music 3 takes max_frames, so its refusal does not name it.
            assert!(!err.contains("max_frames"), "{err:?}");
        }
    }
    #[test]
    fn diarization_requests_need_bounded_finite_pcm() {
        let family = crate::coreml::diarization::FAMILY;
        let r = AudioRequest {
            task: AudioTask::Diarization,
            ..AudioRequest::default()
        };
        assert!(validate_request(family, &r, &[]).is_err());
        assert!(validate_request(family, &r, &[0.0, f32::NAN]).is_err());
        assert!(validate_request(family, &r, &[0.0; 16_000]).is_ok());
        let sampled = AudioRequest {
            temperature: Some(0.7),
            ..r.clone()
        };
        assert!(validate_request(family, &sampled, &[0.0; 16_000]).is_err());
        let task: AudioTask = serde_json::from_str("\"diarization\"").unwrap();
        assert_eq!(task, AudioTask::Diarization);
    }
    #[test]
    fn music_json_without_steps_leaves_the_count_to_the_checkpoint() {
        // The shape Swift's encoder sends for an untouched Steps control:
        // snake_case keys, nil fields omitted.
        let untouched: AudioRequest = serde_json::from_str(
            r#"{"task":"music","caption":"lofi","lyrics":"[instrumental]","duration_seconds":10,"max_frames":250,"context_size":10240,"seed":0}"#,
        )
        .unwrap();
        assert_eq!(music_request(&untouched).steps, None);
        let explicit: AudioRequest =
            serde_json::from_str(r#"{"task":"music","steps":12}"#).unwrap();
        assert_eq!(music_request(&explicit).steps, Some(12));
    }
    #[test]
    #[ignore = "requires TURBOSPARK_MUSIC3_TURBO_DIR and a Metal device"]
    fn real_music3_turbo_session_runs_the_checkpoint_step_count() {
        let path = std::env::var_os("TURBOSPARK_MUSIC3_TURBO_DIR").unwrap();
        let _serial = crate::heavy::serial_test_lock();
        let session = AudioSession::open(path.into(), AudioTask::Music, false).unwrap();
        let request: AudioRequest = serde_json::from_str(
            r#"{"task":"music","caption":"lofi piano","lyrics":"[instrumental]","duration_seconds":2,"max_frames":50,"context_size":10240,"seed":0}"#,
        )
        .unwrap();
        let cancel = AudioCancel::default();
        let mut totals = Vec::new();
        let mut step_times = Vec::new();
        let mut last = std::time::Instant::now();
        // The first chunk's steps are the evidence; the rest of the job is
        // cancelled so the gate stays short.
        let _ = session.execute(request, vec![], cancel.clone(), |event| {
            if let AudioEvent::Progress(p) = event {
                if p.stage == "euler" {
                    let now = std::time::Instant::now();
                    if p.completed > 0 {
                        step_times.push(now - last);
                    }
                    last = now;
                    totals.push(p.total);
                    if p.total.is_some_and(|t| p.completed + 1 >= t) {
                        cancel.cancel();
                    }
                }
            }
        });
        eprintln!("Music 3 Turbo euler totals {totals:?}, step times {step_times:?}");
        assert!(!totals.is_empty(), "no flow step progress");
        assert!(totals.iter().all(|t| *t == Some(8)), "{totals:?}");
    }
    #[test]
    fn diarization_transcript_labels_turns_without_text() {
        use crate::coreml::{Diarization, SpeakerTurn};
        let d = Diarization {
            turns: vec![
                SpeakerTurn {
                    speaker: 0,
                    start: 0.03,
                    end: 2.5,
                },
                SpeakerTurn {
                    speaker: 1,
                    start: 2.5,
                    end: 4.0,
                },
            ],
            speakers: 2,
        };
        let t = diarization_transcript(&d);
        assert!(t.text.is_empty());
        let labels: Vec<_> = t.segments.iter().map(|s| s.speaker.as_deref()).collect();
        assert_eq!(labels, [Some("S1"), Some("S2")]);
        assert_eq!(t.segments[1].start_seconds, Some(2.5));
        assert!(t
            .segments
            .iter()
            .all(|s| s.text.is_empty() && s.words.is_none()));
    }
    fn enhancement_request(rate: Option<u32>) -> AudioRequest {
        AudioRequest {
            task: AudioTask::Enhancement,
            input_sample_rate: rate,
            ..AudioRequest::default()
        }
    }
    #[test]
    fn enhancement_validation_bounds_rate_length_and_values() {
        let f = MOSSFORMER2_SE_FAMILY;
        let one_second = vec![0.1f32; 16_000];
        assert!(validate_request(f, &enhancement_request(Some(16_000)), &one_second).is_ok());
        let missing = validate_request(f, &enhancement_request(None), &one_second).unwrap_err();
        assert!(missing.contains("input_sample_rate"), "{missing}");
        for rate in [7_999, 192_001] {
            let err =
                validate_request(f, &enhancement_request(Some(rate)), &one_second).unwrap_err();
            assert!(err.contains("8000 through 192000"), "{rate}: {err}");
        }
        assert!(validate_request(f, &enhancement_request(Some(48_000)), &[]).is_err());
        assert!(validate_request(f, &enhancement_request(Some(48_000)), &[0.0, f32::NAN]).is_err());
        // The output bound applies after resampling to 48 kHz: the most
        // input that fits at 8 kHz is a sixth of the 48 kHz output limit.
        let fits = vec![0.0f32; MAX_OUTPUT_SAMPLES / 6];
        assert!(validate_request(f, &enhancement_request(Some(8_000)), &fits).is_ok());
        let over = vec![0.0f32; MAX_OUTPUT_SAMPLES / 6 + 1];
        assert!(validate_request(f, &enhancement_request(Some(8_000)), &over).is_err());
        // A Drama 3 sampler field is still refused.
        let mut sampled = enhancement_request(Some(16_000));
        sampled.temperature = Some(0.5);
        assert!(validate_request(f, &sampled, &one_second).is_err());
    }
    #[test]
    fn enhancement_family_comes_from_model_type_or_the_published_weight_file() {
        let dir = std::env::temp_dir().join(format!("ts-enhance-sniff-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert!(
            enhancement_family(&dir).is_err(),
            "an empty directory is no model"
        );
        // A bare model.safetensors names nothing: other families use it too.
        std::fs::write(dir.join("model.safetensors"), b"x").unwrap();
        assert!(enhancement_family(&dir).is_err());
        std::fs::write(dir.join("model_fp16.safetensors"), b"x").unwrap();
        assert_eq!(enhancement_family(&dir).unwrap(), MOSSFORMER2_SE_FAMILY);
        // A declared family wins over the file names, and an unknown one
        // is refused rather than guessed.
        std::fs::write(dir.join("config.json"), r#"{"model_type":"deepfilternet"}"#).unwrap();
        assert!(enhancement_family(&dir)
            .unwrap_err()
            .contains("deepfilternet"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
    /// The session path on the tiny seeded fixture: a 48 kHz job matches the
    /// model's own output exactly, a 16 kHz job comes back resampled to
    /// 48 kHz, and progress reaches its total.
    #[test]
    fn enhancement_session_runs_the_fixture_and_resamples_input() {
        let fixture =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata/mossformer2_se");
        let dir = std::env::temp_dir().join(format!("ts-enhance-session-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(fixture.join("config.json"), dir.join("config.json")).unwrap();
        std::fs::copy(
            fixture.join("tiny_weights.safetensors"),
            dir.join("model_fp32.safetensors"),
        )
        .unwrap();
        let _serial = crate::heavy::serial_test_lock();
        let session = AudioSession::open(dir.clone(), AudioTask::Enhancement, false).unwrap();
        assert_eq!(session.family(), MOSSFORMER2_SE_FAMILY);
        let model = audio::sts::mossformer2_se::MossFormer2Se::open(&dir).unwrap();
        let run = |rate: u32, input: Vec<f32>| {
            let mut pcm = Vec::new();
            let mut last = None;
            let result = session
                .execute(
                    enhancement_request(Some(rate)),
                    input,
                    AudioCancel::default(),
                    |event| match event {
                        AudioEvent::Pcm(chunk) => pcm.extend(chunk),
                        AudioEvent::Progress(p) if p.stage == "enhance" => last = Some(p),
                        AudioEvent::Progress(_) => {}
                    },
                )
                .unwrap();
            assert_eq!(result.sample_count, pcm.len());
            let format = result.pcm_format.unwrap();
            assert_eq!((format.sample_rate, format.channels), (48_000, 1));
            let last = last.unwrap();
            assert_eq!(Some(last.completed), last.total);
            pcm
        };
        let tone = |rate: u32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (i as f32 * 220.0 * std::f32::consts::TAU / rate as f32).sin() * 0.2)
                .collect()
        };
        let native = tone(48_000, 48_000);
        assert_eq!(run(48_000, native.clone()), model.enhance(&native).unwrap());
        // Not a hop multiple: the model returns less than a hop short, and
        // the session pads the tail with silence to the input's length.
        let ragged = tone(48_000, 48_000 + 100);
        let direct = model.enhance(&ragged).unwrap();
        assert!(
            direct.len() < ragged.len(),
            "the fixture must exercise the pad"
        );
        let padded = run(48_000, ragged.clone());
        assert_eq!(padded.len(), ragged.len());
        assert_eq!(&padded[..direct.len()], &direct[..]);
        assert!(padded[direct.len()..].iter().all(|&v| v == 0.0));
        let low = tone(16_000, 16_000);
        let expected = model
            .enhance(&enhancement_pcm(&enhancement_request(Some(16_000)), &low).unwrap())
            .unwrap();
        let resampled = run(16_000, low);
        assert_eq!(resampled.len(), 48_000);
        assert_eq!(&resampled[..expected.len()], &expected[..]);
        drop(session);
        std::fs::remove_dir_all(&dir).unwrap();
    }
    fn separation_request(rate: Option<u32>, channels: Option<u8>) -> AudioRequest {
        AudioRequest {
            task: AudioTask::Separation,
            input_sample_rate: rate,
            input_channels: channels,
            ..AudioRequest::default()
        }
    }
    #[test]
    fn separation_validation_bounds_rate_channels_length_and_values() {
        let f = MEL_ROFORMER_FAMILY;
        let stereo = vec![0.1f32; 2 * 44_100];
        let ok = |r: AudioRequest, s: &[f32]| validate_request(f, &r, s);
        assert!(ok(separation_request(Some(44_100), Some(2)), &stereo).is_ok());
        assert!(ok(separation_request(Some(48_000), Some(1)), &stereo).is_ok());
        let missing = ok(separation_request(None, Some(2)), &stereo).unwrap_err();
        assert!(missing.contains("input_sample_rate"), "{missing}");
        let missing = ok(separation_request(Some(44_100), None), &stereo).unwrap_err();
        assert!(missing.contains("input_channels"), "{missing}");
        for channels in [0u8, 3] {
            let err = ok(separation_request(Some(44_100), Some(channels)), &stereo).unwrap_err();
            assert!(err.contains("1 or 2"), "{channels}: {err}");
        }
        assert!(ok(separation_request(Some(7_999), Some(2)), &stereo).is_err());
        // A stereo job must hold whole frames.
        assert!(ok(separation_request(Some(44_100), Some(2)), &[0.0; 3]).is_err());
        assert!(ok(separation_request(Some(44_100), Some(2)), &[]).is_err());
        assert!(ok(
            separation_request(Some(44_100), Some(1)),
            &[0.0, f32::INFINITY]
        )
        .is_err());
        // The output bound is 6 minutes of 44.1 kHz stereo after resampling:
        // mono at 22.05 kHz fits a quarter of the output limit in samples.
        let fits = vec![0.0f32; MAX_OUTPUT_SAMPLES / 4];
        assert!(ok(separation_request(Some(22_050), Some(1)), &fits).is_ok());
        let over = vec![0.0f32; MAX_OUTPUT_SAMPLES / 4 + 1];
        assert!(ok(separation_request(Some(22_050), Some(1)), &over).is_err());
        // The input bound applies first: stereo 44.1 kHz input is capped by
        // the PCM append limit before the 6-minute output limit.
        let long = vec![0.0f32; MAX_INPUT_SAMPLES + 2];
        assert!(ok(separation_request(Some(192_000), Some(2)), &long).is_err());
    }
    /// The session path on the tiny seeded fixture: 44.1 kHz stereo matches
    /// the model's own overlap-add exactly (interleaved), mono input is
    /// duplicated and resampled, and progress reaches its total.
    #[test]
    fn separation_session_runs_the_fixture_and_converts_input() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata/mel_roformer");
        let dir = std::env::temp_dir().join(format!("ts-separate-session-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // A short chunk keeps the fixture fast; the family comes from the
        // declared model_type, as in the published config.
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(fixture.join("config.json")).unwrap()).unwrap();
        config["chunk_size"] = 4096.into();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        std::fs::copy(
            fixture.join("tiny_weights.safetensors"),
            dir.join("model.safetensors"),
        )
        .unwrap();
        let _serial = crate::heavy::serial_test_lock();
        assert!(
            AudioSession::open(dir.clone(), AudioTask::Separation, false).is_err(),
            "a config without model_type is refused"
        );
        config["model_type"] = "mel_band_roformer".into();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        let session = AudioSession::open(dir.clone(), AudioTask::Separation, false).unwrap();
        assert_eq!(session.family(), MEL_ROFORMER_FAMILY);
        let model = audio::sts::mel_roformer::MelRoFormer::open(&dir).unwrap();
        let run = |rate: u32, channels: u8, input: Vec<f32>| {
            let mut pcm = Vec::new();
            let mut last = None;
            let result = session
                .execute(
                    separation_request(Some(rate), Some(channels)),
                    input,
                    AudioCancel::default(),
                    |event| match event {
                        AudioEvent::Pcm(chunk) => pcm.extend(chunk),
                        AudioEvent::Progress(p) if p.stage == "separate" => last = Some(p),
                        AudioEvent::Progress(_) => {}
                    },
                )
                .unwrap();
            assert_eq!(result.sample_count, pcm.len());
            let format = result.pcm_format.unwrap();
            assert_eq!((format.sample_rate, format.channels), (44_100, 2));
            assert!(format.interleaved);
            let last = last.unwrap();
            assert_eq!(Some(last.completed), last.total);
            pcm
        };
        let tone = |rate: u32, hz: f32, n: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (i as f32 * hz * std::f32::consts::TAU / rate as f32).sin() * 0.2)
                .collect()
        };
        let planar = |interleaved: &[f32]| -> Vec<f32> {
            (0..2)
                .flat_map(|c| interleaved.iter().skip(c).step_by(2).copied())
                .collect::<Vec<f32>>()
        };
        let (left, right) = (tone(44_100, 220.0, 9_001), tone(44_100, 330.0, 9_001));
        let stereo: Vec<f32> = left
            .iter()
            .zip(&right)
            .flat_map(|(&l, &r)| [l, r])
            .collect();
        let vocals = run(44_100, 2, stereo.clone());
        assert_eq!(vocals.len(), stereo.len());
        assert_eq!(planar(&vocals), model.separate(&planar(&stereo)).unwrap());
        let mono = tone(22_050, 220.0, 4_000);
        let input = separation_pcm(&separation_request(Some(22_050), Some(1)), &mono).unwrap();
        assert_eq!(input.len(), 2 * 8_000);
        assert!(
            input.chunks_exact(2).all(|f| f[0] == f[1]),
            "mono is duplicated"
        );
        let vocals = run(22_050, 1, mono);
        assert_eq!(planar(&vocals), model.separate(&planar(&input)).unwrap());
        drop(session);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn ace_base() -> AudioRequest {
        AudioRequest {
            task: AudioTask::Music,
            caption: "piano".into(),
            lyrics: "[Instrumental]".into(),
            duration_seconds: Some(10.0),
            steps: None,
            ..AudioRequest::default()
        }
    }

    /// Each ACE-Step setting alone, named for the failure message.
    fn ace_settings(base: &AudioRequest) -> [(&'static str, AudioRequest); 11] {
        let with = |set: fn(&mut AudioRequest)| {
            let mut r = base.clone();
            set(&mut r);
            r
        };
        [
            ("bpm", with(|r| r.bpm = Some(120))),
            ("key_scale", with(|r| r.key_scale = Some("C major".into()))),
            (
                "time_signature",
                with(|r| r.time_signature = Some("4".into())),
            ),
            ("shift", with(|r| r.shift = Some(3.0))),
            ("dcw", with(|r| r.dcw = Some(true))),
            (
                "variation",
                with(|r| {
                    r.variation_seed = Some(5);
                    r.variation_strength = Some(0.25);
                }),
            ),
            // Needs a session with the planner.
            ("plan_with_lm", with(|r| r.plan_with_lm = Some(true))),
            // Needs a session with a LoRA (checked by `execute`).
            ("lora_strength", with(|r| r.lora_strength = Some(0.5))),
            // The last three need an SFT or base session.
            ("guidance_scale", with(|r| r.guidance_scale = Some(5.0))),
            (
                "guidance_interval_start",
                with(|r| r.guidance_interval_start = Some(0.2)),
            ),
            (
                "guidance_interval_end",
                with(|r| r.guidance_interval_end = Some(0.8)),
            ),
        ]
    }

    /// A Flash request as the hosts send one.
    fn flash_base() -> AudioRequest {
        serde_json::from_str(
            r#"{"task":"music","caption":"folk","lyrics":"[Verse]\nhello","duration_seconds":30,
                "language":"en"}"#,
        )
        .unwrap()
    }

    #[test]
    fn ace_flash_takes_the_song_metadata_and_leaves_the_rest_to_the_model() {
        let got = ace_flash_request(&AudioRequest {
            bpm: Some(96),
            key_scale: Some("F# minor".into()),
            time_signature: Some("3".into()),
            seed: Some(7),
            ..flash_base()
        })
        .unwrap();
        assert_eq!(got.bpm.as_deref(), Some("96"));
        assert_eq!(got.key_scale.as_deref(), Some("F# minor"));
        assert_eq!(got.time_signature.as_deref(), Some("3"));
        assert_eq!(got.language.as_deref(), Some("en"));
        assert_eq!((got.duration_seconds, got.seed), (Some(30.0), 7));

        let open = ace_flash_request(&AudioRequest {
            duration_seconds: None,
            language: None,
            ..flash_base()
        })
        .unwrap();
        assert_eq!(open.given_fields(), 0);
        assert_eq!(
            validate_request(ACE_FLASH_FAMILY, &flash_base(), &[]),
            Ok(())
        );
    }

    #[test]
    fn ace_flash_refuses_what_it_would_ignore_or_cannot_read() {
        type Edit = fn(&mut AudioRequest);
        let cases: [(Edit, &str); 20] = [
            (|r| r.shift = Some(3.0), "ACE-Step 1.5 settings"),
            (|r| r.dcw = Some(true), "ACE-Step 1.5 settings"),
            (|r| r.guidance_scale = Some(2.0), "ACE-Step 1.5 settings"),
            (|r| r.cover_strength = Some(0.5), "ACE-Step 1.5 settings"),
            (|r| r.variation_seed = Some(1), "ACE-Step 1.5 settings"),
            (|r| r.plan_with_lm = Some(true), "ACE-Step 1.5 settings"),
            (|r| r.lora_strength = Some(1.0), "ACE-Step 1.5 settings"),
            (|r| r.max_frames = Some(250), "max_frames"),
            (|r| r.top_k = Some(5), "top_k"),
            (|r| r.context_size = Some(4096), "context_size"),
            (|r| r.steps = Some(8), "steps"),
            (|r| r.bpm = Some(20), "bpm"),
            (|r| r.time_signature = Some("5".into()), "time_signature"),
            // Either would end the plan's line and start another field.
            (|r| r.key_scale = Some("C\nbpm: 9".into()), "key_scale"),
            (|r| r.key_scale = Some("C # x".into()), "key_scale"),
            (|r| r.language = Some("en: x".into()), "language"),
            (|r| r.language = Some(String::new()), "language"),
            (|r| r.caption = "  ".into(), "description"),
            (|r| r.lyrics = "la ".repeat(2000), "4096 characters"),
            (|r| r.duration_seconds = Some(601.0), "600"),
        ];
        for (i, (edit, names)) in cases.iter().enumerate() {
            let mut request = flash_base();
            edit(&mut request);
            let error = validate_request(ACE_FLASH_FAMILY, &request, &[]).unwrap_err();
            assert!(error.contains(names), "case {i}: {error}");
        }
        let error = validate_request(ACE_FLASH_FAMILY, &flash_base(), &[0.0; 100]).unwrap_err();
        assert!(error.contains("PCM"), "{error}");
        // The schedule it runs anyway is not a setting it ignores.
        let fixed = AudioRequest {
            steps: Some(crate::ace_flash_song::STEPS),
            ..flash_base()
        };
        assert_eq!(validate_request(ACE_FLASH_FAMILY, &fixed, &[]), Ok(()));
    }

    #[test]
    fn ace_step_settings_are_refused_by_every_other_family() {
        let speech = AudioRequest {
            task: AudioTask::TextToSpeech,
            text: "Hello.".into(),
            speed: 1.0,
            ..AudioRequest::default()
        };
        let clone = AudioRequest {
            consent: true,
            reference_sample_rate: Some(24_000),
            ..speech.clone()
        };
        let transcribe = AudioRequest::default();
        let music3 = AudioRequest {
            steps: Some(30),
            ..ace_base()
        };
        let none: &[f32] = &[];
        let reference = vec![0.0f32; 48_000];
        let heard = vec![0.0f32; 1_600];
        let cases = [
            (MUSIC3_FAMILY, &music3, none),
            (MEGATTS3_FAMILY, &clone, reference.as_slice()),
            (FISH_DRAMA3_FAMILY, &speech, none),
            (OMNIVOICE_FAMILY, &speech, none),
            ("kokoro", &speech, none),
            ("whisper", &transcribe, heard.as_slice()),
            ("qwen3_asr", &transcribe, heard.as_slice()),
            (crate::fluid_speech::FAMILY, &transcribe, heard.as_slice()),
        ];
        for (family, base, samples) in cases {
            // The base must be accepted, so a refusal below is the setting's.
            assert_eq!(validate_request(family, base, samples), Ok(()), "{family}");
            for (name, request) in ace_settings(base) {
                let err = validate_request(family, &request, samples)
                    .expect_err(&format!("{family} took {name}"));
                assert!(err.contains("ACE-Step"), "{family} {name}: {err}");
            }
        }
        for (name, request) in ace_settings(&ace_base()) {
            let guided = name.starts_with("guidance");
            let planner = name == "plan_with_lm";
            assert_eq!(
                validate(ACE_STEP15_FAMILY, guided, planner, &request, &[]),
                Ok(()),
                "{name}"
            );
        }
    }

    /// The model reads 256 caption tokens; the byte limit only bounds the
    /// work done before that cut.
    #[test]
    fn ace_step_caption_size_is_limited() {
        let mut r = ace_base();
        r.caption = "a".repeat(32_768);
        assert!(ace_step15_request(&r, &[], false).is_ok());
        r.caption.push('a');
        let err = ace_step15_request(&r, &[], false).unwrap_err();
        assert!(err.contains("caption must be at most 32768 bytes"), "{err}");
    }

    /// `lora_strength` is upstream's 0 through 1, reaches the runner
    /// request, and needs a session holding a LoRA.
    #[test]
    fn ace_step_lora_strength_range_and_pass_through() {
        for ok in [0.0, 0.35, 1.0] {
            let mut r = ace_base();
            r.lora_strength = Some(ok);
            assert_eq!(
                ace_step15_request(&r, &[], false).unwrap().lora_strength,
                Some(ok)
            );
        }
        assert_eq!(
            ace_step15_request(&ace_base(), &[], false)
                .unwrap()
                .lora_strength,
            None
        );
        for bad in [-0.01, 1.01, f64::NAN, f64::INFINITY] {
            let mut r = ace_base();
            r.lora_strength = Some(bad);
            let err = ace_step15_request(&r, &[], false).unwrap_err();
            assert!(
                err.contains("lora_strength must be 0 through 1"),
                "{bad}: {err}"
            );
        }
        let r: AudioRequest =
            serde_json::from_str(r#"{"task":"music","lora_strength":0.5}"#).unwrap();
        assert_eq!(r.lora_strength, Some(0.5));
    }

    /// `plan_with_lm` needs a session holding the planner and a text2music
    /// request; false is the same as unset anywhere on ACE-Step.
    #[test]
    fn ace_step_plan_with_lm_needs_the_planner_and_no_source() {
        let mut planned = ace_base();
        planned.plan_with_lm = Some(true);
        for guided in [false, true] {
            assert_eq!(
                validate(ACE_STEP15_FAMILY, guided, false, &planned, &[]),
                Err(PLAN_NEEDS_PLANNER.into())
            );
            assert_eq!(
                validate(ACE_STEP15_FAMILY, guided, true, &planned, &[]),
                Ok(())
            );
        }
        assert!(
            ace_step15_request(&planned, &[], false)
                .unwrap()
                .plan_with_lm
        );
        let mut off = ace_base();
        off.plan_with_lm = Some(false);
        assert_eq!(validate(ACE_STEP15_FAMILY, false, false, &off, &[]), Ok(()));
        assert!(!ace_step15_request(&off, &[], false).unwrap().plan_with_lm);
        assert!(
            !ace_step15_request(&ace_base(), &[], false)
                .unwrap()
                .plan_with_lm
        );
        // A restyle follows its source, so it cannot plan.
        let pcm = vec![0.25f32; 48_000];
        let mut restyle: AudioRequest = serde_json::from_str(
            r#"{"task":"music","input_sample_rate":8000,"input_channels":1,"plan_with_lm":true}"#,
        )
        .unwrap();
        assert_eq!(restyle.plan_with_lm, Some(true));
        let err = validate(ACE_STEP15_FAMILY, false, true, &restyle, &pcm).unwrap_err();
        assert!(err.contains("plan_with_lm is for text2music"), "{err}");
        restyle.plan_with_lm = None;
        assert_eq!(
            validate(ACE_STEP15_FAMILY, false, true, &restyle, &pcm),
            Ok(())
        );
    }

    /// Turbo keeps its fixed 8 steps and trained shifts and refuses guidance;
    /// an SFT or base session takes free steps, any shift from 1 to 5 and
    /// guidance (upstream's 7 over the whole schedule when unset), and turns
    /// DCW off unless asked.
    #[test]
    fn ace_step_guided_sessions_take_steps_shift_and_guidance() {
        let request = |set: &dyn Fn(&mut AudioRequest)| {
            let mut r = ace_base();
            set(&mut r);
            r
        };
        let turbo = |set: &dyn Fn(&mut AudioRequest)| {
            validate(ACE_STEP15_FAMILY, false, false, &request(set), &[])
        };
        let guided = |set: &dyn Fn(&mut AudioRequest)| {
            validate(ACE_STEP15_FAMILY, true, false, &request(set), &[])
        };
        let refused = |got: Result<(), String>, field: &str| {
            let err = got.unwrap_err();
            assert!(err.contains(field), "{field}: {err}");
        };
        assert_eq!(turbo(&|r| r.steps = Some(8)), Ok(()));
        refused(turbo(&|r| r.steps = Some(50)), "8-step");
        refused(turbo(&|r| r.shift = Some(2.5)), "shift");
        for set in [
            &(|r: &mut AudioRequest| r.guidance_scale = Some(7.0)) as &dyn Fn(&mut AudioRequest),
            &|r| r.guidance_interval_start = Some(0.0),
            &|r| r.guidance_interval_end = Some(1.0),
        ] {
            refused(turbo(set), "turbo");
        }

        for steps in [1, 50, 200] {
            assert_eq!(guided(&|r| r.steps = Some(steps)), Ok(()), "{steps}");
        }
        for steps in [0, 201] {
            refused(guided(&|r| r.steps = Some(steps)), "steps");
        }
        for shift in [1.0, 2.5, 5.0] {
            assert_eq!(guided(&|r| r.shift = Some(shift)), Ok(()), "{shift}");
        }
        for shift in [0.5, 5.5, f32::NAN] {
            refused(guided(&|r| r.shift = Some(shift)), "shift");
        }
        for scale in [0.5, 15.5, f32::NAN] {
            refused(guided(&|r| r.guidance_scale = Some(scale)), "guidance");
        }
        refused(
            guided(&|r| {
                r.guidance_interval_start = Some(0.8);
                r.guidance_interval_end = Some(0.2);
            }),
            "interval",
        );
        refused(guided(&|r| r.guidance_interval_end = Some(1.5)), "interval");

        let base = ace_base();
        let unset = ace_step15_request(&base, &[], true).unwrap();
        assert_eq!(unset.steps, None);
        assert_eq!(unset.guidance, Some(crate::ace_step15::Guidance::default()));
        assert!(!unset.dcw);
        let set = request(&|r| {
            r.steps = Some(50);
            r.shift = Some(2.5);
            r.dcw = Some(true);
            r.guidance_scale = Some(5.5);
            r.guidance_interval_start = Some(0.2);
            r.guidance_interval_end = Some(0.85);
        });
        let got = ace_step15_request(&set, &[], true).unwrap();
        assert_eq!((got.steps, got.shift, got.dcw), (Some(50), 2.5, true));
        assert_eq!(
            got.guidance,
            Some(crate::ace_step15::Guidance {
                scale: 5.5,
                start: 0.2,
                end: 0.85
            })
        );
        let plain = ace_step15_request(&base, &[], false).unwrap();
        assert_eq!((plain.steps, plain.guidance, plain.dcw), (None, None, true));
    }

    #[test]
    fn ace_step_setting_ranges() {
        let check = |set: &dyn Fn(&mut AudioRequest)| {
            let mut r = ace_base();
            set(&mut r);
            validate_request(ACE_STEP15_FAMILY, &r, &[])
        };
        let refused = |set: &dyn Fn(&mut AudioRequest), field: &str| {
            let err = check(set).unwrap_err();
            assert!(err.contains(field), "{field}: {err}");
        };
        for bpm in [30, 300] {
            assert_eq!(check(&|r| r.bpm = Some(bpm)), Ok(()), "{bpm}");
        }
        for bpm in [0, 29, 301] {
            refused(&|r| r.bpm = Some(bpm), "bpm");
        }
        for shift in [1.0, 2.0, 3.0] {
            assert_eq!(check(&|r| r.shift = Some(shift)), Ok(()), "{shift}");
        }
        for shift in [0.0, 2.5, 4.0, f32::NAN] {
            refused(&|r| r.shift = Some(shift), "shift");
        }
        for ts in ["2", "3", "4", "6"] {
            assert_eq!(
                check(&|r| r.time_signature = Some(ts.into())),
                Ok(()),
                "{ts}"
            );
        }
        for ts in ["", "5", "4/4", " 4"] {
            refused(&|r| r.time_signature = Some(ts.into()), "time_signature");
        }
        let longest = "k".repeat(32);
        assert_eq!(check(&|r| r.key_scale = Some(longest.clone())), Ok(()));
        let over = "k".repeat(33);
        for key in ["", "   ", "C major\n", "C\u{7}", over.as_str()] {
            refused(&|r| r.key_scale = Some(key.into()), "key_scale");
        }
        for strength in [0.0, 0.5, 1.0] {
            let set = |r: &mut AudioRequest| {
                r.variation_seed = Some(9);
                r.variation_strength = Some(strength);
            };
            assert_eq!(check(&set), Ok(()), "{strength}");
        }
        for strength in [-0.01, 1.01, f32::NAN] {
            refused(
                &|r| {
                    r.variation_seed = Some(9);
                    r.variation_strength = Some(strength);
                },
                "variation_strength",
            );
        }
        refused(&|r| r.variation_seed = Some(9), "together");
        refused(&|r| r.variation_strength = Some(0.5), "together");
    }

    #[test]
    fn ace_step_settings_default_to_the_turbo_recipe_and_carry_when_set() {
        let unset = ace_base();
        let got = ace_step15_request(&unset, &[], false).unwrap();
        assert_eq!(
            (got.bpm, got.key_scale, got.time_signature, got.shift),
            (None, "", "", 3.0)
        );
        assert!(got.dcw);
        // The wire spelling, with the whole-number shift a Swift host sends.
        let set: AudioRequest = serde_json::from_str(
            r#"{"task":"music","duration_seconds":10,"bpm":96,"key_scale":"F# minor",
                "time_signature":"6","shift":1,"dcw":false}"#,
        )
        .unwrap();
        let got = ace_step15_request(&set, &[], false).unwrap();
        assert_eq!(
            (got.bpm, got.key_scale, got.time_signature, got.shift),
            (Some(96), "F# minor", "6", 1.0)
        );
        assert!(!got.dcw);
        assert!(got.variation.is_none());
        let varied: AudioRequest = serde_json::from_str(
            r#"{"task":"music","duration_seconds":10,"seed":3,"variation_seed":8,
                "variation_strength":0.2}"#,
        )
        .unwrap();
        let got = ace_step15_request(&varied, &[], false).unwrap();
        assert_eq!(
            got.variation,
            Some(crate::ace_step15::Variation {
                seed: 8,
                strength: 0.2
            })
        );
        assert_eq!(got.seed, 3);
    }

    #[test]
    fn ace_step_restyle_maps_the_pcm_and_the_strengths() {
        // 6 s of mono 8 kHz: 288,000 frames at 48 kHz, above the minimum.
        let pcm = vec![0.25f32; 48_000];
        // The wire spelling. duration_seconds is absent, so the container
        // default fills in 10; a restyle must not read it.
        let plain: AudioRequest =
            serde_json::from_str(r#"{"task":"music","input_sample_rate":8000,"input_channels":1}"#)
                .unwrap();
        assert_eq!(plain.duration_seconds, Some(10.0));
        let got = ace_step15_request(&plain, &pcm, false).unwrap();
        assert_eq!(got.duration_seconds, 0.0);
        let source = got.source.unwrap();
        assert_eq!(
            (source.pcm.len(), source.sample_rate, source.channels),
            (48_000, 8_000, 1)
        );
        assert_eq!((source.cover_strength, source.noise_strength), (0.5, 0.0));
        assert!(source.vae_noise.is_none());

        let set: AudioRequest = serde_json::from_str(
            r#"{"task":"music","input_sample_rate":8000,"input_channels":1,
                "cover_strength":1,"cover_noise_strength":0.25,"duration_seconds":null}"#,
        )
        .unwrap();
        let source = ace_step15_request(&set, &pcm, false)
            .unwrap()
            .source
            .unwrap();
        assert_eq!((source.cover_strength, source.noise_strength), (1.0, 0.25));

        // Without PCM it is text2music, with no source.
        let text = AudioRequest {
            task: AudioTask::Music,
            // `Default` carries Music 3's 30 steps.
            steps: None,
            ..AudioRequest::default()
        };
        assert!(ace_step15_request(&text, &[], false)
            .unwrap()
            .source
            .is_none());
    }

    #[test]
    fn ace_step_repaint_maps_the_region_and_checks_it() {
        // 6 s of mono 8 kHz.
        let pcm = vec![0.25f32; 48_000];
        let parse = |json: &str| -> AudioRequest {
            serde_json::from_str(&format!(
                r#"{{"task":"music","input_sample_rate":8000,"input_channels":1,{json}}}"#
            ))
            .unwrap()
        };
        let section = parse(r#""repaint_start_seconds":1.5,"repaint_end_seconds":4"#);
        let got = ace_step15_request(&section, &pcm, false).unwrap();
        assert_eq!(
            got.repaint,
            Some(crate::ace_step15::Repaint {
                start_seconds: 1.5,
                end_seconds: 4.0,
                strength: 0.5
            })
        );
        let source = got.source.unwrap();
        assert_eq!((source.cover_strength, source.noise_strength), (1.0, 0.0));
        // An extend from the end, with a strength.
        let extend =
            parse(r#""repaint_start_seconds":6,"repaint_end_seconds":20,"repaint_strength":0.3"#);
        let got = ace_step15_request(&extend, &pcm, false).unwrap();
        assert_eq!(
            got.repaint.map(|p| (p.end_seconds, p.strength)),
            Some((20.0, 0.3))
        );
        // A restyle has no repaint.
        assert!(
            ace_step15_request(&parse(r#""cover_strength":1"#), &pcm, false)
                .unwrap()
                .repaint
                .is_none()
        );
        for (needle, json) in [
            ("together", r#""repaint_start_seconds":1"#),
            ("together", r#""repaint_end_seconds":2"#),
            ("together", r#""repaint_strength":0.5"#),
            (
                "past",
                r#""repaint_start_seconds":6.5,"repaint_end_seconds":8"#,
            ),
            (
                "after",
                r#""repaint_start_seconds":3,"repaint_end_seconds":3"#,
            ),
            (
                "0 or later",
                r#""repaint_start_seconds":-1,"repaint_end_seconds":3"#,
            ),
            (
                "600",
                r#""repaint_start_seconds":1,"repaint_end_seconds":601"#,
            ),
            (
                "strength",
                r#""repaint_start_seconds":1,"repaint_end_seconds":2,"repaint_strength":1.5"#,
            ),
            (
                "cover_strength",
                r#""repaint_start_seconds":1,"repaint_end_seconds":2,"cover_strength":1"#,
            ),
            (
                "cover_strength",
                r#""repaint_start_seconds":1,"repaint_end_seconds":2,"cover_noise_strength":0"#,
            ),
        ] {
            let err = validate_request(ACE_STEP15_FAMILY, &parse(json), &pcm).unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
        }
        // Without the source song there is nothing to repaint.
        let err = validate_request(
            ACE_STEP15_FAMILY,
            &parse(r#""repaint_start_seconds":1,"repaint_end_seconds":2"#),
            &[],
        )
        .unwrap_err();
        assert!(err.contains("PCM"), "{err}");
        // Every other family refuses the repaint settings.
        let mut music3 = ace_base();
        music3.steps = Some(30);
        music3.repaint_start_seconds = Some(1.0);
        let err = validate_request(MUSIC3_FAMILY, &music3, &[]).unwrap_err();
        assert!(err.contains("ACE-Step"), "{err}");
    }

    #[test]
    fn ace_step_restyle_inputs_are_checked() {
        let base = AudioRequest {
            task: AudioTask::Music,
            input_sample_rate: Some(8_000),
            input_channels: Some(1),
            steps: None,
            ..AudioRequest::default()
        };
        let pcm = vec![0.25f32; 48_000];
        let check = |r: &AudioRequest, pcm: &[f32]| validate_request(ACE_STEP15_FAMILY, r, pcm);
        assert_eq!(check(&base, &pcm), Ok(()));
        let with = |mutate: &dyn Fn(&mut AudioRequest)| {
            let mut r = base.clone();
            mutate(&mut r);
            r
        };
        for (needle, r) in [
            ("input_sample_rate", with(&|r| r.input_sample_rate = None)),
            ("input_channels", with(&|r| r.input_channels = None)),
            ("channels", with(&|r| r.input_channels = Some(0))),
            ("channels", with(&|r| r.input_channels = Some(9))),
            ("rate", with(&|r| r.input_sample_rate = Some(7_999))),
            ("rate", with(&|r| r.input_sample_rate = Some(192_001))),
            // 48,000 values at 48 kHz is one second.
            ("5.12", with(&|r| r.input_sample_rate = Some(48_000))),
            ("cover_strength", with(&|r| r.cover_strength = Some(1.01))),
            ("cover_strength", with(&|r| r.cover_strength = Some(-0.01))),
            (
                "cover_strength",
                with(&|r| r.cover_strength = Some(f32::NAN)),
            ),
            (
                "cover_noise_strength",
                with(&|r| r.cover_noise_strength = Some(1.5)),
            ),
            (
                "cover_noise_strength",
                with(&|r| r.cover_noise_strength = Some(-1.0)),
            ),
            ("steps", with(&|r| r.steps = Some(30))),
        ] {
            let err = check(&r, &pcm).unwrap_err();
            assert!(err.contains(needle), "{needle}: {err}");
        }
        // 301 s at 8 kHz is past the 300 s limit.
        let long = vec![0.0f32; 301 * 8_000];
        assert!(check(&base, &long).unwrap_err().contains("300"));
        let mut bad = pcm.clone();
        bad[17] = f32::INFINITY;
        assert!(check(&base, &bad).unwrap_err().contains("finite"));
        // Not whole stereo frames.
        let stereo = with(&|r| r.input_channels = Some(2));
        assert!(check(&stereo, &pcm[..47_999]).is_err());
        // The restyle settings without a source would be ignored.
        for r in [
            with(&|r| r.cover_strength = Some(0.5)),
            with(&|r| r.cover_noise_strength = Some(0.0)),
        ] {
            assert!(check(&r, &[]).unwrap_err().contains("PCM"));
        }
    }

    /// Only ACE-Step takes the restyle settings, and only it takes PCM for
    /// a music job.
    #[test]
    fn other_families_refuse_the_restyle_settings_and_music_pcm() {
        let music = AudioRequest {
            task: AudioTask::Music,
            caption: "upbeat synth pop".into(),
            lyrics: "[verse]\nla la la".into(),
            input_sample_rate: Some(48_000),
            input_channels: Some(2),
            ..AudioRequest::default()
        };
        assert_eq!(validate_request(MUSIC3_FAMILY, &music, &[]), Ok(()));
        let err = validate_request(MUSIC3_FAMILY, &music, &[0.0; 8]).unwrap_err();
        assert!(err.contains("PCM"), "{err}");
        for (family, task) in [
            (MUSIC3_FAMILY, AudioTask::Music),
            (MEGATTS3_FAMILY, AudioTask::TextToSpeech),
            (FISH_DRAMA3_FAMILY, AudioTask::TextToSpeech),
            (OMNIVOICE_FAMILY, AudioTask::TextToSpeech),
            ("kokoro", AudioTask::TextToSpeech),
            ("whisper", AudioTask::SpeechToText),
            (crate::coreml::diarization::FAMILY, AudioTask::Diarization),
            (MOSSFORMER2_SE_FAMILY, AudioTask::Enhancement),
            (MEL_ROFORMER_FAMILY, AudioTask::Separation),
        ] {
            for set in [
                |r: &mut AudioRequest| r.cover_strength = Some(0.5),
                |r: &mut AudioRequest| r.cover_noise_strength = Some(0.5),
            ] {
                let mut r = AudioRequest {
                    task,
                    ..music.clone()
                };
                set(&mut r);
                let err = validate_request(family, &r, &[0.0; 8]).unwrap_err();
                assert!(err.contains("ACE-Step settings"), "{family}: {err}");
            }
        }
    }

    #[test]
    fn ace_step_stages_keep_their_wire_names() {
        use audio::music::ace_step15::Stage;
        let wire = |s| {
            let p = ace_step15_progress(s);
            (p.stage, p.completed, p.total)
        };
        assert_eq!(
            wire(Stage::Source { index: 1, total: 4 }),
            ("source".into(), 1, Some(4))
        );
        assert_eq!(wire(Stage::Text), ("text".into(), 0, None));
        assert_eq!(
            wire(Stage::Plan {
                index: 7,
                total: 150
            }),
            ("plan".into(), 7, Some(150))
        );
        assert_eq!(wire(Stage::Condition), ("condition".into(), 0, None));
        assert_eq!(
            wire(Stage::Step { index: 2, total: 5 }),
            ("dit_step".into(), 2, Some(5))
        );
        assert_eq!(wire(Stage::Decode), ("decode".into(), 0, None));
    }

    #[test]
    fn ace_step_songs_past_the_shared_output_limit_are_delivered() {
        // The longest admitted request, in stereo at the model's rate.
        assert_eq!(ACE_STEP15_MAX_OUTPUT_SAMPLES, 600 * 48_000 * 2);
        let mut song = crate::ace_step15::Rendered {
            interleaved: vec![0.0; MAX_OUTPUT_SAMPLES + 2],
            sample_rate: 48_000,
            caption_truncated: true,
            lyrics_truncated: false,
        };
        let (tx, rx) = mpsc::sync_channel(2);
        // The event channel is bounded, so drain it as the session does.
        let drain = std::thread::spawn(move || {
            rx.iter()
                .map(|e| match e {
                    AudioEvent::Pcm(chunk) => chunk.len(),
                    AudioEvent::Progress(_) => 0,
                })
                .sum::<usize>()
        });
        let cancel = AudioCancel::default();
        let err = emit_pcm(&song.interleaved, &cancel, &tx, &mut 0).unwrap_err();
        assert!(err.contains(&MAX_OUTPUT_SAMPLES.to_string()), "{err}");

        let blank: AudioResult = serde_json::from_str(
            r#"{"transcript":null,"pcm_format":null,"sample_count":0,"seed":null}"#,
        )
        .unwrap();
        assert!(!blank.caption_truncated && !blank.lyrics_truncated);
        let mut result = blank.clone();
        deliver_ace_step15(&song, 9, &cancel, &tx, &mut result).unwrap();
        assert_eq!(result.sample_count, MAX_OUTPUT_SAMPLES + 2);
        assert_eq!(result.seed, Some(9));
        assert!(result.caption_truncated && !result.lyrics_truncated);

        song.interleaved = vec![0.0; 2];
        (song.caption_truncated, song.lyrics_truncated) = (false, true);
        let mut result = blank;
        deliver_ace_step15(&song, 9, &cancel, &tx, &mut result).unwrap();
        assert!(!result.caption_truncated && result.lyrics_truncated);
        drop(tx);
        // The refused call sent nothing.
        assert_eq!(drain.join().unwrap(), MAX_OUTPUT_SAMPLES + 4);
    }
}
