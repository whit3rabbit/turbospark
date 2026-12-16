#![cfg(target_os = "macos")]
//! ACE-Step 1.5 through the native audio session: request validation by
//! default, and an ignored real session (TURBOSPARK_ACE_STEP15_ROOT, with
//! `silence_latent.safetensors` converted) that renders a song end to end
//! and checks the admission estimate against the measured footprint.

use std::path::PathBuf;

use turbospark_runtime::native_audio::{
    validate_request, AudioCancel, AudioEvent, AudioRequest, AudioSession, AudioTask,
    ACE_STEP15_FAMILY, MUSIC3_FAMILY,
};

fn ace() -> AudioRequest {
    AudioRequest {
        task: AudioTask::Music,
        caption: "orchestral strings, solo cello, slow and warm, classical".into(),
        lyrics: "[Instrumental]".into(),
        duration_seconds: Some(10.0),
        steps: None,
        seed: Some(7),
        ..AudioRequest::default()
    }
}

#[test]
fn ace_requests_validate_and_refuse_foreign_settings() {
    assert_eq!(validate_request(ACE_STEP15_FAMILY, &ace(), &[]), Ok(()));
    let ok_steps = AudioRequest {
        steps: Some(8),
        language: Some("zh".into()),
        ..ace()
    };
    assert_eq!(validate_request(ACE_STEP15_FAMILY, &ok_steps, &[]), Ok(()));
    let refused = [
        // PCM is a restyle source, which needs its rate and layout.
        ("pcm without a rate", ace(), vec![0.0f32; 4]),
        (
            "strength without a source",
            AudioRequest {
                cover_strength: Some(0.5),
                ..ace()
            },
            vec![],
        ),
        (
            "steps",
            AudioRequest {
                steps: Some(30),
                ..ace()
            },
            vec![],
        ),
        (
            "context",
            AudioRequest {
                context_size: Some(512),
                ..ace()
            },
            vec![],
        ),
        (
            "max_frames",
            AudioRequest {
                max_frames: Some(250),
                ..ace()
            },
            vec![],
        ),
        (
            "no duration",
            AudioRequest {
                duration_seconds: None,
                ..ace()
            },
            vec![],
        ),
        (
            "zero duration",
            AudioRequest {
                duration_seconds: Some(0.0),
                ..ace()
            },
            vec![],
        ),
        (
            "long",
            AudioRequest {
                duration_seconds: Some(600.5),
                ..ace()
            },
            vec![],
        ),
        (
            "nan",
            AudioRequest {
                duration_seconds: Some(f64::NAN),
                ..ace()
            },
            vec![],
        ),
        (
            "language",
            AudioRequest {
                language: Some("en us".into()),
                ..ace()
            },
            vec![],
        ),
        (
            "temperature",
            AudioRequest {
                temperature: Some(0.7),
                ..ace()
            },
            vec![],
        ),
    ];
    for (name, r, pcm) in refused {
        assert!(
            validate_request(ACE_STEP15_FAMILY, &r, &pcm).is_err(),
            "{name}: should be refused"
        );
    }
    // A restyle: 6 s of stereo, and no duration.
    let restyle = AudioRequest {
        input_sample_rate: Some(48_000),
        input_channels: Some(2),
        duration_seconds: None,
        ..ace()
    };
    let song = vec![0.1f32; 2 * 6 * 48_000];
    assert_eq!(validate_request(ACE_STEP15_FAMILY, &restyle, &song), Ok(()));
    assert!(validate_request(MUSIC3_FAMILY, &restyle, &song).is_err());
    // Music 3 keeps its own rules: steps 30 and a context size are fine.
    let music3 = AudioRequest {
        steps: Some(30),
        context_size: Some(2048),
        ..ace()
    };
    assert_eq!(validate_request(MUSIC3_FAMILY, &music3, &[]), Ok(()));
}

#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT; loads the real checkpoint on Metal"]
fn real_session_renders_a_song() {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let before = gpu::process_footprint().unwrap();
    let session = AudioSession::open(root.clone(), AudioTask::Music, false).unwrap();
    let opened = gpu::process_footprint().unwrap();
    assert_eq!(session.family(), ACE_STEP15_FAMILY);
    let estimate =
        turbospark_runtime::ace_step15::open_bytes(&root, None, None, None, None).unwrap();
    let mut stages = Vec::new();
    let mut pcm = 0usize;
    let mut rendered = Vec::new();
    let result = session
        .execute(
            ace(),
            Vec::new(),
            AudioCancel::default(),
            |event| match event {
                AudioEvent::Progress(p) => stages.push((p.stage, p.completed, p.total)),
                AudioEvent::Pcm(chunk) => {
                    pcm += chunk.len();
                    rendered.extend(chunk);
                }
            },
        )
        .unwrap();
    let peak = gpu::process_footprint().unwrap();
    let format = result.pcm_format.unwrap();
    eprintln!(
        "session: open footprint {:.2} GiB (estimate {:.2} GiB), after one 10 s song {:.2} GiB, \
         stages {}",
        (opened - before) as f64 / (1u64 << 30) as f64,
        estimate as f64 / (1u64 << 30) as f64,
        (peak - before) as f64 / (1u64 << 30) as f64,
        stages.len()
    );
    assert_eq!(
        (format.sample_rate, format.channels, format.interleaved),
        (48_000, 2, true)
    );
    assert_eq!(pcm, 2 * 480_000);
    assert_eq!(result.sample_count, pcm);
    assert_eq!(result.seed, Some(7));
    // The session announces `running`, then the pipeline's own stages.
    let mut want = vec![
        ("running".to_string(), 0, None),
        ("text".to_string(), 0, None),
        ("condition".to_string(), 0, None),
    ];
    want.extend((0..8).map(|i| ("dit_step".to_string(), i, Some(8))));
    want.push(("decode".to_string(), 0, None));
    assert_eq!(stages, want);
    // A restyle on the same session: 6 s of that song as the source.
    let source = rendered[..2 * 6 * 48_000].to_vec();
    let mut restyle_stages = Vec::new();
    let mut restyle_pcm = 0usize;
    let request = AudioRequest {
        input_sample_rate: Some(48_000),
        input_channels: Some(2),
        cover_noise_strength: Some(0.2),
        ..ace()
    };
    let restyled = session
        .execute(
            request,
            source,
            AudioCancel::default(),
            |event| match event {
                AudioEvent::Progress(p) => restyle_stages.push((p.stage, p.completed, p.total)),
                AudioEvent::Pcm(chunk) => restyle_pcm += chunk.len(),
            },
        )
        .unwrap();
    // 6 s is 150 latent frames; duration_seconds (10) is ignored. Noise
    // strength 0.2 enters at the fourth of the eight timesteps.
    assert_eq!(restyle_pcm, 2 * 150 * 1920);
    assert_eq!(restyled.sample_count, restyle_pcm);
    let mut want = vec![
        ("running".to_string(), 0, None),
        ("source".to_string(), 0, Some(1)),
        ("text".to_string(), 0, None),
        ("condition".to_string(), 0, None),
    ];
    want.extend((0..5).map(|i| ("dit_step".to_string(), i, Some(5))));
    want.push(("decode".to_string(), 0, None));
    assert_eq!(restyle_stages, want);
    // The estimate must not undercount what opening actually costs.
    assert!(
        estimate >= opened - before,
        "admission estimate {estimate} below the measured open footprint {}",
        opened - before
    );
}

/// The SFT DiT through the session (TURBOSPARK_ACE_STEP15_DIT_DIR): a free
/// step count and guidance reach it, the turbo-only checks follow the loaded
/// DiT, and the admission estimate counts the replacing DiT.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_DIT_DIR; Metal"]
fn real_guided_session_takes_steps_and_guidance() {
    use turbospark_runtime::native_audio::AceStepParts;
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let dit = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_DIT_DIR").unwrap());
    let before = gpu::process_footprint().unwrap();
    let session = AudioSession::open_with_parts(
        root.clone(),
        AudioTask::Music,
        false,
        false,
        AceStepParts {
            dit: Some(dit.clone()),
            ..AceStepParts::default()
        },
    )
    .unwrap();
    let opened = gpu::process_footprint().unwrap();
    let estimate =
        turbospark_runtime::ace_step15::open_bytes(&root, None, Some(&dit), None, None).unwrap();
    assert_eq!(session.family(), ACE_STEP15_FAMILY);
    let run = |request: AudioRequest| {
        let mut steps = Vec::new();
        let result = session.execute(request, Vec::new(), AudioCancel::default(), |event| {
            if let AudioEvent::Progress(p) = event {
                if p.stage == "dit_step" {
                    steps.push((p.completed, p.total));
                }
            }
        });
        (result, steps)
    };
    let (result, steps) = run(AudioRequest {
        steps: Some(3),
        guidance_scale: Some(5.0),
        guidance_interval_start: Some(0.2),
        guidance_interval_end: Some(0.9),
        duration_seconds: Some(6.0),
        ..ace()
    });
    let result = result.unwrap();
    assert_eq!(steps, vec![(0, Some(3)), (1, Some(3)), (2, Some(3))]);
    assert_eq!(result.sample_count, 2 * 150 * 1920);
    // A turbo-only limit no longer applies, and a guided limit does.
    let (refused, _) = run(AudioRequest {
        steps: Some(201),
        ..ace()
    });
    assert!(refused.unwrap_err().contains("steps"));
    eprintln!(
        "guided session: open footprint {:.2} GiB (estimate {:.2} GiB)",
        (opened - before) as f64 / (1u64 << 30) as f64,
        estimate as f64 / (1u64 << 30) as f64
    );
    assert!(
        estimate >= opened - before,
        "admission estimate {estimate} below the measured open footprint {}",
        opened - before
    );
}

/// The XL turbo DiT through the session (TURBOSPARK_ACE_STEP15_XL_TURBO_DIR):
/// it comes as a replacing DiT like SFT, but its config is turbo, so the
/// session keeps turbo's fixed 8 steps and refuses guidance. The admission
/// estimate counts its f32 shards as the bf16 they load as.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_XL_TURBO_DIR; Metal"]
fn real_xl_turbo_session_keeps_turbo_limits() {
    use turbospark_runtime::native_audio::AceStepParts;
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let dit = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_XL_TURBO_DIR").unwrap());
    let before = gpu::process_footprint().unwrap();
    let session = AudioSession::open_with_parts(
        root.clone(),
        AudioTask::Music,
        false,
        false,
        AceStepParts {
            dit: Some(dit.clone()),
            ..AceStepParts::default()
        },
    )
    .unwrap();
    let opened = gpu::process_footprint().unwrap();
    let estimate =
        turbospark_runtime::ace_step15::open_bytes(&root, None, Some(&dit), None, None).unwrap();
    let run = |request: AudioRequest| {
        let mut steps = Vec::new();
        let result = session.execute(request, Vec::new(), AudioCancel::default(), |event| {
            if let AudioEvent::Progress(p) = event {
                if p.stage == "dit_step" {
                    steps.push(p.completed);
                }
            }
        });
        (result, steps)
    };
    for refused in [
        AudioRequest {
            steps: Some(3),
            ..ace()
        },
        AudioRequest {
            guidance_scale: Some(5.0),
            ..ace()
        },
    ] {
        assert!(run(refused).0.is_err());
    }
    let (result, steps) = run(AudioRequest {
        duration_seconds: Some(6.0),
        ..ace()
    });
    let result = result.unwrap();
    assert_eq!(steps, (0..8).collect::<Vec<_>>());
    assert_eq!(result.sample_count, 2 * 150 * 1920);
    eprintln!(
        "xl turbo session: open footprint {:.2} GiB (estimate {:.2} GiB)",
        (opened - before) as f64 / (1u64 << 30) as f64,
        estimate as f64 / (1u64 << 30) as f64
    );
    assert!(
        estimate >= opened - before,
        "admission estimate {estimate} below the measured open footprint {}",
        opened - before
    );
}

/// The planner through the session (TURBOSPARK_ACE_STEP15_LM): a
/// `plan_with_lm` request reports one `plan` stage per code (5 a second)
/// before the DiT's stages, renders the requested length, and the
/// admission estimate counts the planner. A planned run with the same
/// seed renders the same song; plain text2music still works on the
/// session.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_LM; Metal"]
fn real_planner_session_plans_then_renders() {
    use turbospark_runtime::native_audio::AceStepParts;
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let lm = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_LM").unwrap());
    let before = gpu::process_footprint().unwrap();
    let session = AudioSession::open_with_parts(
        root.clone(),
        AudioTask::Music,
        false,
        false,
        AceStepParts {
            planner: Some(lm.clone()),
            ..AceStepParts::default()
        },
    )
    .unwrap();
    let opened = gpu::process_footprint().unwrap();
    let estimate =
        turbospark_runtime::ace_step15::open_bytes(&root, None, None, Some(&lm), None).unwrap();
    let run = |request: AudioRequest| {
        let mut stages = Vec::new();
        let mut pcm = Vec::new();
        let started = std::time::Instant::now();
        let result = session
            .execute(
                request,
                Vec::new(),
                AudioCancel::default(),
                |event| match event {
                    AudioEvent::Progress(p) => stages.push((p.stage, p.completed, p.total)),
                    AudioEvent::Pcm(chunk) => pcm.extend(chunk),
                },
            )
            .unwrap();
        (result, stages, pcm, started.elapsed().as_secs_f64())
    };
    let planned = AudioRequest {
        bpm: Some(100),
        key_scale: Some("A minor".into()),
        time_signature: Some("4".into()),
        plan_with_lm: Some(true),
        ..ace()
    };
    let (result, stages, pcm, seconds) = run(planned.clone());
    let peak = gpu::process_footprint().unwrap();
    assert_eq!(result.sample_count, 2 * 480_000);
    assert_eq!(stages[0].0, "running");
    let plan: Vec<_> = stages.iter().filter(|s| s.0 == "plan").collect();
    assert_eq!(plan.len(), 50);
    assert_eq!(plan.last().unwrap(), &&("plan".to_string(), 50, Some(50)));
    // Planning comes before the DiT's own stages.
    assert_eq!(stages[1..51].iter().filter(|s| s.0 == "plan").count(), 50);
    assert_eq!(stages[51].0, "text");
    let (again, _, pcm_again, _) = run(planned);
    assert_eq!(again.sample_count, result.sample_count);
    assert_eq!(pcm_again, pcm, "same seed, same plan and song");
    let (plain, plain_stages, _, _) = run(ace());
    assert_eq!(plain.sample_count, 2 * 480_000);
    assert!(plain_stages.iter().all(|s| s.0 != "plan"));
    eprintln!(
        "planner session: open footprint {:.2} GiB (estimate {:.2} GiB), after a planned \
         10 s song {:.2} GiB; planned run {seconds:.1} s",
        (opened - before) as f64 / (1u64 << 30) as f64,
        estimate as f64 / (1u64 << 30) as f64,
        (peak - before) as f64 / (1u64 << 30) as f64,
    );
    assert!(
        estimate >= opened - before,
        "admission estimate {estimate} below the measured open footprint {}",
        opened - before
    );
}
