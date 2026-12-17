#![cfg(target_os = "macos")]
//! ACE-Step 1.5 on Metal: the condition encoder, DiT, turbo sampler and
//! FSQ cover path with projections resident on `gpu::Music3Device`
//! (bf16 weights, tiled float32 GEMM) and unmasked attention on the
//! device, checked against the same reference arrays as the CPU gates.
//!
//! The backend here is test-local on purpose: it is the seam the runtime
//! runner will own once the family is wired (crates/runtime/src is not
//! touched yet). Tiny fixtures run by default; the real checkpoint and
//! the timing run are ignored and need TURBOSPARK_ACE_STEP15_DIT and
//! TURBOSPARK_ACE_STEP15_DIT_REF (see the family README).

use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, Instant};

use audio::backend::{
    AttentionShape, ComputeBackend, ConvShape, DType, DeviceWeight, WeightData, WeightEncoding,
};
use audio::music::ace_step15::{
    cover_hints, cover_switch_step, sample_turbo, turbo_schedule, AceConfig, AceStep15,
    AudioDetokenizer, AudioTokenizer, ConditionEncoder, Conditioning, Dit, Guidance, Loader,
    OobleckConfig, OobleckVae, Repaint, Source, StepCondition, Text2Music,
};
use audio::SpeechError;
use gpu::{Music3DType, Music3Device, Music3Encoding, Music3Weight};
use model_io::safetensors::SafetensorsFile;

fn metal_error(e: gpu::GpuError) -> SpeechError {
    SpeechError::Unsupported {
        why: format!("ACE-Step Metal: {e}"),
    }
}

/// Dense 16- or 32-bit weights with F32 logical compute, and F32
/// non-causal attention. Everything else is refused, not approximated.
struct MetalBackend {
    device: Music3Device,
    prof: Rc<Prof>,
}
struct MetalWeight(Music3Weight, Rc<Prof>);

/// Wall time spent inside device calls, including upload and readback.
#[derive(Default)]
struct Prof {
    linear: Cell<Duration>,
    linears: Cell<usize>,
    attention: Cell<Duration>,
    attentions: Cell<usize>,
    conv: Cell<Duration>,
    convs: Cell<usize>,
}

impl Prof {
    fn add(&self, which: &Cell<Duration>, count: &Cell<usize>, started: Instant) {
        which.set(which.get() + started.elapsed());
        count.set(count.get() + 1);
    }
    fn reset(&self) {
        self.linear.set(Duration::ZERO);
        self.linears.set(0);
        self.attention.set(Duration::ZERO);
        self.attentions.set(0);
        self.conv.set(Duration::ZERO);
        self.convs.set(0);
    }
}

fn metal() -> MetalBackend {
    MetalBackend {
        device: Music3Device::new().expect("Metal device"),
        prof: Rc::default(),
    }
}

impl ComputeBackend for MetalBackend {
    fn load_weight(&self, data: WeightData<'_>) -> audio::Result<Rc<dyn DeviceWeight>> {
        let encoding = match data.encoding {
            WeightEncoding::Bf16 => Music3Encoding::Bf16,
            WeightEncoding::F16 => Music3Encoding::F16,
            WeightEncoding::F32 => Music3Encoding::F32,
            other => {
                return Err(SpeechError::Unsupported {
                    why: format!("ACE-Step Metal loads dense weights only, got {other:?}"),
                })
            }
        };
        if data.dtype != DType::F32 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step Metal computes in F32".into(),
            });
        }
        let w = self
            .device
            .load_weight(data.shape, data.bytes, encoding, &[], &[], &[])
            .map_err(metal_error)?;
        let w = if data.tiled_f32 { w.tiled_for_f32() } else { w };
        Ok(Rc::new(MetalWeight(w, self.prof.clone())))
    }

    fn attention(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        s: AttentionShape,
        d: DType,
    ) -> audio::Result<Vec<f32>> {
        if d != DType::F32 || s.causal || s.kv_time_major || s.offset != 0 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step attention is non-causal F32".into(),
            });
        }
        let started = Instant::now();
        let out = self
            .device
            .attention_typed(
                q,
                k,
                v,
                s.batch,
                s.queries,
                s.keys,
                s.heads,
                s.kv_heads,
                s.dim,
                false,
                false,
                0,
                Music3DType::F32,
            )
            .map_err(metal_error);
        self.prof
            .add(&self.prof.attention, &self.prof.attentions, started);
        out
    }
}

impl DeviceWeight for MetalWeight {
    fn linear(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        rows: usize,
        input: usize,
        output: usize,
        d: DType,
    ) -> audio::Result<Vec<f32>> {
        if d != DType::F32 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step linear is F32".into(),
            });
        }
        let started = Instant::now();
        let out = self
            .0
            .linear_typed(x, bias, rows, input, output, Music3DType::F32)
            .map_err(metal_error);
        self.1.add(&self.1.linear, &self.1.linears, started);
        out
    }
    fn embedding(&self, _ids: &[i32], _width: usize) -> audio::Result<Vec<f32>> {
        Err(SpeechError::Unsupported {
            why: "ACE-Step DiT has no device embeddings".into(),
        })
    }
    fn convolution(
        &self,
        x: &[f32],
        bias: Option<&[f32]>,
        s: ConvShape,
        d: DType,
    ) -> audio::Result<Vec<f32>> {
        if d != DType::F32 {
            return Err(SpeechError::Unsupported {
                why: "ACE-Step VAE convolution is F32".into(),
            });
        }
        let started = Instant::now();
        let out = self
            .0
            .convolution_f32_grouped(
                x,
                bias,
                s.input_channels,
                s.output_channels,
                s.kernel,
                s.stride,
                s.padding,
                s.dilation,
                s.transpose,
                1,
            )
            .map_err(metal_error);
        self.1.add(&self.1.conv, &self.1.convs, started);
        out
    }
}

fn read_npy(path: &Path) -> (Vec<usize>, Vec<u8>, String) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_len])
        .unwrap()
        .to_string();
    let start = header.find('(').unwrap() + 1;
    let end = header[start..].find(')').unwrap() + start;
    let shape = header[start..end]
        .split(',')
        .filter_map(|p| p.trim().parse::<usize>().ok())
        .collect();
    (shape, bytes[10 + header_len..].to_vec(), header)
}

fn f32s(dir: &Path, name: &str) -> (Vec<usize>, Vec<f32>) {
    let (shape, raw, header) = read_npy(&dir.join(format!("{name}.npy")));
    assert!(header.contains("'<f4'"), "{name}: not f32");
    let data = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    (shape, data)
}

fn i32s(dir: &Path, name: &str) -> Vec<i32> {
    let (_, raw, header) = read_npy(&dir.join(format!("{name}.npy")));
    assert!(header.contains("'<i4'"), "{name}: not i32");
    raw.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn rel_err(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter().all(|v| v.is_finite()),
        "non-finite device output"
    );
    let scale = want.iter().fold(1.0f32, |m, v| m.max(v.abs()));
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / scale
}

fn context(src: &[f32], chunk: &[f32], frames: usize, a: usize) -> Vec<f32> {
    let mut ctx = Vec::with_capacity(frames * 2 * a);
    for f in 0..frames {
        ctx.extend_from_slice(&src[f * a..(f + 1) * a]);
        ctx.extend_from_slice(&chunk[f * a..(f + 1) * a]);
    }
    ctx
}

/// Every stage on the device path against the reference arrays in
/// `dir`, each fed the reference output of the stage before it.
/// The Metal stages against a reference folder. `lora` adapts the DiT
/// only, as upstream wraps only the decoder.
fn check(
    config: &AceConfig,
    files: &[SafetensorsFile],
    dir: &Path,
    lora: Option<Rc<audio::music::ace_step15::lora::Lora>>,
) -> Vec<(&'static str, f32)> {
    let backend: Rc<dyn ComputeBackend> = Rc::new(metal());
    // As the pipeline loads a DiT folder: every shard, XL rounded to bf16.
    let l = Loader::sharded(files, Some(backend)).rounding_to_bf16(config.xl);
    let enc_model = ConditionEncoder::load(&l, config).unwrap();
    let dit = Dit::load(&l.clone().with_lora(lora.clone()), config).unwrap();
    if let Some(lora) = &lora {
        lora.finish().unwrap();
    }
    let tokenizer = AudioTokenizer::load(&l, config).unwrap();
    let detokenizer = AudioDetokenizer::load(&l, config).unwrap();
    let a = config.audio_acoustic_hidden_dim;
    let (ls, lyric) = f32s(dir, "lyric");
    let (rs, refer) = f32s(dir, "refer");
    let (ts, text) = f32s(dir, "text");
    let mut out = Vec::new();
    let (enc, _) = enc_model
        .forward(&Conditioning {
            text: &text,
            text_len: ts[0],
            lyric: &lyric,
            lyric_len: ls[0],
            refer: &refer,
            refer_len: rs[0],
        })
        .unwrap();
    let (es, want_enc) = f32s(dir, "encoder");
    out.push(("encoder", rel_err(&enc, &want_enc)));
    let embedded = dit.embed_condition(&want_enc, es[0]).unwrap();
    let (xs, x) = f32s(dir, "x");
    let frames = xs[0];
    let (_, ctx_in) = f32s(dir, "context");
    let v = dit
        .forward(&x, &ctx_in, frames, 0.75, &embedded, es[0])
        .unwrap();
    out.push(("velocity", rel_err(&v, &f32s(dir, "velocity").1)));
    let (_, src) = f32s(dir, "src");
    let (_, chunk) = f32s(dir, "chunk");
    let (_, noise) = f32s(dir, "noise");
    let schedule = turbo_schedule(3.0);
    let plain = context(&src, &chunk, frames, a);
    let latents = sample_turbo(
        &dit,
        &noise,
        frames,
        &schedule,
        StepCondition {
            context: &plain,
            enc: &embedded,
            enc_seq: es[0],
        },
        None,
        None,
        |_| true,
    )
    .unwrap()
    .unwrap();
    out.push(("latents", rel_err(&latents, &f32s(dir, "latents").1)));
    let (_, silence) = f32s(dir, "silence");
    let (tokens, indices) = tokenizer.tokenize(&src, frames, &silence).unwrap();
    out.push(("tokens", rel_err(&tokens, &f32s(dir, "tokens").1)));
    let want_idx = i32s(dir, "indices");
    let mismatched = indices
        .iter()
        .zip(&want_idx)
        .filter(|(a, b)| a != b)
        .count();
    out.push(("indices", mismatched as f32));
    let (_, want_hints) = f32s(dir, "hints");
    let hints = cover_hints(&tokenizer, &detokenizer, &src, frames, &silence).unwrap();
    out.push(("hints_chained", rel_err(&hints, &want_hints)));
    let (ns, want_enc_nc) = f32s(dir, "encoder_nc");
    let embedded_nc = dit.embed_condition(&want_enc_nc, ns[0]).unwrap();
    let cover_ctx = context(&want_hints, &chunk, frames, a);
    let fallback_ctx = context(&silence[..frames * a], &chunk, frames, a);
    let cover = sample_turbo(
        &dit,
        &noise,
        frames,
        &schedule,
        StepCondition {
            context: &cover_ctx,
            enc: &embedded,
            enc_seq: es[0],
        },
        Some((
            cover_switch_step(schedule.len(), 0.5).unwrap(),
            StepCondition {
                context: &fallback_ctx,
                enc: &embedded_nc,
                enc_seq: ns[0],
            },
        )),
        None,
        |_| true,
    )
    .unwrap()
    .unwrap();
    out.push((
        "latents_cover",
        rel_err(&cover, &f32s(dir, "latents_cover").1),
    ));
    out
}

fn report(tag: &str, errs: &[(&str, f32)], tol: f32, max_index_flips: usize) {
    let line: Vec<String> = errs.iter().map(|(n, e)| format!("{n} {e:.2e}")).collect();
    eprintln!("{tag}: {}", line.join(" "));
    for (stage, e) in errs {
        if *stage == "indices" {
            assert!(
                *e as usize <= max_index_flips,
                "{tag}: {e} FSQ indices differ"
            );
        } else {
            assert!(
                *e <= tol,
                "{tag} {stage}: relative error {e:.3e} > {tol:.1e}"
            );
        }
    }
}

fn config_at(path: &Path) -> AceConfig {
    let text = std::fs::read_to_string(path).unwrap();
    AceConfig::from_json(&serde_json::from_str(&text).unwrap()).unwrap()
}

/// A DiT folder's shards (one `model.safetensors`, or an index), checked
/// for duplicate names as the pipeline does.
fn shards(dir: &Path) -> Vec<SafetensorsFile> {
    let files = audio::nn::open_shards(dir).unwrap();
    audio::music::ace_step15::check_unique_tensors(&files).unwrap();
    files
}

fn tiny_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata/ace_step15_dit")
}

/// Measured on M4 Max: worst stage 2.1e-6 (velocity). The bound keeps
/// about 5x headroom. Scaling the device attention or linear outputs by
/// 1.001 fails it at every stage that reaches the device.
const TINY_TOL: f32 = 1e-5;

#[test]
fn tiny_metal_matches_reference() {
    if Music3Device::new().is_err() {
        eprintln!("no Metal device; skipping");
        return;
    }
    let dir = tiny_dir();
    let config = config_at(&dir.join("tiny_config.json"));
    let file = SafetensorsFile::open(&dir.join("tiny_weights.safetensors")).unwrap();
    report(
        "tiny metal",
        &check(&config, std::slice::from_ref(&file), &dir, None),
        TINY_TOL,
        0,
    );
}

/// The tiny XL model (DiT wider than the encoder, timbre CLS, f32 weights
/// over two shards rounded to bf16) on the device, same bound.
#[test]
fn tiny_xl_metal_matches_reference() {
    if Music3Device::new().is_err() {
        eprintln!("no Metal device; skipping");
        return;
    }
    let dir = tiny_dir().with_file_name("ace_step15_dit_xl");
    let config = config_at(&dir.join("tiny_config.json"));
    assert!(config.xl);
    report(
        "tiny xl metal",
        &check(&config, &shards(&dir), &dir, None),
        TINY_TOL,
        0,
    );
}

fn real_dirs() -> (PathBuf, PathBuf) {
    let (Ok(dit), Ok(reference)) = (
        std::env::var("TURBOSPARK_ACE_STEP15_DIT"),
        std::env::var("TURBOSPARK_ACE_STEP15_DIT_REF"),
    ) else {
        panic!("set TURBOSPARK_ACE_STEP15_DIT and TURBOSPARK_ACE_STEP15_DIT_REF");
    };
    (PathBuf::from(dit), PathBuf::from(reference))
}

#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_DIT and TURBOSPARK_ACE_STEP15_DIT_REF"]
fn real_metal_matches_reference() {
    let (dit_dir, ref_dir) = real_dirs();
    let config = config_at(&dit_dir.join("config.json"));
    // Measured on M4 Max: worst stage 5.8e-6 (text2music latents).
    report(
        "real metal",
        &check(&config, &shards(&dit_dir), &ref_dir, None),
        2e-5,
        0,
    );
}

/// The real DiT with a PEFT LoRA against upstream's PEFT path: the
/// reference is `gen_ace_step15_dit_fixtures.py --real ... --lora <adapter>
/// --strength S`, which wraps the decoder with `PeftModel.from_pretrained`
/// and scales it as `set_lora_scale` does; the strength comes from its
/// manifest. The encoder, tokenizer and hints stages are the unadapted
/// model's and must match as the plain gate does.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_DIT, TURBOSPARK_ACE_STEP15_LORA and TURBOSPARK_ACE_STEP15_LORA_REF"]
fn real_metal_lora_matches_peft() {
    use audio::music::ace_step15::lora::Lora;
    let var =
        |name: &str| PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")));
    let (dit_dir, adapter, ref_dir) = (
        var("TURBOSPARK_ACE_STEP15_DIT"),
        var("TURBOSPARK_ACE_STEP15_LORA"),
        var("TURBOSPARK_ACE_STEP15_LORA_REF"),
    );
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(ref_dir.join("manifest.json")).unwrap())
            .unwrap();
    let strength = manifest["lora_strength"]
        .as_f64()
        .expect("a LoRA reference");
    let config = config_at(&dit_dir.join("config.json"));
    let lora = Rc::new(Lora::load(&adapter).unwrap());
    assert_eq!(
        Some(lora.count() as u64),
        manifest["lora_layers"].as_u64(),
        "PEFT adapted a different number of layers"
    );
    lora.set_strength(strength).unwrap();
    report(
        &format!("real metal lora {strength}"),
        &check(&config, &shards(&dit_dir), &ref_dir, Some(lora)),
        2e-5,
        0,
    );
}

/// Timing only, no parity: one DiT forward and the 8-step loop at
/// `ACE_STEP15_SECONDS` of latents (default 30), plus device residency.
/// Not a frozen benchmark row (see docs/BENCHMARKING.md).
#[test]
#[ignore = "timing; needs TURBOSPARK_ACE_STEP15_DIT"]
fn real_metal_timing() {
    let (dit_dir, _) = real_dirs();
    let seconds: usize = std::env::var("ACE_STEP15_SECONDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let config = config_at(&dit_dir.join("config.json"));
    let files = shards(&dit_dir);
    let backend = Rc::new(metal());
    let started = Instant::now();
    let l = Loader::sharded(&files, Some(backend.clone())).rounding_to_bf16(config.xl);
    let dit = Dit::load(&l, &config).unwrap();
    let load = started.elapsed();
    let resident = backend.device.resident_weight_bytes();
    let a = config.audio_acoustic_hidden_dim;
    let frames = seconds * 25;
    let enc_seq = 300;
    let mut state = 0x2545_F491u32;
    let mut noise = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as f32 / u32::MAX as f32) * 2.0 - 1.0
    };
    let x: Vec<f32> = (0..frames * a).map(|_| noise()).collect();
    let ctx: Vec<f32> = (0..frames * 2 * a).map(|_| noise()).collect();
    let enc: Vec<f32> = (0..enc_seq * config.encoder_hidden_size)
        .map(|_| noise() * 0.1)
        .collect();
    let enc = dit.embed_condition(&enc, enc_seq).unwrap();
    // Discard one warm-up forward (pipeline compilation, cold device).
    dit.forward(&x, &ctx, frames, 0.75, &enc, enc_seq).unwrap();
    backend.prof.reset();
    let t = Instant::now();
    dit.forward(&x, &ctx, frames, 0.75, &enc, enc_seq).unwrap();
    let one = t.elapsed();
    let p = &backend.prof;
    eprintln!(
        "profile, one forward {:.3} s: device linear {:.3} s ({} calls), device attention \
         {:.3} s ({} calls), host {:.3} s",
        one.as_secs_f64(),
        p.linear.get().as_secs_f64(),
        p.linears.get(),
        p.attention.get().as_secs_f64(),
        p.attentions.get(),
        (one - p.linear.get() - p.attention.get()).as_secs_f64()
    );
    // The same weights with every layer full: what host banded attention
    // costs (not a valid model, timing only).
    let mut unwindowed = config.clone();
    unwindowed.sliding_window = None;
    let full = Dit::load(&l, &unwindowed).unwrap();
    full.forward(&x, &ctx, frames, 0.75, &enc, enc_seq).unwrap();
    backend.prof.reset();
    let t = Instant::now();
    full.forward(&x, &ctx, frames, 0.75, &enc, enc_seq).unwrap();
    let nf = t.elapsed();
    eprintln!(
        "profile, no windows {:.3} s: device linear {:.3} s, device attention {:.3} s ({} calls), \
         host {:.3} s",
        nf.as_secs_f64(),
        p.linear.get().as_secs_f64(),
        p.attention.get().as_secs_f64(),
        p.attentions.get(),
        (nf - p.linear.get() - p.attention.get()).as_secs_f64()
    );
    drop(full);
    let t = Instant::now();
    let schedule = turbo_schedule(3.0);
    sample_turbo(
        &dit,
        &x,
        frames,
        &schedule,
        StepCondition {
            context: &ctx,
            enc: &enc,
            enc_seq,
        },
        None,
        None,
        |_| true,
    )
    .unwrap()
    .unwrap();
    let eight = t.elapsed();
    eprintln!(
        "timing: {seconds} s ({frames} frames): load {:.1} s, resident {:.2} GiB, \
         one forward {:.2} s, 8 steps {:.2} s",
        load.as_secs_f64(),
        resident as f64 / (1u64 << 30) as f64,
        one.as_secs_f64(),
        eight.as_secs_f64()
    );
}

fn vae_at(dir: &Path, weights: &str, backend: Option<&MetalBackend>) -> OobleckVae {
    let text = std::fs::read_to_string(dir.join(if weights.starts_with("tiny") {
        "tiny_config.json"
    } else {
        "config.json"
    }))
    .unwrap();
    let config = OobleckConfig::from_json(&serde_json::from_str(&text).unwrap()).unwrap();
    let file = SafetensorsFile::open(&dir.join(weights)).unwrap();
    let mut vae = OobleckVae::load(config, &file).unwrap();
    if let Some(b) = backend {
        vae.attach_backend(b).unwrap();
    }
    vae
}

/// Encode, sample with the recorded noise, decode; per-stage errors.
fn vae_check(vae: &OobleckVae, dir: &Path, tag: &str) -> Vec<(&'static str, f32)> {
    let (ashape, audio) = f32s(dir, &format!("{tag}_audio"));
    let (lshape, mean) = f32s(dir, &format!("{tag}_mean"));
    let (_, std) = f32s(dir, &format!("{tag}_std"));
    let (_, noise) = f32s(dir, &format!("{tag}_noise"));
    let (_, sample) = f32s(dir, &format!("{tag}_sample"));
    let (_, decoded) = f32s(dir, &format!("{tag}_decoded"));
    let m = vae.encode(&audio, ashape[1]).unwrap();
    let (wave, _) = vae.decode(&sample, lshape[1]).unwrap();
    vec![
        ("mean", rel_err(&m.mean, &mean)),
        ("std", rel_err(&m.std, &std)),
        ("sample", rel_err(&m.sample(&noise).unwrap(), &sample)),
        ("decode", rel_err(&wave, &decoded)),
    ]
}

fn vae_tiny_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../audio/testdata/ace_step15_vae")
}

#[test]
fn tiny_metal_vae_matches_reference() {
    if Music3Device::new().is_err() {
        eprintln!("no Metal device; skipping");
        return;
    }
    let backend = metal();
    let dir = vae_tiny_dir();
    let vae = vae_at(&dir, "tiny_weights.safetensors", Some(&backend));
    for tag in ["a", "b"] {
        report(
            &format!("tiny metal vae {tag}"),
            &vae_check(&vae, &dir, tag),
            TINY_TOL,
            0,
        );
    }
    assert!(
        backend.prof.convs.get() > 0,
        "no convolution reached the device"
    );
}

fn vae_dirs() -> (PathBuf, PathBuf) {
    let (Ok(vae), Ok(reference)) = (
        std::env::var("TURBOSPARK_ACE_STEP15_VAE"),
        std::env::var("TURBOSPARK_ACE_STEP15_VAE_REF"),
    ) else {
        panic!("set TURBOSPARK_ACE_STEP15_VAE and TURBOSPARK_ACE_STEP15_VAE_REF");
    };
    (PathBuf::from(vae), PathBuf::from(reference))
}

#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_VAE and TURBOSPARK_ACE_STEP15_VAE_REF"]
fn real_metal_vae_matches_reference() {
    let (vae_dir, ref_dir) = vae_dirs();
    let backend = metal();
    let vae = vae_at(
        &vae_dir,
        "diffusion_pytorch_model.safetensors",
        Some(&backend),
    );
    report(
        "real metal vae",
        &vae_check(&vae, &ref_dir, "real"),
        2e-5,
        0,
    );
}

/// Timing, plus tiled against untiled on the device. Decode and encode of
/// `ACE_STEP15_SECONDS` (default 30). Not a frozen benchmark row.
#[test]
#[ignore = "timing; needs TURBOSPARK_ACE_STEP15_VAE"]
fn real_metal_vae_timing() {
    let (vae_dir, _) = vae_dirs();
    let seconds: usize = std::env::var("ACE_STEP15_SECONDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(30);
    let backend = metal();
    let vae = vae_at(
        &vae_dir,
        "diffusion_pytorch_model.safetensors",
        Some(&backend),
    );
    let frames = seconds * 25;
    let latents: Vec<f32> = (0..64 * frames)
        .map(|i| ((i as f32) * 0.37).sin())
        .collect();
    // Warm-up on a short window (pipeline compilation).
    vae.decode(&latents[..64 * 8], 8).ok();
    let decode_untiled = vae.decode(&latents[..], frames);
    backend.prof.reset();
    let t = Instant::now();
    let (tiled, samples) = vae.decode_tiled(&latents, frames, 512, 64).unwrap();
    let tiled_time = t.elapsed();
    let conv = backend.prof.conv.get();
    let convs = backend.prof.convs.get();
    let t = Instant::now();
    let m = vae.encode(&tiled, samples).unwrap();
    let encode = t.elapsed();
    assert_eq!(m.frames, frames);
    let seam = match &decode_untiled {
        Ok((untiled, _)) => format!("{:.2e}", rel_err(&tiled, untiled)),
        Err(e) => format!("untiled refused: {e}"),
    };
    eprintln!(
        "vae metal: {seconds} s: tiled decode (512/64) {:.2} s (device conv {:.2} s, {convs} \
         calls, host {:.2} s), encode {:.2} s, tiled vs untiled {seam}",
        tiled_time.as_secs_f64(),
        conv.as_secs_f64(),
        (tiled_time - conv).as_secs_f64(),
        encode.as_secs_f64(),
    );
}

/// Loads the checkpoint at `root` on the device, with the VAE from
/// TURBOSPARK_ACE_STEP15_VAE_DIR (the ScragVAE gate) and the DiT from
/// TURBOSPARK_ACE_STEP15_DIT_DIR (the SFT and base gates) when they are
/// set. Each reference must come from the generator's `--vae` / `--dit`
/// with the same folder.
fn load_model(root: &std::path::Path, backend: Rc<dyn ComputeBackend>) -> AceStep15 {
    let folder = |var: &str| std::env::var_os(var).map(PathBuf::from);
    let (vae, dit) = (
        folder("TURBOSPARK_ACE_STEP15_VAE_DIR"),
        folder("TURBOSPARK_ACE_STEP15_DIT_DIR"),
    );
    AceStep15::load_with_parts(root, vae.as_deref(), dit.as_deref(), None, Some(backend)).unwrap()
}

/// The steps and guidance a reference was sampled with: `None` for turbo,
/// the `guided` settings of a `--dit` reference otherwise.
fn sampling(req: &serde_json::Value) -> (Option<usize>, Option<Guidance>) {
    let g = &req["guided"];
    if g.is_null() {
        return (None, None);
    }
    let f = |k: &str| g[k].as_f64().unwrap() as f32;
    (
        Some(g["infer_steps"].as_u64().unwrap() as usize),
        Some(Guidance {
            scale: f("diffusion_guidance_scale"),
            start: f("cfg_interval_start"),
            end: f("cfg_interval_end"),
        }),
    )
}

/// The reference's DCW: upstream's turbo default when it was on.
fn reference_dcw(req: &serde_json::Value) -> Option<audio::music::ace_step15::Dcw> {
    req["dcw"]
        .as_bool()
        .unwrap_or(false)
        .then_some(audio::music::ace_step15::Dcw::TURBO)
}

/// End to end on the device path: the same request and replayed noise as
/// `tools/gen_ace_step15_e2e_reference.py`, decoded to a WAV beside the
/// reference. Needs TURBOSPARK_ACE_STEP15_ROOT (silence latent converted)
/// and TURBOSPARK_ACE_STEP15_E2E_REF.
fn metal_e2e(
    refdir_var: &str,
    dcw: Option<audio::music::ace_step15::Dcw>,
    wav: &str,
    latents_tol: f32,
    audio_tol: f32,
) {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refdir = PathBuf::from(std::env::var(refdir_var).unwrap());
    let req: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(refdir.join("request.json")).unwrap())
            .unwrap();
    let (_, noise) = f32s(&refdir, "noise");
    let backend: Rc<dyn ComputeBackend> = Rc::new(metal());
    let started = Instant::now();
    let mut model = load_model(&root, backend);
    let load = started.elapsed();
    let request = Text2Music {
        caption: req["caption"].as_str().unwrap(),
        lyrics: req["lyrics"].as_str().unwrap(),
        language: req["language"].as_str().unwrap(),
        bpm: req["bpm"].as_u64().map(|b| b as u32),
        key_scale: req["key_scale"].as_str().unwrap(),
        time_signature: req["time_signature"].as_str().unwrap(),
        duration_seconds: req["duration"].as_f64().unwrap(),
        shift: req["shift"].as_f64().unwrap() as f32,
        steps: sampling(&req).0,
        guidance: sampling(&req).1,
        seed: 0,
        noise: Some(&noise),
        variation: None,
        repaint: None,
        codes: None,
        dcw,
        source: None,
    };
    assert_eq!(
        model.is_turbo(),
        req["guided"].is_null(),
        "set TURBOSPARK_ACE_STEP15_DIT_DIR exactly when the reference has a DiT"
    );
    assert_eq!(
        req["dcw"].as_bool().unwrap_or(false),
        dcw.is_some(),
        "reference DCW setting"
    );
    // A first run compiles pipelines on a cold device; time the second.
    model.text2music(&request, |_| true).unwrap().unwrap();
    let t = Instant::now();
    let out = model.text2music(&request, |_| true).unwrap().unwrap();
    let total = t.elapsed();
    let (le, ae) = (
        rel_err(&out.latents, &f32s(&refdir, "latents").1),
        rel_err(&out.audio, &f32s(&refdir, "audio").1),
    );
    eprintln!(
        "e2e metal ({wav}): latents {le:.2e} audio {ae:.2e}; load {:.1} s, total {:.1} s (text {:.2}, \
         condition {:.2}, sampling {:.2}, decode {:.2})",
        load.as_secs_f64(),
        total.as_secs_f64(),
        out.timings.text.as_secs_f64(),
        out.timings.condition.as_secs_f64(),
        out.timings.sampling.as_secs_f64(),
        out.timings.decode.as_secs_f64()
    );
    let mut interleaved = Vec::with_capacity(out.audio.len());
    for i in 0..out.samples {
        interleaved.push(out.audio[i]);
        interleaved.push(out.audio[out.samples + i]);
    }
    let wave = audio::waveform::Waveform::new(48_000, 2, interleaved).unwrap();
    std::fs::write(refdir.join(wav), audio::wav::write_wav_f32(&wave)).unwrap();
    assert!(le <= latents_tol, "latents: relative error {le:.3e}");
    assert!(
        ae <= audio_tol,
        "audio: relative error {ae:.3e} > {audio_tol:.1e}"
    );
}

/// The restyle references of `gen_ace_step15_e2e_reference.py --cover` on
/// the device path. Needs TURBOSPARK_ACE_STEP15_ROOT and
/// TURBOSPARK_ACE_STEP15_COVER_REF.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_COVER_REF"]
fn real_metal_restyle_matches_reference() {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refs = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_COVER_REF").unwrap());
    let backend: Rc<dyn ComputeBackend> = Rc::new(metal());
    let mut model = load_model(&root, backend);
    let mut worst = [0.0f32; 4];
    for case in ["s50_n00", "s50_n20"] {
        let dir = refs.join(case);
        let req: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).unwrap())
                .unwrap();
        let npy = |name: &str| f32s(&dir, name).1;
        let (pcm, vae_noise, noise) = (npy("source"), npy("vae_noise"), npy("noise"));
        let out = model
            .text2music(
                &Text2Music {
                    caption: req["caption"].as_str().unwrap(),
                    lyrics: req["lyrics"].as_str().unwrap(),
                    language: req["language"].as_str().unwrap(),
                    bpm: req["bpm"].as_u64().map(|b| b as u32),
                    key_scale: req["key_scale"].as_str().unwrap(),
                    time_signature: req["time_signature"].as_str().unwrap(),
                    duration_seconds: 0.0,
                    shift: req["shift"].as_f64().unwrap() as f32,
                    steps: sampling(&req).0,
                    guidance: sampling(&req).1,
                    seed: 0,
                    noise: Some(&noise),
                    variation: None,
                    repaint: None,
                    codes: None,
                    dcw: reference_dcw(&req),
                    source: Some(Source {
                        pcm: &pcm,
                        sample_rate: 48_000,
                        channels: 2,
                        cover_strength: req["cover_strength"].as_f64().unwrap() as f32,
                        noise_strength: req["cover_noise_strength"].as_f64().unwrap() as f32,
                        vae_noise: Some(&vae_noise),
                    }),
                },
                |_| true,
            )
            .unwrap()
            .unwrap();
        let errors = [
            rel_err(&out.source_latents, &npy("source_latents")),
            rel_err(&out.cover_hints, &npy("cover_hints")),
            rel_err(&out.latents, &npy("latents")),
            rel_err(&out.audio, &npy("audio")),
        ];
        eprintln!(
            "restyle metal {case}: source latents, hints, latents, audio {errors:?}; source \
             {:.2} s, text {:.2}, condition {:.2}, sampling {:.2}, decode {:.2}",
            out.timings.source.as_secs_f64(),
            out.timings.text.as_secs_f64(),
            out.timings.condition.as_secs_f64(),
            out.timings.sampling.as_secs_f64(),
            out.timings.decode.as_secs_f64()
        );
        let mut interleaved = Vec::with_capacity(out.audio.len());
        for i in 0..out.samples {
            interleaved.push(out.audio[i]);
            interleaved.push(out.audio[out.samples + i]);
        }
        let wave = audio::waveform::Waveform::new(48_000, 2, interleaved).unwrap();
        std::fs::write(dir.join("rust_metal.wav"), audio::wav::write_wav_f32(&wave)).unwrap();
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
    }
    // The CPU gate explains the latent and audio bounds; a guided (SFT or
    // base) reference takes the same ones.
    for (error, tol) in worst.iter().zip([4e-5, 4e-5, 5e-4, 3e-3]) {
        assert!(*error <= tol, "worst {worst:?}");
    }
}

/// The repaint references of `gen_ace_step15_e2e_reference.py --repaint`
/// on the device path: a section, an extend past the source end, and the
/// strength-1 case with no injection or blend. Needs
/// TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_REPAINT_REF.
/// A guided reference (`--dit`, with TURBOSPARK_ACE_STEP15_DIT_DIR) is made
/// with `--steps 2`: at 50 steps the SFT repaint trajectory amplifies f32
/// rounding (upstream nudged by 4e-5 diverges from itself at the same steps;
/// the module README has the measurement), so only a short run checks the
/// guided repaint at these bounds. Measured at 2 steps: latents 1.3e-4,
/// audio 6.6e-4. Dropping the last-step injection moves latents by 0.28.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_REPAINT_REF"]
fn real_metal_repaint_matches_reference() {
    let root = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_ROOT").unwrap());
    let refs = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_REPAINT_REF").unwrap());
    let backend: Rc<dyn ComputeBackend> = Rc::new(metal());
    let mut model = load_model(&root, backend);
    let mut worst = [0.0f32; 3];
    // Turbo references hold the first three, `--dit` ones the first and
    // last.
    let cases = ["r_s50", "x_s30", "r_s100", "r_s00"];
    for case in cases.into_iter().filter(|c| refs.join(c).is_dir()) {
        let dir = refs.join(case);
        let req: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(dir.join("request.json")).unwrap())
                .unwrap();
        let npy = |name: &str| f32s(&dir, name).1;
        let (pcm, vae_noise, noise) = (npy("source"), npy("vae_noise"), npy("noise"));
        let out = model
            .text2music(
                &Text2Music {
                    caption: req["caption"].as_str().unwrap(),
                    lyrics: req["lyrics"].as_str().unwrap(),
                    language: req["language"].as_str().unwrap(),
                    bpm: req["bpm"].as_u64().map(|b| b as u32),
                    key_scale: req["key_scale"].as_str().unwrap(),
                    time_signature: req["time_signature"].as_str().unwrap(),
                    duration_seconds: 0.0,
                    shift: req["shift"].as_f64().unwrap() as f32,
                    steps: sampling(&req).0,
                    guidance: sampling(&req).1,
                    seed: 0,
                    noise: Some(&noise),
                    variation: None,
                    repaint: Some(Repaint {
                        start_seconds: req["repaint_start"].as_f64().unwrap(),
                        end_seconds: req["repaint_end"].as_f64().unwrap(),
                        strength: req["repaint_strength"].as_f64().unwrap(),
                    }),
                    codes: None,
                    dcw: reference_dcw(&req),
                    source: Some(Source {
                        pcm: &pcm,
                        sample_rate: 48_000,
                        channels: 2,
                        cover_strength: 1.0,
                        noise_strength: 0.0,
                        vae_noise: Some(&vae_noise),
                    }),
                },
                |_| true,
            )
            .unwrap()
            .unwrap();
        assert_eq!(out.frames as u64, req["frames"].as_u64().unwrap());
        let errors = [
            rel_err(&out.source_latents, &npy("source_latents")),
            rel_err(&out.latents, &npy("latents")),
            rel_err(&out.audio, &npy("audio")),
        ];
        eprintln!(
            "repaint metal {case}: source latents, latents, audio {errors:?}; source {:.2} s, \
             sampling {:.2}, decode {:.2}",
            out.timings.source.as_secs_f64(),
            out.timings.sampling.as_secs_f64(),
            out.timings.decode.as_secs_f64()
        );
        let mut interleaved = Vec::with_capacity(out.audio.len());
        for i in 0..out.samples {
            interleaved.push(out.audio[i]);
            interleaved.push(out.audio[out.samples + i]);
        }
        let wave = audio::waveform::Waveform::new(48_000, 2, interleaved).unwrap();
        std::fs::write(dir.join("rust_metal.wav"), audio::wav::write_wav_f32(&wave)).unwrap();
        for (w, e) in worst.iter_mut().zip(errors) {
            *w = w.max(e);
        }
    }
    // The CPU gate (`real_repaint_matches_reference`) explains the bounds;
    // a guided (SFT or base) reference takes the same ones.
    for (error, tol) in worst.iter().zip([4e-5, 5e-4, 3e-3]) {
        assert!(*error <= tol, "worst {worst:?}");
    }
}

/// The tiled source encode of the real VAE on the device. Needs
/// TURBOSPARK_ACE_STEP15_VAE and TURBOSPARK_ACE_STEP15_COVER_TILED_REF
/// (`gen_ace_step15_cover_fixtures.py --real-tiled`).
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_VAE and TURBOSPARK_ACE_STEP15_COVER_TILED_REF"]
fn real_metal_tiled_encode_matches_reference() {
    let vae_dir = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_VAE").unwrap());
    let dir = PathBuf::from(std::env::var("TURBOSPARK_ACE_STEP15_COVER_TILED_REF").unwrap());
    let backend = metal();
    let vae = vae_at(
        &vae_dir,
        "diffusion_pytorch_model.safetensors",
        Some(&backend),
    );
    let (shape, audio) = f32s(&dir, "audio");
    let started = Instant::now();
    let m = vae
        .encode_tiled(&audio, shape[1], 30 * 48_000, 2 * 48_000, |_, _| true)
        .unwrap()
        .unwrap();
    eprintln!(
        "tiled encode metal: {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let (mean_shape, mean) = f32s(&dir, "mean");
    assert_eq!(m.frames, mean_shape[1]);
    let sample = m.sample(&f32s(&dir, "noise").1).unwrap();
    report(
        "real metal tiled encode",
        &[
            ("mean", rel_err(&m.mean, &mean)),
            ("std", rel_err(&m.std, &f32s(&dir, "std").1)),
            ("sample", rel_err(&sample, &f32s(&dir, "sample").1)),
        ],
        // See the CPU gate for what bounds this (measured 2.1e-5).
        5e-5,
        0,
    );
}

/// Whether TURBOSPARK_ACE_STEP15_DIT_DIR holds an XL DiT, which the
/// turbo end-to-end gates bound on their own (see `XL_*_TOL`).
fn dit_is_xl() -> bool {
    std::env::var_os("TURBOSPARK_ACE_STEP15_DIT_DIR")
        .is_some_and(|d| config_at(&PathBuf::from(d).join("config.json")).xl)
}

/// XL turbo end-to-end bounds, (latents, audio). Teacher-forced on
/// upstream's own pre-step latents, the port's velocity matches at every
/// step within 4.0e-5, and plain latents land at upstream's own MPS-vs-CPU
/// gap (2.9e-5 Metal, 3.9e-5 CPU, against 2.6e-5; the latents bound is the
/// 2B one, so CPU keeps only 3% headroom). With DCW the trajectory crosses t = 0.75
/// where upstream's DiT moves its velocity by 1.5e-4 for a 5.8e-6 input
/// change, so f32 noise from the first steps grows tenfold: latents
/// measured 1.37e-4 (Metal) and 1.28e-4 (CPU), audio 8.0e-4 and 6.0e-4.
/// The XL decoder operating point also turns a latent gap into 2.7x to
/// 3.3x as much audio gap (upstream's own run, nudged). About 3x headroom on each; the 2B bounds are
/// unchanged.
const XL_PLAIN_TOL: (f32, f32) = (4e-5, 2e-4);
const XL_DCW_TOL: (f32, f32) = (4e-4, 2.5e-3);

#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_E2E_REF"]
fn real_metal_text2music_matches_reference() {
    // Audio measured 6.7e-6 (2B), 6.35e-5 (XL turbo).
    let (latents, audio) = if dit_is_xl() {
        XL_PLAIN_TOL
    } else {
        (4e-5, 4e-5)
    };
    metal_e2e(
        "TURBOSPARK_ACE_STEP15_E2E_REF",
        None,
        "rust_metal.wav",
        latents,
        audio,
    );
}

#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT and TURBOSPARK_ACE_STEP15_E2E_DCW_REF"]
fn real_metal_text2music_dcw_matches_reference() {
    // Audio measured 9.6e-5; see the CPU DCW gate for why the decoder
    // amplifies the latent gap tenfold at this operating point.
    let (latents, audio) = if dit_is_xl() {
        XL_DCW_TOL
    } else {
        (4e-5, 3e-4)
    };
    metal_e2e(
        "TURBOSPARK_ACE_STEP15_E2E_DCW_REF",
        Some(audio::music::ace_step15::Dcw::TURBO),
        "rust_metal_dcw.wav",
        latents,
        audio,
    );
}

/// Bounds of the guided (SFT and base) gates: turbo's own, not wider.
/// Measured on M4 Max: SFT at 50 steps, latents 2.0e-5 and audio 1.4e-4;
/// base at 32 steps with an interval, 8.4e-6 and 2.1e-5. XL SFT is gated
/// at 2 steps (1.6e-5 and 9.0e-5): from 8 steps up upstream on MPS against
/// itself on CPU already exceeds these bounds (8.0e-5 at 8, 5.4e-4 at 50),
/// while every teacher-forced step of the port stays within 3.3e-5
/// (README, XL DiTs).
const GUIDED_LATENTS_TOL: f32 = 4e-5;
const GUIDED_AUDIO_TOL: f32 = 3e-4;

/// The SFT or base DiT with guidance (`--dit` reference). Needs
/// TURBOSPARK_ACE_STEP15_ROOT, TURBOSPARK_ACE_STEP15_DIT_DIR and
/// TURBOSPARK_ACE_STEP15_GUIDED_REF.
#[test]
#[ignore = "needs TURBOSPARK_ACE_STEP15_ROOT, _DIT_DIR and _GUIDED_REF"]
fn real_metal_guided_text2music_matches_reference() {
    metal_e2e(
        "TURBOSPARK_ACE_STEP15_GUIDED_REF",
        None,
        "rust_metal_guided.wav",
        GUIDED_LATENTS_TOL,
        GUIDED_AUDIO_TOL,
    );
}

/// A PEFT adapter folder for `targets` (checkpoint projection names) at
/// `rank`, with factors drawn from a fixed sine so the test is repeatable.
fn write_lora(dir: &Path, file: &SafetensorsFile, targets: &[&str], rank: usize) {
    std::fs::create_dir_all(dir).unwrap();
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    let mut put = |name: String, shape: [usize; 2], salt: f32| {
        let n = shape[0] * shape[1];
        let start = data.len();
        for i in 0..n {
            data.extend(((i as f32 * 0.61 + salt).sin() * 0.05).to_le_bytes());
        }
        header.insert(
            name,
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
        );
    };
    for (i, target) in targets.iter().enumerate() {
        let shape = &file.descriptor(&format!("{target}.weight")).unwrap().shape;
        let (output, input) = (shape[0], shape[1]);
        let key = format!(
            "base_model.model.{}",
            target.strip_prefix("decoder.").unwrap()
        );
        put(format!("{key}.lora_A.weight"), [rank, input], i as f32);
        put(
            format!("{key}.lora_B.weight"),
            [output, rank],
            i as f32 + 0.5,
        );
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend(header);
    out.extend(data);
    std::fs::write(dir.join("adapter_model.safetensors"), out).unwrap();
    let config =
        serde_json::json!({"peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank, "bias": "none"});
    std::fs::write(dir.join("adapter_config.json"), config.to_string()).unwrap();
}

/// A LoRA runs the same on Metal as on the CPU: its factors upload as f32
/// device weights beside the bf16 base. Strength 0 on Metal is the base
/// exactly, and the adapter moves the velocity well past the tolerance, so
/// the comparison is not of two unadapted passes.
#[test]
fn tiny_metal_lora_matches_cpu() {
    use audio::music::ace_step15::lora::Lora;
    if Music3Device::new().is_err() {
        eprintln!("no Metal device; skipping");
        return;
    }
    let dir = tiny_dir();
    let config = config_at(&dir.join("tiny_config.json"));
    let file = SafetensorsFile::open(&dir.join("tiny_weights.safetensors")).unwrap();
    let adapter = std::env::temp_dir().join(format!("ts-ace-lora-metal-{}", std::process::id()));
    let targets = [
        "decoder.layers.0.self_attn.q_proj",
        "decoder.layers.0.self_attn.v_proj",
        "decoder.layers.0.cross_attn.o_proj",
        "decoder.layers.1.mlp.up_proj",
        "decoder.condition_embedder",
    ];
    write_lora(&adapter, &file, &targets, 4);
    let (xs, x) = f32s(&dir, "x");
    let (_, ctx) = f32s(&dir, "context");
    let (es, enc) = f32s(&dir, "encoder");
    let velocity = |loader: &Loader<'_>| {
        let dit = Dit::load(loader, &config).unwrap();
        let embedded = dit.embed_condition(&enc, es[0]).unwrap();
        dit.forward(&x, &ctx, xs[0], 0.75, &embedded, es[0])
            .unwrap()
    };
    let backend: Rc<dyn ComputeBackend> = Rc::new(metal());
    let base = velocity(&Loader::with_backend(&file, backend.clone()));

    let cpu_lora = Rc::new(Lora::load(&adapter).unwrap());
    let cpu = velocity(&Loader::cpu(&file).with_lora(Some(cpu_lora.clone())));
    cpu_lora.finish().unwrap();
    let metal_lora = Rc::new(Lora::load(&adapter).unwrap());
    let l = Loader::with_backend(&file, backend).with_lora(Some(metal_lora.clone()));
    let dit = Dit::load(&l, &config).unwrap();
    metal_lora.finish().unwrap();
    // The condition embedder is adapted too, so each strength re-embeds, as
    // a request does after setting it.
    let run = |strength: f64| {
        metal_lora.set_strength(strength).unwrap();
        let embedded = dit.embed_condition(&enc, es[0]).unwrap();
        dit.forward(&x, &ctx, xs[0], 0.75, &embedded, es[0])
            .unwrap()
    };
    let adapted = run(1.0);
    let moved = rel_err(&adapted, &base);
    let err = rel_err(&adapted, &cpu);
    eprintln!("tiny metal lora: vs cpu {err:.2e}, moved {moved:.2e}");
    assert!(
        moved > 100.0 * TINY_TOL,
        "the LoRA barely moved the velocity: {moved}"
    );
    assert!(err < TINY_TOL, "metal lora vs cpu {err}");
    assert_eq!(run(0.0), base, "strength 0 is the base exactly");
    std::fs::remove_dir_all(&adapter).unwrap();
}
