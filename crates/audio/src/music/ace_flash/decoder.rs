//! Audio decoder: 25 Hz latents to 48 kHz stereo through an inverse STFT.
//!
//! Transcribed from upstream `acemusic/backend/mlx/audio_decoder.py` and
//! `istft.py`. A bottleneck on the latent, one shared 2-D block, then seven
//! upsampling blocks and a 7x7 convolution that run once per stereo channel
//! with the same weights and predict real and imaginary STFT bins.
//!
//! Feature maps are `[batch, time, frequency, channels]`, as upstream. The
//! 2-D part sits behind [`SpectrumStack`] so a device can run it without
//! moving its feature maps (about 1 GB each for a full chunk) to the host.

use serde_json::Value;
use turbospark_model_io::safetensors::SafetensorsFile;

use crate::dsp::hann_window;
use crate::fft::ComplexF32;
use crate::nn::{load_tensor, Linear};
use crate::ops;
use crate::stft::{istft, StftOptions};
use crate::{Result, SpeechError};

/// `(time, frequency)` strides of the seven upsampling blocks.
pub const STRIDES: [(usize, usize); 7] = [(2, 2), (2, 2), (1, 2), (1, 2), (1, 4), (1, 2), (1, 2)];

/// `(input, output)` channels of those blocks, in units of the width.
const CHANNELS: [(usize, usize); 7] = [(8, 8), (8, 4), (4, 4), (4, 4), (4, 2), (2, 2), (2, 1)];

/// Frequency bins the bottleneck emits.
const BOTTLENECK_BINS: usize = 8;

/// Frequency positions per im2col block, which bounds the scratch memory.
const FREQUENCY_BLOCK: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderConfig {
    pub width: usize,
    pub latent_channels: usize,
    pub fft_size: usize,
    pub hop_size: usize,
    pub samples_per_latent: usize,
    pub chunk_frames: usize,
    pub chunk_overlap: usize,
}

impl DecoderConfig {
    pub fn from_json(v: &Value) -> Result<Self> {
        let field = |name: &str| {
            v.get(name)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| bad(name, "missing or not a non-negative integer"))
        };
        let c = Self {
            width: field("width")?,
            latent_channels: field("latent_channels")?,
            fft_size: field("fft_size")?,
            hop_size: field("hop_size")?,
            samples_per_latent: field("samples_per_latent")?,
            chunk_frames: field("chunk_frames")?,
            chunk_overlap: field("chunk_overlap")?,
        };
        // The block layout is fixed in upstream's code, so the sizes it
        // produces are fixed too. Upstream ignores these config fields.
        let bins = STRIDES.iter().fold(BOTTLENECK_BINS, |n, s| n * s.1);
        let rows = STRIDES.iter().fold(1, |n, s| n * s.0);
        if c.fft_size != 2 * bins {
            return Err(bad("fft_size", "the decoder predicts 2048 bins"));
        }
        if c.hop_size == 0 || c.samples_per_latent != rows * c.hop_size {
            return Err(bad("samples_per_latent", "expected four hops per latent"));
        }
        if !(1..=1024).contains(&c.width) || !(1..=4096).contains(&c.latent_channels) {
            return Err(bad("width", "width or latent_channels is out of range"));
        }
        if !(1..=1024).contains(&c.chunk_frames) || c.chunk_overlap >= c.chunk_frames {
            return Err(bad("chunk_overlap", "must be smaller than chunk_frames"));
        }
        Ok(c)
    }

    /// First latent frame of every chunk: a regular grid, then one chunk
    /// aligned to the end when the grid does not reach it.
    fn chunk_starts(&self, frames: usize) -> Vec<usize> {
        let hop = self.chunk_frames - self.chunk_overlap;
        let mut starts: Vec<usize> = (0..=frames.saturating_sub(self.chunk_frames))
            .step_by(hop)
            .collect();
        let last = frames.saturating_sub(self.chunk_frames);
        if starts.last() != Some(&last) {
            starts.push(last);
        }
        starts
    }
}

fn bad(field: &str, why: &str) -> SpeechError {
    SpeechError::BadConfig {
        field: format!("ace_flash decoder {field}"),
        why: why.into(),
    }
}

fn input(why: String) -> SpeechError {
    SpeechError::Input { why }
}

/// `x + inverse_beta * sin(x * alpha)^2`, one pair of factors per channel
/// in the bottleneck and per frequency bin in the 2-D blocks.
#[derive(Debug, Clone)]
pub struct Snake {
    pub alpha: Vec<f32>,
    pub inverse_beta: Vec<f32>,
}

impl Snake {
    fn load(file: &SafetensorsFile, name: &str, size: usize) -> Result<Self> {
        Ok(Self {
            alpha: load_tensor(file, &format!("{name}.alpha"), &[size])?,
            inverse_beta: load_tensor(file, &format!("{name}.inverse_beta"), &[size])?,
        })
    }

    /// Applies the factors to runs of `group` values, cycling over them.
    fn apply(&self, x: &mut [f32], group: usize) {
        let factors = || self.alpha.iter().zip(&self.inverse_beta);
        for row in x.chunks_exact_mut(group * self.alpha.len()) {
            for (cell, (&alpha, &inverse_beta)) in row.chunks_exact_mut(group).zip(factors()) {
                for v in cell {
                    let wave = (*v * alpha).sin();
                    *v += inverse_beta * wave * wave;
                }
            }
        }
    }
}

/// A 2-D kernel stored `[output, time, frequency, input]`.
#[derive(Debug, Clone)]
pub struct Kernel2d {
    pub weight: Vec<f32>,
    pub output: usize,
    pub input: usize,
    pub taps: (usize, usize),
}

impl Kernel2d {
    fn load(
        file: &SafetensorsFile,
        name: &str,
        output: usize,
        taps: (usize, usize),
        input: usize,
    ) -> Result<Self> {
        let shape = [output, taps.0, taps.1, input];
        Ok(Self {
            weight: load_tensor(file, &format!("{name}.weight"), &shape)?,
            output,
            input,
            taps,
        })
    }

    /// Cross-correlation at stride 1 with `low` zeros before each axis and
    /// enough after it to keep the input size.
    fn forward(&self, x: &[f32], map: Map, low: (usize, usize), bias: Option<&[f32]>) -> Vec<f32> {
        let (kt, kf) = self.taps;
        let columns = kt * kf * self.input;
        let rows = ops::par_map(map.batch * map.time, |index| {
            let (batch, time) = (index / map.time, index % map.time);
            let mut out = Vec::with_capacity(map.bins * self.output);
            for first in (0..map.bins).step_by(FREQUENCY_BLOCK) {
                let count = FREQUENCY_BLOCK.min(map.bins - first);
                let mut patch = vec![0.0f32; count * columns];
                for t in 0..kt {
                    let Some(row) = (time + t).checked_sub(low.0).filter(|&r| r < map.time) else {
                        continue;
                    };
                    let source = (batch * map.time + row) * map.bins;
                    for cell in 0..count {
                        for f in 0..kf {
                            let bin = (first + cell + f).checked_sub(low.1);
                            let Some(bin) = bin.filter(|&b| b < map.bins) else {
                                continue;
                            };
                            let from = (source + bin) * self.input;
                            let to = cell * columns + (t * kf + f) * self.input;
                            patch[to..to + self.input].copy_from_slice(&x[from..from + self.input]);
                        }
                    }
                }
                out.extend(ops::linear(
                    &patch,
                    &self.weight,
                    bias,
                    count,
                    columns,
                    self.output,
                ));
            }
            out
        });
        rows.concat()
    }

    /// The ordinary convolution that yields output phase `(t, f)` of this
    /// kernel used as a transposed convolution at `stride`, and its low
    /// padding. With padding `(taps - stride) / 2`, output `s * i + r` only
    /// meets taps `s * j + (r + padding) % s`, so no inserted zeros are
    /// ever convolved.
    pub fn phase(
        &self,
        stride: (usize, usize),
        phase: (usize, usize),
    ) -> (Kernel2d, (usize, usize)) {
        let axis = |taps: usize, stride: usize, phase: usize| {
            let (padding, count) = ((taps - stride) / 2, taps / stride);
            let (shift, first) = ((phase + padding) / stride, (phase + padding) % stride);
            let picks: Vec<usize> = (0..count).rev().map(|j| stride * j + first).collect();
            (picks, count - 1 - shift)
        };
        let (time, low_t) = axis(self.taps.0, stride.0, phase.0);
        let (freq, low_f) = axis(self.taps.1, stride.1, phase.1);
        let mut weight = Vec::with_capacity(self.output * time.len() * freq.len() * self.input);
        for out in 0..self.output {
            for &t in &time {
                for &f in &freq {
                    let at = ((out * self.taps.0 + t) * self.taps.1 + f) * self.input;
                    weight.extend_from_slice(&self.weight[at..at + self.input]);
                }
            }
        }
        let kernel = Kernel2d {
            weight,
            output: self.output,
            input: self.input,
            taps: (time.len(), freq.len()),
        };
        (kernel, (low_t, low_f))
    }
}

/// Shape of a channels-last feature map, without its channel count.
#[derive(Debug, Clone, Copy)]
struct Map {
    batch: usize,
    time: usize,
    bins: usize,
}

/// Snake, 3x3 convolution, the same Snake, transposed convolution, plus a
/// projected nearest-upsampled shortcut.
#[derive(Debug, Clone)]
pub struct Block {
    pub stride: (usize, usize),
    pub act: Snake,
    pub conv: Kernel2d,
    pub conv_bias: Vec<f32>,
    /// `[output, time taps, frequency taps, input]`, `output == input`.
    pub up: Kernel2d,
    pub projection: Linear,
    /// The transposed convolution's bias, folded into the projection's.
    pub shortcut_bias: Vec<f32>,
}

impl Block {
    fn load(
        file: &SafetensorsFile,
        name: &str,
        (input, output): (usize, usize),
        stride: (usize, usize),
        bins: usize,
    ) -> Result<Self> {
        let taps = |s: usize| (2 * s).max(3);
        let projection = Linear::load(file, &format!("{name}.projection"), input, output, true)?;
        let up_bias = load_tensor(file, &format!("{name}.transposed_conv.bias"), &[output])?;
        let own = projection.bias.iter().flatten();
        let shortcut_bias = own.zip(&up_bias).map(|(a, b)| a + b).collect();
        Ok(Self {
            stride,
            act: Snake::load(file, &format!("{name}.act"), bins)?,
            conv: Kernel2d::load(file, &format!("{name}.conv1"), output, (3, 3), input)?,
            conv_bias: load_tensor(file, &format!("{name}.conv1.bias"), &[output])?,
            up: Kernel2d::load(
                file,
                &format!("{name}.transposed_conv"),
                output,
                (taps(stride.0), taps(stride.1)),
                output,
            )?,
            projection,
            shortcut_bias,
        })
    }

    fn forward(&self, mut x: Vec<f32>, map: Map) -> (Vec<f32>, Map) {
        let cells = map.batch * map.time * map.bins;
        let (input, output) = (self.projection.input, self.projection.output);
        // A 1x1 projection commutes with nearest upsampling, so it runs at
        // the input resolution.
        let shortcut = ops::linear(
            &x,
            &self.projection.weight,
            Some(&self.shortcut_bias),
            cells,
            input,
            output,
        );
        self.act.apply(&mut x, input);
        let mut x = self.conv.forward(&x, map, (1, 1), Some(&self.conv_bias));
        self.act.apply(&mut x, output);

        let (st, sf) = self.stride;
        let up = Map {
            batch: map.batch,
            time: map.time * st,
            bins: map.bins * sf,
        };
        let mut y = vec![0.0f32; cells * st * sf * output];
        for t in 0..st {
            for f in 0..sf {
                let (kernel, low) = self.up.phase(self.stride, (t, f));
                let part = kernel.forward(&x, map, low, None);
                let cells = part.chunks_exact(output).zip(shortcut.chunks_exact(output));
                for (cell, (value, skip)) in cells.enumerate() {
                    let (row, bin) = (cell / map.bins, cell % map.bins);
                    // `row` counts across the batch, which strides with time.
                    let at = ((row * st + t) * up.bins + bin * sf + f) * output;
                    for ((y, v), s) in y[at..at + output].iter_mut().zip(value).zip(skip) {
                        *y = v + s;
                    }
                }
            }
        }
        (y, up)
    }
}

/// The 2-D part of the decoder.
#[derive(Debug, Clone)]
pub struct ConvStack {
    pub pre: Block,
    pub stream: Vec<Block>,
    pub output: Kernel2d,
    pub output_bias: Vec<f32>,
}

impl ConvStack {
    fn load(file: &SafetensorsFile, width: usize) -> Result<Self> {
        let mut bins = BOTTLENECK_BINS;
        let mut stream = Vec::with_capacity(STRIDES.len());
        for (index, (&stride, &(a, b))) in STRIDES.iter().zip(&CHANNELS).enumerate() {
            let name = format!("decoder_stream.{index}");
            let channels = (a * width, b * width);
            stream.push(Block::load(file, &name, channels, stride, bins)?);
            bins *= stride.1;
        }
        Ok(Self {
            pre: Block::load(
                file,
                "pre_split_block",
                (8 * width, 16 * width),
                (1, 1),
                BOTTLENECK_BINS,
            )?,
            stream,
            output: Kernel2d::load(file, "output_conv", 2, (7, 7), width)?,
            output_bias: load_tensor(file, "output_conv.bias", &[2])?,
        })
    }
}

/// Runs the 2-D part: `[frames, 8, 8 * width]` to the left then right
/// `[4 * frames, 2048, (re, im)]` spectra, concatenated.
pub trait SpectrumStack {
    fn spectrum(&self, x: Vec<f32>, frames: usize) -> Result<Vec<f32>>;
}

impl SpectrumStack for ConvStack {
    fn spectrum(&self, x: Vec<f32>, frames: usize) -> Result<Vec<f32>> {
        let map = Map {
            batch: 1,
            time: frames,
            bins: BOTTLENECK_BINS,
        };
        let (x, mut map) = self.pre.forward(x, map);
        // The channel halves are the stereo channels from here on.
        let half = self.pre.projection.output / 2;
        let mut split = Vec::with_capacity(x.len());
        for side in 0..2 {
            for cell in x.chunks_exact(2 * half) {
                split.extend_from_slice(&cell[side * half..(side + 1) * half]);
            }
        }
        map.batch = 2;
        let mut x = split;
        for block in &self.stream {
            (x, map) = block.forward(x, map);
        }
        Ok(self
            .output
            .forward(&x, map, (3, 3), Some(&self.output_bias)))
    }
}

/// Latents `[frames, latent_channels]` to interleaved stereo at 48 kHz.
pub struct Decoder {
    pub config: DecoderConfig,
    act: Snake,
    conv1: Linear,
    act2: Snake,
    conv2: Linear,
    shortcut: Linear,
    stack: Box<dyn SpectrumStack>,
}

impl Decoder {
    /// Runs every step on the CPU.
    pub fn load(config: DecoderConfig, file: &SafetensorsFile) -> Result<Self> {
        Self::load_with(config, file, |stack| Ok(Box::new(stack)))
    }

    /// Hands the 2-D weights to `place`, which returns whatever runs them.
    pub fn load_with(
        config: DecoderConfig,
        file: &SafetensorsFile,
        place: impl FnOnce(ConvStack) -> Result<Box<dyn SpectrumStack>>,
    ) -> Result<Self> {
        let (latent, channels) = (config.latent_channels, 64 * config.width);
        // 8192 in the checkpoint, where it also equals 64 * width.
        let middle = file
            .descriptor("bottleneck_block.conv1.weight")
            .and_then(|d| d.shape.first().copied())
            .unwrap_or(channels);
        let linear = |name: &str, from: usize, to: usize| {
            Linear::load(file, &format!("bottleneck_block.{name}"), from, to, true)
        };
        Ok(Self {
            config,
            act: Snake::load(file, "bottleneck_block.act", latent)?,
            conv1: linear("conv1", latent, middle)?,
            act2: Snake::load(file, "bottleneck_block.act2", middle)?,
            conv2: linear("conv2", middle, channels)?,
            shortcut: linear("shortcut", latent, channels)?,
            stack: place(ConvStack::load(file, config.width)?)?,
        })
    }

    /// Bottleneck output as `[frames, 8 bins, 8 * width]`.
    fn bottleneck(&self, latent: &[f32], frames: usize) -> Vec<f32> {
        let mut x = latent.to_vec();
        self.act.apply(&mut x, 1);
        let mut x = self.conv1.forward(&x, frames);
        self.act2.apply(&mut x, 1);
        let x = self.conv2.forward(&x, frames);
        let shortcut = self.shortcut.forward(latent, frames);
        // Stored as 8 * width groups of 8 bins; the 2-D part wants the bins
        // outside the channels.
        let channels = 8 * self.config.width;
        let mut out = Vec::with_capacity(x.len());
        let rows = x.chunks_exact(channels * BOTTLENECK_BINS);
        for (row, skip) in rows.zip(shortcut.chunks_exact(channels * BOTTLENECK_BINS)) {
            for bin in 0..BOTTLENECK_BINS {
                for c in 0..channels {
                    let at = c * BOTTLENECK_BINS + bin;
                    out.push(row[at] + skip[at]);
                }
            }
        }
        out
    }

    /// One chunk as `[left, right]`, each `frames * samples_per_latent`.
    fn chunk(&self, latent: &[f32], frames: usize) -> Result<[Vec<f32>; 2]> {
        let c = &self.config;
        let spectrum = self
            .stack
            .spectrum(self.bottleneck(latent, frames), frames)?;
        let bins = c.fft_size / 2;
        let samples = frames * c.samples_per_latent;
        let side = samples / c.hop_size * bins * 2;
        if spectrum.len() != 2 * side {
            return Err(input(format!(
                "decoder stack returned {} values, expected {}",
                spectrum.len(),
                2 * side
            )));
        }
        let options = StftOptions {
            fft_size: c.fft_size,
            hop: c.hop_size,
            window: hann_window(c.fft_size),
            center: true,
        };
        let wave = |half: &[f32]| -> Result<Vec<f32>> {
            let rows: Vec<Vec<ComplexF32>> = half
                .chunks_exact(2 * bins)
                .map(|row| {
                    let pairs = row.chunks_exact(2);
                    let mut row: Vec<_> = pairs.map(|p| ComplexF32::new(p[0], p[1])).collect();
                    // A real signal has a real DC bin. The model predicts an
                    // imaginary part anyway; upstream's irfft ignores it and
                    // this crate's packed inverse would not.
                    row[0].im = 0.0;
                    row.push(ComplexF32::new(0.0, 0.0)); // Nyquist, not predicted
                    row
                })
                .collect();
            let wave = istft(&rows, &options, samples)?;
            if wave.len() != samples {
                return Err(input(format!(
                    "inverse STFT gave {} of {samples} samples",
                    wave.len()
                )));
            }
            Ok(wave)
        };
        Ok([wave(&spectrum[..side])?, wave(&spectrum[side..])?])
    }

    /// Decodes `[frames, latent_channels]` to interleaved stereo.
    pub fn decode(&self, latent: &[f32]) -> Result<Vec<f32>> {
        let mut pcm = Vec::new();
        self.decode_from(latent, 0, |piece| {
            pcm.extend_from_slice(piece);
            Ok(())
        })?;
        Ok(pcm)
    }

    /// Streams interleaved stereo from `start_sample` on, one piece per
    /// chunk, on the chunk grid of the whole latent. Chunks that end before
    /// `start_sample` are not run.
    pub fn decode_from(
        &self,
        latent: &[f32],
        start_sample: usize,
        mut emit: impl FnMut(&[f32]) -> Result<()>,
    ) -> Result<()> {
        let c = &self.config;
        let width = c.latent_channels;
        if latent.is_empty() || latent.len() % width != 0 {
            return Err(input(format!(
                "latent holds {} values, expected a positive multiple of {width}",
                latent.len()
            )));
        }
        if let Some(at) = latent.iter().position(|v| !v.is_finite()) {
            return Err(input(format!("latent value {at} is not finite")));
        }
        let frames = latent.len() / width;
        let spl = c.samples_per_latent;
        if start_sample > frames * spl {
            return Err(input("start sample is outside the latent".into()));
        }
        let margin = c.chunk_overlap / 2 * spl;
        let starts = c.chunk_starts(frames);
        let mut position = start_sample;
        for (index, &start) in starts.iter().enumerate() {
            let count = c.chunk_frames.min(frames - start);
            let trim = if index + 1 < starts.len() { margin } else { 0 };
            let end = count * spl - trim;
            if start * spl + end <= position {
                continue;
            }
            let [left, right] =
                self.chunk(&latent[start * width..(start + count) * width], count)?;
            // The end-aligned last chunk may overlap more than the margins.
            let from = position - start * spl;
            let sides = left[from..end].iter().zip(&right[from..end]);
            let piece: Vec<f32> = sides.flat_map(|(&l, &r)| [l, r]).collect();
            emit(&piece)?;
            position = start * spl + end;
        }
        Ok(())
    }
}
