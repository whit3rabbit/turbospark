//! The large INT4 matrices of a dense Qwen (or, asked for by name, Muse
//! Glimmer) install with a DFlash2 drafter,
//! rearranged at open into 64-row strips (`docs/designs/int4-strips.md`). The
//! install's files are not touched. A front end asks with [`set_int4_strips`],
//! `TURBOSPARK_INT4_STRIPS` overrides it, and an open nobody asked for keeps
//! the weights as they are.
//!
//! The rearranged region is a private copy with its own index, and the file
//! mapping is dropped, so the weights are not held twice. A rearranged matrix
//! carries [`DTYPE_INT4_STRIPS`], a tag no install may store: a reader that
//! does not know the layout refuses it by name instead of decoding scrambled
//! codes.
//!
//! The cost is that the copy is anonymous memory. macOS can drop a file
//! mapping's pages and read them again; these it must compress or swap.

use memmap2::MmapMut;
use model_io::{ArchConfig, ResidentBuffer, ResidentIndex, ResidentIndexEntry};

use crate::families::qwen::{DflashDraftPolicy, DraftPolicies, MtpDraftPolicy};
use crate::real_forward_dispatch::{dflash_tile_mode, int4_mma8_min_rows, int4_mma8_setting};
use crate::real_forward_types::RealForwardError;
use crate::real_forward_utils::entry;

/// INT4 affine at group 64 in strips. In memory only: the open refuses it on
/// disk (`readable_resident_dtype`). `file_offset` holds the codes and
/// `scale_offset` the interleaved BF16 scale and bias pairs.
pub(crate) const DTYPE_INT4_STRIPS: u8 = 244;

/// Every tensor's alignment in the copy, past what any kernel asks for.
const ALIGN: usize = 256;
/// Bytes of codes one job rearranges, about. Small enough to balance threads.
const JOB_BYTES: usize = 4 << 20;

/// Whether an open rearranges its weights, as REQUESTED.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Int4Strips {
    /// Never. What an open gets when no front end asked, so a harness never
    /// depends on how much memory the machine had free that minute.
    #[default]
    Off,
    /// When DFlash2 will run and memory measured at open leaves room.
    Auto,
    /// Whenever the open can use them and the Mac could hold them at all.
    On,
}

impl Int4Strips {
    /// `auto|on|off`, case-insensitive. None so a parser can refuse a typo.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "on" => Some(Self::On),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::On => "on",
        }
    }
}

/// What became of one open's request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Int4StripsOutcome {
    pub requested: Int4Strips,
    pub active: bool,
    /// Why not, `None` when active.
    pub reason: Option<String>,
}

impl std::fmt::Display for Int4StripsOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.reason {
            None => f.write_str("weights rearranged for DFlash2: on (held in process memory)"),
            Some(why) => write!(f, "weights rearranged for DFlash2: off ({why})"),
        }
    }
}

/// The front end's request for later opens in this process, and why DFlash2
/// would never run in them (sampled output, a rate cap), if it would not.
/// Process-wide for `set_expert_slot_wiring`'s reason.
static REQUEST: std::sync::Mutex<(Int4Strips, Option<&'static str>)> =
    std::sync::Mutex::new((Int4Strips::Off, None));

/// Sets the request for later opens. `idle` names what keeps DFlash2 from
/// running in them: `Auto` then keeps the memory, `On` does not ask.
pub fn set_int4_strips(mode: Int4Strips, idle: Option<&'static str>) {
    *REQUEST.lock().unwrap_or_else(|e| e.into_inner()) = (mode, idle);
}

/// The request an open uses. `TURBOSPARK_INT4_STRIPS` (`1`, `0` or `auto`)
/// wins, so a measuring arm is never overridden by a front end's setting.
fn requested() -> (Int4Strips, Option<&'static str>) {
    let (mode, idle) = *REQUEST.lock().unwrap_or_else(|e| e.into_inner());
    match std::env::var("TURBOSPARK_INT4_STRIPS").as_deref() {
        Ok("1") => (Int4Strips::On, idle),
        Ok("0") => (Int4Strips::Off, idle),
        Ok("auto") => (Int4Strips::Auto, idle),
        _ => (mode, idle),
    }
}

/// What this open does. Reads the machine's memory only when `Auto` has a use
/// for the answer.
pub(crate) fn decide(
    arch: &ArchConfig,
    index: &ResidentIndex,
    speculation: &DraftPolicies,
    folded: bool,
) -> Int4StripsOutcome {
    let (requested, idle) = requested();
    let reason = refusal(
        requested,
        idle,
        || usable(requested, arch, index, speculation, folded),
        index.header.resident_size,
        gpu::physical_memory(),
        gpu::committed_memory_bytes,
    );
    Int4StripsOutcome {
        requested,
        active: reason.is_none(),
        reason,
    }
}

/// Why the weights stay as they are, or `None` to rearrange them.
///
/// `Auto` takes the check resident experts take
/// (`model_io::resident_auto_headroom_fits`), because the cost is the same:
/// memory macOS cannot drop, held for the life of the model. `On` was asked
/// for by name, so it is only held to what the Mac could ever fit.
fn refusal(
    requested: Int4Strips,
    idle: Option<&str>,
    usable: impl FnOnce() -> bool,
    need: u64,
    physical: u64,
    committed: impl FnOnce() -> Option<u64>,
) -> Option<String> {
    let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
    if requested == Int4Strips::Off {
        return Some("off".to_string());
    }
    if !usable() {
        return Some(
            "only dense Qwen models with DFlash2 on use it, and Muse Glimmer when asked by name"
                .to_string(),
        );
    }
    if requested == Int4Strips::On {
        let fits = model_io::LoadGuard::default().available(physical, 0) >= need;
        return (!fits).then(|| {
            format!(
                "{:.1} GiB of weights do not fit in this Mac's memory",
                gib(need)
            )
        });
    }
    if let Some(idle) = idle {
        return Some(idle.to_string());
    }
    let committed = committed();
    if model_io::resident_auto_headroom_fits(physical, committed, need) {
        return None;
    }
    let reserve = model_io::RESIDENT_AUTO_HEADROOM_BYTES;
    Some(match committed {
        Some(held) => format!(
            "not enough free memory: needs {:.1} GiB, {:.1} GiB of {:.0} GiB is in use",
            gib(need.saturating_add(reserve)),
            gib(held),
            gib(physical)
        ),
        None => "memory in use could not be read".to_string(),
    })
}

/// Whether this open has a use for strips: tied to the 8-row tile being on
/// for the drafter's runs, because nothing else gains from the layout.
fn usable(
    requested: Int4Strips,
    arch: &ArchConfig,
    index: &ResidentIndex,
    speculation: &DraftPolicies,
    folded: bool,
) -> bool {
    let env = |name: &str| std::env::var(name).ok();
    let setting = int4_mma8_setting();
    let block = match speculation.dflash {
        DflashDraftPolicy::Off => return false,
        DflashDraftPolicy::Auto => crate::families::qwen::dflash_auto_block(setting, true),
        DflashDraftPolicy::Fixed(n) | DflashDraftPolicy::Dflash2(n) => n,
    };
    // The split has no strip arm. It steps aside for a DFlash2 drafter unless
    // this says otherwise, and a front end may turn it on after the open.
    let ane = cfg!(feature = "ane-prefill")
        && env("TURBOSPARK_ANE_PREFILL_DFLASH").as_deref() == Some("1");
    let family = match arch.family {
        model_io::ModelFamily::QwenGdnDense => true,
        // No verdict of its own yet, so `Auto` leaves its weights alone.
        model_io::ModelFamily::MuseGlimmer => requested == Int4Strips::On,
        _ => false,
    };
    family
        && !folded
        && !matches!(speculation.mtp, MtpDraftPolicy::Fixed(_))
        && crate::families::qwen::install_has_dflash(index)
        && dflash_tile_mode(setting, true, block) == gpu::Int4Mma8Mode::Shared
        // Prefill paths with no strip kernel.
        && env("TURBOSPARK_PREFILL_STEEL").as_deref() != Some("0")
        && !crate::real_forward_dispatch::tensor_ops()
        && !ane
}

fn is_strip_shape(e: &ResidentIndexEntry) -> bool {
    let (rows, cols) = (e.shape.0 as usize, e.shape.1 as usize);
    e.dtype == 4
        && rows >= int4_mma8_min_rows()
        && rows % gpu::INT4_STRIP_ROWS == 0
        && cols > 0
        && cols % 64 == 0
        && e.scale_size as usize == rows * (cols / 64) * 2
        && e.bias_size == e.scale_size
        // Read a row at a time by the token lookup.
        && !e.name.ends_with("embed_tokens.weight")
}

enum Job<'a> {
    Copy {
        from: &'a [u8],
        to: &'a mut [u8],
    },
    Strips {
        codes: &'a [u8],
        scales: &'a [u8],
        biases: &'a [u8],
        cols: usize,
        to: &'a mut [u8],
        pairs: &'a mut [u8],
    },
}

impl Job<'_> {
    fn run(self) {
        match self {
            Job::Copy { from, to } => to.copy_from_slice(from),
            Job::Strips {
                codes,
                scales,
                biases,
                cols,
                to,
                pairs,
            } => gpu::pack_int4_strips_into(codes, scales, biases, cols, to, pairs),
        }
    }
}

/// Takes the next `len` bytes of `rest`, leaving it at the next `ALIGN`.
fn carve<'a>(rest: &mut &'a mut [u8], at: &mut usize, len: usize) -> (usize, &'a mut [u8]) {
    let start = *at;
    let step = len.next_multiple_of(ALIGN);
    let (head, tail) = std::mem::take(rest).split_at_mut(step);
    *rest = tail;
    *at += step;
    (start, &mut head[..len])
}

/// The rearranged copy of `buffer` and the index that describes it.
pub(crate) fn rearrange(
    index: &ResidentIndex,
    buffer: &ResidentBuffer,
) -> Result<(ResidentIndex, ResidentBuffer), RealForwardError> {
    let base = index.header.index_size;
    let mut entries: Vec<ResidentIndexEntry> = index.entries.values().cloned().collect();
    entries.sort_by_key(|e| e.file_offset);
    let span = |n: u64| (n as usize).next_multiple_of(ALIGN);
    let total: usize = entries
        .iter()
        .map(|e| {
            if is_strip_shape(e) {
                span(e.size_bytes) + span(2 * e.scale_size)
            } else {
                span(e.size_bytes) + span(e.scale_size) + span(e.bias_size)
            }
        })
        .sum();
    let mut region = MmapMut::map_anon(total.max(ALIGN)).map_err(|e| {
        RealForwardError::Unsupported(format!(
            "no memory for {total} bytes of rearranged weights: {e}"
        ))
    })?;

    let data = buffer.data();
    let read = |offset: u64, len: u64| {
        let at = (offset - base) as usize;
        &data[at..at + len as usize]
    };
    let mut jobs: Vec<Job<'_>> = Vec::new();
    let (mut rest, mut at) = (&mut region[..], 0usize);
    let mut out = ResidentIndex {
        header: index.header,
        entries: std::collections::HashMap::with_capacity(entries.len()),
    };
    for mut e in entries {
        let codes = read(e.file_offset, e.size_bytes);
        let (code_at, code_to) = carve(&mut rest, &mut at, codes.len());
        e.file_offset = base + code_at as u64;
        if !is_strip_shape(&e) {
            jobs.extend(
                codes
                    .chunks(JOB_BYTES)
                    .zip(code_to.chunks_mut(JOB_BYTES))
                    .map(|(from, to)| Job::Copy { from, to }),
            );
            for (offset, len) in [
                (&mut e.scale_offset, e.scale_size),
                (&mut e.bias_offset, e.bias_size),
            ] {
                if len > 0 {
                    let from = read(*offset, len);
                    let (plane_at, to) = carve(&mut rest, &mut at, from.len());
                    *offset = base + plane_at as u64;
                    jobs.push(Job::Copy { from, to });
                }
            }
        } else {
            let cols = e.shape.1 as usize;
            let (scales, biases) = (
                read(e.scale_offset, e.scale_size),
                read(e.bias_offset, e.bias_size),
            );
            let (pairs_at, pairs) = carve(&mut rest, &mut at, 2 * scales.len());
            let strip = gpu::INT4_STRIP_ROWS * cols / 2;
            let plane = gpu::INT4_STRIP_ROWS * (cols / 64) * 2;
            let strips = (JOB_BYTES / strip).max(1);
            jobs.extend(
                codes
                    .chunks(strips * strip)
                    .zip(scales.chunks(strips * plane))
                    .zip(biases.chunks(strips * plane))
                    .zip(code_to.chunks_mut(strips * strip))
                    .zip(pairs.chunks_mut(2 * strips * plane))
                    .map(|((((codes, scales), biases), to), pairs)| Job::Strips {
                        codes,
                        scales,
                        biases,
                        cols,
                        to,
                        pairs,
                    }),
            );
            e.dtype = DTYPE_INT4_STRIPS;
            e.scale_offset = base + pairs_at as u64;
            e.scale_size *= 2;
            e.bias_offset = e.scale_offset;
            e.bias_size = 0;
        }
        out.entries.insert(e.name.clone(), e);
    }
    out.header.resident_size = total as u64;

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let queue = std::sync::Mutex::new(jobs.into_iter());
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| loop {
                let job = queue.lock().expect("no job panics holding it").next();
                match job {
                    Some(job) => job.run(),
                    None => break,
                }
            });
        }
    });
    let region = ResidentBuffer::from_anonymous(region).map_err(RealForwardError::Model)?;
    foundation::engaged!("int4_strips");
    Ok((out, region))
}

/// [`crate::real_forward_utils::resident_matrix`] for a rearranged matrix.
pub(crate) fn strip_matrix<'a>(
    weights: &'a gpu::ResidentGpuWeights,
    index: &ResidentIndex,
    name: &str,
    rows: usize,
    cols: usize,
) -> Result<gpu::Int4StripMatrix<'a>, RealForwardError> {
    let e = entry(index, name)?;
    if e.dtype != DTYPE_INT4_STRIPS || (e.shape.0 as usize, e.shape.1 as usize) != (rows, cols) {
        return Err(RealForwardError::Unsupported(format!(
            "tensor {name}: dtype {} of shape {}x{} is not a {rows}x{cols} matrix in strips",
            e.dtype, e.shape.0, e.shape.1
        )));
    }
    let base = index.header.index_size;
    Ok(gpu::Int4StripMatrix {
        buffer: weights.buffer(),
        codes_offset: weights.gpu_offset(e.file_offset - base),
        pairs_offset: weights.gpu_offset(e.scale_offset - base),
        rows,
        cols,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_needs_a_use_and_room_and_on_needs_only_the_mac() {
        const GIB: u64 = 1 << 30;
        let ask = |mode, idle, usable: bool, need: u64, physical: u64, held: Option<u64>| {
            refusal(
                mode,
                idle,
                || usable,
                need * GIB,
                physical * GIB,
                || held.map(|h| h * GIB),
            )
        };
        let auto = |idle, usable, held| ask(Int4Strips::Auto, idle, usable, 16, 36, held);
        // 16 GiB of weights and the 5 GiB kept free, in 36 GiB.
        assert_eq!(auto(None, true, Some(15)), None);
        assert!(auto(None, true, Some(16))
            .unwrap()
            .contains("needs 21.0 GiB, 16.0 GiB of 36 GiB is in use"));
        assert!(auto(None, true, None)
            .unwrap()
            .contains("could not be read"));
        // Room, and nothing to use it for.
        assert_eq!(auto(Some("sampled"), true, Some(1)).unwrap(), "sampled");
        assert!(auto(None, false, Some(1)).unwrap().contains("DFlash2"));

        // Asked for by name: other programs and idle runs do not matter.
        let on = |usable, need| ask(Int4Strips::On, Some("sampled"), usable, need, 36, None);
        assert_eq!(on(true, 32), None);
        assert!(on(true, 33).unwrap().contains("do not fit"));
        assert!(on(false, 1).is_some());
        assert!(ask(Int4Strips::Off, None, true, 1, 36, Some(0)).is_some());

        for mode in [Int4Strips::Off, Int4Strips::Auto, Int4Strips::On] {
            assert_eq!(Int4Strips::parse(mode.as_str()), Some(mode));
        }
        assert_eq!(Int4Strips::parse("yes"), None);
    }

    /// Every plain tensor keeps its bytes, every matrix in strips is what the
    /// packer makes of its row-major bytes, and nothing overlaps.
    #[test]
    fn the_copy_holds_every_tensor() {
        const BASE: u64 = 512;
        // An odd leading byte count, so the source offsets are unaligned.
        let mut data = vec![7u8; 6];
        let mut entries = std::collections::HashMap::new();
        let mut add = |name: &str, dtype: u8, shape: (u32, u32), sizes: [usize; 3]| {
            let mut offsets = [0u64; 3];
            for (o, len) in offsets.iter_mut().zip(sizes) {
                *o = BASE + data.len() as u64;
                let seed = data.len();
                data.extend((0..len).map(|i| ((i * 31 + seed) % 251) as u8));
            }
            let e = ResidentIndexEntry {
                name: name.to_string(),
                dtype,
                file_offset: offsets[0],
                size_bytes: sizes[0] as u64,
                shape: (shape.0, shape.1, 0, 0),
                scale_offset: offsets[1],
                scale_size: sizes[1] as u64,
                bias_offset: offsets[2],
                bias_size: sizes[2] as u64,
            };
            entries.insert(name.to_string(), e);
        };
        let affine = |rows: usize, cols: usize| {
            [rows * cols / 2, rows * cols / 64 * 2, rows * cols / 64 * 2]
        };
        add("norm", 1, (130, 0), [260, 0, 0]);
        // 19 MB of codes: several jobs.
        add("wide", 4, (6144, 6144), affine(6144, 6144));
        add("small", 4, (1024, 128), affine(1024, 128));
        add("ragged", 4, (4128, 128), affine(4128, 128));
        add("x.embed_tokens.weight", 4, (4096, 64), affine(4096, 64));
        let index = ResidentIndex {
            header: model_io::ResidentIndexHeader {
                index_size: BASE,
                resident_size: data.len() as u64,
                entry_count: entries.len() as u64,
            },
            entries,
        };
        let path = std::env::temp_dir().join(format!("turbospark-strips-{}", std::process::id()));
        std::fs::write(&path, [vec![0u8; BASE as usize], data.clone()].concat()).unwrap();
        let source = ResidentBuffer::map(&path, BASE, data.len() as u64).unwrap();
        let (moved, copy) = rearrange(&index, &source).unwrap();
        let _ = std::fs::remove_file(&path);

        let old = |o: u64, n: u64| &data[(o - BASE) as usize..(o - BASE + n) as usize];
        let new = |o: u64, n: u64| &copy.data()[(o - BASE) as usize..(o - BASE + n) as usize];
        let mut spans = Vec::new();
        for (name, was) in &index.entries {
            let is = &moved.entries[name];
            assert_eq!((is.shape, is.size_bytes), (was.shape, was.size_bytes));
            assert_eq!((is.file_offset - BASE) % ALIGN as u64, 0);
            assert_eq!((is.scale_offset - BASE) % 4 * is.scale_size.min(1), 0);
            spans.push((is.file_offset, is.size_bytes));
            spans.push((is.scale_offset, is.scale_size));
            let codes = old(was.file_offset, was.size_bytes);
            let scales = old(was.scale_offset, was.scale_size);
            let biases = old(was.bias_offset, was.bias_size);
            if name == "wide" {
                assert_eq!(is.dtype, DTYPE_INT4_STRIPS);
                let (rows, cols) = (was.shape.0 as usize, was.shape.1 as usize);
                let (want, pairs) = gpu::pack_int4_strips(codes, scales, biases, rows, cols);
                assert!(new(is.file_offset, is.size_bytes) == want, "{name} codes");
                assert!(new(is.scale_offset, is.scale_size) == pairs, "{name} pairs");
            } else {
                assert_eq!(is.dtype, was.dtype, "{name}");
                assert!(new(is.file_offset, is.size_bytes) == codes, "{name}");
                assert!(new(is.scale_offset, is.scale_size) == scales, "{name}");
                assert!(new(is.bias_offset, is.bias_size) == biases, "{name}");
                spans.push((is.bias_offset, is.bias_size));
            }
        }
        spans.retain(|s| s.1 > 0);
        spans.sort();
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0));
        assert!(!crate::real_forward_layout::readable_resident_dtype(
            "any",
            DTYPE_INT4_STRIPS
        ));
    }
}
