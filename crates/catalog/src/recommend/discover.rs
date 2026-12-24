//! The network arm: which repositories on Hugging Face are worth installing
//! here.
//!
//! **THE FILTER IS THE EXISTING PROBE, AND THAT IS THE WHOLE POINT.** Popular
//! is not the same as runnable: most of the top GGUF repositories are
//! architectures with no decode flow here, or are published only at block
//! types with no kernels. Every candidate goes through
//! [`crate::probe::probe`] unchanged, so a discovered row is refused for the
//! same reason and in the same words `turbospark-model probe` would refuse
//! it, and the accepting path is one this repo already tests.
//!
//! ## Choosing a quantization
//!
//! A popular GGUF repository publishes ten files and the probe refuses to
//! guess between them. Choosing is this module's one real decision, and it is
//! where shoehorn's solve translates into a codebase that installs published
//! artifacts: upstream computes the bits-per-weight a budget affords and
//! synthesizes a mixed-precision file to match, while this picks the largest
//! PUBLISHED file that plausibly fits.
//!
//! The pre-filter is by NAME, and it is deliberately approximate. It exists
//! to avoid reading ten headers, not to decide anything -- the header is what
//! decides, because a file named `Q3_K_M` built with an imatrix contains
//! IQ3_XXS and no Q3_K at all (ROADMAP Phase S measured exactly that). So a
//! name that survives the filter is probed and may still be refused, and a
//! name that does not survive is never probed at all, which is the only cost
//! of being wrong in that direction.
//!
//! ## What it cannot do
//!
//! A GGUF carries llama.cpp's tokenizer representation and this port loads an
//! HF `tokenizer.json`, so a discovered repository needs a SIDECAR repository
//! and nothing in the file list says which one. The card's `base_model` is
//! the answer where it has one; where it does not, the candidate is reported
//! as needing `--sidecar-repo` rather than dropped, because "this would run
//! if you told me where its tokenizer lives" and "this would not run" are
//! different answers and only one of them is a dead end.

use crate::hf::{Client, RepoRef};
use crate::probe::{probe, Verdict};

use super::rank::{rank, suspicious, Evidence};
use super::{fit, Machine, Origin, Recommendation, Shape};

/// How the scan is bounded.
#[derive(Debug, Clone)]
pub struct DiscoverOptions {
    /// How many popular repositories to consider.
    pub scan: usize,
    /// The context window to fit against.
    pub context: u32,
    /// The expert-cache slot policy to fit against. A slot count is half of
    /// what a footprint means (`slots x layers x expert_stride`), so a caller
    /// that resolves slots differently to this scan would rank against a
    /// configuration it will not open under.
    pub slots: model_io::ExpertCacheSlots,
    /// How many repositories to probe at once. Every probe is two or three
    /// small requests and the wall clock is entirely latency, so this is
    /// worth having; it is bounded because the ceiling here is Hugging
    /// Face's patience rather than this machine's.
    pub concurrency: usize,
}

impl Default for DiscoverOptions {
    fn default() -> Self {
        Self {
            scan: 20,
            context: 4096,
            slots: model_io::ExpertCacheSlots::Auto,
            concurrency: 8,
        }
    }
}

/// The block types with kernels here, best quality first.
///
/// Exactly `model_io::EXECUTABLE_GGUF_TYPES`, which a test holds it to: a
/// type missing here is one the app refuses to install. The list is ORDERED,
/// and the order is what makes "the largest that fits" a quality ladder rather
/// than a byte count. `Q4_K` before `IQ4` is deliberate: they are close in
/// size and the K-quant is the better-understood path here.
#[rustfmt::skip]
const QUANT_LADDER: [&str; 28] = [
    "Q8_0", "Q6_K", "Q5_K", "Q5_1", "Q5_0",
    "Q4_K", "IQ4_XS", "IQ4_NL", "MXFP4", "NVFP4", "Q4_1", "Q4_0",
    "Q3_K", "IQ3_S", "IQ3_XXS",
    "Q2_K", "IQ2_S", "IQ2_XS", "IQ2_XXS", "Q2_0", "TQ2_0",
    "IQ1_M", "IQ1_S", "TQ1_0", "Q1_0", "IQ1_XS", "IQ1_XXS", "IQ1_XXXS",
];

/// The lowest rung a scan picks while anything at or above it is published.
/// Below 3 bits quality falls off sharply, and a small machine would otherwise
/// be handed the 1-bit file of a model that streams at 4. Not a statement
/// about what runs: the picker offers every rung.
const SCAN_FLOOR: &str = "IQ3_XXS";

/// Rank popular Hugging Face repositories for this machine.
///
/// Returns candidates in the same [`Recommendation`] shape the catalog arm
/// produces, so a caller can concatenate the two and rank once. Every row
/// here carries [`Evidence::Discovered`], which sorts below every curated row
/// that fits.
pub fn discover(
    client: &Client,
    machine: &Machine,
    options: &DiscoverOptions,
) -> Result<Vec<Recommendation>, String> {
    let repos = client.popular_gguf_repos(options.scan)?;
    let workers = options.concurrency.clamp(1, 16).min(repos.len().max(1));

    let mut out: Vec<Recommendation> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in repos.chunks(repos.len().div_ceil(workers).max(1)) {
            handles.push(scope.spawn(move || {
                chunk
                    .iter()
                    .filter_map(|repo| consider(client, machine, options, repo))
                    .collect::<Vec<_>>()
            }));
        }
        for handle in handles {
            // A panicking worker would otherwise take the whole scan down
            // with it; one unreachable repository is not a reason to lose
            // nineteen good answers.
            if let Ok(mut rows) = handle.join() {
                out.append(&mut rows);
            }
        }
    });

    rank(&mut out, super::Recommendation::key);
    Ok(out)
}

/// One repository, or `None` when it offers nothing this port could run.
fn consider(
    client: &Client,
    machine: &Machine,
    options: &DiscoverOptions,
    listed: &crate::hf::PopularRepo,
) -> Option<Recommendation> {
    let repo = RepoRef::parse(&listed.id).ok()?;
    let files = client.file_list_with_sizes(&repo).ok()?;
    let file = choose_quantization(&files, machine.physical_bytes)?;

    let sidecar = listed
        .base_model
        .as_deref()
        .and_then(|b| RepoRef::parse(b).ok());
    let report = probe(client, &repo, Some(&file.name), sidecar.as_ref()).ok()?;

    let mut notes = report.warnings.clone();
    if sidecar.is_none() {
        notes.push(
            "its card names no base model, so this port has nowhere to fetch a \
             tokenizer.json from; install it with --sidecar-repo pointing at the \
             checkpoint it was converted from."
                .to_string(),
        );
    }
    if let Verdict::Refused(why) = &report.verdict {
        notes.push(why.clone());
    }

    let install_bytes = report.download_bytes.or(file.size).unwrap_or(0);
    let shape = Shape {
        // A GGUF install is close to its source file: the expert blobs are
        // written verbatim and only the small resident core is transcoded.
        install_bytes,
        expert_stride: report.expert_stride,
        arch: report.arch.clone(),
        measured_counted: None,
        mtp_draft: None,
        resident_experts: report.resident_experts(machine.residency_room),
    };
    let mut fitted = fit(
        &shape,
        machine.physical_bytes,
        options.context,
        options.slots,
        machine.load_guard,
    );
    // A refusal upstream of the arithmetic outranks the arithmetic: a model
    // with no decode flow does not "fit" whatever its footprint would be.
    if !report.verdict.is_runnable() {
        fitted.verdict = super::FitVerdict::Refused;
    }

    Some(Recommendation {
        origin: Origin::Discovered {
            repo: listed.id.clone(),
            file: Some(file.name.clone()),
        },
        name: format!("{} ({})", listed.id, quant_label(&file.name)),
        family: report.architecture.clone(),
        // A discovered repository's date is not one this table can vouch for.
        released: None,
        fit: fitted,
        evidence: Evidence::Discovered,
        measured: None,
        chip_measured: None,
        suspicious: suspicious(&listed.id, install_bytes),
        // A discovered repository has no frozen row anywhere, on any chip.
        throughput: None,
        notes,
    })
}

/// The largest file this machine could hold whose name names a block type
/// with kernels, falling back to the smallest such file when none fits.
///
/// The fallback matters and is not a formality: a streamed MoE whose file is
/// larger than memory RUNS, which is what the engine is for, so refusing to
/// even look at one would drop exactly the class of model this port exists to
/// serve. It is the fit arithmetic downstream that decides, on the real
/// shape, not this.
fn choose_quantization(
    files: &[crate::hf::RepoFile],
    physical: u64,
) -> Option<crate::hf::RepoFile> {
    let (mut runnable, _) = gguf_candidates(files);
    runnable.retain(|f| ladder_rank(&f.name).is_some());
    let floor = QUANT_LADDER.iter().position(|label| *label == SCAN_FLOOR);
    let above_floor = |f: &crate::hf::RepoFile| ladder_rank(&f.name) <= floor;
    if runnable.iter().any(above_floor) {
        runnable.retain(above_floor);
    }
    // Ties on size are broken by the ladder, so a repository publishing two
    // files of near-identical length picks the better-understood type.
    runnable.sort_by(|a, b| {
        a.size
            .cmp(&b.size)
            .then(ladder_rank(&b.name).cmp(&ladder_rank(&a.name)))
    });
    runnable
        .iter()
        .rfind(|f| f.size.is_some_and(|s| s <= physical))
        .or_else(|| runnable.first())
        .cloned()
}

/// The GGUFs a listing offers as models, and how many shard parts belong to no
/// complete set.
///
/// A complete split set is ONE candidate under its first part's name, which is
/// what the installer is pointed at (`repack::gguf_shard_names` finds the
/// rest), and it is as large as all its parts. An incomplete one is no
/// candidate, because it installs a fraction of a model that then fails to
/// open. A projector or a draft head is no candidate either.
fn gguf_candidates(files: &[crate::hf::RepoFile]) -> (Vec<crate::hf::RepoFile>, usize) {
    let mut candidates = Vec::new();
    let mut skipped = 0;
    let mut sets = std::collections::BTreeMap::<(&str, usize), Vec<(usize, Option<u64>)>>::new();
    for file in files {
        if !file.name.ends_with(".gguf") || crate::quant::is_companion_gguf(&file.name) {
            continue;
        }
        match shard_part(&file.name) {
            Some((stem, index, count)) => sets
                .entry((stem, count))
                .or_default()
                .push((index, file.size)),
            // Named like a part, but not in the spelling the installer expands.
            None if file.name.contains("-of-0") => skipped += 1,
            None => candidates.push(file.clone()),
        }
    }
    for ((stem, count), mut parts) in sets {
        parts.sort_unstable();
        if !parts.iter().map(|(index, _)| *index).eq(1..=count) {
            skipped += parts.len();
            continue;
        }
        candidates.push(crate::hf::RepoFile {
            name: format!("{stem}-00001-of-{count:05}.gguf"),
            // One unsized part makes the total unknown, never smaller.
            size: parts
                .iter()
                .try_fold(0u64, |total, (_, size)| total.checked_add(*size.as_ref()?)),
        });
    }
    (candidates, skipped)
}

/// `(stem, index, count)` of a `<stem>-00001-of-00003.gguf` part. Five digits
/// exactly, the one spelling `repack::gguf_shard_names` expands.
fn shard_part(name: &str) -> Option<(&str, usize, usize)> {
    let number = |text: &str| {
        (text.len() == 5 && text.bytes().all(|b| b.is_ascii_digit()))
            .then(|| text.parse::<usize>().ok())
            .flatten()
    };
    let (part, count) = name.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, index) = part.rsplit_once('-')?;
    Some((stem, number(index)?, number(count)?))
}

/// Every `.gguf` a repository publishes, with the quantization its name
/// declares, ordered best-quality first.
///
/// **THIS IS A LISTING AND NOT A CHOICE.** `choose_quantization` answers
/// "what should a scan pick"; this answers "what is on offer", which is a
/// different question with a different failure mode -- a picker showing three
/// of a repository's eight files reads as the repository having three, so a
/// file naming a type with no kernels is LISTED with `executable: false`
/// rather than filtered away. What refuses it is the probe, in the words the
/// probe already uses.
///
/// One API call and no header reads, so it is cheap enough to populate a menu
/// on open. A fit needs an `ArchConfig`, which needs a header read per file,
/// so a caller probes the file the user actually picks.
///
/// A complete split set is one entry (`gguf_candidates`). Parts of an
/// incomplete one are COUNTED rather than merely dropped, because a repository
/// that publishes nothing else would otherwise present an empty picker, which
/// reads as "no GGUF here" instead of "this set is missing parts". Vision
/// projectors and draft heads are not models, so they are not listed at all.
pub fn gguf_variants(client: &Client, repo: &RepoRef) -> Result<GgufVariants, String> {
    let files = client.file_list_with_sizes(repo)?;
    Ok(gguf_variants_from_files(&files))
}

/// [`gguf_variants`] over a listing the caller already holds, so a flow that
/// needs the file list for something else does not pay for a second API call.
pub fn gguf_variants_from_files(files: &[crate::hf::RepoFile]) -> GgufVariants {
    let (candidates, sharded_skipped) = gguf_candidates(files);
    let mut variants: Vec<GgufVariant> = candidates
        .into_iter()
        .map(|f| {
            let rank = ladder_rank(&f.name);
            GgufVariant {
                file: f.name,
                bytes: f.size,
                quant_label: rank.map(|i| QUANT_LADDER[i].to_string()),
                ladder_rank: rank,
                executable: rank.is_some(),
            }
        })
        .collect();
    // Best quality first, and an unrecognized type last rather than first --
    // `None` sorts below `Some` on `Option`, which is the wrong end for a
    // menu, so the key is built explicitly.
    variants.sort_by_key(|v| (v.ladder_rank.unwrap_or(usize::MAX), v.file.clone()));

    GgufVariants {
        variants,
        sharded_skipped,
    }
}

/// One publishable `.gguf` in a repository. See [`gguf_variants`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufVariant {
    /// The file to install. For a split set, its first part.
    pub file: String,
    /// The whole variant, every part of a split set included. `None` when
    /// Hugging Face reported no length for some of it, never 0.
    pub bytes: Option<u64>,
    /// The `QUANT_LADDER` entry the filename names, or `None` when it names
    /// none. `Q4_K_M` is a FILE-NAME label rather than a ggml type, so this is
    /// what the name declares and not what the header contains.
    pub quant_label: Option<String>,
    pub ladder_rank: Option<usize>,
    /// Whether the type this name declares has kernels here.
    pub executable: bool,
}

/// The result of [`gguf_variants`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufVariants {
    pub variants: Vec<GgufVariant>,
    /// How many `.gguf` files were parts of an incomplete shard set, and so
    /// unpickable.
    pub sharded_skipped: usize,
}

/// Where a filename sits on [`QUANT_LADDER`], or `None` when it names no
/// executable type. The nearest path component that names one decides.
fn ladder_rank(name: &str) -> Option<usize> {
    name.rsplit('/').find_map(|part| {
        crate::quant::quant_tokens(part)
            .into_iter()
            .filter_map(token_rank)
            .min()
    })
}

/// The rung of the type a file-name token stands for. Many tokens are
/// llama.cpp file types, which are mixes: they take the rung of the type most
/// of the file is stored in.
fn token_rank(token: &str) -> Option<usize> {
    let block_type = match token {
        // Q8_0 with its most sensitive tensors in 16 bits. There is no Q8_K
        // file type, and the ggml type has no kernel.
        "Q8_K_XL" => "Q8_0",
        "IQ3_M" | "IQ3_XS" => "IQ3_S",
        "IQ2_M" => "IQ2_S",
        _ => ["_XL", "_L", "_M", "_S"]
            .iter()
            .find_map(|size| token.strip_suffix(size).filter(|k| k.ends_with("_K")))
            .unwrap_or(token),
    };
    QUANT_LADDER.iter().position(|label| *label == block_type)
}

/// The quantization a filename names, for display.
fn quant_label(name: &str) -> &'static str {
    ladder_rank(name).map(|i| QUANT_LADDER[i]).unwrap_or("?")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::RepoFile;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn file(name: &str, size: u64) -> RepoFile {
        RepoFile {
            name: name.to_string(),
            size: Some(size),
        }
    }

    /// The real file list of `Qwen/Qwen3-30B-A3B-GGUF`, read live
    /// 2026-08-18. Its sizes are the published ones.
    fn qwen3_30b() -> Vec<RepoFile> {
        vec![
            file(".gitattributes", 1823),
            file("Qwen3-30B-A3B-Q4_K_M.gguf", 18_556_685_824),
            file("Qwen3-30B-A3B-Q5_0.gguf", 21_080_509_952),
            file("Qwen3-30B-A3B-Q5_K_M.gguf", 21_725_580_800),
            file("Qwen3-30B-A3B-Q6_K.gguf", 25_092_531_712),
        ]
    }

    /// The ladder names exactly the types with kernels, so a type that gains
    /// or loses one cannot leave the picker saying the opposite.
    #[test]
    fn the_ladder_is_the_executable_types() {
        let mut ladder: Vec<String> = QUANT_LADDER
            .iter()
            .map(|label| label.to_ascii_lowercase())
            .collect();
        ladder.sort();
        let mut executable: Vec<String> = model_io::EXECUTABLE_GGUF_TYPES
            .iter()
            .map(|name| name.to_string())
            .collect();
        executable.sort();
        assert_eq!(ladder, executable);
        // And a file named after any of them lands on its own rung.
        for (rung, label) in QUANT_LADDER.iter().enumerate() {
            assert_eq!(ladder_rank(&format!("m-{label}.gguf")), Some(rung));
        }
    }

    /// Every GGUF the curated table installs is one the picker lists and calls
    /// executable, whatever separator or file type its name uses.
    #[test]
    fn every_curated_gguf_file_has_a_ladder_rank() {
        let catalog = crate::Catalog::embedded().expect("embedded catalog");
        let unranked: Vec<&str> = catalog
            .entries()
            .filter_map(|entry| entry.source.file.as_deref())
            .filter(|file| file.ends_with(".gguf"))
            .filter(|file| ladder_rank(file).is_none() || crate::quant::is_companion_gguf(file))
            .collect();
        assert!(unranked.is_empty(), "{unranked:?}");
    }

    #[test]
    fn a_name_is_ranked_by_its_whole_quantization_token() {
        for (name, label) in [
            ("m-Q5_0.gguf", "Q5_0"),
            ("m-Q2_K.gguf", "Q2_K"),
            ("m-Q3_K_L.gguf", "Q3_K"),
            ("m.Q8_0.gguf", "Q8_0"),
            ("m_Q4_K_M.gguf", "Q4_K"),
            ("m-IQ3_XXS.gguf", "IQ3_XXS"),
            // llama.cpp file types that are mixes of the types beside them.
            ("m-IQ3_M.gguf", "IQ3_S"),
            ("m-IQ2_M.gguf", "IQ2_S"),
            ("m-UD-Q8_K_XL.gguf", "Q8_0"),
            // A second token that names no type here does not hide the first.
            ("m-f16-Q4_K_M.gguf", "Q4_K"),
        ] {
            assert_eq!(quant_label(name), label, "{name}");
        }
        // The ARM-packed layouts share a prefix with Q4_0 and have no kernel.
        for name in [
            "m-Q4_0_4_4.gguf",
            "m-Q4_0_4_8.gguf",
            "m-Q4_0_8_8.gguf",
            "m-BF16.gguf",
            "weights.gguf",
        ] {
            assert!(ladder_rank(name).is_none(), "{name}");
        }
    }

    /// The largest that fits, and the fallback when none does. A 64 GB
    /// machine takes the Q6_K; a 19 GB machine cannot hold it and takes the
    /// Q4_K_M; an 8 GB machine holds none of them and still gets the
    /// smallest rather than nothing, because a streamed MoE larger than
    /// memory is the case this engine exists for.
    #[test]
    fn the_largest_fitting_quantization_wins_and_the_smallest_is_the_fallback() {
        let files = qwen3_30b();
        for (memory, chosen) in [
            (64, "Qwen3-30B-A3B-Q6_K.gguf"),
            (20, "Qwen3-30B-A3B-Q5_0.gguf"),
            (19, "Qwen3-30B-A3B-Q4_K_M.gguf"),
            (8, "Qwen3-30B-A3B-Q4_K_M.gguf"),
        ] {
            assert_eq!(
                choose_quantization(&files, memory * GIB).unwrap().name,
                chosen,
                "{memory} GiB"
            );
        }
        // A repository with nothing executable in it is not a candidate.
        assert!(choose_quantization(&[file("m-BF16.gguf", 1)], 64 * GIB).is_none());
        assert!(choose_quantization(&[file("README.md", 1)], 64 * GIB).is_none());
    }

    /// The scan does not hand a small machine a 1- or 2-bit file while a
    /// better one is published, but takes it when nothing better is.
    #[test]
    fn a_very_low_bit_file_is_chosen_only_when_it_is_all_there_is() {
        let both = vec![
            file("m-IQ1_S.gguf", 4 * GIB),
            file("m-Q2_K.gguf", 6 * GIB),
            file("m-Q4_K_M.gguf", 20 * GIB),
        ];
        assert_eq!(
            choose_quantization(&both, 8 * GIB).unwrap().name,
            "m-Q4_K_M.gguf"
        );
        assert_eq!(
            choose_quantization(&both[..2], 8 * GIB).unwrap().name,
            "m-Q2_K.gguf"
        );
        // The floor is the scan's and not the picker's.
        assert!(gguf_variants_from_files(&both)
            .variants
            .iter()
            .all(|variant| variant.executable));
    }

    /// `ggml-org/pixtral-12b-GGUF`, read live 2026-12-23. The projector ties
    /// with the text model on quantization and sorts first by name.
    fn pixtral_12b() -> Vec<RepoFile> {
        vec![
            file("mmproj-pixtral-12b-Q8_0.gguf", 463_091_616),
            file("mmproj-pixtral-12b-f16.gguf", 870_070_176),
            file("pixtral-12b-Q2_K.gguf", 4_791_047_808),
            file("pixtral-12b-Q4_K_M.gguf", 7_477_204_608),
            file("pixtral-12b-Q8_0.gguf", 13_022_369_408),
            file("pixtral-12b-f16.gguf", 24_504_276_608),
        ]
    }

    #[test]
    fn a_vision_projector_is_never_a_variant() {
        let found = gguf_variants_from_files(&pixtral_12b());
        assert_eq!(found.variants[0].file, "pixtral-12b-Q8_0.gguf");
        assert_eq!(found.variants.len(), 4);
        for name in [
            "mmproj-BF16.gguf",
            "llava-v1.5-7b-mmproj-Q8_0.gguf",
            "sub/model.mmproj-Q8_0.gguf",
            "MMPROJ_model-Q8_0.gguf",
        ] {
            assert!(
                gguf_variants_from_files(&[file(name, 1)])
                    .variants
                    .is_empty(),
                "{name}"
            );
        }
    }

    /// Draft heads published beside a model are not models either:
    /// `ggml-org/gpt-oss-20b-GGUF` and `unsloth/Qwen4-35B-A3B-GGUF`, 2026-12-23.
    #[test]
    fn a_draft_head_is_never_a_variant() {
        let found = gguf_variants_from_files(&[
            file("eagle3-gpt-oss-20b-Q8_0.gguf", 921_488_000),
            file("gpt-oss-20b-MXFP4.gguf", 12_109_566_624),
            file("MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", 431_124_544),
            file("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", 2_006_805_984),
        ]);
        assert_eq!(found.variants.len(), 1);
        assert_eq!(found.variants[0].file, "gpt-oss-20b-MXFP4.gguf");
    }

    /// `Qwen/Qwen3-VL-30B-A3B-Instruct-GGUF`, read live 2026-12-23. Both text
    /// files exceed 16 GiB, so the only file that "fits" is the projector.
    #[test]
    fn the_smallest_text_file_is_the_fallback_beside_a_small_projector() {
        let files = [
            file("Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf", 18_556_687_168),
            file("Qwen3VL-30B-A3B-Instruct-Q8_0.gguf", 32_483_932_992),
            file("mmproj-Qwen3VL-30B-A3B-Instruct-F16.gguf", 1_083_499_584),
            file("mmproj-Qwen3VL-30B-A3B-Instruct-Q8_0.gguf", 712_148_928),
        ];
        assert_eq!(
            choose_quantization(&files, 16 * GIB).unwrap().name,
            "Qwen3VL-30B-A3B-Instruct-Q4_K_M.gguf"
        );
    }

    /// A complete split set is one candidate, named by the part the installer
    /// is pointed at and sized by all of them.
    #[test]
    fn a_complete_shard_set_is_one_variant_with_the_summed_size() {
        let sharded = vec![
            file("Q4/big-Q4_K_M-00001-of-00002.gguf", 9_000_000_000),
            file("Q4/big-Q4_K_M-00002-of-00002.gguf", 5_000_000_000),
        ];
        let found = gguf_variants_from_files(&sharded);
        assert_eq!(found.sharded_skipped, 0);
        assert_eq!(found.variants.len(), 1);
        let variant = &found.variants[0];
        assert_eq!(variant.file, "Q4/big-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(variant.bytes, Some(14_000_000_000));
        assert!(variant.executable);

        let chosen = choose_quantization(&sharded, 64 * GIB).unwrap();
        assert_eq!(chosen.name, "Q4/big-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(chosen.size, Some(14_000_000_000));

        // The set is judged on its total, not on its first part.
        let mut mixed = sharded.clone();
        mixed.push(file("small-Q3_K_M.gguf", 8_000_000_000));
        assert_eq!(
            choose_quantization(&mixed, 10 * GIB).unwrap().name,
            "small-Q3_K_M.gguf"
        );

        // One unsized part leaves the total unknown, never understated.
        let mut unsized_part = sharded;
        unsized_part[1].size = None;
        assert_eq!(
            gguf_variants_from_files(&unsized_part).variants[0].bytes,
            None
        );
    }

    /// **AN INCOMPLETE SHARD SET IS NOT A CANDIDATE.** Installing part of one
    /// installs a fraction of a model that then fails to open.
    #[test]
    fn an_incomplete_shard_set_is_counted_and_not_offered() {
        let incomplete = vec![
            file("big-Q4_K_M-00001-of-00005.gguf", 9_000_000_000),
            file("big-Q4_K_M-00002-of-00005.gguf", 9_000_000_000),
        ];
        assert!(choose_quantization(&incomplete, 64 * GIB).is_none());
        let found = gguf_variants_from_files(&incomplete);
        assert!(found.variants.is_empty());
        assert_eq!(found.sharded_skipped, 2);
        // A count no listing could hold is refused without walking it.
        let hostile = [file("m-Q4_K_M-00001-of-99999.gguf", 1)];
        assert_eq!(gguf_variants_from_files(&hostile).sharded_skipped, 1);
        // And a single file of the same quantization beside them is chosen.
        let mut mixed = incomplete;
        mixed.push(file("small-Q4_K_M.gguf", 4_000_000_000));
        assert_eq!(
            choose_quantization(&mixed, 64 * GIB).unwrap().name,
            "small-Q4_K_M.gguf"
        );
    }

    /// Two files of the same size resolve by quality rather than by
    /// whichever the file list happened to sort first.
    #[test]
    fn a_size_tie_is_broken_by_the_quality_ladder() {
        let tied = vec![
            file("m-IQ4_XS.gguf", 4_000_000_000),
            file("m-Q4_K_M.gguf", 4_000_000_000),
        ];
        assert_eq!(
            choose_quantization(&tied, 64 * GIB).unwrap().name,
            "m-Q4_K_M.gguf"
        );
    }
}
