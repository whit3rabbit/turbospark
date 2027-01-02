//! The embedded catalog's structural invariants.
//!
//! Every assertion here is about the TABLE rather than about the network, so
//! this runs in the default suite. What it cannot see is whether the rows
//! still describe reality; `catalog_network.rs` is that, and it is
//! `#[ignore]`d.

use turbospark_catalog::{Catalog, SourceKind, Status};

struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl std::ops::Deref for TempDir {
    type Target = std::path::Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<std::path::Path> for TempDir {
    fn as_ref(&self) -> &std::path::Path {
        &self.0
    }
}

#[test]
fn the_embedded_catalog_parses_and_every_row_validates() {
    let catalog = Catalog::embedded().expect("the embedded models.json parses");
    assert!(
        catalog.len() >= 10,
        "the curated table lost rows: {}",
        catalog.len()
    );
    for entry in catalog.entries() {
        entry
            .validate()
            .unwrap_or_else(|e| panic!("row {} does not validate: {e}", entry.alias));
    }
}

/// The app's Featured tab is the default Discover view, so the embedded table
/// must feature something, and two rows sharing a rank would leave their order
/// to alias spelling rather than to whoever picked them.
#[test]
fn the_featured_rows_exist_and_have_distinct_ranks() {
    let catalog = Catalog::embedded().expect("the embedded models.json parses");
    let mut ranks: Vec<(u16, &str)> = catalog
        .entries()
        .filter_map(|e| e.featured_rank.map(|r| (r, e.alias.as_str())))
        .collect();
    assert!(
        !ranks.is_empty(),
        "no row is featured; the app's default tab would be empty"
    );
    ranks.sort();
    for pair in ranks.windows(2) {
        assert_ne!(
            pair[0].0, pair[1].0,
            "{} and {} share featured rank {}",
            pair[0].1, pair[1].1, pair[0].0
        );
    }
}

/// `upstream` groups quantizations of one model, and `released` is read from
/// it, so two rows naming one upstream must carry one date. A row that names
/// an upstream must be dated, and every date must be a real `YYYY-MM-DD`
/// (string order is what `recommend --newest` sorts by).
#[test]
fn rows_sharing_an_upstream_share_one_valid_release_date() {
    let catalog = Catalog::embedded().expect("the embedded models.json parses");
    let mut by_upstream: std::collections::BTreeMap<&str, (&str, &str)> = Default::default();
    for entry in catalog.entries() {
        if let Some(date) = entry.released.as_deref() {
            let parts: Vec<&str> = date.split('-').collect();
            let valid = parts.len() == 3
                && parts[0].len() == 4
                && parts[1].len() == 2
                && parts[2].len() == 2
                && parts.iter().all(|p| p.bytes().all(|b| b.is_ascii_digit()))
                && (1..=12).contains(&parts[1].parse::<u32>().unwrap_or(0))
                && (1..=31).contains(&parts[2].parse::<u32>().unwrap_or(0));
            assert!(
                valid,
                "{}: released {date:?} is not YYYY-MM-DD",
                entry.alias
            );
        }
        let Some(upstream) = entry.upstream.as_deref() else {
            continue;
        };
        assert!(
            upstream.split('/').count() == 2 && !upstream.contains(' '),
            "{}: upstream {upstream:?} is not owner/name",
            entry.alias
        );
        let date = entry
            .released
            .as_deref()
            .unwrap_or_else(|| panic!("{} names an upstream but no date", entry.alias));
        if let Some((first, seen)) = by_upstream.insert(upstream, (entry.alias.as_str(), date)) {
            assert_eq!(
                seen, date,
                "{first} and {} share {upstream} but not a release date",
                entry.alias
            );
        }
    }
}

/// The two newest families the welcome screen leads with must be dated, or
/// its Latest order silently drops them below every dated row.
#[test]
fn the_newest_families_are_dated() {
    let catalog = Catalog::embedded().expect("the embedded models.json parses");
    for (prefix, upstream) in [
        ("qwen4-35b-a3b", "Qwen/Qwen4-35B-A3B"),
        ("inkling2-mini", "thinkingmachines/Inkling-2-Mini"),
    ] {
        let rows: Vec<_> = catalog
            .entries()
            .filter(|e| {
                e.alias.starts_with(prefix) && e.kind == turbospark_catalog::EntryKind::Model
            })
            .collect();
        assert!(!rows.is_empty(), "no {prefix} rows");
        for row in rows {
            assert_eq!(row.upstream.as_deref(), Some(upstream), "{}", row.alias);
            assert!(row.released.is_some(), "{} is undated", row.alias);
        }
    }
}

/// The family string is what `list` and `info` print and what a reader will
/// match against `docs/MODEL_FAMILY.md`. A typo there is invisible until
/// somebody greps for it, so it is pinned against the real enum.
#[test]
fn every_row_names_a_family_this_port_actually_has() {
    let known: Vec<&str> = model_io::all_known_architectures()
        .iter()
        .map(|a| a.family.as_str())
        .collect();
    for entry in Catalog::embedded().unwrap().entries() {
        assert!(
            known.contains(&entry.family.as_str()),
            "row {} claims family {:?}, which is not a ModelFamily here. Known: {known:?}",
            entry.alias,
            entry.family
        );
    }
}

/// GGUF rows whose weights repo also ships the HF tokenizer files. SimeronAI
/// publishes safetensors, GGUFs and `tokenizer.json` in one repo.
const SAME_REPO_GGUF_SIDECARS: &[&str] = &["marlin4b", "marlin9b"];

/// **The rule this test exists for is the expensive one** (AGENTS.md
/// Gotcha 47): a GGUF carries llama.cpp's tokenizer representation, not an HF
/// `tokenizer.json`, so its sidecars come from another repository unless the
/// row is listed in `SAME_REPO_GGUF_SIDECARS`. A row
/// that leaves `sidecars.repo` defaulted is claiming something impossible and
/// would 404 after the stream rather than before it.
#[test]
fn every_gguf_row_takes_its_sidecars_from_another_repo() {
    for entry in Catalog::embedded().unwrap().entries() {
        if entry.source.kind != SourceKind::Gguf {
            continue;
        }
        assert!(
            entry.sidecars.repo.is_some(),
            "gguf row {} must name a sidecar repo",
            entry.alias
        );
        if SAME_REPO_GGUF_SIDECARS.contains(&entry.alias.as_str()) {
            assert_eq!(
                entry.sidecar_repo(),
                entry.source.repo,
                "{} is listed as shipping its own sidecars but takes them from elsewhere",
                entry.alias
            );
        } else {
            assert_ne!(
                entry.sidecar_repo(),
                entry.source.repo,
                "gguf row {}'s sidecar repo is its own weights repo, which must be \
                 listed in SAME_REPO_GGUF_SIDECARS with its reason",
                entry.alias
            );
        }
        assert!(
            entry.source.file.is_some(),
            "gguf row {} must name a file",
            entry.alias
        );
    }
}

/// MLX rows whose own repository lacks a file the tokenizer needs, so the
/// sidecars come from another repo. The `qwen4-35b-a3b-oq*` rows: the oQ conversions
/// ship `tiktoken.model` and no `tokenizer.json`; unsloth's MLX repo has it.
const CROSS_REPO_MLX_SIDECARS: &[&str] = &[
    "qwen4-35b-a3b-oq3e",
    "qwen4-35b-a3b-oq4e",
    "qwen4-35b-a3b-oq5e",
];

/// An MLX row is the mirror: one repository holds both, and naming a file
/// would be meaningless because the walk reads the shard index.
#[test]
fn every_mlx_row_is_self_contained_and_names_no_file() {
    for entry in Catalog::embedded().unwrap().entries() {
        if entry.source.kind != SourceKind::Mlx {
            continue;
        }
        assert!(
            entry.source.file.is_none(),
            "mlx row {} names a file",
            entry.alias
        );
        if CROSS_REPO_MLX_SIDECARS.contains(&entry.alias.as_str()) {
            assert_ne!(
                entry.sidecar_repo(),
                entry.source.repo,
                "{} is listed as taking sidecars from elsewhere but does not",
                entry.alias
            );
            continue;
        }
        assert_eq!(
            entry.sidecar_repo(),
            entry.source.repo,
            "mlx row {} takes sidecars from elsewhere, which is legal but must be \
             listed in CROSS_REPO_MLX_SIDECARS with its reason",
            entry.alias
        );
    }
}

/// **The sidecar list is per REPOSITORY and this asserts that it varies.**
/// `ternary27b` and `qwen38-27b` are ONE architecture and their file lists
/// are near-inverses: the first ships `merges.txt` and no
/// `generation_config.json`, the second the reverse. If this test ever goes
/// green because both lists became identical, somebody has copied one to the
/// other and a 20-minute stream is about to fail at the end.
#[test]
fn two_checkpoints_of_one_architecture_have_different_sidecar_lists() {
    let catalog = Catalog::embedded().unwrap();
    let ternary = catalog.get("ternary27b").expect("ternary27b row");
    let qwen38 = catalog.get("qwen38-27b").expect("qwen38-27b row");
    assert_eq!(ternary.family, qwen38.family, "these share an architecture");
    assert_ne!(
        ternary.sidecars.files, qwen38.sidecars.files,
        "the two lists are identical, which means one was copied from the other"
    );
    assert!(ternary.sidecars.files.iter().any(|f| f == "merges.txt"));
    assert!(!ternary
        .sidecars
        .files
        .iter()
        .any(|f| f == "generation_config.json"));
    assert!(!qwen38.sidecars.files.iter().any(|f| f == "merges.txt"));
    assert!(qwen38
        .sidecars
        .files
        .iter()
        .any(|f| f == "generation_config.json"));
}

/// **A GGUF install is not a compression step, so its `install_bytes` may not
/// sit below its `download_bytes`.**
///
/// The walk copies quantized expert bytes through VERBATIM and only transcodes
/// the small F32 resident core, so the two figures are equal in practice --
/// measured on the real TinyLlama pull, where a 904,385,920-byte GGUF produced
/// a 904,385,920-byte install. The field's job is the free-space warning,
/// where being generous is harmless and being short is not, and hand-estimated
/// figures drifted 6-8% UNDER on four rows before this test existed: on the
/// 26.9 GB Gemma Q8_0 row that is a two-gigabyte understatement of what a pull
/// needs.
///
/// MLX rows are deliberately exempt. They legitimately shrink, because the
/// walk drops the vision tower -- `bonsai27b` installs 3.9 GB from a 5.1 GB
/// checkpoint, and 333 vision tensors are 0.858 GiB of the difference.
///
/// **A GGUF WALK CAN SHRINK TOO, AND TWO ROWS NOW DO**, which is why an
/// `install_bytes` exactly equal to a `download_bytes` is a deliberate
/// rounding here rather than a copied figure. `ornith9b` really installs
/// 189,503 bytes UNDER its download (the F32-to-BF16 transcode of 177
/// tensors), and `ornith35b-gguf` 953 MB under (its source declares an MTP
/// block and `plan::classify` skips every `blk.<n>` at or above the trunk
/// count by name, so 256 experts never land). Neither is a reason to relax
/// this assertion: the field's contract is "approximate in the generous
/// direction only", so declaring the download size is both permitted and
/// conservative, and the measured truth is recorded in each row's `notes`.
/// Relaxing it would need a measured-install field the schema does not have,
/// and would give back the guard that caught four understated rows.
#[test]
fn a_gguf_rows_install_is_never_smaller_than_its_download() {
    for entry in Catalog::embedded().unwrap().entries() {
        if entry.source.kind != SourceKind::Gguf {
            continue;
        }
        assert!(
            entry.install_bytes >= entry.download_bytes,
            "{}: install_bytes {} is under download_bytes {}. A GGUF walk copies \
             expert bytes verbatim, so the install is at least as large; an \
             understated figure short-changes the free-space check.",
            entry.alias,
            entry.install_bytes,
            entry.download_bytes
        );
    }
}

/// A `verified` row claims a frozen number exists, so it has to name the test
/// that asserts it. Nothing else in the repo links the two.
#[test]
fn every_verified_row_names_at_least_one_gate() {
    for entry in Catalog::embedded().unwrap().entries() {
        if entry.status == Status::Verified {
            assert!(
                !entry.gates.is_empty(),
                "row {} claims `verified` and names no gate target",
                entry.alias
            );
        }
    }
}

/// A `caveat` row exists BECAUSE of its note, so an empty one is a row that
/// says "something is wrong" and does not say what.
#[test]
fn every_caveat_row_explains_itself() {
    for entry in Catalog::embedded().unwrap().entries() {
        if entry.status == Status::Caveat {
            let notes = entry
                .notes
                .as_deref()
                .unwrap_or_else(|| panic!("caveat row {} has no notes", entry.alias));
            assert!(notes.len() > 40, "row {}'s note is too thin", entry.alias);
        }
    }
}

#[test]
fn curated_qwen25_gguf_artifacts_are_immutable() {
    let is_commit =
        |revision: &str| revision.len() == 40 && revision.chars().all(|c| c.is_ascii_hexdigit());
    let catalog = Catalog::embedded().unwrap();
    let rows: Vec<_> = catalog
        .entries()
        .filter(|entry| entry.alias.starts_with("qwen25-7b-q"))
        .collect();
    assert!(
        !rows.is_empty(),
        "the curated Qwen2.5 GGUF rows disappeared"
    );
    for entry in rows {
        assert!(
            is_commit(&entry.source.revision),
            "row {} has mutable weights revision {:?}",
            entry.alias,
            entry.source.revision
        );
        assert!(
            is_commit(entry.sidecar_revision()),
            "row {} has mutable sidecar revision {:?}",
            entry.alias,
            entry.sidecar_revision()
        );
    }
}

/// A pinned row's revision must be a commit sha, because the whole value of
/// pinning is that the bytes cannot move under a frozen number. Rows at
/// `main` float on purpose (their publishers offer nothing else) and are
/// allowed; what is refused is a revision that is neither.
#[test]
fn a_revision_is_either_a_commit_sha_or_the_literal_main() {
    let is_pinned = |rev: &str| {
        rev == "main" || (rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit()))
    };
    for entry in Catalog::embedded().unwrap().entries() {
        assert!(
            is_pinned(&entry.source.revision),
            "row {}'s revision {:?} is neither `main` nor a 40-character sha",
            entry.alias,
            entry.source.revision
        );
        if let Some(mtp) = &entry.mtp {
            assert!(
                is_pinned(&mtp.revision),
                "row {}'s mtp.revision {:?} is neither `main` nor a 40-character sha",
                entry.alias,
                mtp.revision
            );
        }
    }
}

/// **`mtp.repo` must be a DIFFERENT repository from `source.repo`.** The
/// whole reason a row carries one is that `source`'s own conversion drops
/// the head; naming the same repo twice would ask the walk to find `mtp.*`
/// tensors in bytes already established to lack them.
#[test]
fn an_mtp_source_names_a_different_repository_from_the_trunk() {
    let catalog = Catalog::embedded().unwrap();
    let row = catalog.get("qwen38-27b-mtp").expect("qwen38-27b-mtp row");
    let mtp = row
        .mtp
        .as_ref()
        .expect("qwen38-27b-mtp names an mtp source");
    assert_ne!(mtp.repo, row.source.repo);
    assert_eq!(mtp.repo, "Qwen/Qwen3.8-27B");
    // The trunk itself is unchanged from qwen38-27b: same repo, same pin,
    // same tokenizer sidecars. Only the mtp field is new.
    let headless = catalog.get("qwen38-27b").expect("qwen38-27b row");
    assert_eq!(row.source, headless.source);
    assert_eq!(row.sidecars, headless.sidecars);
    assert!(
        headless.mtp.is_none(),
        "the headless row must name no mtp source"
    );
}

/// **A GGUF head file is the one case `mtp.repo` may equal `source.repo`.**
/// unsloth ships the qwen4exp head as its own GGUF in the trunk's repository,
/// at a later revision, so the row pins both revisions and the file; the
/// trunk stays the headless row's, byte for byte.
#[test]
fn the_qwen4_mtp_row_pins_the_head_file_at_its_own_revision() {
    let catalog = Catalog::embedded().unwrap();
    let row = catalog
        .get("qwen4-35b-a3b-q4kxl-mtp")
        .expect("qwen4-35b-a3b-q4kxl-mtp row");
    let mtp = row.mtp.as_ref().expect("the row names an mtp source");
    assert_eq!(mtp.repo, row.source.repo);
    assert_eq!(mtp.revision, "252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c");
    assert_ne!(mtp.revision, row.source.revision);
    assert_eq!(mtp.file.as_deref(), Some("MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"));
    assert_eq!(row.source.kind, SourceKind::Gguf);
    let headless = catalog
        .get("qwen4-35b-a3b-q4kxl")
        .expect("qwen4-35b-a3b-q4kxl row");
    assert_eq!(row.source, headless.source);
    assert_eq!(row.sidecars, headless.sidecars);
    assert!(headless.mtp.is_none());
    // The plan carries the file, so the GGUF walk grafts rather than merges.
    let plan = turbospark_catalog::InstallPlan::from_entry(row);
    assert_eq!(plan.mtp_file, mtp.file);
    assert_eq!(
        plan.mtp.as_ref().map(|m| m.revision.as_str()),
        Some(mtp.revision.as_str())
    );
    // A row without a file keeps the different-repository rule.
    let plain = turbospark_catalog::InstallPlan::from_entry(
        catalog.get("qwen38-27b-mtp").expect("qwen38-27b-mtp row"),
    );
    assert!(plain.mtp.is_some() && plain.mtp_file.is_none());
}

/// Ajax keeps its adapter and its head in the weights' own repository, so a
/// row that dropped either would still install and talk.
#[test]
fn the_ajax_rows_merge_their_adapter_and_carry_their_head() {
    let catalog = Catalog::embedded().unwrap();
    for alias in ["ajax-9b-4bit", "ajax-9b-8bit"] {
        let row = catalog.get(alias).expect(alias);
        let plan = turbospark_catalog::InstallPlan::from_entry(row);
        assert_eq!(plan.adapter.as_ref(), Some(&plan.weights), "{alias}");
        assert_eq!(plan.adapter_dir.as_deref(), Some("ajax-adapter"));
        assert_eq!(plan.mtp.as_ref(), Some(&plan.weights), "{alias}");
        assert_eq!(plan.mtp_file.as_deref(), Some("mtp.safetensors"));
        let mut gguf = row.clone();
        gguf.source.kind = SourceKind::Gguf;
        gguf.source.file = Some("m.gguf".to_string());
        gguf.sidecars.repo = Some(row.source.repo.clone());
        gguf.sidecars.revision = Some(row.source.revision.clone());
        gguf.mtp = None;
        let err = gguf.validate().unwrap_err();
        assert!(err.contains("mlx model row only"), "{err}");
    }
    assert_eq!(
        catalog.resolve_name("ajax").map(|e| e.alias.as_str()),
        Some("ajax-9b-4bit")
    );
}

/// A head file is in its row's own format, GGUF or safetensors, and without a
/// file the same-repository rule still holds.
#[test]
fn an_mtp_file_is_validated_against_the_row_kind() {
    let row = |kind: &str, file: Option<&str>, mtp_repo: &str| {
        let file_field = match file {
            Some(f) => format!(r#", "file": "{f}""#),
            None => String::new(),
        };
        let source_file = if kind == "gguf" {
            r#", "file": "m.gguf""#
        } else {
            ""
        };
        format!(
            r#"{{"schema_version": 1, "models": [{{
                "alias": "custom-mtp-row",
                "name": "x",
                "family": "qwen4exp",
                "source": {{"kind": "{kind}", "repo": "o/trunk", "revision": "main"{source_file}}},
                "sidecars": {{"repo": "o/trunk", "revision": "main", "files": ["tokenizer.json"]}},
                "download_bytes": 1,
                "install_bytes": 1,
                "status": "runs",
                "mtp": {{"repo": "{mtp_repo}", "revision": "main"{file_field}}}
            }}]}}"#
        )
    };
    let load = |text: String| {
        let dir = TempDir(std::env::temp_dir().join(format!(
            "turbospark-catalog-mtp-file-{}-{}",
            std::process::id(),
            text.len()
        )));
        std::fs::create_dir_all(&*dir).unwrap();
        std::fs::write(dir.join("models.json"), text).unwrap();
        Catalog::load(&dir).map(|_| ())
    };
    assert!(load(row("gguf", Some("MTP/h.gguf"), "o/trunk")).is_ok());
    let mlx = load(row("mlx", Some("MTP/h.gguf"), "o/trunk")).unwrap_err();
    assert!(mlx.contains("not a .safetensors file"), "{mlx}");
    assert!(load(row("mlx", Some("mtp.safetensors"), "o/trunk")).is_ok());
    let not_gguf = load(row("gguf", Some("MTP/h.bin"), "o/trunk")).unwrap_err();
    assert!(not_gguf.contains("not a .gguf file"), "{not_gguf}");
    let same_repo = load(row("gguf", None, "o/trunk")).unwrap_err();
    assert!(same_repo.contains("same repository"), "{same_repo}");
}

/// A user override merges by alias and is held to the same validation.
#[test]
fn a_user_override_replaces_a_row_and_is_validated() {
    let dir =
        TempDir(std::env::temp_dir().join(format!("turbospark-catalog-{}", std::process::id())));
    std::fs::create_dir_all(&*dir).unwrap();

    std::fs::write(
        dir.join("models.json"),
        r#"{"schema_version": 1, "models": [{
            "alias": "tinyllama",
            "name": "my own build",
            "family": "llama",
            "source": {"kind": "gguf", "repo": "me/mine", "revision": "main",
                       "file": "mine.gguf"},
            "sidecars": {"repo": "me/tokenizer", "revision": "main",
                         "files": ["tokenizer.json"]},
            "download_bytes": 1, "install_bytes": 1, "status": "runs"
        }]}"#,
    )
    .unwrap();
    let catalog = Catalog::load(&dir).expect("the override loads");
    assert_eq!(catalog.get("tinyllama").unwrap().name, "my own build");
    assert!(catalog.is_user_row("tinyllama"));
    assert!(
        !catalog.is_user_row("gemma4"),
        "an untouched curated row must not be marked as the user's"
    );

    // A malformed override fails at LOAD, which is the point: the same file
    // accepted here would 404 a quarter of an hour into a walk.
    std::fs::write(
        dir.join("models.json"),
        r#"{"schema_version": 1, "models": [{
            "alias": "broken",
            "name": "no sidecar repo on a gguf row",
            "family": "llama",
            "source": {"kind": "gguf", "repo": "me/mine", "revision": "main",
                       "file": "mine.gguf"},
            "sidecars": {"files": ["tokenizer.json"]},
            "download_bytes": 1, "install_bytes": 1, "status": "runs"
        }]}"#,
    )
    .unwrap();
    let err = Catalog::load(&dir).expect_err("a gguf row with no sidecar repo is refused");
    assert!(err.contains("sidecars.repo"), "unhelpful message: {err}");

    // A future schema is refused rather than best-effort parsed: the failure
    // mode of guessing is a silently dropped field.
    std::fs::write(
        dir.join("models.json"),
        r#"{"schema_version": 99, "models": []}"#,
    )
    .unwrap();
    let err = Catalog::load(&dir).expect_err("a future schema is refused");
    assert!(err.contains("schema_version"), "unhelpful message: {err}");

    std::fs::remove_dir_all(&dir).ok();
}

/// **A row written before `measured` existed must still load.** The field is
/// additive and defaults, which is why the schema version did not move -- and
/// a user override on disk is exactly the file that was written against the
/// older shape. This is spelled out rather than left to
/// `a_user_override_replaces_a_row_and_is_validated` to imply, because that
/// test would keep passing if somebody made the field required and only
/// updated the fixture beside it.
#[test]
fn a_row_written_before_measured_existed_still_loads() {
    let dir = TempDir(
        std::env::temp_dir().join(format!("turbospark-catalog-old-{}", std::process::id())),
    );
    std::fs::create_dir_all(&*dir).unwrap();
    std::fs::write(
        dir.join("models.json"),
        r#"{"schema_version": 1, "models": [{
            "alias": "tinyllama",
            "name": "written before the measured field existed",
            "family": "llama",
            "source": {"kind": "gguf", "repo": "me/mine", "revision": "main",
                       "file": "mine.gguf"},
            "sidecars": {"repo": "me/tokenizer", "revision": "main",
                         "files": ["tokenizer.json"]},
            "download_bytes": 1, "install_bytes": 1, "status": "runs"
        }]}"#,
    )
    .unwrap();
    let catalog = Catalog::load(&dir).expect("a row with no measured block loads");
    let row = catalog.get("tinyllama").unwrap();
    assert!(row.measured.is_empty());
    assert!(
        row.measured_for("Apple M4 Max").is_none(),
        "no rows means no match, not a panic"
    );

    // And a malformed one fails at LOAD, like every other structural check
    // here. `min` above `max` is the specific mistake the worst-observed
    // convention invites: a bench footer prints the cases in protocol order,
    // not in speed order.
    std::fs::write(
        dir.join("models.json"),
        r#"{"schema_version": 1, "models": [{
            "alias": "backwards",
            "name": "min above max",
            "family": "llama",
            "source": {"kind": "gguf", "repo": "me/mine", "revision": "main",
                       "file": "mine.gguf"},
            "sidecars": {"repo": "me/tokenizer", "revision": "main",
                         "files": ["tokenizer.json"]},
            "download_bytes": 1, "install_bytes": 1, "status": "runs",
            "measured": [{"chip": "Apple M4 Max", "context": 4096,
                          "expert_cache_slots": 16, "peak_footprint_mib": 100,
                          "decode_tok_s_min": 40.0, "decode_tok_s_max": 20.0,
                          "measured_on": "2026-08-18", "source": "made up"}]
        }]}"#,
    )
    .unwrap();
    let err = Catalog::load(&dir).expect_err("a backwards measured row is refused");
    assert!(err.contains("above max"), "unhelpful message: {err}");

    std::fs::remove_dir_all(&dir).ok();
}

/// **Every row whose gates include a memory oracle carries the evidence that
/// oracle was calibrated against.** This is the catalog half of the link;
/// `oracle_common::assert_agrees_with_catalog` is the other half and checks
/// the numbers agree. Without this one a row could quietly drop its measured
/// block and the oracle-side check would have nothing to compare against and
/// pass -- which is the shape of failure a paired test invites.
#[test]
fn every_row_with_a_memory_oracle_gate_records_what_that_oracle_measured() {
    let catalog = Catalog::embedded().expect("the embedded catalog parses");
    for entry in catalog.entries() {
        if !entry.gates.iter().any(|g| g.contains("memory_oracle")) {
            continue;
        }
        let m = entry
            .measured_for("Apple M4 Max")
            .unwrap_or_else(|| panic!("{}: names a memory oracle gate but records no measured row for the machine those gates were run on", entry.alias));
        assert!(
            matches!(m.context, 2048 | 4096 | 8192 | 12288),
            "{}: measured at {} context, which is not one of this repo's per-family \
             protocol windows (4096 shared, 8192 for dense llama/gpt-oss/muse_glimmer, \
             2048 for qwen4_exp's own compressed_attention.index_budget, 12288 for \
             museglimmer-1.5's longer reasoning)",
            entry.alias,
            m.context
        );
    }
}

/// A missing override is not an error; the curated table is the whole answer.
#[test]
fn a_missing_user_override_is_not_an_error() {
    let dir = std::env::temp_dir().join(format!("turbospark-catalog-none-{}", std::process::id()));
    let loaded = Catalog::load(&dir).expect("no override is fine");
    assert_eq!(loaded.len(), Catalog::embedded().unwrap().len());
}

#[test]
fn find_matches_alias_name_and_repo() {
    let catalog = Catalog::embedded().unwrap();
    assert!(catalog.find("gemma").len() >= 3, "alias and name match");
    assert!(
        !catalog.find("mlx-community").is_empty(),
        "repo should be searchable"
    );
    assert!(catalog.find("no-such-model-anywhere").is_empty());
}

#[test]
fn every_tag_resolves_to_its_alias_and_aliases_still_win() {
    let catalog = Catalog::embedded().expect("the embedded catalog loads its tags");
    assert_eq!(catalog.resolve_name("qwen3.6:35b").unwrap().alias, "qwen36");
    assert_eq!(catalog.resolve_name("QWEN3.6").unwrap().alias, "qwen36");
    assert_eq!(
        catalog.resolve_name("gemma4:26b-q8").unwrap().alias,
        "gemma4-gguf"
    );
    // An alias resolves to itself, never through a tag.
    for entry in catalog.entries() {
        assert_eq!(
            catalog.resolve_name(&entry.alias).unwrap().alias,
            entry.alias
        );
    }
    assert!(catalog.resolve_name("qwen3.6:36b").is_none());
    assert_eq!(catalog.tags_for("qwen36")[0], "qwen3.6");
    assert!(catalog
        .find("qwen3.6")
        .iter()
        .any(|entry| entry.alias == "qwen36"));
}

/// A drafter fetched at install time is pinned, so a re-upload cannot change
/// what a new install runs.
#[test]
fn every_dflash2_drafter_is_pinned_to_a_commit() {
    let catalog = Catalog::embedded().expect("catalog");
    let mut rows = 0;
    for entry in catalog.entries() {
        let Some(draft) = &entry.dflash2 else {
            continue;
        };
        rows += 1;
        assert!(
            draft.revision.len() == 40 && draft.revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "{}: dflash2.revision {:?} is not a commit sha",
            entry.alias,
            draft.revision
        );
    }
    assert_eq!(rows, 2, "the two Inkling rows that carry a DSpark drafter");
}
