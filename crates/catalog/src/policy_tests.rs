//! SkyCUA installs over a loopback repository laid out like the published
//! one: a root config, a trunk in `backbone/`, an overlay in `policy/`.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::MutexGuard;

use super::*;
use crate::gguf_source::tests::{fixture_server, set_endpoint, ENDPOINT_LOCK, REVISION};
use crate::{install_with_byte_progress, InstallPlan, SourceKind};

type Files = BTreeMap<String, Vec<u8>>;

const GOOD_CONFIG: &[u8] = br#"{"version": 3, "model": {"format_version": "qwen38_tool_v1"}}"#;

fn lock() -> MutexGuard<'static, ()> {
    ENDPOINT_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn repo_files() -> Files {
    let (config, weights) = repack::synthetic_qwen_gdn_dense_checkpoint(128, 2);
    let tokenizer =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../tokenizer/tests/fixtures/ChatMLTokenizer");
    let read = |name: &str| std::fs::read(tokenizer.join(name)).unwrap();
    [
        ("config.json", br#"{"model_type": "skycua"}"#.to_vec()),
        ("backbone/config.json", config.into_bytes()),
        ("backbone/model.safetensors", weights),
        ("backbone/tokenizer.json", read("tokenizer.json")),
        (
            "backbone/tokenizer_config.json",
            read("tokenizer_config.json"),
        ),
        (CONFIG_PATH, GOOD_CONFIG.to_vec()),
        (WEIGHTS_PATH, (0..40_000u32).map(|i| i as u8).collect()),
    ]
    .into_iter()
    .map(|(name, bytes)| (name.to_string(), bytes))
    .collect()
}

fn pins(files: &Files) -> Vec<PinnedAsset> {
    POLICY_FILES
        .iter()
        .map(|path| PinnedAsset {
            path: path.to_string(),
            size: files[*path].len() as u64,
            sha256: model_io::hash_data(&files[*path]),
        })
        .collect()
}

/// The plan a catalog row with these pins makes, at the fixture's repository.
fn plan_at(pins: Vec<PinnedAsset>, revision: &str) -> InstallPlan {
    let mut entry = crate::Catalog::embedded()
        .unwrap()
        .get(SKYCUA_ALIAS)
        .unwrap()
        .clone();
    entry.source.repo = "owner/model".to_string();
    entry.source.revision = revision.to_string();
    entry.sidecars.files = vec!["tokenizer.json".into(), "tokenizer_config.json".into()];
    // The fixture trunk has no tower.
    entry.include_vision = false;
    entry.policy.as_mut().unwrap().files = pins;
    entry.validate().unwrap();
    InstallPlan::from_entry(&entry)
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tsp_policy_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn install(plan: &InstallPlan, dir: &Path, client: &Client) -> Result<crate::Installed, String> {
    install_with_byte_progress(plan, dir, client, |_| {}, None, None)
}

/// What a runtime would find: a finished trunk, or an overlay to apply.
fn looks_installed(dir: &Path) -> bool {
    dir.join("manifest.json").exists() || dir.join(POLICY_DIR).exists()
}

/// Both folders land in one install: the trunk from `backbone/`, the overlay
/// unchanged with a record of its source.
#[test]
fn a_two_folder_repository_installs_the_trunk_and_the_policy() {
    let _lock = lock();
    let files = repo_files();
    let server = fixture_server(files.clone());
    let (_reset, client) = set_endpoint(&server);
    let dir = temp_dir("install");
    let plan = plan_at(pins(&files), REVISION);
    let installed = install(&plan, &dir, &client).unwrap();

    assert_eq!(installed.arch.family, model_io::ModelFamily::QwenGdnDense);
    assert_eq!(installed.model.repo, "owner/model");
    assert!(dir.join("manifest.json").is_file());
    for path in POLICY_FILES {
        assert_eq!(std::fs::read(dir.join(path)).unwrap(), files[path]);
    }
    let record = read_record(&dir.join(POLICY_DIR)).unwrap();
    assert_eq!(record.repository, "owner/model");
    assert_eq!(record.revision, REVISION);
    for pin in pins(&files) {
        let entry = &record.files[local_name(&pin.path)];
        assert_eq!((entry.size, &entry.sha256), (pin.size, &pin.sha256));
    }
    // Nothing but the overlay and its record, and no staging folder.
    assert_eq!(std::fs::read_dir(dir.join(POLICY_DIR)).unwrap().count(), 3);
    assert!(!dir.join(STAGING_DIR).exists());
    // The size a library lists counts the overlay.
    assert!(installed.model.install_bytes > files[WEIGHTS_PATH].len() as u64);
    std::fs::remove_dir_all(&dir).unwrap();
    let fetched: Vec<String> = server
        .requests()
        .into_iter()
        .filter(|request| request.contains("/resolve/"))
        .collect();
    for request in &fetched {
        assert!(request.contains(REVISION), "{request}");
        assert!(
            request.contains("/backbone/") || request.contains("/policy/"),
            "{request}"
        );
    }
    assert!(fetched
        .iter()
        .any(|request| request.ends_with("/backbone/model.safetensors")));
}

/// A file that is not the pinned one is refused before the trunk is fetched,
/// and a retry with the right pin works.
#[test]
fn a_policy_with_the_wrong_hash_is_refused() {
    let _lock = lock();
    let files = repo_files();
    for path in POLICY_FILES {
        let server = fixture_server(files.clone());
        let (_reset, client) = set_endpoint(&server);
        let dir = temp_dir("hash");
        let mut wrong = pins(&files);
        wrong
            .iter_mut()
            .find(|pin| pin.path == path)
            .unwrap()
            .sha256 = "0".repeat(64);
        let error = install(&plan_at(wrong, REVISION), &dir, &client).unwrap_err();
        assert!(error.contains(path) && error.contains("SHA-256"), "{error}");
        assert!(!looks_installed(&dir));
        assert!(!server
            .requests()
            .iter()
            .any(|request| request.contains("backbone/model.safetensors")));
        // Right after: nothing of the refused try stands in the way.
        install(&plan_at(pins(&files), REVISION), &dir, &client).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[test]
fn a_repository_without_the_policy_is_refused() {
    let _lock = lock();
    for path in POLICY_FILES {
        let mut files = repo_files();
        let plan = plan_at(pins(&files), REVISION);
        files.remove(path);
        let server = fixture_server(files);
        let (_reset, client) = set_endpoint(&server);
        let dir = temp_dir("missing");
        let error = install(&plan, &dir, &client).unwrap_err();
        assert!(error.contains(&format!("has no {path}")), "{error}");
        assert!(!looks_installed(&dir));
        std::fs::remove_dir_all(&dir).unwrap();

        let repo = RepoRef::new("owner/model", REVISION);
        let report = crate::probe(&client, &repo, None, None).unwrap();
        assert!(!report.verdict.is_runnable());
    }
}

/// The pin matches here, so only the version check can refuse it.
#[test]
fn an_unknown_policy_version_is_refused() {
    let _lock = lock();
    for config in [
        r#"{"version": 4, "model": {"format_version": "qwen38_tool_v1"}}"#,
        r#"{"version": 3, "model": {"format_version": "qwen38_tool_v2"}}"#,
        r#"{"model": {"format_version": "qwen38_tool_v1"}}"#,
        r#"{"version": 3}"#,
    ] {
        let mut files = repo_files();
        files.insert(CONFIG_PATH.to_string(), config.as_bytes().to_vec());
        let plan = plan_at(pins(&files), REVISION);
        let server = fixture_server(files);
        let (_reset, client) = set_endpoint(&server);
        let dir = temp_dir("version");
        let error = install(&plan, &dir, &client).unwrap_err();
        assert!(error.contains("is supported"), "{config}: {error}");
        assert!(!looks_installed(&dir));
        std::fs::remove_dir_all(&dir).unwrap();

        let repo = RepoRef::new("owner/model", REVISION);
        let report = crate::probe(&client, &repo, None, None).unwrap();
        assert!(!report.verdict.is_runnable(), "{config}");
    }
}

/// Stopped while the overlay's weights download: no `policy/`, no manifest,
/// and the next try finishes.
#[test]
fn an_interrupted_policy_download_leaves_no_finished_install() {
    let _lock = lock();
    let files = repo_files();
    let server = fixture_server(files.clone());
    let (_reset, client) = set_endpoint(&server);
    let dir = temp_dir("interrupted");
    let plan = plan_at(pins(&files), REVISION);
    let cancel = CancelFlag::new();
    let stop = cancel.clone();
    let error = install_with_byte_progress(
        &plan,
        &dir,
        &client,
        |line| {
            if line.starts_with("fetching the policy overlay") {
                stop.cancel();
            }
        },
        None,
        Some(&cancel),
    )
    .unwrap_err();
    assert_eq!(error, INSTALL_CANCELLED);
    assert!(dir.join(STAGING_DIR).is_dir(), "the download had started");
    assert!(!looks_installed(&dir));

    install(&plan, &dir, &client).unwrap();
    verify(&dir).unwrap();
    assert!(!dir.join(STAGING_DIR).exists());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A second pull into the folder keeps a good overlay, replaces a damaged
/// one, drops it for a plan that has none, and never touches a `policy/`
/// folder somebody else made. The plan names a branch, and the record the
/// commit it pointed at.
#[test]
fn an_existing_policy_folder_is_checked_before_it_is_kept_or_removed() {
    let _lock = lock();
    let files = repo_files();
    let server = fixture_server(files.clone());
    let (_reset, client) = set_endpoint(&server);
    let dir = temp_dir("existing");
    std::fs::create_dir_all(&dir).unwrap();
    let plan = plan_at(pins(&files), "main").policy.unwrap();
    let pull = || fetch(&plan, &dir, &client, &mut |_: &str| {}, None, None);
    let weight_requests = || {
        server
            .requests()
            .iter()
            .filter(|request| request.contains(WEIGHTS_PATH))
            .count()
    };
    pull().unwrap();
    let record = read_record(&dir.join(POLICY_DIR)).unwrap();
    assert_eq!(record.revision, REVISION);
    let first = weight_requests();
    pull().unwrap();
    assert_eq!(weight_requests(), first, "a good overlay is not fetched");

    let installed = dir.join(WEIGHTS_PATH);
    let mut damaged = files[WEIGHTS_PATH].clone();
    damaged[7] ^= 1;
    std::fs::write(&installed, damaged).unwrap();
    pull().unwrap();
    assert_eq!(std::fs::read(&installed).unwrap(), files[WEIGHTS_PATH]);

    std::fs::write(&installed, b"short").unwrap();
    assert!(verify(&dir).unwrap_err().contains("wrong size"));

    remove_stale(&dir).unwrap();
    assert!(!dir.join(POLICY_DIR).exists());

    std::fs::create_dir(dir.join(POLICY_DIR)).unwrap();
    std::fs::write(dir.join(POLICY_DIR).join("mine.txt"), b"keep").unwrap();
    remove_stale(&dir).unwrap();
    assert!(pull().unwrap_err().contains("not a policy folder"));
    assert!(dir.join(POLICY_DIR).join("mine.txt").is_file());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A repository pulled by name is read through its `backbone/` folder, and
/// its overlay is still held to the catalog's pins.
#[test]
fn a_probed_repository_resolves_to_its_backbone_and_the_known_policy() {
    let _lock = lock();
    let files = repo_files();
    let server = fixture_server(files.clone());
    let (_reset, client) = set_endpoint(&server);
    let repo = RepoRef::new("owner/model", REVISION);
    let report = crate::probe(&client, &repo, None, None).unwrap();
    assert!(report.verdict.is_runnable(), "{:?}", report.verdict);
    assert_eq!(report.family, Some(model_io::ModelFamily::QwenGdnDense));
    assert_eq!(report.repo, repo.with_subfolder(Some("backbone")));

    let plan = InstallPlan::from_probe("mine", &report, repo.clone());
    assert_eq!(plan.kind, SourceKind::Mlx);
    assert_eq!(plan.weights, report.repo);
    assert_eq!(plan.sidecars, report.repo);
    let policy = plan.policy.as_ref().unwrap();
    assert_eq!(policy.repo, repo);
    assert_eq!(policy.files, skycua_pins());
    assert_eq!(policy.files.len(), 2);
    // The fixture's overlay is not the published one.
    let dir = temp_dir("probed");
    let error = install(&plan, &dir, &client).unwrap_err();
    assert!(error.contains("does not match its pinned"), "{error}");
    assert!(!looks_installed(&dir));
    std::fs::remove_dir_all(&dir).unwrap();
}

/// A subfolder scopes the listing, the file addresses and the pinned copy.
#[test]
fn a_subfolder_is_carried_through_listing_address_and_pin() {
    let _lock = lock();
    let mut files = repo_files();
    // A sibling whose name only starts like the folder is outside it.
    files.insert("backbone-old/config.json".to_string(), b"{}".to_vec());
    let server = fixture_server(files);
    let (_reset, client) = set_endpoint(&server);
    let backbone = RepoRef::new("owner/model", "main").with_subfolder(Some("backbone"));
    let want = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    ];
    assert_eq!(client.file_list(&backbone).unwrap(), want);
    let sized: Vec<String> = client
        .file_list_with_sizes(&backbone)
        .unwrap()
        .into_iter()
        .map(|file| file.name)
        .collect();
    assert_eq!(sized, want);

    let pinned = client.pin_revision(&backbone, None).unwrap();
    assert_eq!(pinned.revision, REVISION);
    assert_eq!(pinned.subfolder.as_deref(), Some("backbone"));
    assert!(pinned.file_url("config.json").ends_with(&format!(
        "/owner/model/resolve/{REVISION}/backbone/config.json"
    )));
    assert_eq!(
        pinned.to_string(),
        format!("owner/model@{REVISION} (backbone/)")
    );
    assert!(pinned
        .with_subfolder(None)
        .file_url("config.json")
        .ends_with(&format!("/resolve/{REVISION}/config.json")));
}

#[test]
fn a_row_with_an_unusable_policy_or_subfolder_is_refused() {
    let row = crate::Catalog::embedded()
        .unwrap()
        .get(SKYCUA_ALIAS)
        .unwrap()
        .clone();
    row.validate().unwrap();
    let refused = |change: &dyn Fn(&mut crate::CatalogEntry)| {
        let mut row = row.clone();
        change(&mut row);
        row.validate().unwrap_err()
    };
    for folder in ["../x", "/backbone", "backbone/", ""] {
        refused(&|row| row.source.subfolder = Some(folder.to_string()));
    }
    refused(&|row| row.family = "qwen3".to_string());
    refused(&|row| {
        row.policy.as_mut().unwrap().files.pop();
    });
    refused(&|row| {
        let policy = row.policy.as_mut().unwrap();
        policy.files.push(policy.files[0].clone());
    });
    refused(&|row| row.policy.as_mut().unwrap().files[1].sha256 = "main".to_string());
    refused(&|row| row.policy.as_mut().unwrap().files[1].size = 0);
}
