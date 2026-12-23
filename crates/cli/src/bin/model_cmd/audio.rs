//! The audio commands: `list-audio`, `pull-audio`, and the audio side of
//! `path` and `rm`.
//!
//! Every pinned row in the audio catalog installs here through the same
//! `AudioCatalog::install_acknowledged` the app calls over the FFI, so a CLI
//! pull lands in `<root>/models/audio/<alias>.gturbo` with the receipt the app
//! verifies before it loads anything. MiniMax Music 3 keeps its own installer
//! (`install_music`), which promotes a different source layout. Fish Audio
//! Drama 3 streams its checkpoint through a converter and has its own command.
//!
//! Some rows run only in the TurboSpark app (FluidAudio's Core ML models).
//! They install here all the same: the CLI is how a headless box or a script
//! gets the bytes in place, and the listing says which rows the Rust side can
//! run.

use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use catalog::library::{Availability, LocationEnv, INTERNAL_LIBRARY_ID};
use catalog::{
    AudioCatalog, AudioProfile, Catalog, Client, InstallKind, InstalledEntry, ModelModality, Store,
    StoreError,
};

use super::library::clean_path;
use super::{
    confirm_removal, destination, human_bytes, install_sigint_handler, installs_matching, progress,
    INTERRUPTED,
};
use crate::{Error, Options};

/// What the listing says about where a row runs.
fn runs_where(profile: &AudioProfile) -> &'static str {
    let caps = &profile.capabilities;
    if caps.backend == "swift_coreml" {
        "app only"
    } else if caps.can_run {
        "rust"
    } else {
        "no runner"
    }
}

fn is_audio(entry: &InstalledEntry) -> bool {
    entry.row.effective_modality() == ModelModality::Audio
}

/// Every pinned audio profile, plus any MiniMax Music 3 row the audio
/// catalog does not carry, marking the ones installed.
pub fn list_audio(store: &Store) -> Result<(), Error> {
    let audio = AudioCatalog::embedded().map_err(Error::Failed)?;
    // Read once: each listing locates every library. Not `resolve_audio`,
    // which would take a folder of that name in the working directory.
    let recorded: Vec<String> = installs_matching(store, None)
        .into_iter()
        .filter(|entry| is_audio(entry) && entry.availability == Availability::Available)
        .map(|entry| entry.row.alias)
        .collect();
    let status = |alias: &String| {
        if recorded.contains(alias) || store.audio_install_path(alias).is_dir() {
            "installed"
        } else {
            "available"
        }
    };
    println!(
        "  {:<36} {:<16} {:<26} {:>10}  {:<10} {:<10} LICENSE TERMS",
        "ALIAS", "TASK", "FAMILY", "SIZE", "RUNS IN", "STATUS"
    );
    let mut seen = Vec::new();
    for profile in audio.entries() {
        let alias = &profile.identity.alias;
        seen.push(alias.clone());
        let terms = if profile.acknowledgments.is_empty() {
            String::new()
        } else {
            let ids: Vec<&str> = profile
                .acknowledgments
                .iter()
                .map(|a| a.id.as_str())
                .collect();
            format!("--accept {}", ids.join(" --accept "))
        };
        println!(
            "  {:<36} {:<16} {:<26} {:>10}  {:<10} {:<10} {}",
            alias,
            profile.identity.task.as_str(),
            profile.family,
            human_bytes(profile.download_bytes),
            runs_where(profile),
            status(alias),
            terms
        );
    }
    let music = catalog::embedded_music_entries().map_err(Error::Failed)?;
    for entry in music.iter().filter(|e| !seen.contains(&e.alias)) {
        println!(
            "  {:<36} {:<16} {:<26} {:>10}  {:<10} {:<10}",
            entry.alias,
            "music",
            "minimax_music3",
            "",
            "rust",
            status(&entry.alias)
        );
    }
    Ok(())
}

/// Installs one pinned audio profile through the shared authenticated Hub
/// transport and its verified staging lifecycle, into `--library` or the
/// default library, settled before any request. `accepted` lists the
/// acknowledgment ids the caller passed with `--accept`.
pub fn pull_audio(
    catalog: &Catalog,
    store: &Store,
    client: &Client,
    alias: &str,
    options: &Options,
) -> Result<(), Error> {
    let audio = AudioCatalog::embedded().map_err(Error::Failed)?;
    let profile = audio.get(alias);
    let music_only = profile.is_none()
        && catalog::embedded_music_entries()
            .map_err(Error::Failed)?
            .iter()
            .any(|e| e.alias == alias);
    if profile.is_none() && !music_only {
        return Err(Error::Failed(format!(
            "no pinned audio profile named {alias:?}; `turbospark-model list-audio` lists them"
        )));
    }
    if let Some(profile) = profile {
        if profile.family == "fish_drama3" {
            return Err(Error::Failed(format!(
                "{alias} streams its checkpoint through a converter; use `turbospark-model pull-drama3`"
            )));
        }
        // Terms first, then the check, so the refusal shows what was refused.
        for ack in &profile.acknowledgments {
            println!("[{}] {}\n", ack.id, ack.summary);
        }
        let missing: Vec<&str> = profile
            .acknowledgments
            .iter()
            .filter(|a| !options.accept.contains(&a.id))
            .map(|a| a.id.as_str())
            .collect();
        if !missing.is_empty() {
            let flags: Vec<String> = missing.iter().map(|id| format!("--accept {id}")).collect();
            return Err(Error::Failed(format!(
                "{alias} has terms to accept. Pass {} to accept them and install.",
                flags.join(" ")
            )));
        }
    }
    // An id the row does not carry is a typo or the wrong model: refuse it
    // rather than install while the caller believes terms were accepted.
    let carried: Vec<&str> = profile
        .map(|p| p.acknowledgments.iter().map(|a| a.id.as_str()).collect())
        .unwrap_or_default();
    if let Some(stray) = options
        .accept
        .iter()
        .find(|id| !carried.contains(&id.as_str()))
    {
        return Err(Error::Failed(format!(
            "{alias} has no terms with id {stray:?}"
        )));
    }
    let (target, env) =
        destination::library_target(store, InstallKind::Audio, alias, options.library.as_deref())?;

    INTERRUPTED.store(false, Ordering::Release);
    install_sigint_handler();
    let cancel = catalog::CancelFlag::new();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watcher_done = Arc::clone(&done);
    let watcher_cancel = cancel.clone();
    let watcher = thread::spawn(move || {
        while !watcher_done.load(Ordering::Acquire) {
            if INTERRUPTED.load(Ordering::Acquire) {
                watcher_cancel.cancel();
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
    });
    let mut last_path = None::<String>;
    let mut progress = |state: catalog::HubDownloadProgress| {
        if state.current_path != last_path {
            if let Some(path) = &state.current_path {
                eprintln!("[pull-audio] downloading {path}");
            }
            last_path = state.current_path;
        }
        if state.completed_files == state.total_files && state.total_files > 0 {
            eprintln!(
                "[pull-audio] verified {} file(s), {}",
                state.completed_files,
                human_bytes(state.completed_bytes)
            );
        }
    };
    // Music keeps its own promote step; every other row takes the shared one.
    let result = match profile.filter(|p| p.family != "minimax_music3") {
        Some(profile) => audio.install_acknowledged_into(
            client,
            catalog,
            store,
            &profile.identity,
            &options.accept,
            target.library_id.as_deref(),
            &env,
            &mut progress,
            &cancel,
        ),
        None => catalog::install_music_into(
            client,
            catalog,
            store,
            alias,
            target.library_id.as_deref(),
            &env,
            &mut progress,
            &cancel,
        ),
    };
    done.store(true, Ordering::Release);
    watcher
        .join()
        .map_err(|_| Error::Failed("audio pull cancellation watcher failed".to_string()))?;
    let installed = result.map_err(destination::failure)?;
    println!(
        "\ninstalled {} ({}) to {}",
        installed.alias,
        human_bytes(installed.install_bytes),
        installed.path.display()
    );
    if let Some(profile) = profile {
        if profile.capabilities.backend == "swift_coreml" {
            println!("note: this model runs in the TurboSpark app, not in the Rust server.");
        }
    }
    Ok(())
}

/// The audio install directory, on This Mac or in a library, or `None` when
/// the alias is not an installed audio row, so the caller can say so once for
/// every kind.
pub fn path_audio(store: &Store, alias: &str) -> Option<std::path::PathBuf> {
    store.resolve_audio(alias)
}

/// Delete an audio install. Catalog rows go through `AudioCatalog::delete`,
/// which checks ownership before it removes anything; a music install has no
/// audio receipt, which that would refuse, so it is removed as a managed
/// directory. A row whose folder is gone is only forgotten.
pub fn remove_audio(store: &Store, alias: &str, yes: bool) -> Result<(), Error> {
    let env = LocationEnv::system(store.root()).map_err(Error::Failed)?;
    let entry = store
        .installed_with_availability(&env)
        .into_iter()
        .find(|entry| is_audio(entry) && entry.row.alias == alias);
    // A library's row wins over This Mac's folder, as it does when resolving.
    let library = entry.as_ref().and_then(|entry| {
        let id = entry.row.library.as_deref()?;
        (id != INTERNAL_LIBRARY_ID).then_some((entry, id))
    });
    let this_mac = store.audio_install_path(alias);
    let path = match (&entry, library) {
        (_, None) if this_mac.is_dir() => this_mac,
        (None, _) => return Err(Error::Failed(format!("{alias} is not installed"))),
        (Some(entry), _) => match &entry.availability {
            Availability::Available if library.is_some() => entry.row.path.clone(),
            Availability::NotConnected { library } => {
                return Err(destination::failure(StoreError::NotConnected {
                    library: library.clone(),
                }))
            }
            Availability::Missing => return super::forget_missing(store, &env, entry, alias, yes),
            // Recorded somewhere this store does not manage.
            Availability::Available => {
                return Err(Error::Failed(format!("{alias} is not installed")))
            }
        },
    };
    let bytes = catalog::directory_bytes(&path);
    let shown = clean_path(&path);
    if !yes {
        confirm_removal(
            &format!(
                "delete {shown} ({})? This cannot be undone and re-installing means \
                 downloading the model again.",
                human_bytes(bytes)
            ),
            alias,
        )?;
    }
    let audio = AudioCatalog::embedded().map_err(Error::Failed)?;
    let pb = progress::spinner(format!("removing {shown}..."));
    let removed = match audio.get(alias).filter(|p| p.family != "minimax_music3") {
        Some(profile) => audio
            .delete(store, &profile.identity)
            .map_err(Error::Failed),
        None => remove_music(store, &env, library, alias, &path),
    };
    pb.finish_and_clear();
    removed?;
    println!("removed {shown} ({})", human_bytes(bytes));
    Ok(())
}

/// Removes the music install at `path` and its row, which in a library is in
/// the drive's marker too.
fn remove_music(
    store: &Store,
    env: &LocationEnv,
    library: Option<(&InstalledEntry, &str)>,
    alias: &str,
    path: &Path,
) -> Result<(), Error> {
    if let Some((_, id)) = library {
        // Refuses a read-only library. The path came from the drive's
        // marker, which could name a folder holding other installs.
        let own = store
            .library_root_for_install(Some(id), env)
            .and_then(|root| Store::audio_install_path_in(&root, alias))
            .map_err(destination::failure)?;
        if path != own {
            return Err(Error::Failed(format!(
                "{} is not the install folder of {alias:?}, so it is not deleted",
                clean_path(path)
            )));
        }
    }
    std::fs::remove_dir_all(path)
        .map_err(|e| Error::Failed(format!("removing {}: {e}", clean_path(path))))?;
    match library {
        Some((entry, _)) => store
            .forget_install(&entry.install_id, env)
            .map_err(destination::failure),
        None => store.forget_audio(alias).map_err(Error::Failed),
    }
}
