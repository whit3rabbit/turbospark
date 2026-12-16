//! Additive audio catalog and worker/job ABI. Callback buffers are borrowed.
use super::libraries::{
    clean, coded, parse_options, refuse_while_busy, refuse_while_moving, require_listed,
    store_fault, MESSAGE_LIMIT,
};
use crate::abi::{self, guard_result};
use crate::strings;
use catalog::audio_catalog::{AudioCatalog, AudioProfileIdentity};
use catalog::library::{Availability, LocationEnv, INTERNAL_LIBRARY_ID};
use catalog::{ModelModality, Store, StoreError};
use std::os::raw::{c_char, c_int, c_void};

type AbiResult<T> = Result<T, (c_int, String)>;
fn invalid(e: impl ToString) -> (c_int, String) {
    (abi::TS_ERR_INVALID_ARGUMENT, e.to_string())
}
/// The default store and the live location environment, which locates the
/// libraries audio rows are in. Building it spawns nothing: the mount table
/// is read only when a library has to be searched for.
fn located() -> AbiResult<(Store, LocationEnv)> {
    let store = Store::default_store().map_err(invalid)?;
    let env = LocationEnv::system(store.root()).map_err(invalid)?;
    Ok((store, env))
}
/// The name of the library to connect when the audio install `alias` is in a
/// library that is not connected. Asked of the registry rather than read out
/// of an error sentence, which a drive's own text could imitate.
fn offline_library(store: &Store, env: &LocationEnv, alias: &str) -> Option<String> {
    store
        .installed_with_availability(env)
        .into_iter()
        .find_map(|entry| {
            let in_library = entry
                .row
                .library
                .as_deref()
                .is_some_and(|id| id != INTERNAL_LIBRARY_ID);
            match entry.availability {
                Availability::NotConnected { library }
                    if in_library
                        && entry.row.alias == alias
                        && entry.row.effective_modality() == ModelModality::Audio =>
                {
                    Some(library)
                }
                _ => None,
            }
        })
}
/// Classifies a failed audio install. The install's own cancel flag decides,
/// not the message: the audio downloader words its cancellation several ways
/// ("cancelled by the caller", "hub transfer cancelled by the caller",
/// "audio verification cancelled"), none of them `catalog::INSTALL_CANCELLED`.
/// Every other failure keeps its existing `TS_ERR_INVALID_ARGUMENT` code.
fn install_failure(message: String, cancelled: bool) -> (c_int, String) {
    if cancelled {
        (abi::TS_ERR_CANCELLED, message)
    } else {
        invalid(message)
    }
}
/// [`install_failure`] for an install into a library (4.3). The four errors
/// about a library carry their stable code ahead of the sentence, however the
/// cancel flag stands: they say what went wrong, and a cancel does not.
fn store_install_failure(error: StoreError, cancelled: bool) -> (c_int, String) {
    match error {
        StoreError::Io(message) => install_failure(message, cancelled),
        coded => store_fault(&coded),
    }
}
unsafe fn identity(json: *const c_char) -> AbiResult<AudioProfileIdentity> {
    serde_json::from_str(strings::required(json, "identity").map_err(invalid)?).map_err(invalid)
}
unsafe fn clear_output(out: *mut *mut c_char) -> AbiResult<()> {
    if out.is_null() {
        return Err(invalid("out must not be null"));
    }
    *out = std::ptr::null_mut();
    Ok(())
}
unsafe fn output<T: serde::Serialize>(value: &T, out: *mut *mut c_char) -> AbiResult<()> {
    strings::emit(&serde_json::to_string(value).map_err(invalid)?, out).map_err(invalid)
}

/// A cancel request for one `ts_audio_session_open_cancellable` call. Portable
/// and tiny (one flag), so a host can create it before the open starts and
/// press Stop from any thread while the open is running.
pub struct TsAudioOpenToken {
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl TsAudioOpenToken {
    pub(crate) fn flag(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        std::sync::Arc::clone(&self.cancelled)
    }
}
#[no_mangle]
pub unsafe extern "C" fn ts_audio_open_token_new(out: *mut *mut TsAudioOpenToken) -> c_int {
    guard_result(|| {
        if out.is_null() {
            return Err(invalid("out must not be null"));
        }
        *out = Box::into_raw(Box::new(TsAudioOpenToken {
            cancelled: Default::default(),
        }));
        Ok(())
    })
}
/// Asks the open this token was passed to to stop. Safe from any thread and
/// never blocks; a no-op on NULL or on a token whose open already finished.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_open_token_cancel(token: *const TsAudioOpenToken) -> c_int {
    guard_result(|| {
        if let Some(token) = token.as_ref() {
            token
                .cancelled
                .store(true, std::sync::atomic::Ordering::Release);
        }
        Ok(())
    })
}
/// Frees a token. NULL is a no-op. Do not free it while an open using it is
/// still running.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_open_token_free(token: *mut TsAudioOpenToken) -> c_int {
    guard_result(|| {
        if !token.is_null() {
            drop(Box::from_raw(token));
        }
        Ok(())
    })
}

#[no_mangle]
pub unsafe extern "C" fn ts_audio_catalog_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        output(
            &AudioCatalog::embedded()
                .map_err(invalid)?
                .entries()
                .collect::<Vec<_>>(),
            out,
        )
    })
}
/// The installed audio models, in the buckets of `AudioInstalledReport`. A
/// model in a library is reported at the folder it has now, under wherever
/// the library is connected, and one whose library is not connected is in
/// `not_connected` with the library's name, never in `incompatible` (3.1,
/// 3.4). A library's name is raw here, as in every JSON this crate writes:
/// the app truncates it for display.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_installed_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        let (store, env) = located()?;
        // An older writer drops `library` and `relative_path` from the rows it
        // rewrites. The audio report does not restore them, so such a row
        // would be called an install at a foreign path. The installed listing
        // does restore them (and records that), so it runs first.
        let _ = store.installed_with_availability(&env);
        output(
            &AudioCatalog::embedded()
                .map_err(invalid)?
                .installed_report_with(&store, &env),
            out,
        )
    })
}
/// The folder of an audio install, after the quick check of its receipt and
/// file sizes (`ts_audio_verify` hashes the bytes). An install in a library
/// that is not connected is refused as `not_connected: <sentence naming the
/// library>`.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_resolve(
    identity_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        let identity = identity(identity_json)?;
        let (store, env) = located()?;
        let path = AudioCatalog::embedded()
            .map_err(invalid)?
            .resolve_with(&store, &identity, &env)
            .map_err(
                |message| match offline_library(&store, &env, &identity.alias) {
                    Some(library) => coded(
                        "not_connected",
                        &StoreError::NotConnected { library }.to_string(),
                    ),
                    // These sentences can carry a library's name or a path on a
                    // drive anyone could have written.
                    None => invalid(clean(&message, MESSAGE_LIMIT)),
                },
            )?;
        strings::emit(&path.to_string_lossy(), out).map_err(invalid)
    })
}
/// Verify a managed install before a host-owned provider loads it. This uses
/// the same immutable byte gate as native audio session open.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_verify(
    identity_json: *const c_char,
    token: *const TsAudioOpenToken,
    callback: Option<
        unsafe extern "C" fn(*mut c_void, c_int, *const c_char, usize, *const f32, usize),
    >,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        let identity = identity(identity_json)?;
        let cancelled = || {
            token
                .as_ref()
                .is_some_and(|token| token.cancelled.load(std::sync::atomic::Ordering::Acquire))
        };
        let path = AudioCatalog::embedded().map_err(invalid)?.verify_observed(
            &catalog::Store::default_store().map_err(invalid)?,
            &identity,
            &cancelled,
            &mut |_, completed, total| {
                if let Some(callback) = callback {
                    let event = serde_json::json!({"stage":"verifying","completed":completed,"total":total});
                    let json = event.to_string();
                    callback(userdata, 1, json.as_ptr().cast(), json.len(), std::ptr::null(), 0);
                }
            },
        ).map_err(|message| if message == catalog::VERIFY_CANCELLED {
            (abi::TS_ERR_CANCELLED, message)
        } else { invalid(message) })?;
        strings::emit(&path.to_string_lossy(), out).map_err(invalid)
    })
}
/// Deletes an audio install. Refused as `busy` while an install or a model
/// move runs, like every call that writes the registry (4.6).
#[no_mangle]
pub unsafe extern "C" fn ts_audio_delete(identity_json: *const c_char) -> c_int {
    guard_result(|| {
        let identity = identity(identity_json)?;
        refuse_while_busy("delete an audio model")?;
        AudioCatalog::embedded()
            .map_err(invalid)?
            .delete(
                &catalog::Store::default_store().map_err(invalid)?,
                &identity,
            )
            .map_err(invalid)
    })
}
/// Removes an owned install that has no receipt (one `ts_audio_installed_json`
/// reports under `needsAdoption`), even when its payload could not pass
/// adoption. A receipt-backed install is refused here and goes through
/// `ts_audio_delete`; neither path ever promotes damaged bytes. Refused as
/// `busy` while an install or a model move runs.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_delete_legacy(identity_json: *const c_char) -> c_int {
    guard_result(|| {
        let identity = identity(identity_json)?;
        refuse_while_busy("delete an audio model")?;
        AudioCatalog::embedded()
            .map_err(invalid)?
            .delete_legacy(
                &catalog::Store::default_store().map_err(invalid)?,
                &identity,
            )
            .map_err(invalid)
    })
}
/// Adopts a legacy install into This Mac's registry. Refused as `busy` while
/// an install or a model move runs, because it writes the registry.
#[no_mangle]
pub unsafe extern "C" fn ts_audio_adopt(
    identity_json: *const c_char,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        let identity = identity(identity_json)?;
        refuse_while_busy("adopt an audio model")?;
        let row = AudioCatalog::embedded()
            .map_err(invalid)?
            .adopt_legacy(
                &catalog::Store::default_store().map_err(invalid)?,
                &identity,
                &catalog::CancelFlag::new(),
            )
            .map_err(invalid)?;
        output(&row, out)
    })
}
/// Uses the same owner/pause/cancel registry as existing model installations.
/// A profile with acknowledgments refuses here; see
/// [`ts_audio_install_with_options`].
#[no_mangle]
pub unsafe extern "C" fn ts_audio_install(
    identity_json: *const c_char,
    callback: crate::TsInstallCallback,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| install(identity_json, &[], None, callback, userdata, out))
}

/// Install options. `acknowledged` lists the ids of the profile's
/// acknowledgments the user accepted; every one must be present. `library`
/// is the id of the library to install into, as `ts_libraries_json` lists it
/// ("internal", an absent key and `null` are This Mac).
#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct InstallOptions {
    #[serde(default)]
    acknowledged: Vec<String>,
    #[serde(default)]
    library: Option<String>,
}

/// [`ts_audio_install`] with `options_json` (`{"acknowledged": [id, ...],
/// "library": id}`; NULL or empty means none).
#[no_mangle]
pub unsafe extern "C" fn ts_audio_install_with_options(
    identity_json: *const c_char,
    options_json: *const c_char,
    callback: crate::TsInstallCallback,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        let options: InstallOptions =
            match strings::optional(options_json, "options").map_err(invalid)? {
                Some(json) => parse_options(json)?,
                None => InstallOptions::default(),
            };
        install(
            identity_json,
            &options.acknowledged,
            options.library.as_deref(),
            callback,
            userdata,
            out,
        )
    })
}

/// Installs into `library`, This Mac for `None`. Where it lands is settled
/// before the first request, so a library that is not connected, one a newer
/// TurboSpark wrote, or an alias another library holds fails before any
/// transfer starts. The answer is the row recorded, with the library keys the
/// installed listing adds to its rows (4.2): `library`, `library_name` and
/// `install_id`.
unsafe fn install(
    identity_json: *const c_char,
    acknowledged: &[String],
    library: Option<&str>,
    callback: crate::TsInstallCallback,
    userdata: *mut c_void,
    out: *mut *mut c_char,
) -> AbiResult<()> {
    if out.is_null() {
        return Err(invalid("out must not be null"));
    }
    *out = std::ptr::null_mut();
    refuse_while_moving()?;
    let active = crate::models::ActiveInstall::register();
    let identity = identity(identity_json)?;
    require_listed(library)?;
    let (store, env) = located()?;
    let row = AudioCatalog::embedded()
        .map_err(invalid)?
        .install_acknowledged_into(
            &catalog::Client::new(),
            &catalog::Catalog::embedded().map_err(invalid)?,
            &store,
            &identity,
            acknowledged,
            library,
            &env,
            &mut |progress| {
                if let Some(cb) = callback {
                    let stage = progress
                        .current_path
                        .as_deref()
                        .unwrap_or("audio download")
                        .to_string();
                    cb(
                        userdata,
                        crate::TS_INSTALL_BYTES,
                        stage.as_ptr().cast(),
                        stage.len(),
                        progress.completed_bytes,
                        progress.total_bytes,
                    );
                }
            },
            active.cancel_flag(),
        )
        .map_err(|e| store_install_failure(e, active.cancel_flag().is_cancelled()))?;
    let name = crate::models::library_name_of(&store, &row);
    output(
        &crate::models::installed_value(&row, &name).map_err(invalid)?,
        out,
    )
}

#[cfg(target_os = "macos")]
mod native {
    use super::*;
    use runtime::native_audio::{
        validate_pcm, AceStepParts, AudioCancel, AudioEvent, AudioRequest, AudioSession, AudioTask,
    };
    use std::sync::{
        atomic::{AtomicU8, Ordering},
        Arc, Mutex,
    };
    pub struct TsAudioSession {
        session: Arc<AudioSession>,
    }
    struct JobState {
        samples: Vec<f32>,
        started: bool,
    }
    pub struct TsAudioJob {
        session: Arc<AudioSession>,
        request: AudioRequest,
        cancel: AudioCancel,
        state: Mutex<JobState>,
        status: AtomicU8,
    }
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct OpenOptions {
        task: AudioTask,
        #[serde(default)]
        allow_portable: bool,
        #[serde(default)]
        allow_experimental_metal: bool,
        #[serde(default)]
        expected_family: Option<String>,
        /// A VAE folder that replaces an ACE-Step 1.5 checkpoint's own.
        #[serde(default)]
        vae: Option<String>,
        /// A DiT folder (SFT or base) that replaces an ACE-Step 1.5
        /// checkpoint's turbo DiT.
        #[serde(default)]
        dit: Option<String>,
        /// The 5 Hz LM planner folder an ACE-Step 1.5 session loads for
        /// requests with `plan_with_lm`.
        #[serde(default)]
        planner: Option<String>,
        /// A PEFT LoRA folder (`adapter_config.json`,
        /// `adapter_model.safetensors`) for an ACE-Step 1.5 session's DiT.
        #[serde(default)]
        lora: Option<String>,
    }
    /// The catalog family of a VAE install an ACE-Step session may load.
    const ACE_STEP15_VAE_FAMILY: &str = "ace_step15_vae";
    /// A managed `vae` folder must be a VAE add-on (`family` is its catalog
    /// family; `None` is a local folder, which the loader checks).
    pub(crate) fn check_vae_install(family: Option<&str>) -> Result<(), String> {
        match family {
            Some(family) if family != ACE_STEP15_VAE_FAMILY => Err(format!(
                "the vae folder is a {family} install, not an ACE-Step VAE"
            )),
            _ => Ok(()),
        }
    }
    /// The catalog family of a DiT install an ACE-Step session may load.
    const ACE_STEP15_DIT_FAMILY: &str = "ace_step15_dit";
    /// A managed `dit` folder must be a DiT add-on (SFT or base), as
    /// [`check_vae_install`] for the VAE.
    pub(crate) fn check_dit_install(family: Option<&str>) -> Result<(), String> {
        match family {
            Some(family) if family != ACE_STEP15_DIT_FAMILY => Err(format!(
                "the dit folder is a {family} install, not an ACE-Step DiT"
            )),
            _ => Ok(()),
        }
    }
    /// The catalog family of a planner install an ACE-Step session may load.
    const ACE_STEP15_LM_FAMILY: &str = "ace_step15_lm";
    /// A managed `planner` folder must be a planner install, as
    /// [`check_vae_install`] for the VAE.
    pub(crate) fn check_planner_install(family: Option<&str>) -> Result<(), String> {
        match family {
            Some(family) if family != ACE_STEP15_LM_FAMILY => Err(format!(
                "the planner folder is a {family} install, not an ACE-Step planner"
            )),
            _ => Ok(()),
        }
    }
    /// A `lora` folder is the user's own file, never a catalog install: no
    /// managed model is an adapter.
    pub(crate) fn check_lora_install(family: Option<&str>) -> Result<(), String> {
        match family {
            Some(family) => Err(format!(
                "the lora folder is a {family} install, not a LoRA adapter"
            )),
            None => Ok(()),
        }
    }
    pub type TsAudioCallback =
        Option<unsafe extern "C" fn(*mut c_void, c_int, *const c_char, usize, *const f32, usize)>;
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_session_open(
        path: *const c_char,
        options: *const c_char,
        out: *mut *mut TsAudioSession,
    ) -> c_int {
        guard_result(|| open_session(path, options, None, None, std::ptr::null_mut(), out))
    }

    /// [`ts_audio_session_open`] that can be stopped and can report progress.
    ///
    /// `token` may be NULL (never cancelled). `callback` may be NULL; when
    /// given it receives kind 1 progress JSON
    /// `{"stage":"verifying","completed":bytes,"total":bytes}` while a managed
    /// model's files are hashed. Cancellation is honoured within one hash chunk
    /// (1 MiB) during that verification, and once more just before the engine
    /// loads; the load itself is not interruptible. A cancelled open returns
    /// `TS_ERR_CANCELLED` and leaves `*out` NULL.
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_session_open_cancellable(
        path: *const c_char,
        options: *const c_char,
        token: *const TsAudioOpenToken,
        callback: TsAudioCallback,
        userdata: *mut c_void,
        out: *mut *mut TsAudioSession,
    ) -> c_int {
        guard_result(|| open_session(path, options, token.as_ref(), callback, userdata, out))
    }

    unsafe fn open_session(
        path: *const c_char,
        options: *const c_char,
        token: Option<&TsAudioOpenToken>,
        callback: TsAudioCallback,
        userdata: *mut c_void,
        out: *mut *mut TsAudioSession,
    ) -> AbiResult<()> {
        {
            if out.is_null() {
                return Err(invalid("out must not be null"));
            }
            *out = std::ptr::null_mut();
            let options: OpenOptions =
                serde_json::from_str(strings::required(options, "options").map_err(invalid)?)
                    .map_err(invalid)?;
            let path = strings::required(path, "path").map_err(invalid)?;
            verify_open(path, token, callback, userdata)?;
            if let Some(vae) = options.vae.as_deref() {
                // A managed install here must be a VAE add-on: the ACE-Step
                // checkpoint or another model is not a decoder to load.
                let family = verify_managed(vae, token, callback, userdata)?;
                check_vae_install(family.as_deref()).map_err(invalid)?;
            }
            if let Some(dit) = options.dit.as_deref() {
                let family = verify_managed(dit, token, callback, userdata)?;
                check_dit_install(family.as_deref()).map_err(invalid)?;
            }
            if let Some(planner) = options.planner.as_deref() {
                let family = verify_managed(planner, token, callback, userdata)?;
                check_planner_install(family.as_deref()).map_err(invalid)?;
            }
            if let Some(lora) = options.lora.as_deref() {
                let family = verify_managed(lora, token, callback, userdata)?;
                check_lora_install(family.as_deref()).map_err(invalid)?;
            }
            let session = AudioSession::open_with_parts(
                path.into(),
                options.task,
                options.allow_portable,
                options.allow_experimental_metal,
                AceStepParts {
                    vae: options.vae.map(Into::into),
                    dit: options.dit.map(Into::into),
                    planner: options.planner.map(Into::into),
                    lora: options.lora.map(Into::into),
                },
            )
            .map_err(|e| abi::audio_error(e, false, abi::TS_ERR_OPEN))?;
            if let Some(expected) = options.expected_family.as_deref() {
                if session.family() != expected {
                    return Err(invalid(format!(
                        "selected audio family {expected} does not match loaded family {}",
                        session.family()
                    )));
                }
            }
            *out = Box::into_raw(Box::new(TsAudioSession {
                session: Arc::new(session),
            }));
            Ok(())
        }
    }

    /// Verifies a managed install against the pinned catalog before it is
    /// opened, reporting kind 1 progress through `callback`. Shared by audio
    /// sessions and streams so neither can load an unverified managed model.
    /// A path outside the managed store (a local model) is not hashed.
    pub(crate) unsafe fn verify_open(
        path: &str,
        token: Option<&TsAudioOpenToken>,
        callback: TsAudioCallback,
        userdata: *mut c_void,
    ) -> AbiResult<()> {
        verify_managed(path, token, callback, userdata).map(|_| ())
    }

    /// [`verify_open`] that also returns the catalog family of a managed
    /// install, or `None` for a local folder.
    unsafe fn verify_managed(
        path: &str,
        token: Option<&TsAudioOpenToken>,
        callback: TsAudioCallback,
        userdata: *mut c_void,
    ) -> AbiResult<Option<String>> {
        {
            let flag = token.map(|t| t.flag());
            let cancelled = || {
                flag.as_ref()
                    .map(|f| f.load(Ordering::Acquire))
                    .unwrap_or(false)
            };
            let cancelled_error = || (abi::TS_ERR_CANCELLED, catalog::VERIFY_CANCELLED.to_string());
            let store = catalog::Store::default_store().map_err(invalid)?;
            let model_path = std::path::Path::new(path);
            if cancelled() {
                return Err(cancelled_error());
            }
            let mut family = None;
            if model_path.starts_with(store.audio_models_dir()) {
                let catalog = AudioCatalog::embedded().map_err(invalid)?;
                let profile = catalog
                    .entries()
                    .find(|profile| store.audio_install_path(&profile.identity.alias) == model_path)
                    .ok_or_else(|| invalid("managed audio model is not in the pinned catalog"))?;
                let mut report = |_asset: &str, completed: u64, total: u64| {
                    if let Some(cb) = callback {
                        let json = format!(
                            r#"{{"stage":"verifying","completed":{completed},"total":{total}}}"#
                        );
                        cb(
                            userdata,
                            1,
                            json.as_ptr().cast(),
                            json.len(),
                            std::ptr::null(),
                            0,
                        );
                    }
                };
                catalog
                    .verify_observed(&store, &profile.identity, &cancelled, &mut report)
                    .map_err(|e| {
                        if e == catalog::VERIFY_CANCELLED {
                            cancelled_error()
                        } else {
                            invalid(e)
                        }
                    })?;
                family = Some(profile.family.clone());
            }
            // The last point a stop is honoured: past here the engine load is
            // not interruptible, so a request that arrived during the final
            // chunk should not still cost a full load.
            if cancelled() {
                return Err(cancelled_error());
            }
            Ok(family)
        }
    }
    /// Refuses close while jobs reference the session. Close the job after run returns.
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_session_close(handle: *mut TsAudioSession) -> c_int {
        guard_result(|| {
            if let Some(session) = handle.as_ref() {
                if Arc::strong_count(&session.session) > 1 {
                    return Err(invalid("close all audio jobs before closing the session"));
                }
                drop(Box::from_raw(handle));
            }
            Ok(())
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_session_cancel(handle: *const TsAudioSession) -> c_int {
        guard_result(|| {
            if let Some(s) = handle.as_ref() {
                s.session.cancel();
            }
            Ok(())
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_job_open(
        handle: *const TsAudioSession,
        request: *const c_char,
        out: *mut *mut TsAudioJob,
    ) -> c_int {
        guard_result(|| {
            if out.is_null() {
                return Err(invalid("out must not be null"));
            }
            *out = std::ptr::null_mut();
            let session = handle
                .as_ref()
                .ok_or_else(|| invalid("session must not be null"))?;
            let request: AudioRequest =
                serde_json::from_str(strings::required(request, "request").map_err(invalid)?)
                    .map_err(invalid)?;
            *out = Box::into_raw(Box::new(TsAudioJob {
                session: session.session.clone(),
                request,
                cancel: AudioCancel::default(),
                status: AtomicU8::new(0),
                state: Mutex::new(JobState {
                    samples: Vec::new(),
                    started: false,
                }),
            }));
            Ok(())
        })
    }
    /// Appends mono f32 samples, 1..32000 per call, at most 28,800,000 total
    /// (30 minutes at 16 kHz). Transcription and diarization take 16 kHz,
    /// cloning the request's reference_sample_rate, enhancement its
    /// input_sample_rate, separation its input_channels interleaved at its
    /// input_sample_rate. An ACE-Step music job restyles the appended song,
    /// laid out as for separation.
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_job_append(
        handle: *const TsAudioJob,
        pcm: *const f32,
        count: usize,
    ) -> c_int {
        guard_result(|| {
            let job = handle
                .as_ref()
                .ok_or_else(|| invalid("job must not be null"))?;
            if pcm.is_null() || count == 0 || count > runtime::native_audio::MAX_PCM_CHUNK {
                return Err(invalid("invalid PCM chunk pointer or sample count"));
            }
            let samples = std::slice::from_raw_parts(pcm, count);
            let mut state = job
                .state
                .lock()
                .map_err(|_| invalid("audio job state poisoned"))?;
            if state.started {
                return Err(invalid("audio job already started"));
            }
            job.cancel.checkpoint().map_err(invalid)?;
            validate_pcm(samples, state.samples.len()).map_err(invalid)?;
            state.samples.extend_from_slice(samples);
            Ok(())
        })
    }
    /// Synchronous drain. kind 1 is UTF-8 progress JSON; kind 2 is borrowed PCM.
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_job_run(
        handle: *const TsAudioJob,
        callback: TsAudioCallback,
        userdata: *mut c_void,
        out: *mut *mut c_char,
    ) -> c_int {
        guard_result(|| {
            if out.is_null() {
                return Err(invalid("out must not be null"));
            }
            *out = std::ptr::null_mut();
            let job = handle
                .as_ref()
                .ok_or_else(|| invalid("job must not be null"))?;
            let samples = {
                let mut state = job
                    .state
                    .lock()
                    .map_err(|_| invalid("audio job state poisoned"))?;
                if state.started {
                    return Err(invalid("audio job already started"));
                }
                state.started = true;
                job.status.store(1, Ordering::Release);
                std::mem::take(&mut state.samples)
            };
            let result =
                job.session
                    .execute(job.request.clone(), samples, job.cancel.clone(), |event| {
                        if let Some(cb) = callback {
                            match event {
                                AudioEvent::Progress(progress) => {
                                    if let Ok(json) = serde_json::to_string(&progress) {
                                        cb(
                                            userdata,
                                            1,
                                            json.as_ptr().cast(),
                                            json.len(),
                                            std::ptr::null(),
                                            0,
                                        );
                                    }
                                }
                                AudioEvent::Pcm(pcm) => {
                                    cb(userdata, 2, std::ptr::null(), 0, pcm.as_ptr(), pcm.len())
                                }
                            }
                        }
                    });
            job.status.store(
                if result.is_ok() {
                    2
                } else if job.cancel.is_cancelled() {
                    3
                } else {
                    4
                },
                Ordering::Release,
            );
            let cancelled = job.cancel.is_cancelled();
            output(
                &result.map_err(|e| abi::audio_error(e, cancelled, abi::TS_ERR_GENERATE))?,
                out,
            )
        })
    }
    /// Independent of the job's operation mutex and worker. Safe during `run`.
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_job_cancel(handle: *const TsAudioJob) -> c_int {
        guard_result(|| {
            if let Some(job) = handle.as_ref() {
                job.cancel.cancel();
            }
            Ok(())
        })
    }
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_job_status_json(
        handle: *const TsAudioJob,
        out: *mut *mut c_char,
    ) -> c_int {
        guard_result(|| {
            clear_output(out)?;
            let job = handle
                .as_ref()
                .ok_or_else(|| invalid("job must not be null"))?;
            let state = match job.status.load(Ordering::Acquire) {
                0 if job.cancel.is_cancelled() => "cancelled",
                0 => "created",
                1 => "running",
                2 => "succeeded",
                3 => "cancelled",
                _ => "failed",
            };
            output(
                &serde_json::json!({"state":state,"cancellation_requested":job.cancel.is_cancelled()}),
                out,
            )
        })
    }
    /// Caller must first wait for run to return; closing cannot race any job call.
    #[no_mangle]
    pub unsafe extern "C" fn ts_audio_job_close(handle: *mut TsAudioJob) -> c_int {
        guard_result(|| {
            if let Some(job) = handle.as_ref() {
                if job.status.load(Ordering::Acquire) == 1 {
                    return Err(invalid("cancel and drain the running job before closing"));
                }
                drop(Box::from_raw(handle));
            }
            Ok(())
        })
    }
}
#[cfg(target_os = "macos")]
pub use native::*;

#[cfg(not(target_os = "macos"))]
mod unsupported {
    use super::*;
    type TsAudioSession = c_void;
    type TsAudioJob = c_void;
    type TsAudioCallback =
        Option<unsafe extern "C" fn(*mut c_void, c_int, *const c_char, usize, *const f32, usize)>;
    macro_rules! refused {($name:ident($($arg:ident:$ty:ty),*) $(,$out:ident)?)=>{
 #[no_mangle] pub unsafe extern "C" fn $name($($arg:$ty),*)->c_int {guard_result(||{let _=($($arg),*);$(if !$out.is_null(){*$out=std::ptr::null_mut();})?Err((abi::TS_ERR_UNSUPPORTED,"native audio inference requires macOS".into()))})}
 };}
    refused!(
        ts_audio_session_open(
            path: *const c_char,
            options: *const c_char,
            out: *mut *mut TsAudioSession,
        ),
        out
    );
    refused!(
        ts_audio_session_open_cancellable(
            path: *const c_char,
            options: *const c_char,
            token: *const super::TsAudioOpenToken,
            callback: TsAudioCallback,
            userdata: *mut c_void,
            out: *mut *mut TsAudioSession,
        ),
        out
    );
    refused!(ts_audio_session_close(handle: *mut TsAudioSession));
    refused!(ts_audio_session_cancel(handle: *const TsAudioSession));
    refused!(
        ts_audio_job_open(
            handle: *const TsAudioSession,
            request: *const c_char,
            out: *mut *mut TsAudioJob,
        ),
        out
    );
    refused!(ts_audio_job_append(handle: *const TsAudioJob, pcm: *const f32, count: usize));
    refused!(
        ts_audio_job_run(
            handle: *const TsAudioJob,
            callback: TsAudioCallback,
            userdata: *mut c_void,
            out: *mut *mut c_char,
        ),
        out
    );
    refused!(
        ts_audio_job_status_json(handle: *const TsAudioJob, out: *mut *mut c_char),
        out
    );
    refused!(ts_audio_job_cancel(handle: *const TsAudioJob));
    refused!(ts_audio_job_close(handle: *mut TsAudioJob));
}
#[cfg(not(target_os = "macos"))]
pub use unsupported::*;

#[no_mangle]
pub unsafe extern "C" fn ts_audio_capabilities_json(out: *mut *mut c_char) -> c_int {
    guard_result(|| {
        clear_output(out)?;
        output(
            &catalog::audio_catalog::family_capabilities().map_err(invalid)?,
            out,
        )
    })
}

/// Host-owned permit for heavyweight work implemented outside Rust (such as MLX).
pub struct TsHeavyWorkPermit {
    _guard: runtime::heavy::HeavyWorkGuard,
}
#[no_mangle]
pub unsafe extern "C" fn ts_heavy_work_try_acquire(out: *mut *mut TsHeavyWorkPermit) -> c_int {
    guard_result(|| {
        if out.is_null() {
            return Err(invalid("out must not be null"));
        }
        *out = std::ptr::null_mut();
        if let Some(guard) = runtime::heavy::HeavyWorkGuard::try_acquire() {
            *out = Box::into_raw(Box::new(TsHeavyWorkPermit { _guard: guard }));
        }
        Ok(())
    })
}
#[no_mangle]
pub unsafe extern "C" fn ts_heavy_work_release(permit: *mut TsHeavyWorkPermit) -> c_int {
    guard_result(|| {
        if !permit.is_null() {
            drop(Box::from_raw(permit));
        }
        Ok(())
    })
}

#[cfg(test)]
mod install_cancel_tests {
    use super::*;

    #[test]
    fn audio_verify_clears_output_before_rejecting_invalid_identity() {
        let mut out = std::ptr::NonNull::<c_char>::dangling().as_ptr();
        let result = unsafe {
            ts_audio_verify(
                std::ptr::null(),
                std::ptr::null(),
                None,
                std::ptr::null_mut(),
                &mut out,
            )
        };
        assert_eq!(result, abi::TS_ERR_INVALID_ARGUMENT);
        assert!(out.is_null());
    }

    #[test]
    fn a_cancelled_install_is_cancelled_whatever_the_downloader_wrote() {
        for text in [
            "cancelled by the caller",
            "hub transfer cancelled by the caller",
            "audio verification cancelled",
        ] {
            assert_eq!(
                install_failure(text.into(), true).0,
                abi::TS_ERR_CANCELLED,
                "{text}"
            );
        }
        // Without the flag the existing classification is unchanged.
        assert_eq!(
            install_failure("disk full".into(), false).0,
            abi::TS_ERR_INVALID_ARGUMENT
        );
    }

    /// Into a library, the four errors about the library keep their code
    /// ahead of the sentence, whether or not the install was cancelled, and a
    /// plain failure is classified as before.
    #[test]
    fn a_library_install_failure_keeps_its_code_and_the_rest_is_unchanged() {
        for cancelled in [false, true] {
            for (error, code) in [
                (
                    StoreError::NotConnected {
                        library: "T7".into(),
                    },
                    "not_connected",
                ),
                (
                    StoreError::LibraryDisconnected {
                        library: "T7".into(),
                    },
                    "library_disconnected",
                ),
                (
                    StoreError::LibraryReadOnly {
                        library: "T7".into(),
                    },
                    "library_read_only",
                ),
                (StoreError::HomeOnly, "home_only"),
            ] {
                let (status, message) = store_install_failure(error, cancelled);
                assert_eq!(status, abi::TS_ERR_INVALID_ARGUMENT, "{code}");
                assert!(message.starts_with(&format!("{code}: ")), "{message}");
            }
        }
        assert_eq!(
            store_install_failure(StoreError::Io("cancelled by the caller".into()), true).0,
            abi::TS_ERR_CANCELLED
        );
        assert_eq!(
            store_install_failure(StoreError::Io("disk full".into()), false),
            (abi::TS_ERR_INVALID_ARGUMENT, "disk full".to_string())
        );
    }

    /// The production installer, pre-cancelled so it stops before any network
    /// or filesystem work, must come out of the classifier as a cancel.
    #[test]
    fn the_real_audio_installer_cancel_maps_to_cancelled() {
        let audio = AudioCatalog::embedded().unwrap();
        let identity = audio.get("whisper-base").unwrap().identity.clone();
        let flag = catalog::CancelFlag::new();
        flag.cancel();
        let dir = std::env::temp_dir().join(format!("ts-audio-cancel-{}", std::process::id()));
        let error = audio
            .install(
                &catalog::Client::new(),
                &catalog::Catalog::embedded().unwrap(),
                &catalog::Store::new(dir.clone()),
                &identity,
                &mut |_| {},
                &flag,
            )
            .expect_err("a pre-cancelled install must not run");
        assert_eq!(
            install_failure(error.clone(), flag.is_cancelled()).0,
            abi::TS_ERR_CANCELLED,
            "{error}"
        );
        assert!(
            !dir.exists(),
            "a cancelled install must not touch the store"
        );
    }
}

#[cfg(all(test, target_os = "macos"))]
mod vae_option_tests {
    use super::*;
    use std::ffi::CString;

    /// A managed `vae` must be a VAE add-on: the ACE-Step checkpoint or any
    /// other install is refused before it loads. A local folder passes here
    /// and is checked by the loader.
    #[test]
    fn a_managed_vae_must_be_a_vae_install() {
        assert!(check_vae_install(Some("ace_step15_vae")).is_ok());
        assert!(check_vae_install(None).is_ok());
        for family in ["ace_step15", "ace_step15_dit", "megatts3", "voice_isolator"] {
            let err = check_vae_install(Some(family)).unwrap_err();
            assert!(err.contains(family), "{err}");
        }
    }

    /// The same for a managed `dit`: only a DiT add-on loads.
    #[test]
    fn a_managed_dit_must_be_a_dit_install() {
        assert!(check_dit_install(Some("ace_step15_dit")).is_ok());
        assert!(check_dit_install(None).is_ok());
        for family in ["ace_step15", "ace_step15_vae", "megatts3"] {
            let err = check_dit_install(Some(family)).unwrap_err();
            assert!(err.contains(family), "{err}");
        }
    }

    /// The same for a managed `planner`: only a planner install loads.
    #[test]
    fn a_managed_planner_must_be_a_planner_install() {
        assert!(check_planner_install(Some("ace_step15_lm")).is_ok());
        assert!(check_planner_install(None).is_ok());
        for family in ["ace_step15", "ace_step15_dit", "ace_step15_vae", "qwen3"] {
            let err = check_planner_install(Some(family)).unwrap_err();
            assert!(err.contains(family), "{err}");
        }
    }

    /// No catalog install is a LoRA adapter.
    #[test]
    fn a_lora_is_never_a_managed_install() {
        assert!(check_lora_install(None).is_ok());
        for family in ["ace_step15", "ace_step15_dit", "ace_step15_lm", "kokoro"] {
            let err = check_lora_install(Some(family)).unwrap_err();
            assert!(err.contains(family), "{err}");
        }
    }

    /// The option reaches the session: a model that is not ACE-Step refuses
    /// it instead of opening without it.
    #[test]
    fn the_vae_and_dit_options_are_refused_off_ace_step() {
        let dir = std::env::temp_dir().join(format!("ts-ffi-vae-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = CString::new(dir.to_str().unwrap()).unwrap();
        for (key, what) in [
            ("vae", "a VAE choice"),
            ("dit", "a DiT choice"),
            ("planner", "a planner"),
            ("lora", "a LoRA"),
        ] {
            let options = CString::new(format!(
                r#"{{"task":"music","allow_portable":true,"{key}":{:?}}}"#,
                dir.to_str().unwrap()
            ))
            .unwrap();
            let mut session = std::ptr::null_mut();
            let rc =
                unsafe { ts_audio_session_open(path.as_ptr(), options.as_ptr(), &mut session) };
            assert_ne!(rc, 0);
            assert!(session.is_null());
            let mut buf = [0u8; 512];
            let n = unsafe { crate::ts_last_error(buf.as_mut_ptr().cast(), buf.len()) };
            let err = String::from_utf8_lossy(&buf[..n.min(buf.len() - 1)]).into_owned();
            assert!(
                err.contains(&format!("{what} applies only to ACE-Step 1.5")),
                "{err}"
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
