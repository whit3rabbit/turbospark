//! The Hugging Face surface: resolve URLs, the repository file list, and
//! small-file GETs.
//!
//! Model pulls use ranged reads through `repack::HttpRangeSource`. Image
//! packing has a different contract: the packer needs complete safetensors
//! shards in a temporary Diffusers tree before it can emit its own packed
//! payload. `Client::download_to` is the deliberately narrow full-file arm
//! for that path, with the same retry ladder and authentication as metadata
//! calls. It never buffers a weight file in memory.
//!
//! Two things worth knowing about the endpoints:
//!
//! - `resolve/<rev>/<path>` 302s into the Xet LFS bridge for anything
//!   LFS-backed and serves small files directly. Both are fine for a plain
//!   GET; only ranged reads care about the difference.
//! - `api/models/<repo>/revision/<rev>` returns a `siblings` array naming
//!   every file in the repo. That is how [`probe`](mod@crate::probe) learns which
//!   sidecars exist rather than guessing a list, which is the failure that
//!   cost a 20-minute re-stream (AGENTS.md Gotcha 47).

use crate::hub_validation::{HubMetadataValidator, HubValidationError, ValidationReport};
use serde_json::Value;
use std::io::Read;

/// Typed bounded GET failures for the explicit live catalog path.
///
/// Other Hugging Face callers retain the legacy string-returning methods.
#[derive(Debug)]
pub(crate) enum HubRequestError {
    Offline,
    Cancelled,
    SourceMetadata(&'static str),
    Transport(String),
    HttpStatus {
        status: u16,
        retry_after_secs: Option<u64>,
    },
    ResponseTooLarge,
    BodyRead(String),
}

/// An in-process override for [`hf_endpoint`], set by [`set_hf_endpoint_override`].
///
/// This exists instead of `std::env::set_var`/`remove_var` because this
/// crate's callers mutate the endpoint from a GUI thread (`ts_hf_endpoint_set`,
/// a user switching mirrors in settings) while `hf_endpoint()` is read from
/// worker threads for the whole life of a multi-minute install or probe walk
/// -- a data race on the process environment table with no synchronization,
/// which several libc implementations document as unsound under concurrent
/// access. A `RwLock` around a plain value has no such hazard.
static HF_ENDPOINT_OVERRIDE: std::sync::RwLock<Option<String>> = std::sync::RwLock::new(None);

/// The base URL for Hugging Face endpoints. Prefers the in-process override
/// set via [`set_hf_endpoint_override`], falling back to `$HF_ENDPOINT`
/// (read once at process start by most callers, so this still honors a
/// mirror set before this crate ever runs), defaulting to
/// `https://huggingface.co`.
pub fn hf_endpoint() -> String {
    let endpoint = configured_hf_endpoint();
    warn_once_if_insecure(&endpoint);
    endpoint
}

fn configured_hf_endpoint() -> String {
    if let Ok(guard) = HF_ENDPOINT_OVERRIDE.read() {
        if let Some(url) = guard.as_ref() {
            return url.trim_end_matches('/').to_string();
        }
    }
    std::env::var("HF_ENDPOINT")
        .unwrap_or_else(|_| "https://huggingface.co".to_string())
        .trim_end_matches('/')
        .to_string()
}

/// The warning for a mirror that is not https. Plain http lets anyone on the
/// path read and rewrite metadata (file lists, sizes, unpinned revisions).
/// The token is still withheld by the https host allowlist and pinned
/// content stays digest-verified, so this warns rather than refuses: local
/// http mirrors are a legitimate setup.
fn insecure_endpoint_warning(endpoint: &str) -> Option<String> {
    let lower = endpoint.to_ascii_lowercase();
    if lower.starts_with("https://") {
        return None;
    }
    Some(format!(
        "warning: Hugging Face endpoint {endpoint:?} is not https; metadata \
         from it can be read or altered in transit and HF_TOKEN is not sent to it"
    ))
}

/// Warns once per distinct endpoint, since `hf_endpoint` runs for every URL.
fn warn_once_if_insecure(endpoint: &str) {
    static LAST_WARNED: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let Some(message) = insecure_endpoint_warning(endpoint) else {
        return;
    };
    if let Ok(mut last) = LAST_WARNED.lock() {
        if last.as_deref() != Some(endpoint) {
            *last = Some(endpoint.to_string());
            eprintln!("{message}");
        }
    }
}

/// Sets (`Some`) or clears (`None`) the in-process override [`hf_endpoint`]
/// prefers over `$HF_ENDPOINT`. The synchronized replacement for mutating
/// the process environment directly; see [`hf_endpoint`]'s doc for why that
/// matters here specifically.
pub fn set_hf_endpoint_override(value: Option<String>) {
    if let Ok(mut guard) = HF_ENDPOINT_OVERRIDE.write() {
        *guard = value;
    }
}

/// A repository coordinate: `owner/name` at a revision, and optionally one
/// folder inside it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoRef {
    pub repo: String,
    pub revision: String,
    /// The folder a checkpoint sits in when it is not at the repository root
    /// (SkyCUA's `backbone/`). File names passed to [`Self::file_url`] and
    /// returned by [`Client::file_list`] are relative to it. It never comes
    /// from a user's `owner/name` text, only from a catalog row or a probe.
    pub subfolder: Option<String>,
}

impl RepoRef {
    /// Creates a new repository reference from owner/name and revision.
    pub fn new(repo: impl Into<String>, revision: impl Into<String>) -> Self {
        Self {
            repo: repo.into(),
            revision: revision.into(),
            subfolder: None,
        }
    }

    /// The same repository and revision, scoped to `subfolder` (or to the
    /// root for `None`).
    pub fn with_subfolder(&self, subfolder: Option<&str>) -> Self {
        Self {
            subfolder: subfolder.map(str::to_string),
            ..self.clone()
        }
    }

    /// Parse `owner/name` or `owner/name@revision`. An omitted revision is
    /// `main`, which is what every Hugging Face URL means by default and
    /// what the floating catalog rows already record.
    pub fn parse(text: &str) -> Result<Self, String> {
        let (repo, revision) = match text.split_once('@') {
            Some((repo, rev)) if !rev.is_empty() => (repo, rev),
            Some((_, _)) => return Err(format!("{text:?}: empty revision after '@'")),
            None => (text, "main"),
        };
        // `file_url` and `api_url` splice both halves into the URL with
        // `format!`, and discovery feeds this a hub-authored
        // `cardData.base_model`. The hub charset rules keep `?`, `#`, `%` and
        // dot segments from rewriting the request path or query.
        if !crate::hub_validation::valid_repo_id(repo) {
            return Err(format!(
                "{repo:?} is not owner/name (try mlx-community/gemma-4-26b-a4b-it-4bit)"
            ));
        }
        if !crate::hub_validation::valid_relative_path(revision) {
            return Err(format!(
                "{text:?}: revision {revision:?} is not a valid ref"
            ));
        }
        Ok(Self::new(repo, revision))
    }

    /// The `resolve` URL for one file in this repository.
    pub fn file_url(&self, path: &str) -> String {
        let base = format!("{}/{}/resolve/{}", hf_endpoint(), self.repo, self.revision);
        match &self.subfolder {
            Some(folder) => format!("{base}/{folder}/{path}"),
            None => format!("{base}/{path}"),
        }
    }

    /// `name`, a path from the repository root, relative to this reference's
    /// subfolder. `None` for a file outside it.
    fn scoped<'a>(&self, name: &'a str) -> Option<&'a str> {
        match &self.subfolder {
            Some(folder) => name.strip_prefix(folder.as_str())?.strip_prefix('/'),
            None => Some(name),
        }
    }

    /// The API URL for this repository's metadata, including `siblings`.
    pub fn api_url(&self) -> String {
        format!(
            "{}/api/models/{}/revision/{}",
            hf_endpoint(),
            self.repo,
            self.revision
        )
    }

    /// The same URL with `?blobs=true`, which adds a `size` to every sibling.
    ///
    /// One request for every file's length, where [`Client::content_length`]
    /// is one request per file. That difference decides whether ranking a
    /// repository's ten published quantizations is one round trip or ten, and
    /// `crate::recommend` does it across twenty repositories at once.
    pub fn api_url_with_sizes(&self) -> String {
        format!("{}?blobs=true", self.api_url())
    }
}

impl std::fmt::Display for RepoRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}@{}", self.repo, self.revision)?;
        match &self.subfolder {
            Some(folder) => write!(f, " ({folder}/)"),
            None => Ok(()),
        }
    }
}

/// One row of the popular-models listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PopularRepo {
    /// `owner/name`.
    pub id: String,
    pub downloads: u64,
    /// The checkpoint this artifact was converted from, when the card names
    /// one. **A GGUF repository carries no `tokenizer.json`**, so without
    /// this a discovered candidate has nowhere to get its sidecars and is
    /// refused for a reason that has nothing to do with whether it would run
    /// (`crates/catalog/CLAUDE.md` Gotcha 4).
    pub base_model: Option<String>,
}

/// A file in a repository, with its length when the listing carried one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoFile {
    pub name: String,
    pub size: Option<u64>,
}

/// A blocking HTTP client for the small-file endpoints.
///
/// Carries the `HF_TOKEN` bearer when one is set. Without it a gated
/// repository answers 401, which reads like a bug in this code rather than
/// like a missing credential, so [`Client::get`] says so by name.
/// Ceiling for the sidecar, config, processor, and index files fetched whole
/// into memory. The largest real one seen locally is a 31 MiB Gemma 4
/// `tokenizer.json`; 256 MiB keeps headroom for larger vocabularies while a
/// hostile mirror can no longer make a "small" JSON fetch buffer gigabytes.
const MAX_SMALL_FILE_BYTES: usize = 256 * 1024 * 1024;

/// Tries a throttled request gets before its status is the answer.
const RETRY_ATTEMPTS: usize = 8;

pub struct Client {
    inner: reqwest::blocking::Client,
    exact_source_head: std::sync::OnceLock<reqwest::blocking::Client>,
    request_timeout: std::time::Duration,
    token: Option<String>,
}

impl Default for Client {
    fn default() -> Self {
        Self::new()
    }
}

impl Client {
    /// Creates a new Hugging Face HTTP client, resolving an authentication
    /// token from flags, environment, store, or system cache.
    pub fn new() -> Self {
        Self::with_token(None)
    }

    /// Creates a client with a caller-supplied request timeout.
    ///
    /// Interactive callers use a shorter bound than model installation: a
    /// recommendation refresh may inspect several independent repositories,
    /// and one unavailable host must not leave the UI spinning indefinitely.
    pub fn with_timeout(timeout: std::time::Duration) -> Self {
        Self::with_token_and_timeout(None, timeout)
    }

    /// Creates a new Hugging Face HTTP client with an optional explicit token override.
    pub fn with_token(explicit_token: Option<String>) -> Self {
        Self::with_token_and_timeout(explicit_token, std::time::Duration::from_secs(120))
    }

    fn with_token_and_timeout(
        explicit_token: Option<String>,
        timeout: std::time::Duration,
    ) -> Self {
        let inner = reqwest::blocking::Client::builder()
            .timeout(timeout)
            .build()
            .expect("blocking HTTP client");
        let token = crate::auth::resolve_hf_token(explicit_token.as_deref());
        Self {
            inner,
            exact_source_head: std::sync::OnceLock::new(),
            request_timeout: timeout,
            token,
        }
    }

    /// The resolved authentication token, if any.
    pub fn token(&self) -> Option<&str> {
        self.token.as_deref()
    }

    /// Whether a token was found, so `probe` can say "no HF_TOKEN is set"
    /// beside a 401 rather than leaving the user to guess.
    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    fn send_response(&self, url: &str) -> Result<reqwest::blocking::Response, reqwest::Error> {
        let mut request = self.inner.get(url);
        if let Some(token) = self
            .token
            .as_ref()
            .filter(|_| repack::hf_token_allowed_for_url(url))
        {
            request = request.bearer_auth(token);
        }
        request.send()
    }

    /// A request under the same retry ladder
    /// `repack::HttpRangeSource::read_chunk_retrying` carries for weight
    /// ranges (`crates/repack/CLAUDE.md` Gotcha 14) -- a SEPARATE
    /// implementation rather than a shared one, because this module's own
    /// doc says why the two clients stay apart (a second client sharing the
    /// ranged downloader's chunking/retry/`http1_only()` machinery would be
    /// the wrong tool for a KB-scale GET). Found live: a real `qwen4_exp`
    /// pull's sidecar fetch (`vocab.json`) hit a 429 and aborted the whole
    /// 68 GiB walk on its first occurrence, the exact failure mode Gotcha 14
    /// already named and fixed -- for the OTHER client. This one had never
    /// received the same fix, because nothing had hit it here before.
    ///
    /// Every status this returns is handed to the caller UNCHANGED once it
    /// is not throttled (or attempts run out), so `get`/`get_optional`/
    /// `content_length`'s own 401/403/404 interpretation is untouched.
    fn send_retrying(&self, url: &str) -> Result<reqwest::blocking::Response, String> {
        self.send_retrying_response(url)
            .map_err(|error| format!("GET {url}: {error}"))
    }

    fn send_retrying_response(
        &self,
        url: &str,
    ) -> Result<reqwest::blocking::Response, reqwest::Error> {
        self.send_retrying_response_controlled(url, None)
            .map(|response| response.expect("uncontrolled requests are never cancelled"))
    }

    fn send_retrying_response_controlled(
        &self,
        url: &str,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<Option<reqwest::blocking::Response>, reqwest::Error> {
        Self::send_with_retries(RETRY_ATTEMPTS, cancel, || self.send_response(url))
    }

    /// A HEAD through `http`, under the GETs' retry ladder. `Ok(None)` means
    /// cancelled.
    fn send_head(
        &self,
        http: &reqwest::blocking::Client,
        url: &str,
        attempts: usize,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<Option<reqwest::blocking::Response>, reqwest::Error> {
        Self::send_with_retries(attempts, cancel, || {
            let mut request = http.head(url);
            if let Some(token) = self
                .token
                .as_ref()
                .filter(|_| repack::hf_token_allowed_for_url(url))
            {
                request = request.bearer_auth(token);
            }
            request.send()
        })
    }

    /// Issues `send` until it is not throttled, `attempts` run out, or `cancel`
    /// fires (`Ok(None)`).
    fn send_with_retries(
        attempts: usize,
        cancel: Option<&repack::CancelFlag>,
        send: impl Fn() -> Result<reqwest::blocking::Response, reqwest::Error>,
    ) -> Result<Option<reqwest::blocking::Response>, reqwest::Error> {
        for attempt in 0..attempts {
            if cancel.is_some_and(|cancel| cancel.checkpoint().is_err()) {
                return Ok(None);
            }
            let response = send()?;
            let status = response.status().as_u16();
            if !throttled_status(status) || attempt + 1 == attempts {
                return Ok(Some(response));
            }
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<u64>().ok());
            // A retry has no verified body to retain. Drop it before pausing
            // so its HTTP timeout cannot expire during the user's pause.
            drop(response);
            let delay = throttle_backoff(attempt, retry_after);
            match cancel {
                Some(cancel) if cancel.wait_for_retry(delay).is_err() => return Ok(None),
                Some(_) => {}
                None => std::thread::sleep(delay),
            }
        }
        unreachable!("attempts is nonzero, so the loop always returns by its last iteration")
    }

    /// One small file. Fails with a message that names the likely cause for
    /// the two statuses that are not bugs: 401/403 (gated, needs `HF_TOKEN`)
    /// and 404 (the file is not in this repo at this revision, which is the
    /// sidecar-list trap).
    pub fn get(&self, url: &str) -> Result<Vec<u8>, String> {
        self.get_with_limit(url, MAX_SMALL_FILE_BYTES)
    }

    /// One small file with a hard response-body ceiling. Metadata callers use
    /// this before parsing so an oversized Hub response cannot be fully
    /// buffered before validation rejects it.
    pub fn get_bounded(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        self.get_with_limit(url, max_bytes)
    }

    /// Bounded GET for live catalog search and trending. It keeps connection
    /// failures, HTTP status, retry metadata, and body-limit failures typed so
    /// the Hub layer can preserve actionable failure state.
    pub(crate) fn get_bounded_for_hub(
        &self,
        url: &str,
        max_bytes: usize,
    ) -> Result<Vec<u8>, HubRequestError> {
        self.get_bounded_for_hub_with_control(url, max_bytes, None)
    }

    /// LFS SHA-256 identifies the file bytes, while Xet ETags identify a
    /// different object. Read the resolve response before its redirect to bind
    /// both authorities without downloading the weight payload.
    pub(crate) fn pinned_lfs_validator(
        &self,
        url: &str,
        expected_size: u64,
        expected_sha256: &str,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<String, HubRequestError> {
        let head_client = self.exact_source_head.get_or_init(|| {
            reqwest::blocking::Client::builder()
                .timeout(self.request_timeout)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("blocking HTTP source metadata client")
        });
        let response = self
            .send_head(head_client, url, RETRY_ATTEMPTS, cancel)
            .map_err(|error| {
                if error.is_connect() {
                    HubRequestError::Offline
                } else {
                    HubRequestError::Transport(format!("HEAD {url}: {error}"))
                }
            })?
            .ok_or(HubRequestError::Cancelled)?;
        if let Some(cancel) = cancel {
            cancel
                .checkpoint()
                .map_err(|_| HubRequestError::Cancelled)?;
        }
        let status = response.status();
        if status.as_u16() != 200 && !status.is_redirection() {
            return Err(HubRequestError::HttpStatus {
                status: status.as_u16(),
                retry_after_secs: response
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|value| value.to_str().ok())
                    .and_then(|value| value.trim().parse::<u64>().ok()),
            });
        }
        let headers = response.headers();
        let size = headers
            .get("x-linked-size")
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok())
            .or_else(|| {
                if status.as_u16() == 200 {
                    response.content_length()
                } else {
                    None
                }
            });
        if size != Some(expected_size) {
            return Err(HubRequestError::SourceMetadata(
                "remote_source_size_matches_pin",
            ));
        }
        let linked = headers
            .get("x-linked-etag")
            .or_else(|| headers.get(reqwest::header::ETAG))
            .and_then(|value| value.to_str().ok())
            .map(|value| value.trim_matches('"'))
            .and_then(|value| crate::hub_validation::normalize_sha256(value).ok());
        if linked.as_deref() != Some(expected_sha256) {
            return Err(HubRequestError::SourceMetadata(
                "remote_source_digest_matches_pin",
            ));
        }
        let validator = match headers.get("x-xet-hash") {
            Some(value) => value
                .to_str()
                .ok()
                .and_then(|value| crate::hub_validation::normalize_sha256(value).ok())
                .ok_or(HubRequestError::SourceMetadata("remote_validator_shape"))?,
            None => linked.expect("linked digest matched the pin"),
        };
        Ok(validator)
    }

    pub(crate) fn get_bounded_for_hub_with_control(
        &self,
        url: &str,
        max_bytes: usize,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<Vec<u8>, HubRequestError> {
        loop {
            if let Some(cancel) = cancel {
                cancel
                    .checkpoint()
                    .map_err(|_| HubRequestError::Cancelled)?;
            }
            let response = self
                .send_retrying_response_controlled(url, cancel)
                .map_err(|error| {
                    if error.is_connect() {
                        HubRequestError::Offline
                    } else {
                        HubRequestError::Transport(format!("GET {url}: {error}"))
                    }
                })?
                .ok_or(HubRequestError::Cancelled)?;
            let status = response.status().as_u16();
            if status != 200 {
                return Err(HubRequestError::HttpStatus {
                    status,
                    retry_after_secs: response
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|value| value.to_str().ok())
                        .and_then(|value| value.trim().parse::<u64>().ok()),
                });
            }
            match read_response_bounded_for_hub(response, max_bytes, cancel)? {
                Some(bytes) => return Ok(bytes),
                None => continue,
            }
        }
    }

    fn get_with_limit(&self, url: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
        self.get_with_final_path(url, max_bytes)
            .map(|(body, _)| body)
    }

    /// The body, and the URL path that answered once redirects were followed.
    fn get_with_final_path(
        &self,
        url: &str,
        max_bytes: usize,
    ) -> Result<(Vec<u8>, String), String> {
        let response = self.send_retrying(url)?;
        let path = response.url().path().to_string();
        let status = response.status().as_u16();
        let body = match status {
            200 => read_response_bounded(response, url, max_bytes),
            401 | 403 if !self.has_token() => Err(format!(
                "GET {url}: HTTP {status}. This repository is gated and no HF_TOKEN \
                 is set; accept its licence on huggingface.co, then export a token."
            )),
            401 | 403 => Err(format!(
                "GET {url}: HTTP {status}. HF_TOKEN is set, so either it lacks access \
                 to this repository or its licence has not been accepted."
            )),
            404 => Err(format!(
                "GET {url}: HTTP 404. That file is not in this repository at this \
                 revision -- file lists differ per repository, not per model family."
            )),
            _ => Err(format!("GET {url}: HTTP {status}")),
        }?;
        Ok((body, path))
    }

    /// `get` returning `None` on 404 rather than an error, for the files a
    /// caller is probing for rather than requiring.
    pub fn get_optional(&self, url: &str) -> Result<Option<Vec<u8>>, String> {
        let response = self.send_retrying(url)?;
        match response.status().as_u16() {
            200 => read_response_bounded(response, url, MAX_SMALL_FILE_BYTES).map(Some),
            404 => Ok(None),
            other => Err(format!("GET {url}: HTTP {other}")),
        }
    }

    /// Stream one repository file into an already-selected temporary path.
    ///
    /// The image source materializer needs complete safetensors shards before
    /// its packer can emit the checked image payload. The response body is
    /// copied in bounded chunks rather than collected as one large allocation.
    pub fn download_to(&self, url: &str, destination: &std::path::Path) -> Result<u64, String> {
        self.download_to_with(url, destination, &mut |_| {}, None)
    }

    /// [`Self::download_to`] reporting each chunk's bytes to `on_bytes` and
    /// honouring `cancel` (pause waits, cancel fails with
    /// [`crate::install::INSTALL_CANCELLED`]) between chunks, for the
    /// whole-file installs a user watches and may stop.
    pub fn download_to_with(
        &self,
        url: &str,
        destination: &std::path::Path,
        on_bytes: &mut dyn FnMut(u64),
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<u64, String> {
        let mut response = self.send_retrying(url)?;
        let status = response.status().as_u16();
        if status != 200 {
            return Err(match status {
                401 | 403 if !self.has_token() => format!("GET {url}: HTTP {status}. This repository is gated and no HF_TOKEN is set; accept its licence on huggingface.co, then export a token."),
                401 | 403 => format!("GET {url}: HTTP {status}. HF_TOKEN is set, so either it lacks access to this repository or its licence has not been accepted."),
                404 => format!(
                    "GET {url}: HTTP 404. That file is not in this repository at this revision."
                ),
                _ => format!("GET {url}: HTTP {status}"),
            });
        }
        let parent = destination
            .parent()
            .unwrap_or_else(|| std::path::Path::new("."));
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("creating download directory {}: {e}", parent.display()))?;
        let partial = destination.with_extension(format!(
            "{}partial-{}",
            destination
                .extension()
                .and_then(|extension| extension.to_str())
                .map(|extension| format!("{extension}."))
                .unwrap_or_default(),
            std::process::id()
        ));
        let mut file = std::fs::File::create(&partial)
            .map_err(|e| format!("creating download {}: {e}", partial.display()))?;
        let copied = copy_chunks(&mut response, &mut file, url, on_bytes, cancel);
        let bytes = match copied {
            Ok(bytes) => bytes,
            Err(e) => {
                drop(file);
                let _ = std::fs::remove_file(&partial);
                return Err(e);
            }
        };
        file.sync_all()
            .map_err(|e| format!("syncing download {}: {e}", partial.display()))?;
        drop(file);
        if destination.exists() {
            let _ = std::fs::remove_file(&partial);
            return Err(format!(
                "refusing to overwrite downloaded file {}",
                destination.display()
            ));
        }
        std::fs::rename(&partial, destination).map_err(|e| {
            let _ = std::fs::remove_file(&partial);
            format!("publishing download {}: {e}", destination.display())
        })?;
        Ok(bytes)
    }

    /// Every filename in the repository at this revision, or in the
    /// reference's subfolder when it names one.
    ///
    /// This is the one call that makes probing a repository possible without
    /// knowing anything about it in advance: it says whether the weights are
    /// safetensors or GGUF, which `.gguf` files are on offer, and which
    /// tokenizer sidecars actually exist.
    pub fn file_list(&self, repo: &RepoRef) -> Result<Vec<String>, String> {
        self.file_list_report(repo).map(|report| {
            report_rejections(&report);
            report.valid
        })
    }

    /// Validated file names plus per-file rejections for callers that can
    /// present metadata diagnostics while retaining unrelated safe siblings.
    pub fn file_list_report(
        &self,
        repo: &RepoRef,
    ) -> Result<ValidationReport<Vec<String>>, String> {
        let validator = HubMetadataValidator::default();
        let (body, id) = self.get_listing(repo, &repo.api_url(), &validator)?;
        let mut report = validate_file_list_payload(&body, &validator, &id, &repo.revision)?;
        report.valid = report
            .valid
            .iter()
            .filter_map(|name| repo.scoped(name).map(str::to_string))
            .collect();
        Ok(report)
    }

    /// Every filename in the repository, with its length.
    ///
    /// The names come back sorted like [`Self::file_list`]'s, so the two are
    /// interchangeable where only names are wanted. `size` is `None` for a
    /// sibling the API listed without one rather than 0, because a zero-byte
    /// file and an unreported length are different facts and only one of them
    /// should sort to the bottom of a size ranking (the same reasoning the
    /// probe's unsized ggml types get -- `crates/catalog/CLAUDE.md`).
    pub fn file_list_with_sizes(&self, repo: &RepoRef) -> Result<Vec<RepoFile>, String> {
        self.file_list_with_sizes_report(repo).map(|report| {
            report_rejections(&report);
            report.valid
        })
    }

    /// Validated file names and sizes plus per-file rejections.
    pub fn file_list_with_sizes_report(
        &self,
        repo: &RepoRef,
    ) -> Result<ValidationReport<Vec<RepoFile>>, String> {
        let validator = HubMetadataValidator::default();
        let (body, id) = self.get_listing(repo, &repo.api_url_with_sizes(), &validator)?;
        let mut report =
            validate_file_list_with_sizes_payload(&body, &validator, &id, &repo.revision)?;
        report.valid = report
            .valid
            .iter()
            .filter_map(|file| {
                repo.scoped(&file.name).map(|name| RepoFile {
                    name: name.to_string(),
                    size: file.size,
                })
            })
            .collect();
        Ok(report)
    }

    /// `repo` at the commit its revision names now, for a download that reads
    /// one repository through many requests. A branch can move between them.
    /// A commit is returned as it is, with no request.
    pub(crate) fn pin_revision(
        &self,
        repo: &RepoRef,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<RepoRef, String> {
        if is_commit_sha(&repo.revision) {
            return Ok(repo.clone());
        }
        let url = repo.api_url();
        let validator = HubMetadataValidator::default();
        let body = self
            .get_bounded_for_hub_with_control(&url, validator.limits().max_response_bytes, cancel)
            .map_err(|e| {
                crate::hub::map_hub_request_error(e, &url, self.has_token()).to_string()
            })?;
        let answer = validator
            .validate_repository_payload(&body)
            .map_err(|e| format!("{repo}: {e}"))?;
        // Keeps the id as asked for: a renamed repository redirects file
        // requests too, and a commit of another repository is not found.
        Ok(RepoRef {
            revision: answer.valid.revision,
            ..repo.clone()
        })
    }

    /// One listing, and the repository id its payload must name.
    ///
    /// The Hub redirects a renamed repository's old id, and a card's
    /// `base_model` keeps the old one, so a floating request follows the
    /// redirect to the id it names. A commit-pinned one does not: whoever
    /// pinned it named the repository too, and should hear that it moved.
    fn get_listing(
        &self,
        repo: &RepoRef,
        url: &str,
        validator: &HubMetadataValidator,
    ) -> Result<(Vec<u8>, String), String> {
        let (body, answered_by) =
            self.get_with_final_path(url, validator.limits().max_response_bytes)?;
        let id = redirected_repo(&answered_by)
            .filter(|_| !is_commit_sha(&repo.revision))
            .unwrap_or(&repo.repo);
        Ok((body, id.to_string()))
    }

    /// The most-downloaded GGUF text-generation repositories.
    ///
    /// The entry point for [`crate::recommend::discover`], and the one call in
    /// this module that does not start from a repository the caller already
    /// named. Adapted from shoehorn's `popular_gguf_repos` (see `NOTICE`); the
    /// changes are that it goes through this module's client rather than
    /// shelling out to `curl`, and that it asks for `cardData` so the
    /// sidecar repository comes back in the same request. The endpoint returns
    /// `sha` only when asked, and the validator rejects a row without one.
    pub fn popular_gguf_repos(&self, limit: usize) -> Result<Vec<PopularRepo>, String> {
        self.popular_gguf_repos_report(limit).map(|report| {
            report_rejections(&report);
            report.valid
        })
    }

    /// Validated popular repository rows plus rejected entries from the Hub
    /// response. The legacy vector method remains available to callers that
    /// cannot display row-level diagnostics.
    pub fn popular_gguf_repos_report(
        &self,
        limit: usize,
    ) -> Result<ValidationReport<Vec<PopularRepo>>, String> {
        let url = format!(
            "{}/api/models?filter=gguf&pipeline_tag=text-generation\
             &sort=downloads&direction=-1&limit={limit}\
             &expand[]=sha&expand[]=downloads&expand[]=cardData",
            hf_endpoint()
        );
        let validator = HubMetadataValidator::default();
        let body = self.get_bounded(&url, validator.limits().max_response_bytes)?;
        validate_popular_list_payload(&body, &validator)
    }

    /// The `Content-Length` of a file, without fetching it.
    ///
    /// `probe` reports this and `tests/catalog_network.rs` asserts it, which
    /// is the only rot detector a `main`-pinned row has: a re-upload changes
    /// the size long before anybody notices the numbers moved.
    pub fn content_length(&self, url: &str) -> Result<Option<u64>, String> {
        self.head_length(url, RETRY_ATTEMPTS, None)
            .map(Option::flatten)
    }

    /// [`Self::content_length`] for an install, whose cancel must also end the
    /// wait of a throttled request.
    pub(crate) fn content_length_with_cancel(
        &self,
        url: &str,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<Option<u64>, String> {
        self.head_length(url, RETRY_ATTEMPTS, cancel)?
            .ok_or_else(|| crate::install::INSTALL_CANCELLED.to_string())
    }

    /// [`Self::content_length`] in exactly one request, for a caller that
    /// spends a request budget and can go without the answer.
    pub(crate) fn content_length_once(&self, url: &str) -> Result<Option<u64>, String> {
        self.head_length(url, 1, None).map(Option::flatten)
    }

    /// The outer `None` means cancelled, the inner one an unreported length.
    fn head_length(
        &self,
        url: &str,
        attempts: usize,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<Option<Option<u64>>, String> {
        let Some(response) = self
            .send_head(&self.inner, url, attempts, cancel)
            .map_err(|e| format!("HEAD {url}: {e}"))?
        else {
            return Ok(None);
        };
        if !response.status().is_success() {
            return Err(format!("HEAD {url}: HTTP {}", response.status().as_u16()));
        }
        // `x-linked-size` is the LFS object's real length and is what a
        // Xet-backed file reports; `content-length` covers the rest.
        let headers = response.headers();
        let read = |key: &str| {
            headers
                .get(key)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.parse::<u64>().ok())
        };
        Ok(Some(
            read("x-linked-size").or_else(|| read("content-length")),
        ))
    }

    /// Size fallback keeps the legacy HEAD contract, while controlled source
    /// walks stop before the request, during a retry wait, and before
    /// advancing to the next file.
    pub(crate) fn content_length_for_hub_with_control(
        &self,
        url: &str,
        cancel: Option<&repack::CancelFlag>,
    ) -> Result<Option<u64>, HubRequestError> {
        let result = self.head_length(url, RETRY_ATTEMPTS, cancel);
        if let Some(cancel) = cancel {
            cancel
                .checkpoint()
                .map_err(|_| HubRequestError::Cancelled)?;
        }
        result
            .map_err(HubRequestError::Transport)?
            .ok_or(HubRequestError::Cancelled)
    }
}

fn read_response_bounded(
    response: reqwest::blocking::Response,
    url: &str,
    max_bytes: usize,
) -> Result<Vec<u8>, String> {
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if response
        .content_length()
        .is_some_and(|content_length| content_length > max_u64)
    {
        return Err(format!(
            "GET {url}: response exceeds the {max_bytes}-byte metadata limit"
        ));
    }
    read_bounded_body(response, max_bytes).map_err(|error| format!("GET {url}: {error}"))
}

fn read_response_bounded_for_hub(
    mut response: reqwest::blocking::Response,
    max_bytes: usize,
    cancel: Option<&repack::CancelFlag>,
) -> Result<Option<Vec<u8>>, HubRequestError> {
    let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    if response
        .content_length()
        .is_some_and(|content_length| content_length > max_u64)
    {
        return Err(HubRequestError::ResponseTooLarge);
    }
    let mut body = Vec::with_capacity(max_bytes.min(64 * 1024));
    let mut chunk = [0u8; 64 * 1024];
    loop {
        if let Some(cancel) = cancel {
            if cancel.is_cancelled() {
                return Err(HubRequestError::Cancelled);
            }
            // Drop an unverified response before waiting. A long pause cannot
            // consume its request timeout; resume restarts the bounded fetch.
            if cancel.is_paused() {
                return Ok(None);
            }
        }
        let available = (max_bytes.saturating_sub(body.len()).saturating_add(1)).min(chunk.len());
        let read = response
            .read(&mut chunk[..available])
            .map_err(|error| HubRequestError::BodyRead(error.to_string()))?;
        if read == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..read]);
        if body.len() > max_bytes {
            return Err(HubRequestError::ResponseTooLarge);
        }
    }
    if cancel.is_some_and(repack::CancelFlag::is_cancelled) {
        return Err(HubRequestError::Cancelled);
    }
    Ok(Some(body))
}

fn read_bounded_body<R: Read>(reader: R, max_bytes: usize) -> std::io::Result<Vec<u8>> {
    let read_limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut body = Vec::with_capacity(max_bytes.min(64 * 1024));
    reader.take(read_limit).read_to_end(&mut body)?;
    if body.len() > max_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("response exceeds the {max_bytes}-byte metadata limit"),
        ));
    }
    Ok(body)
}

fn validate_file_list_payload(
    bytes: &[u8],
    validator: &HubMetadataValidator,
    expected_repo: &str,
    expected_revision: &str,
) -> Result<ValidationReport<Vec<String>>, String> {
    let report =
        validate_repository_for_request(bytes, validator, expected_repo, expected_revision)?;
    let mut valid: Vec<String> = report
        .valid
        .files
        .into_iter()
        .map(|file| file.path)
        .collect();
    valid.sort();
    Ok(ValidationReport {
        valid,
        rejected: report.rejected,
    })
}

fn validate_file_list_with_sizes_payload(
    bytes: &[u8],
    validator: &HubMetadataValidator,
    expected_repo: &str,
    expected_revision: &str,
) -> Result<ValidationReport<Vec<RepoFile>>, String> {
    let report =
        validate_repository_for_request(bytes, validator, expected_repo, expected_revision)?;
    let mut valid: Vec<RepoFile> = report
        .valid
        .files
        .into_iter()
        .map(|file| RepoFile {
            name: file.path,
            size: file.size_bytes,
        })
        .collect();
    valid.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(ValidationReport {
        valid,
        rejected: report.rejected,
    })
}

fn validate_repository_for_request(
    bytes: &[u8],
    validator: &HubMetadataValidator,
    expected_repo: &str,
    expected_revision: &str,
) -> Result<ValidationReport<crate::hub_validation::HubRepoMetadata>, String> {
    let report = validator
        .validate_repository_payload(bytes)
        .map_err(|error| error.to_string())?;
    // Hub ids ignore letter case, and the payload carries the canonical one.
    if !report.valid.repo_id.eq_ignore_ascii_case(expected_repo) {
        return Err(HubValidationError::InvalidResponse {
            entry: report.valid.repo_id,
            rule: "repository_id_matches_request",
        }
        .to_string());
    }
    // A floating ref such as `main` resolves to the response SHA. An
    // immutable caller ref must resolve to that exact commit.
    if is_commit_sha(expected_revision)
        && !report
            .valid
            .revision
            .eq_ignore_ascii_case(expected_revision)
    {
        return Err(HubValidationError::InvalidResponse {
            entry: format!("{expected_repo}@{}", report.valid.revision),
            rule: "revision_matches_request",
        }
        .to_string());
    }
    Ok(report)
}

/// The repository id in a listing's `/api/models/<owner>/<name>/revision/<ref>`
/// path, under whatever prefix a mirror adds.
fn redirected_repo(path: &str) -> Option<&str> {
    let (_, rest) = path.split_once("/api/models/")?;
    let (id, _) = rest.split_once("/revision/")?;
    crate::hub_validation::valid_repo_id(id).then_some(id)
}

fn is_commit_sha(revision: &str) -> bool {
    revision.len() == 40 && revision.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn validate_popular_list_payload(
    bytes: &[u8],
    validator: &HubMetadataValidator,
) -> Result<ValidationReport<Vec<PopularRepo>>, String> {
    let report = validator
        .validate_search_payload(bytes)
        .map_err(|error| error.to_string())?;
    let raw: Value = serde_json::from_slice(bytes)
        .map_err(|error| format!("parsing the popular-model listing: {error}"))?;
    let rows = raw
        .as_array()
        .expect("validated search response is an array");
    let valid = report
        .valid
        .into_iter()
        .map(|entry| {
            let raw_entry = rows.iter().find(|row| {
                row.get("id").and_then(Value::as_str) == Some(entry.repo_id.as_str())
                    && row
                        .get("sha")
                        .and_then(Value::as_str)
                        .is_some_and(|sha| sha.eq_ignore_ascii_case(&entry.revision))
            });
            let base_model = raw_entry
                .and_then(|row| row.get("cardData"))
                .and_then(|card_data| card_data.get("base_model"))
                .cloned()
                .and_then(base_model);
            PopularRepo {
                id: entry.repo_id,
                downloads: entry.downloads.unwrap_or(0),
                base_model,
            }
        })
        .collect();
    Ok(ValidationReport {
        valid,
        rejected: report.rejected,
    })
}

fn report_rejections<T>(report: &ValidationReport<T>) {
    for rejected in &report.rejected {
        eprintln!("{rejected}");
    }
}

/// Whether a non-2xx status is the server asking to be retried later, rather
/// than a verdict about the request. Mirrors
/// `repack::ranged_download::http::throttled_status` exactly (429 plus the
/// 5xx gateway pair); duplicated rather than shared because that function is
/// private to a crate this one does not depend on for exactly the reason
/// [`Client`]'s own doc gives.
fn throttled_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// How long to wait before re-issuing a throttled small-file GET. Mirrors
/// `repack::ranged_download::http::throttle_backoff`: the server's own
/// `Retry-After` wins when it sent one, otherwise an exponential backoff
/// from one second (not the sub-second range a plain retry ladder would use,
/// which re-hammers a rate limiter faster than its window moves), capped at
/// 30s so eight attempts stay bounded at about two minutes.
fn throttle_backoff(attempt: usize, retry_after: Option<u64>) -> std::time::Duration {
    const CAP: u64 = 30;
    let seconds = match retry_after {
        Some(after) => after.min(CAP),
        None => (1u64 << attempt.min(5)).min(CAP),
    };
    std::time::Duration::from_secs(seconds)
}

/// Read `cardData.base_model`, which the API spells as either a string or a
/// list of them and which a caller that assumed one shape gets `None` for
/// half the time. A list means the artifact was merged or converted from
/// several; the FIRST is the one whose tokenizer a conversion carries.
fn base_model(value: serde_json::Value) -> Option<String> {
    match value {
        serde_json::Value::String(s) if !s.trim().is_empty() => Some(s),
        serde_json::Value::Array(items) => items.into_iter().find_map(|v| match v {
            serde_json::Value::String(s) if !s.trim().is_empty() => Some(s),
            _ => None,
        }),
        _ => None,
    }
}

/// Copies `from` into `to` in 8 MiB chunks, reporting each and checking
/// `cancel` between them.
fn copy_chunks(
    from: &mut impl std::io::Read,
    to: &mut impl std::io::Write,
    url: &str,
    on_bytes: &mut dyn FnMut(u64),
    cancel: Option<&repack::CancelFlag>,
) -> Result<u64, String> {
    let mut buf = vec![0u8; 8 << 20];
    let mut total = 0u64;
    loop {
        if cancel.is_some_and(|c| c.checkpoint().is_err()) {
            return Err(crate::install::INSTALL_CANCELLED.to_string());
        }
        let n = from
            .read(&mut buf)
            .map_err(|e| format!("reading {url}: {e}"))?;
        if n == 0 {
            return Ok(total);
        }
        to.write_all(&buf[..n])
            .map_err(|e| format!("writing the download of {url}: {e}"))?;
        total += n as u64;
        on_bytes(n as u64);
    }
}

#[cfg(test)]
mod tests {
    use super::{
        base_model, read_bounded_body, throttle_backoff, throttled_status,
        validate_file_list_payload, validate_file_list_with_sizes_payload,
        validate_popular_list_payload, PopularRepo, RepoFile,
    };
    use crate::{HubMetadataValidator, HubValidationError, HubValidationLimits};
    use std::io::Read;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    struct CountingReader {
        bytes: Vec<u8>,
        read_bytes: Arc<AtomicUsize>,
    }

    impl Read for CountingReader {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let count = buffer.len().min(self.bytes.len());
            buffer[..count].copy_from_slice(&self.bytes[..count]);
            self.bytes.drain(..count);
            self.read_bytes.fetch_add(count, Ordering::SeqCst);
            Ok(count)
        }
    }

    #[test]
    fn bounded_metadata_read_consumes_no_more_than_limit_plus_one() {
        let read_bytes = Arc::new(AtomicUsize::new(0));
        let reader = CountingReader {
            bytes: vec![b'x'; 100],
            read_bytes: Arc::clone(&read_bytes),
        };

        let result = read_bounded_body(reader, 8);

        assert!(result.is_err());
        assert_eq!(read_bytes.load(Ordering::SeqCst), 9);
    }

    #[test]
    fn file_list_payload_validation_keeps_safe_rows_and_reports_rejections() {
        let validator = HubMetadataValidator::default();
        let body = format!(
            r#"{{"id":"owner/model","sha":"{}","siblings":[
                {{"rfilename":"config.json","size":4}},
                {{"rfilename":"../escape.gguf","size":8}}
            ]}}"#,
            "0123456789abcdef0123456789abcdef01234567"
        );

        let report =
            validate_file_list_payload(body.as_bytes(), &validator, "owner/model", "main").unwrap();

        assert_eq!(report.valid, vec!["config.json"]);
        assert_eq!(report.rejected.len(), 1);
        assert_eq!(report.rejected[0].entry, "../escape.gguf");
        assert_eq!(report.rejected[0].rule, "safe_relative_path");
    }

    #[test]
    fn sized_file_list_payload_preserves_unknown_sizes_without_zeroing_them() {
        let validator = HubMetadataValidator::default();
        let body = format!(
            r#"{{"id":"owner/model","sha":"{}","siblings":[
                {{"rfilename":"weights.gguf","size":8}},
                {{"rfilename":"tokenizer.json"}}
            ]}}"#,
            "0123456789abcdef0123456789abcdef01234567"
        );

        let report = validate_file_list_with_sizes_payload(
            body.as_bytes(),
            &validator,
            "owner/model",
            "main",
        )
        .unwrap();

        assert_eq!(
            report.valid,
            vec![
                RepoFile {
                    name: "tokenizer.json".to_string(),
                    size: None
                },
                RepoFile {
                    name: "weights.gguf".to_string(),
                    size: Some(8)
                }
            ]
        );
    }

    /// Hub ids ignore letter case, so the canonical spelling of the requested
    /// id is that repository. Any other id is still refused.
    #[test]
    fn a_repository_id_matches_whatever_case_it_was_typed_in() {
        let validator = HubMetadataValidator::default();
        let body = r#"{"id":"Qwen/Qwen3-0.6B",
            "sha":"0123456789abcdef0123456789abcdef01234567",
            "siblings":[{"rfilename":"config.json","size":4}]}"#;
        let list = |expected: &str| {
            validate_file_list_with_sizes_payload(body.as_bytes(), &validator, expected, "main")
        };
        assert_eq!(list("qwen/qwen3-0.6b").unwrap().valid.len(), 1);
        let refused = list("other/model").unwrap_err();
        assert!(
            refused.contains("repository_id_matches_request"),
            "{refused}"
        );
        assert!(refused.contains("Qwen/Qwen3-0.6B"), "{refused}");
    }

    #[test]
    fn popular_list_validation_filters_only_invalid_repositories() {
        let validator = HubMetadataValidator::default();
        let body = format!(
            r#"[
                {{"id":"owner/good","sha":"{}","downloads":12,"cardData":{{"base_model":"base/source"}}}},
                {{"id":"owner/../bad","sha":"{}","downloads":8}},
                {{"id":"owner/also-good","sha":"{}","downloads":null}}
            ]"#,
            "0123456789abcdef0123456789abcdef01234567",
            "0123456789abcdef0123456789abcdef01234567",
            "abcdef0123456789abcdef0123456789abcdef01"
        );

        let report = validate_popular_list_payload(body.as_bytes(), &validator).unwrap();

        assert_eq!(report.valid.len(), 2);
        assert_eq!(
            report.valid[0],
            PopularRepo {
                id: "owner/good".to_string(),
                downloads: 12,
                base_model: Some("base/source".to_string())
            }
        );
        assert_eq!(report.valid[1].id, "owner/also-good");
        assert_eq!(report.valid[1].downloads, 0);
        assert_eq!(report.rejected.len(), 1);
        assert_eq!(report.rejected[0].entry, "owner/../bad");
        assert_eq!(report.rejected[0].rule, "repository_id_shape");
    }

    #[test]
    fn oversized_json_is_rejected_at_the_reader_before_full_buffering() {
        let read_bytes = Arc::new(AtomicUsize::new(0));
        let reader = CountingReader {
            bytes: vec![b' '; 100],
            read_bytes: Arc::clone(&read_bytes),
        };
        let validator = HubMetadataValidator::new(HubValidationLimits {
            max_response_bytes: 8,
            ..HubValidationLimits::default()
        });
        let body = read_bounded_body(reader, validator.limits().max_response_bytes);

        assert!(body.is_err());
        assert_eq!(read_bytes.load(Ordering::SeqCst), 9);
        assert!(matches!(
            validator.validate_search_payload(&[b' '; 9]),
            Err(HubValidationError::OversizedResponse { .. })
        ));
    }

    /// 429 and the 5xx pair retry; nothing else does -- the exact set
    /// `repack`'s own `throttled_status` uses, which is what lets this
    /// module's retry ladder reproduce that fix rather than a narrower or
    /// wider version of it.
    #[test]
    fn throttled_status_matches_the_ranged_downloaders_set() {
        assert!(throttled_status(429));
        for s in [500, 502, 503, 504] {
            assert!(
                throttled_status(s),
                "{s} is a gateway failure, not a verdict"
            );
        }
        for s in [400, 401, 403, 404, 416, 451] {
            assert!(!throttled_status(s), "{s} will not start working");
        }
    }

    /// The server's own `Retry-After` wins over the guessed backoff, and
    /// both are capped so a server naming an hour cannot park a caller for
    /// one.
    #[test]
    fn throttle_backoff_prefers_retry_after_and_caps_both_arms() {
        assert_eq!(throttle_backoff(0, Some(7)).as_secs(), 7);
        assert_eq!(throttle_backoff(5, Some(3)).as_secs(), 3);
        assert_eq!(throttle_backoff(0, Some(3600)).as_secs(), 30);
        let secs: Vec<u64> = (0..8)
            .map(|a| throttle_backoff(a, None).as_secs())
            .collect();
        assert_eq!(secs, vec![1, 2, 4, 8, 16, 30, 30, 30]);
    }

    /// Both shapes the API actually returns. Measured live 2026-08-18:
    /// `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` answers a one-element
    /// LIST and `antirez/deepseek-v4-gguf` answers a bare STRING, so a reader
    /// written against either one alone is wrong about real repositories
    /// rather than about a hypothetical.
    #[test]
    fn a_base_model_is_read_from_a_string_or_a_list() {
        assert_eq!(
            base_model(serde_json::json!("deepseek-ai/DeepSeek-V4-Flash")),
            Some("deepseek-ai/DeepSeek-V4-Flash".to_string())
        );
        assert_eq!(
            base_model(serde_json::json!(["Qwen/Qwen3-Coder-30B-A3B-Instruct"])),
            Some("Qwen/Qwen3-Coder-30B-A3B-Instruct".to_string())
        );
        assert_eq!(base_model(serde_json::json!(null)), None);
        assert_eq!(base_model(serde_json::json!([])), None);
        // Blank is absent, not a repository named "".
        assert_eq!(base_model(serde_json::json!("  ")), None);
        assert_eq!(
            base_model(serde_json::json!(["", "owner/real"])),
            Some("owner/real".to_string())
        );
    }
}

#[cfg(test)]
mod token_host_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// Serves one request and returns the raw request text the client sent.
    fn capture_one_request() -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let url = format!("http://{}/x", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).expect("read request");
            let _ = stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            String::from_utf8_lossy(&buf[..n]).to_string()
        });
        (url, handle)
    }

    #[test]
    fn token_is_not_sent_to_a_non_official_host() {
        let (url, server) = capture_one_request();
        let client = Client::with_token(Some("hf_secret_token_value".to_string()));
        let _ = client.content_length(&url);
        let request = server.join().expect("server thread").to_ascii_lowercase();
        assert!(
            request.starts_with("head /x"),
            "unexpected request: {request}"
        );
        assert!(
            !request.contains("authorization"),
            "token leaked to a non-official host: {request}"
        );
        assert!(!request.contains("hf_secret_token_value"));
    }

    /// Answers one GET with a declared body far above the small-file ceiling
    /// and then trickles a few bytes, so an unbounded reader would wait on
    /// (and try to buffer) the whole claimed length.
    fn serve_oversized_declared_body() -> String {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let url = format!("http://{}/tokenizer.json", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let declared = MAX_SMALL_FILE_BYTES as u64 * 4;
            let _ = stream.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {declared}\r\nConnection: close\r\n\r\n{{"
                )
                .as_bytes(),
            );
        });
        url
    }

    #[test]
    fn non_https_endpoint_warns_and_https_does_not() {
        assert!(super::insecure_endpoint_warning("http://mirror.local:8080")
            .is_some_and(|w| w.contains("not https")));
        assert!(super::insecure_endpoint_warning("ftp://x").is_some());
        assert!(super::insecure_endpoint_warning("https://huggingface.co").is_none());
        assert!(super::insecure_endpoint_warning("HTTPS://hf-mirror.com").is_none());
    }

    #[test]
    fn sidecar_get_refuses_a_body_over_the_small_file_ceiling() {
        let client = Client::with_token(None);
        let error = client
            .get(&serve_oversized_declared_body())
            .expect_err("oversized sidecar must be refused");
        assert!(error.contains("limit"), "unexpected error: {error}");

        let error = client
            .get_optional(&serve_oversized_declared_body())
            .expect_err("oversized optional sidecar must be refused");
        assert!(error.contains("limit"), "unexpected error: {error}");
    }
}

/// The endpoints as the Hub answers them, against a scripted local server.
#[cfg(test)]
mod scripted_hub_tests {
    use super::*;
    use crate::gguf_source::tests::{EndpointReset, ENDPOINT_LOCK};
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::time::{Duration, Instant};

    const SHA: &str = "0123456789abcdef0123456789abcdef01234567";

    /// Answers one request per entry with `answer(index, request_line)`, and
    /// returns the request lines it saw. It gives up two seconds after the
    /// last request, so a client that sends too few fails instead of hanging.
    fn scripted(
        requests: usize,
        answer: impl Fn(usize, &str) -> String + Send + 'static,
    ) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        listener.set_nonblocking(true).expect("nonblocking accept");
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            let mut last = Instant::now();
            while seen.len() < requests && last.elapsed() < Duration::from_secs(2) {
                let Ok((mut stream, _)) = listener.accept() else {
                    std::thread::sleep(Duration::from_millis(2));
                    continue;
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut line = String::new();
                reader.read_line(&mut line).expect("request line");
                let mut header = String::new();
                while reader.read_line(&mut header).unwrap_or(0) > 2 {
                    header.clear();
                }
                let line = line.trim_end().to_string();
                stream
                    .write_all(answer(seen.len(), &line).as_bytes())
                    .expect("response");
                seen.push(line);
                last = Instant::now();
            }
            seen
        });
        (base, handle)
    }

    fn wire(status: &str, headers: &str, body: &str) -> String {
        format!(
            "HTTP/1.1 {status}\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    }

    /// The list endpoint returns `sha` only when asked for it, and a row
    /// without one is rejected, so not asking discovers nothing.
    #[test]
    fn the_popular_listing_asks_for_every_field_its_rows_need() {
        let _lock = ENDPOINT_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let (base, server) = scripted(1, |_, line| {
            let line = line.replace("%5B%5D", "[]");
            let full = line.contains("full=true");
            let mut row = serde_json::json!({"id": "owner/model-GGUF"});
            for (field, value) in [
                ("sha", serde_json::json!(SHA)),
                ("downloads", serde_json::json!(12)),
                ("cardData", serde_json::json!({"base_model": "owner/model"})),
            ] {
                let legacy = field != "sha" && !line.contains("expand[]=");
                if full || legacy || line.contains(&format!("expand[]={field}")) {
                    row[field] = value;
                }
            }
            wire("200 OK", "", &serde_json::json!([row]).to_string())
        });
        let _reset = EndpointReset;
        set_hf_endpoint_override(Some(base));
        let rows = Client::with_timeout(Duration::from_secs(5)).popular_gguf_repos(20);
        server.join().unwrap();
        assert_eq!(
            rows.unwrap(),
            vec![PopularRepo {
                id: "owner/model-GGUF".into(),
                downloads: 12,
                base_model: Some("owner/model".into()),
            }]
        );
    }

    fn renamed_listing(revision: &str, answered: &'static str) -> Result<Vec<RepoFile>, String> {
        let _lock = ENDPOINT_LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let target = format!("/api/models/new-owner/model/revision/{revision}?blobs=true");
        let (base, server) = scripted(2, move |index, _| match index {
            0 => wire(
                "307 Temporary Redirect",
                &format!("Location: {target}\r\n"),
                "",
            ),
            _ => wire(
                "200 OK",
                "",
                &serde_json::json!({
                    "id": answered, "sha": SHA,
                    "siblings": [{"rfilename": "tokenizer.json", "size": 4}]
                })
                .to_string(),
            ),
        });
        let _reset = EndpointReset;
        set_hf_endpoint_override(Some(base));
        let listed = Client::with_timeout(Duration::from_secs(5))
            .file_list_with_sizes(&RepoRef::new("old-owner/model", revision));
        assert_eq!(server.join().unwrap().len(), 2);
        listed
    }

    /// A card's `base_model` keeps the id a repository had when the card was
    /// written, and the Hub redirects that id after a rename.
    #[test]
    fn a_floating_listing_follows_the_hubs_rename_redirect() {
        let listed = renamed_listing("main", "new-owner/model").unwrap();
        assert_eq!(listed[0].name, "tokenizer.json");
    }

    #[test]
    fn a_rename_is_refused_when_pinned_or_when_the_answer_is_a_third_repository() {
        for (revision, answered) in [(SHA, "new-owner/model"), ("main", "third/model")] {
            let refused = renamed_listing(revision, answered).unwrap_err();
            assert!(
                refused.contains("repository_id_matches_request") && refused.contains(answered),
                "{refused}"
            );
        }
    }

    const THROTTLED: &str = "Retry-After: 0\r\n";

    #[test]
    fn a_size_head_rides_out_a_throttle() {
        for status in ["429 Too Many Requests", "503 Service Unavailable"] {
            let (base, server) = scripted(2, move |index, _| match index {
                0 => wire(status, THROTTLED, ""),
                _ => wire("200 OK", "x-linked-size: 77\r\n", ""),
            });
            let client = Client::with_timeout(Duration::from_secs(5));
            let size = client.content_length(&format!("{base}/weights"));
            let seen = server.join().unwrap();
            assert_eq!(size, Ok(Some(77)), "{status}");
            assert_eq!(seen.len(), 2);
            assert!(seen.iter().all(|line| line.starts_with("HEAD ")));
        }
    }

    #[test]
    fn a_size_head_still_fails_at_once_on_a_verdict() {
        let (base, server) = scripted(2, |_, _| wire("404 Not Found", "", ""));
        let client = Client::with_timeout(Duration::from_secs(5));
        let error = client
            .content_length(&format!("{base}/weights"))
            .unwrap_err();
        assert!(error.contains("HTTP 404"), "{error}");
        assert_eq!(server.join().unwrap().len(), 1);
    }

    #[test]
    fn a_pinned_file_head_rides_out_a_throttle_and_reads_the_redirect() {
        let digest = "a".repeat(64);
        let linked = digest.clone();
        let (base, server) = scripted(2, move |index, _| match index {
            0 => wire("429 Too Many Requests", THROTTLED, ""),
            // The linked headers are on the redirect itself. Following it
            // would need a third request, which is not answered.
            _ => wire(
                "302 Found",
                &format!(
                    "Location: /elsewhere\r\nx-linked-size: 4\r\nx-linked-etag: \"{linked}\"\r\n"
                ),
                "",
            ),
        });
        let client = Client::with_timeout(Duration::from_secs(5));
        let validator = client.pinned_lfs_validator(&format!("{base}/f"), 4, &digest, None);
        assert_eq!(server.join().unwrap().len(), 2);
        assert_eq!(validator.unwrap(), digest);
    }

    #[test]
    fn cancelling_a_throttled_head_ends_its_wait() {
        for pinned in [true, false] {
            let (answered, waiting) = std::sync::mpsc::channel();
            let (base, server) = scripted(1, move |_, _| {
                answered.send(()).unwrap();
                wire("429 Too Many Requests", "Retry-After: 30\r\n", "")
            });
            let flag = repack::CancelFlag::new();
            let worker_flag = flag.clone();
            let worker = std::thread::spawn(move || {
                let client = Client::with_timeout(Duration::from_secs(5));
                let url = format!("{base}/f");
                if pinned {
                    client
                        .pinned_lfs_validator(&url, 4, &"a".repeat(64), Some(&worker_flag))
                        .map(|_| ())
                } else {
                    client
                        .content_length_for_hub_with_control(&url, Some(&worker_flag))
                        .map(|_| ())
                }
            });
            waiting.recv_timeout(Duration::from_secs(5)).unwrap();
            // Let the response reach its retry wait before cancelling.
            std::thread::sleep(Duration::from_millis(100));
            let started = Instant::now();
            flag.cancel();
            let result = worker.join().unwrap();
            assert!(
                matches!(result, Err(HubRequestError::Cancelled)),
                "pinned {pinned}: {result:?}"
            );
            assert!(started.elapsed() < Duration::from_secs(5));
            server.join().unwrap();
        }
    }
}
