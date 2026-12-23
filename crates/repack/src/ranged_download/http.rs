//! HTTP range download implementation using reqwest.

use std::fs::{self, File, OpenOptions};
use std::io::{Read as _, Seek as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use super::chunks::{
    chunk_ranges, coalesce_ranges, fill_chunk_jobs, fill_chunks, ChunkJob, COALESCE_MAX_GAP_BYTES,
    MAX_RANGE_BYTES, RANGE_ATTEMPTS, RANGE_CONCURRENCY,
};
use super::{DownloadError, RangeSource};

/// Callback invoked on each downloaded chunk with the chunk's byte count.
pub type ByteProgressCallback = Arc<dyn Fn(u64) + Send + Sync>;

/// A cloneable cancellation flag for a download walk.
///
/// One walk holds one flag; the caller clones it out BEFORE starting so a
/// UI thread can `cancel()` it while the walk is blocking in `read_range`.
/// Every chunk read checks the flag, so a walk stops within one chunk
/// window (a few seconds at the chunk sizes this module issues) rather
/// than at the next tensor or shard boundary. Not a future and not a
/// channel. Pausing parks the walk at a checkpoint without discarding its
/// buffers or files; cancellation wakes paused workers so they can exit.
#[derive(Clone)]
pub struct CancelFlag(Arc<DownloadControl>);

struct DownloadControl {
    cancelled: AtomicBool,
    paused: Mutex<bool>,
    wake: Condvar,
}

impl CancelFlag {
    pub fn new() -> Self {
        Self(Arc::new(DownloadControl {
            cancelled: AtomicBool::new(false),
            paused: Mutex::new(false),
            wake: Condvar::new(),
        }))
    }

    pub fn cancel(&self) {
        // Use the same lock as the wait to avoid losing a cancel between
        // checking the predicate and parking a worker.
        let _paused = self.0.paused.lock().unwrap_or_else(|p| p.into_inner());
        self.0
            .cancelled
            .store(true, std::sync::atomic::Ordering::Release);
        self.0.wake.notify_all();
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.cancelled.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Bounded preflight readers drop their response before waiting so a
    /// paused request does not expire while the user decides when to resume.
    pub fn is_paused(&self) -> bool {
        *self.0.paused.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// In-flight requests finish; subsequent requests wait without losing work.
    pub fn pause(&self) -> bool {
        let mut paused = self.0.paused.lock().unwrap_or_else(|p| p.into_inner());
        if self.is_cancelled() {
            return false;
        }
        *paused = true;
        true
    }

    pub fn resume(&self) -> bool {
        let mut paused = self.0.paused.lock().unwrap_or_else(|p| p.into_inner());
        if self.is_cancelled() {
            return false;
        }
        *paused = false;
        self.0.wake.notify_all();
        true
    }

    /// Wait before issuing a request, never while holding an HTTP response.
    /// A long pause must not consume that response's timeout or retry budget.
    pub fn checkpoint(&self) -> Result<(), DownloadError> {
        let mut paused = self.0.paused.lock().unwrap_or_else(|p| p.into_inner());
        while *paused && !self.is_cancelled() {
            paused = self.0.wake.wait(paused).unwrap_or_else(|p| p.into_inner());
        }
        if self.is_cancelled() {
            Err(DownloadError::Cancelled)
        } else {
            Ok(())
        }
    }

    /// Retry delays share the pause/cancel condition variable so cancellation
    /// wakes the wait immediately and a paused walk cannot issue its next GET.
    pub fn wait_for_retry(&self, duration: std::time::Duration) -> Result<(), DownloadError> {
        let started = std::time::Instant::now();
        let mut paused = self.0.paused.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if self.is_cancelled() {
                return Err(DownloadError::Cancelled);
            }
            if *paused {
                paused = self.0.wake.wait(paused).unwrap_or_else(|p| p.into_inner());
                continue;
            }
            let remaining = duration.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                return Ok(());
            }
            paused = self
                .0
                .wake
                .wait_timeout(paused, remaining)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Identity test for the guard that unregisters its own flag when the
    /// walk ends.
    pub fn same_flag(&self, other: &CancelFlag) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Default for CancelFlag {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for CancelFlag {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CancelFlag")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

/// HTTP-backed [`RangeSource`] using the `blocking` `reqwest` client. Issues
/// `Range: bytes=start-(end-1)` GETs and requires a `206 Partial Content`
/// response, so a server that silently ignores range requests (and would
/// otherwise hand back the whole file) is caught rather than treated as
/// success.
///
/// A call is split into [`MAX_RANGE_BYTES`] chunks, up to
/// [`RANGE_CONCURRENCY`] of them in flight at once, each retried up to
/// [`RANGE_ATTEMPTS`] times. Callers see one contiguous `Vec` either way.
#[derive(Clone)]
struct CachedRedirect {
    url: String,
    expires_at: Instant,
}

/// The content hash an origin or a store gave for a file.
#[derive(Clone, PartialEq)]
enum SourceTag {
    /// `X-Linked-ETag` from the Hub's redirect: the file's own hash, the same
    /// whichever store the redirect names.
    Linked(String),
    /// The `ETag` of the response that carried the bytes.
    Stored(String),
}

pub struct HttpRangeSource {
    url: String,
    client: reqwest::blocking::Client,
    on_bytes: Option<ByteProgressCallback>,
    token: Option<String>,
    /// Set by `with_cancel`: when the flag fires, chunk reads abort with
    /// `DownloadError::Cancelled`. `None` (the default) is every existing
    /// caller -- the CLI has nothing to cancel a walk with, so nothing
    /// there changes shape.
    cancel: Option<CancelFlag>,
    /// Optional durable cache for completed ranges. The catalog enables this
    /// only for immutable repository revisions, so a URL identifies stable
    /// bytes across retries and app launches.
    cache_dir: Option<PathBuf>,
    pinned_identity: Option<(String, u64, Option<String>)>,
    /// The file length the server reported, from the first `Content-Range`
    /// carrying one. Safetensors `data_offsets` come from the checkpoint and
    /// nothing else compares them to the file, so this is what `read_range`
    /// holds a declared range against before allocating for it.
    source_len: OnceLock<u64>,
    /// What identified the file on the first response. A floating revision
    /// can be re-uploaded during a walk, and mixing two uploads gives a
    /// complete install of garbage. See [`Self::check_same_source`].
    source_tag: OnceLock<SourceTag>,
    /// [`CHUNK_DEADLINE`], which tests shorten.
    chunk_deadline: Duration,
    /// Cached unauthenticated CDN redirect target (e.g. Xet CloudFront
    /// presigned URL). Skips repeated 302 round trips through `huggingface.co`
    /// on subsequent ranges and refreshes automatically if expired or rejected.
    resolved_url: RwLock<Option<CachedRedirect>>,
}

/// The longest range `read_range` accepts when the server reports no file
/// length, so there is nothing to check it against. RFC 9110 allows `*`, and
/// Hugging Face does send a real total, so this only applies to a mirror. Far
/// above any single tensor, which keeps real reads working there, and far below
/// where the allocator fails, which is the abort this exists to stop.
const UNKNOWN_LENGTH_MAX_RANGE_BYTES: u64 = 64 * 1024 * 1024 * 1024;

/// `connect_timeout` bounds the TCP/TLS handshake. The blocking client's
/// `timeout` bounds each wait, not the whole request: once for the response
/// headers, then again for every body read (checked in the vendored reqwest
/// 0.13.5, `blocking/client.rs` and `blocking/response.rs`). A cancel is only
/// seen between waits, so this is also how long a cancel can take on a
/// connection that went silent.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
const READ_TIMEOUT: Duration = Duration::from_secs(30);
/// Bounds one whole chunk, which `READ_TIMEOUT` does not: a peer that sends a
/// few bytes at a time would never trip it. Sized for one [`MAX_RANGE_BYTES`]
/// chunk at about 28 KB/s. The retry ladder (`RANGE_ATTEMPTS`) is what
/// recovers from a single slow or dropped chunk.
const CHUNK_DEADLINE: Duration = Duration::from_secs(600);
const MAX_REDIRECTS: usize = 10;
const DEFAULT_REDIRECT_TTL: Duration = Duration::from_secs(600);
const MIN_REDIRECT_TTL: Duration = Duration::from_secs(30);
const MAX_REDIRECT_TTL: Duration = Duration::from_secs(1800);
const REDIRECT_EXPIRY_MARGIN: Duration = Duration::from_secs(60);

fn build_client() -> reqwest::blocking::Client {
    static CLIENT: OnceLock<reqwest::blocking::Client> = OnceLock::new();
    CLIENT.get_or_init(|| new_client(READ_TIMEOUT)).clone()
}

fn new_client(read_timeout: Duration) -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        // `http1_only` IS the optimization; [`RANGE_CONCURRENCY`] on its
        // own is not. Every one of these URLs redirects to the Xet LFS
        // bridge, which speaks HTTP/2, and reqwest would then multiplex
        // all the concurrent chunk GETs onto ONE connection -- so one
        // CloudFront edge, so the one per-edge rate cap, so the
        // concurrency buys exactly nothing. There is no error and no
        // warning in that case, only the old wall clock (AGENTS.md
        // Gotcha 46). HTTP/1.1 forces a connection per in-flight
        // request, which is what the measurement in
        // [`RANGE_CONCURRENCY`]'s table was taken over.
        .http1_only()
        .pool_max_idle_per_host(RANGE_CONCURRENCY * 2)
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(read_timeout)
        // Redirects are followed manually in `send_range_from_origin`
        // so the presigned CDN URL can be cached across chunks while
        // keeping `Authorization` strictly scoped to the origin host.
        .redirect(reqwest::redirect::Policy::none())
        .build()
        // Matches `Client::new`, which panics on the same failure.
        .expect("blocking HTTP client")
}

impl HttpRangeSource {
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            client: build_client(),
            on_bytes: None,
            token: None,
            cancel: None,
            cache_dir: None,
            pinned_identity: None,
            source_len: OnceLock::new(),
            source_tag: OnceLock::new(),
            chunk_deadline: CHUNK_DEADLINE,
            resolved_url: RwLock::new(None),
        }
    }

    pub fn with_progress(url: impl Into<String>, on_bytes: ByteProgressCallback) -> Self {
        Self {
            url: url.into(),
            client: build_client(),
            on_bytes: Some(on_bytes),
            token: None,
            cancel: None,
            cache_dir: None,
            pinned_identity: None,
            source_len: OnceLock::new(),
            source_tag: OnceLock::new(),
            chunk_deadline: CHUNK_DEADLINE,
            resolved_url: RwLock::new(None),
        }
    }

    /// Attach a cancel flag: once `CancelFlag::cancel` has been called on
    /// it, every chunk read this source issues aborts with
    /// `DownloadError::Cancelled`.
    pub fn with_cancel(mut self, cancel: CancelFlag) -> Self {
        self.cancel = Some(cancel);
        self
    }

    /// Attach a bearer authentication token for gated repositories.
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Attach an optional bearer authentication token for gated repositories.
    pub fn with_optional_token(mut self, token: Option<impl Into<String>>) -> Self {
        self.token = token.map(|t| t.into());
        self
    }

    /// Persist completed ranges below `directory` so a later walk can reuse
    /// them. Cache entries carry their own SHA-256 and are ignored on any I/O
    /// or integrity failure. The final install still performs its normal
    /// manifest verification.
    pub fn with_cache_dir(mut self, directory: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(directory.into());
        self
    }

    /// Bind cached ranges and responses to the caller's validated immutable
    /// source, size, and optional strong ETag. Legacy ranged reads retain
    /// their URL cache identity and response contract.
    pub fn with_pinned_identity(
        mut self,
        identity: impl Into<String>,
        total_bytes: u64,
        validator: Option<String>,
    ) -> Self {
        self.pinned_identity = Some((identity.into(), total_bytes, validator));
        self
    }

    /// A whole-file digest failure poisons otherwise internally valid chunks.
    /// Remove only this source's cache so retry can fetch fresh bytes.
    pub fn invalidate_cache(&self) -> Result<(), std::io::Error> {
        let Some(dir) = self.source_cache_dir() else {
            return Ok(());
        };
        match fs::remove_dir_all(dir) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            result => result,
        }
    }

    /// The directory holding only this source's cached ranges, or `None`
    /// without a cache. Callers that publish the bytes elsewhere remove it.
    pub fn source_cache_dir(&self) -> Option<PathBuf> {
        let path = self.cache_path(0, 0)?;
        Some(
            path.parent()
                .expect("cache path has a source parent")
                .to_path_buf(),
        )
    }

    fn cache_path(&self, start: u64, end_exclusive: u64) -> Option<PathBuf> {
        let root = self.cache_dir.as_ref()?;
        let identity = self
            .pinned_identity
            .as_ref()
            .map_or(self.url.as_str(), |(identity, _, _)| identity.as_str());
        let source = model_io::hash_data(identity.as_bytes());
        Some(
            root.join(source)
                .join(format!("{start}-{end_exclusive}.range")),
        )
    }

    fn read_cached_chunk(&self, start: u64, end_exclusive: u64, dst: &mut [u8]) -> bool {
        let Some(path) = self.cache_path(start, end_exclusive) else {
            return false;
        };
        let expected_len = dst.len() as u64 + 64;
        let result = (|| -> Result<(), std::io::Error> {
            let mut file = File::open(&path)?;
            if file.metadata()?.len() != expected_len {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "cached range has the wrong length",
                ));
            }
            let mut expected_hash = [0u8; 64];
            file.read_exact(&mut expected_hash)?;
            file.read_exact(dst)?;
            if model_io::hash_data(dst).as_bytes() != expected_hash {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "cached range hash mismatch",
                ));
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                if let Some(on_bytes) = &self.on_bytes {
                    on_bytes(dst.len() as u64);
                }
                true
            }
            Err(_) => {
                let _ = fs::remove_file(path);
                false
            }
        }
    }

    fn persist_cached_chunk(&self, start: u64, end_exclusive: u64, bytes: &[u8]) {
        static CACHE_TEMP_ID: AtomicU64 = AtomicU64::new(0);
        let Some(path) = self.cache_path(start, end_exclusive) else {
            return;
        };
        let Some(parent) = path.parent() else {
            return;
        };
        if fs::create_dir_all(parent).is_err() {
            return;
        }
        let suffix = CACHE_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let temp = parent.join(format!(".range-{}-{suffix}.tmp", std::process::id()));
        let write = (|| -> Result<(), std::io::Error> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)?;
            file.write_all(model_io::hash_data(bytes).as_bytes())?;
            file.write_all(bytes)?;
            // Skip `sync_all` (`F_FULLFSYNC` on macOS) for temporary resume
            // cache chunks: every entry carries a 64-byte SHA-256 prefix and
            // is atomically renamed; any truncated or un-flushed entry after
            // power loss is detected and refetched by `read_cached_chunk`.
            drop(file);
            match fs::rename(&temp, &path) {
                Ok(()) => Ok(()),
                Err(_) if path.is_file() => {
                    let _ = fs::remove_file(&temp);
                    Ok(())
                }
                Err(error) => Err(error),
            }
        })();
        if write.is_err() {
            let _ = fs::remove_file(temp);
        }
    }

    fn cached_redirect_url(&self) -> Option<String> {
        let guard = self.resolved_url.read().unwrap_or_else(|p| p.into_inner());
        let entry = guard.as_ref()?;
        (Instant::now() < entry.expires_at).then(|| entry.url.clone())
    }

    fn clear_cached_redirect(&self) {
        *self.resolved_url.write().unwrap_or_else(|p| p.into_inner()) = None;
    }

    fn store_cached_redirect(&self, url: String) {
        let ttl = redirect_ttl_for_url(&url);
        *self.resolved_url.write().unwrap_or_else(|p| p.into_inner()) = Some(CachedRedirect {
            url,
            expires_at: Instant::now() + ttl,
        });
    }

    fn send_single_range_request(
        &self,
        url: &str,
        range_header: &str,
        send_auth: bool,
    ) -> Result<reqwest::blocking::Response, DownloadError> {
        let mut request = self
            .client
            .get(url)
            .header(reqwest::header::RANGE, range_header);
        if send_auth {
            if let Some(token) = self
                .token
                .as_ref()
                .filter(|_| hf_token_allowed_for_url(url))
            {
                request = request.bearer_auth(token);
            }
        }
        if let Some((_, _, Some(validator))) = &self.pinned_identity {
            request = request.header(reqwest::header::IF_MATCH, format!("\"{validator}\""));
        }
        request
            .send()
            .map_err(|e| DownloadError::Request(e.to_string()))
    }

    /// Issues one `Range` GET and requires a 206.
    fn send_range(
        &self,
        start: u64,
        end_inclusive: u64,
    ) -> Result<reqwest::blocking::Response, DownloadError> {
        let range_header = format!("bytes={start}-{end_inclusive}");
        if let Some(cached) = self.cached_redirect_url() {
            match self.send_single_range_request(&cached, &range_header, false) {
                Ok(response) if response.status().as_u16() == 206 => {
                    self.check_same_source(&response, None)?;
                    return Ok(response);
                }
                Ok(response) if throttled_status(response.status().as_u16()) => {
                    return Err(unexpected_status(&response));
                }
                Ok(_) | Err(_) => {
                    // Presigned CDN URL expired, was rejected, or dropped;
                    // re-resolve cleanly from the origin URL.
                    self.clear_cached_redirect();
                }
            }
            // The failed request may have used up a whole timeout.
            if let Some(cancel) = &self.cancel {
                cancel.checkpoint()?;
            }
        }
        self.send_range_from_origin(&range_header)
    }

    fn send_range_from_origin(
        &self,
        range_header: &str,
    ) -> Result<reqwest::blocking::Response, DownloadError> {
        let origin_parsed = reqwest::Url::parse(&self.url).ok();
        let mut current_url = self.url.clone();
        let mut linked = None;
        for hop in 0..=MAX_REDIRECTS {
            let current_parsed = reqwest::Url::parse(&current_url).ok();
            let same_as_origin = match (&origin_parsed, &current_parsed) {
                (Some(a), Some(b)) => same_origin(a, b),
                _ => hop == 0,
            };
            let send_auth = same_as_origin && hf_token_allowed_for_url(&current_url);
            let response = self.send_single_range_request(&current_url, range_header, send_auth)?;
            let status = response.status().as_u16();
            linked = linked.or_else(|| strong_tag(&response, "x-linked-etag"));
            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                if hop == MAX_REDIRECTS {
                    return Err(DownloadError::Request("too many redirects".into()));
                }
                let Some(location) = response
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                else {
                    return Err(unexpected_status(&response));
                };
                let next = match current_parsed {
                    Some(base) => base
                        .join(location)
                        .map_err(|e| DownloadError::Request(format!("invalid redirect: {e}")))?
                        .into(),
                    None => location.to_string(),
                };
                current_url = next;
                continue;
            }
            if status != 206 {
                return Err(unexpected_status(&response));
            }
            self.check_same_source(&response, linked)?;
            // Cache unauthenticated redirect targets (e.g. Xet/CloudFront
            // presigned URLs) so subsequent ranges bypass `huggingface.co`.
            if hop > 0 && !send_auth {
                self.store_cached_redirect(current_url);
            }
            return Ok(response);
        }
        Err(DownloadError::Request("too many redirects".into()))
    }

    /// Keeps the file length from the first 206's `Content-Range: bytes
    /// a-b/total` and the file's content hash, and refuses a later response
    /// that disagrees with either. `linked` is the `X-Linked-ETag` met on the
    /// way to this response.
    ///
    /// A missing header or a `*` total leaves that part unknown rather than
    /// failing: the body length check still protects the read itself. Hashes
    /// of different kinds are not compared, since the Hub's store names a file
    /// by its Xet hash and the Hub names it by sha256. A pinned source has its
    /// own, stricter checks in [`Self::read_chunk`].
    fn check_same_source(
        &self,
        response: &reqwest::blocking::Response,
        linked: Option<String>,
    ) -> Result<(), DownloadError> {
        if self.pinned_identity.is_some() {
            return Ok(());
        }
        let changed = || DownloadError::SourceIdentity("source_unchanged_during_download");
        let total = response
            .headers()
            .get(reqwest::header::CONTENT_RANGE)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.rsplit_once('/'))
            .and_then(|(_, total)| total.trim().parse::<u64>().ok());
        if let Some(total) = total {
            if *self.source_len.get_or_init(|| total) != total {
                return Err(changed());
            }
        }
        let tag = linked
            .map(SourceTag::Linked)
            .or_else(|| strong_tag(response, "etag").map(SourceTag::Stored));
        if let Some(tag) = tag {
            let first = self.source_tag.get_or_init(|| tag.clone());
            if std::mem::discriminant(first) == std::mem::discriminant(&tag) && *first != tag {
                return Err(changed());
            }
        }
        Ok(())
    }

    fn known_source_len(&self) -> Option<u64> {
        match &self.pinned_identity {
            Some((_, total_bytes, _)) => Some(*total_bytes),
            None => self.source_len.get().copied(),
        }
    }

    /// Asks the server for the file length with a one-byte range. Bypasses the
    /// range cache, since a cache hit carries no `Content-Range`, and reports
    /// no progress, since no weight bytes moved.
    fn probe_source_len(&self) -> Result<Option<u64>, DownloadError> {
        self.with_retries(|| {
            if let Some(cancel) = &self.cancel {
                cancel.checkpoint()?;
            }
            self.send_range(0, 0).map(drop)
        })?;
        Ok(self.known_source_len())
    }

    /// Refuses a range the file cannot hold, before anything is sized from it.
    ///
    /// Reads of at most one chunk skip the probe: their buffer is bounded no
    /// matter what the header claims, and a short body already fails them, so
    /// they stay one request as they always were. `ShortRead` reports what the
    /// file does hold, matching `MemoryRangeSource`, because `fetch_gguf_header`
    /// re-reads exactly `actual` bytes after a speculative read past EOF.
    fn check_range_within_source(
        &self,
        start: u64,
        end_exclusive: u64,
    ) -> Result<(), DownloadError> {
        let requested = end_exclusive - start;
        let source_len = match self.known_source_len() {
            None if requested > MAX_RANGE_BYTES => self.probe_source_len()?,
            known => known,
        };
        match source_len {
            Some(total) if end_exclusive > total => Err(DownloadError::ShortRead {
                expected: requested,
                actual: total.saturating_sub(start),
            }),
            None if requested > UNKNOWN_LENGTH_MAX_RANGE_BYTES => {
                Err(DownloadError::InvalidRange {
                    start,
                    end_exclusive,
                })
            }
            _ => Ok(()),
        }
    }

    /// One `Range` GET, no retry, written straight into `dst`. Length is
    /// checked here so a truncated body is a retryable error rather than
    /// silent corruption.
    fn read_chunk(
        &self,
        start: u64,
        end_exclusive: u64,
        dst: &mut [u8],
    ) -> Result<(), DownloadError> {
        if let Some(cancel) = &self.cancel {
            cancel.checkpoint()?;
        }
        if self.read_cached_chunk(start, end_exclusive, dst) {
            return Ok(());
        }
        let end_inclusive = end_exclusive.saturating_sub(1);
        let started = Instant::now();
        let mut response = self.send_range(start, end_inclusive)?;
        if let Some((_, total_bytes, validator)) = &self.pinned_identity {
            if response
                .content_length()
                .is_some_and(|size| size != end_exclusive - start)
            {
                return Err(DownloadError::SourceIdentity(
                    "downloaded_size_matches_authoritative_source",
                ));
            }
            let expected = format!("bytes {start}-{end_inclusive}/{total_bytes}");
            if response
                .headers()
                .get(reqwest::header::CONTENT_RANGE)
                .and_then(|value| value.to_str().ok())
                != Some(expected.as_str())
            {
                return Err(DownloadError::SourceIdentity(
                    "downloaded_range_matches_pinned_source",
                ));
            }
            if let (Some(validator), Some(actual)) =
                (validator, response.headers().get(reqwest::header::ETAG))
            {
                let expected = format!("\"{validator}\"");
                if actual.to_str().ok() != Some(expected.as_str()) {
                    return Err(DownloadError::SourceIdentity(
                        "downloaded_validator_matches_pinned_source",
                    ));
                }
            }
        }
        // Read straight into `dst` rather than buffering the whole body via
        // `response.bytes()` and then copying: with `RANGE_CONCURRENCY`
        // chunks in flight, that doubled peak memory above the caller's own
        // buffer (an extra ~512 MiB at the default chunk size and
        // concurrency), which is exactly the overhead the disjoint-slice
        // design in `fill_chunks` exists to avoid. A manual loop rather than
        // `read_exact` so a short body reports how much it actually got
        // (`read_exact` only distinguishes "all" from "not all").
        let expected = end_exclusive - start;
        let mut read = 0usize;
        while read < dst.len() {
            if self.cancel.as_ref().is_some_and(CancelFlag::is_cancelled) {
                return Err(DownloadError::Cancelled);
            }
            if started.elapsed() >= self.chunk_deadline {
                return Err(DownloadError::Request(format!(
                    "bytes {start}-{end_inclusive} took longer than {} s",
                    self.chunk_deadline.as_secs_f32()
                )));
            }
            match response.read(&mut dst[read..]) {
                Ok(0) => break,
                Ok(n) => read += n,
                Err(e) => return Err(DownloadError::Request(e.to_string())),
            }
        }
        if read as u64 != expected {
            return Err(DownloadError::ShortRead {
                expected,
                actual: read as u64,
            });
        }
        if self.pinned_identity.is_some() {
            let mut extra = [0u8; 1];
            if response
                .read(&mut extra)
                .map_err(|error| DownloadError::Request(error.to_string()))?
                != 0
            {
                return Err(DownloadError::SourceIdentity(
                    "downloaded_size_matches_authoritative_source",
                ));
            }
        }
        self.persist_cached_chunk(start, end_exclusive, dst);
        if let Some(on_bytes) = &self.on_bytes {
            on_bytes(read as u64);
        }
        Ok(())
    }

    /// [`Self::read_chunk`] under [`Self::with_retries`].
    fn read_chunk_retrying(
        &self,
        start: u64,
        end_exclusive: u64,
        dst: &mut [u8],
    ) -> Result<(), DownloadError> {
        self.with_retries(|| self.read_chunk(start, end_exclusive, dst))
    }

    /// The retry ladder: [`RANGE_ATTEMPTS`] attempts with an exponential
    /// backoff capped at four seconds.
    ///
    /// **A STATUS IS FATAL OR THROTTLED, AND FOR THE LIFE OF THIS SURFACE
    /// EVERY STATUS WAS FATAL.** The reasoning this replaces was sound for the
    /// case it was written for -- "a range the server will not serve at all is
    /// not going to start working" is true of 404 and 416 -- and it swept in
    /// the one status that means the exact opposite. 429 is the canonical
    /// "back off and retry"; treating it as permanent aborts a twenty-minute
    /// walk on its first occurrence, and this walk CANNOT RESUME, so the whole
    /// stream restarts.
    ///
    /// Found by M-V3's own gate: three consecutive 16 GB `qwen38` streams died
    /// on a 429 from the Xet CDN bridge (NOT from `huggingface.co/resolve`,
    /// whose `ratelimit` header read 2998 of 3000 remaining at the moment of
    /// failure -- the two have separate quotas and only one of them is
    /// observable from a response header).
    ///
    /// 5xx joins it for the same reason: a gateway error is the server saying
    /// "not now". Everything else stays fatal, so a 404 still fails on the
    /// first attempt rather than eight times.
    fn with_retries(
        &self,
        attempt_once: impl FnMut() -> Result<(), DownloadError>,
    ) -> Result<(), DownloadError> {
        self.with_retries_unless(|| false, attempt_once).map(|_| ())
    }

    /// [`Self::with_retries`] that also gives up, answering `Ok(false)`, once
    /// `abandoned` says the result is no longer wanted. That is not an error
    /// so that a caller cannot mistake the transient failure being retried
    /// for the one that ended its download.
    fn with_retries_unless(
        &self,
        abandoned: impl Fn() -> bool,
        mut attempt_once: impl FnMut() -> Result<(), DownloadError>,
    ) -> Result<bool, DownloadError> {
        let mut last = None;
        for attempt in 0..RANGE_ATTEMPTS {
            if abandoned() {
                return Ok(false);
            }
            match attempt_once() {
                Ok(()) => return Ok(true),
                // A cancel is not a network condition: retrying it would
                // spend the ladder's backoffs pretending the caller did not
                // just ask the walk to stop.
                Err(e @ DownloadError::Cancelled) => return Err(e),
                Err(e @ DownloadError::SourceIdentity(_)) => return Err(e),
                Err(DownloadError::UnexpectedStatus {
                    status,
                    retry_after,
                }) if throttled_status(status) => {
                    last = Some(DownloadError::UnexpectedStatus {
                        status,
                        retry_after,
                    });
                    if attempt + 1 < RANGE_ATTEMPTS {
                        self.wait_retry_delay(throttle_backoff(attempt, retry_after), &abandoned)?;
                    }
                }
                Err(e @ DownloadError::UnexpectedStatus { .. }) => return Err(e),
                Err(e) => {
                    last = Some(e);
                    if attempt + 1 < RANGE_ATTEMPTS {
                        self.wait_retry_delay(
                            std::time::Duration::from_millis(250 << attempt.min(4)),
                            &abandoned,
                        )?;
                    }
                }
            }
        }
        Err(last.expect("RANGE_ATTEMPTS is nonzero, so a failed loop recorded an error"))
    }

    /// Waits in short steps, because `abandoned` has nothing to wake a sleep
    /// with and a throttled backoff can last thirty seconds.
    fn wait_retry_delay(
        &self,
        duration: Duration,
        abandoned: impl Fn() -> bool,
    ) -> Result<(), DownloadError> {
        const STEP: Duration = Duration::from_millis(100);
        let started = Instant::now();
        while !abandoned() {
            let remaining = duration.saturating_sub(started.elapsed());
            if remaining.is_zero() {
                break;
            }
            let step = remaining.min(STEP);
            match &self.cancel {
                Some(cancel) => cancel.wait_for_retry(step)?,
                None => std::thread::sleep(step),
            }
        }
        Ok(())
    }

    /// The number of files and range workers available to one download batch.
    pub const FILE_DOWNLOAD_WORKERS: usize = RANGE_CONCURRENCY;

    /// Download a complete remote file. Only a complete file is renamed into
    /// `destination`; an interrupted transfer resumes from the range cache.
    pub fn download_to(&self, destination: &Path, total_bytes: u64) -> Result<u64, DownloadError> {
        Self::download_batch(&[(self, destination, total_bytes)]).map_err(|(_, error)| error)?;
        Ok(total_bytes)
    }

    /// Download up to eight files using one pool of range workers. A failure
    /// carries the file's index in the input so callers can report its path.
    ///
    /// The first range that fails for good ends the batch: no new range is
    /// started and waiting retries stop. Ranges already on the wire finish,
    /// so with a cache directory the next try does not fetch them again.
    pub fn download_batch(files: &[(&Self, &Path, u64)]) -> Result<(), (usize, DownloadError)> {
        if files.len() > Self::FILE_DOWNLOAD_WORKERS {
            return Err((
                0,
                DownloadError::Request("download batch exceeds worker limit".into()),
            ));
        }
        let pending = files
            .iter()
            .enumerate()
            .map(|(index, &(source, destination, size))| {
                PendingDownload::new(source, destination, size).map_err(|error| (index, error))
            })
            .collect::<Result<Vec<_>, _>>()?;

        // Rotate among files so even a large first shard leaves slots for the
        // other files. Idle slots go to any file that still has ranges.
        // The number beside the queue counts dispatched ranges.
        let queue = Mutex::new((
            pending
                .iter()
                .enumerate()
                .filter(|(_, file)| file.size != 0)
                .map(|(index, _)| (index, 0u64))
                .collect::<std::collections::VecDeque<_>>(),
            0u64,
        ));
        let workers = pending
            .iter()
            .map(|file| {
                file.size
                    .div_ceil(MAX_RANGE_BYTES)
                    .min(RANGE_CONCURRENCY as u64) as usize
            })
            .sum::<usize>()
            .min(RANGE_CONCURRENCY);
        let failures = Mutex::new(Vec::new());
        let failed = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    if failed.load(Ordering::Relaxed) {
                        break;
                    }
                    let (order, index, start, end) = {
                        let mut guard = queue.lock().expect("download queue lock");
                        let (queue, dispatched) = &mut *guard;
                        let Some((index, start)) = queue.pop_front() else {
                            break;
                        };
                        *dispatched += 1;
                        let size = pending[index].size;
                        let end = start.saturating_add(MAX_RANGE_BYTES).min(size);
                        if end < size {
                            queue.push_back((index, end));
                        }
                        (*dispatched, index, start, end)
                    };
                    let abandoned = || failed.load(Ordering::Relaxed);
                    if let Err(error) = pending[index].fetch(start, end, abandoned) {
                        failed.store(true, Ordering::Relaxed);
                        failures
                            .lock()
                            .expect("download failure lock")
                            .push((order, index, error));
                    }
                });
            }
        });
        if let Some((index, error)) =
            root_failure(failures.into_inner().expect("download failure lock"))
        {
            return Err((index, error));
        }
        for (index, file) in pending.into_iter().enumerate() {
            file.publish().map_err(|error| (index, error))?;
        }
        Ok(())
    }
}

/// The failure a batch reports, from `(dispatch order, file index, error)`
/// entries in the order they happened.
///
/// A cancel that came first is the user's answer whatever else then broke. A
/// cancel after a real failure is not what stopped the batch, so it must not
/// hide that failure. Among real failures the earliest dispatched one is
/// reported: every range started after it has a higher number, so the choice
/// does not depend on which worker lost the race.
fn root_failure(failures: Vec<(u64, usize, DownloadError)>) -> Option<(usize, DownloadError)> {
    let cancelled = |error: &DownloadError| matches!(error, DownloadError::Cancelled);
    let first_is_cancel = cancelled(&failures.first()?.2);
    failures
        .into_iter()
        .filter(|(_, _, error)| cancelled(error) == first_is_cancel)
        .min_by_key(|(order, _, _)| *order)
        .map(|(_, index, error)| (index, error))
}

struct PendingDownload<'a> {
    source: &'a HttpRangeSource,
    destination: &'a Path,
    size: u64,
    output: Mutex<File>,
    partial: DownloadPartial,
}

impl<'a> PendingDownload<'a> {
    fn new(
        source: &'a HttpRangeSource,
        destination: &'a Path,
        size: u64,
    ) -> Result<Self, DownloadError> {
        static NEXT_PARTIAL: AtomicU64 = AtomicU64::new(0);
        if destination.exists() {
            return Err(DownloadError::Request(format!(
                "refusing to overwrite {}",
                destination.display()
            )));
        }
        if destination.file_name().is_none() {
            return Err(DownloadError::Request(
                "download destination has no file name".into(),
            ));
        }
        let parent = destination.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|error| DownloadError::Request(error.to_string()))?;
        // A remote filename can match another file's conventional .partial
        // name. Exclusive creation keeps each active transfer's bytes separate.
        let (partial, output) = loop {
            let id = NEXT_PARTIAL.fetch_add(1, Ordering::Relaxed);
            let partial = parent.join(format!(
                ".turbospark-download-{}-{id}.partial",
                std::process::id()
            ));
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&partial)
            {
                Ok(output) => break (partial, output),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(DownloadError::Request(error.to_string())),
            }
        };
        let pending = Self {
            source,
            destination,
            size,
            output: Mutex::new(output),
            partial: DownloadPartial(partial),
        };
        pending
            .output
            .lock()
            .expect("download output lock")
            .set_len(size)
            .map_err(|error| DownloadError::Request(error.to_string()))?;
        Ok(pending)
    }

    /// Fetches one range into the partial file, or gives up without an error
    /// between two attempts once `abandoned` says the batch has failed.
    fn fetch(
        &self,
        start: u64,
        end: u64,
        abandoned: impl Fn() -> bool,
    ) -> Result<(), DownloadError> {
        let mut bytes = vec![0u8; (end - start) as usize];
        if !self
            .source
            .with_retries_unless(abandoned, || self.source.read_chunk(start, end, &mut bytes))?
        {
            return Ok(());
        }
        let mut output = self.output.lock().expect("download output lock");
        output
            .seek(std::io::SeekFrom::Start(start))
            .and_then(|_| output.write_all(&bytes))
            .map_err(|error| DownloadError::Request(error.to_string()))
    }

    fn publish(self) -> Result<(), DownloadError> {
        if let Some(cancel) = &self.source.cancel {
            cancel.checkpoint()?;
        }
        self.output
            .into_inner()
            .expect("download output lock")
            .sync_all()
            .map_err(|error| DownloadError::Request(error.to_string()))?;
        if self.destination.exists() {
            return Err(DownloadError::Request(format!(
                "refusing to overwrite {}",
                self.destination.display()
            )));
        }
        fs::rename(&self.partial.0, self.destination)
            .map_err(|error| DownloadError::Request(error.to_string()))
    }
}

struct DownloadPartial(PathBuf);

impl Drop for DownloadPartial {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// Whether a non-206 status is the server asking to be retried later.
///
/// 429 is the whole point (see [`HttpRangeSource::read_chunk_retrying`]); the
/// 5xx pair are gateway failures that a CDN recovers from. A LIST rather than
/// a `>= 500` range, so a future status is fatal until someone establishes it
/// is not -- the failure this replaces came from a rule that was too broad,
/// and widening it back by default would repeat that in the other direction.
fn throttled_status(status: u16) -> bool {
    matches!(status, 429 | 500 | 502 | 503 | 504)
}

/// How long to wait before re-issuing a throttled range.
///
/// The server's own `Retry-After` wins when it sent one, because it knows its
/// window and this side is guessing. Otherwise an exponential backoff from ONE
/// SECOND, which is deliberately slower than the 250ms transport ladder: that
/// one recovers from a dropped connection, and re-hammering a rate limiter at
/// 250ms simply spends the retries before the window moves.
///
/// Capped at 30s so eight attempts span about a minute at worst, which is
/// bounded against a walk that already takes twenty.
fn throttle_backoff(attempt: usize, retry_after: Option<u64>) -> std::time::Duration {
    const CAP: u64 = 30;
    let seconds = match retry_after {
        Some(after) => after.min(CAP),
        None => (1u64 << attempt.min(5)).min(CAP),
    };
    std::time::Duration::from_secs(seconds)
}

fn unexpected_status(response: &reqwest::blocking::Response) -> DownloadError {
    let status = response.status().as_u16();
    // `Retry-After` is read HERE because it is a property of this
    // response and is gone by the time the ladder sees the error.
    // Seconds form only: the HTTP-date form is legal and no CDN in
    // this walk's path uses it, so parsing one would be untested code
    // guarding an unobserved case.
    let retry_after = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<u64>().ok());
    DownloadError::UnexpectedStatus {
        status,
        retry_after,
    }
}

/// A header holding a strong validator. A weak one (`W/"..."`) does not
/// promise equal bytes.
fn strong_tag(response: &reqwest::blocking::Response, name: &str) -> Option<String> {
    let value = response.headers().get(name)?.to_str().ok()?;
    (!value.starts_with("W/")).then(|| value.to_string())
}

fn same_origin(a: &reqwest::Url, b: &reqwest::Url) -> bool {
    a.scheme() == b.scheme()
        && a.host_str()
            .zip(b.host_str())
            .is_some_and(|(ha, hb)| ha.eq_ignore_ascii_case(hb))
        && a.port_or_known_default() == b.port_or_known_default()
}

/// Derives a bounded TTL from a presigned redirect URL's `Expires` (epoch
/// seconds) or `X-Amz-Expires` (delta seconds) query parameter when present.
fn redirect_ttl_for_url(url: &str) -> Duration {
    let Ok(parsed) = reqwest::Url::parse(url) else {
        return DEFAULT_REDIRECT_TTL;
    };
    let now_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    for (key, value) in parsed.query_pairs() {
        if key.eq_ignore_ascii_case("Expires") {
            if let Ok(expiry_epoch) = value.parse::<u64>() {
                let remaining = expiry_epoch.saturating_sub(now_epoch);
                let safe = Duration::from_secs(remaining).saturating_sub(REDIRECT_EXPIRY_MARGIN);
                return safe.clamp(MIN_REDIRECT_TTL, MAX_REDIRECT_TTL);
            }
        } else if key.eq_ignore_ascii_case("X-Amz-Expires") {
            if let Ok(seconds) = value.parse::<u64>() {
                let safe = Duration::from_secs(seconds).saturating_sub(REDIRECT_EXPIRY_MARGIN);
                return safe.clamp(MIN_REDIRECT_TTL, MAX_REDIRECT_TTL);
            }
        }
    }
    DEFAULT_REDIRECT_TTL
}

impl RangeSource for HttpRangeSource {
    fn read_range(&self, start: u64, end_exclusive: u64) -> Result<Vec<u8>, DownloadError> {
        if let Some(cancel) = &self.cancel {
            cancel.checkpoint()?;
        }
        if start > end_exclusive {
            return Err(DownloadError::InvalidRange {
                start,
                end_exclusive,
            });
        }
        self.check_range_within_source(start, end_exclusive)?;
        let chunks = chunk_ranges(start, end_exclusive, MAX_RANGE_BYTES);
        let mut out = vec![0u8; (end_exclusive - start) as usize];
        fill_chunks(
            &mut out,
            &chunks,
            RANGE_CONCURRENCY,
            |chunk_start, chunk_end, dst| self.read_chunk_retrying(chunk_start, chunk_end, dst),
        )?;
        Ok(out)
    }

    fn read_ranges(&self, ranges: &[(u64, u64)]) -> Result<Vec<Vec<u8>>, DownloadError> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }
        if ranges.len() == 1 {
            return self.read_range(ranges[0].0, ranges[0].1).map(|v| vec![v]);
        }
        if let Some(cancel) = &self.cancel {
            cancel.checkpoint()?;
        }
        for &(start, end_exclusive) in ranges {
            if start > end_exclusive {
                return Err(DownloadError::InvalidRange {
                    start,
                    end_exclusive,
                });
            }
        }
        let spans = coalesce_ranges(ranges, COALESCE_MAX_GAP_BYTES);
        if spans.is_empty() {
            return Ok(vec![Vec::new(); ranges.len()]);
        }
        let mut total_span_bytes = 0u64;
        for span in &spans {
            self.check_range_within_source(span.start, span.end_exclusive)?;
            total_span_bytes = total_span_bytes
                .checked_add(span.end_exclusive - span.start)
                .ok_or(DownloadError::InvalidRange {
                    start: span.start,
                    end_exclusive: span.end_exclusive,
                })?;
        }
        if self.known_source_len().is_none() && total_span_bytes > UNKNOWN_LENGTH_MAX_RANGE_BYTES {
            let last = spans.last().expect("spans is non-empty");
            return Err(DownloadError::InvalidRange {
                start: spans[0].start,
                end_exclusive: last.end_exclusive,
            });
        }

        let mut span_buffers: Vec<Vec<u8>> = spans
            .iter()
            .map(|span| vec![0u8; (span.end_exclusive - span.start) as usize])
            .collect();
        {
            let mut jobs: Vec<ChunkJob<'_>> = Vec::new();
            for (span, buf) in spans.iter().zip(span_buffers.iter_mut()) {
                let chunks = chunk_ranges(span.start, span.end_exclusive, MAX_RANGE_BYTES);
                let mut rest: &mut [u8] = buf.as_mut_slice();
                for (chunk_start, chunk_end) in chunks {
                    let (head, tail) = rest.split_at_mut((chunk_end - chunk_start) as usize);
                    let job_index = jobs.len();
                    jobs.push((job_index, chunk_start, chunk_end, head));
                    rest = tail;
                }
            }
            fill_chunk_jobs(jobs, RANGE_CONCURRENCY, |chunk_start, chunk_end, dst| {
                self.read_chunk_retrying(chunk_start, chunk_end, dst)
            })?;
        }

        let mut out = vec![Vec::new(); ranges.len()];
        for (span, buf) in spans.into_iter().zip(span_buffers) {
            if span.members.len() == 1 {
                let member = span.members[0];
                if ranges[member] == (span.start, span.end_exclusive) {
                    out[member] = buf;
                    continue;
                }
            }
            for member in span.members {
                let (rs, re) = ranges[member];
                let lo = (rs - span.start) as usize;
                let hi = (re - span.start) as usize;
                out[member] = buf[lo..hi].to_vec();
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::io::{Read as _, Write as _};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use super::super::{DownloadError, RangeSource};
    use super::{
        root_failure, throttle_backoff, throttled_status, ByteProgressCallback, CancelFlag,
        HttpRangeSource,
    };

    fn temp_dir(label: &str) -> std::path::PathBuf {
        static ID: AtomicU64 = AtomicU64::new(0);
        std::env::temp_dir().join(format!(
            "turbospark-range-{label}-{}-{}",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn seed_cache(source: &HttpRangeSource, start: u64, bytes: &[u8]) {
        let path = source
            .cache_path(start, start + bytes.len() as u64)
            .expect("cache path");
        fs::create_dir_all(path.parent().unwrap()).expect("cache parent");
        let mut file = fs::File::create(path).expect("cache file");
        file.write_all(model_io::hash_data(bytes).as_bytes())
            .expect("cache hash");
        file.write_all(bytes).expect("cache bytes");
    }

    #[test]
    fn an_inverted_range_is_rejected_before_any_request() {
        let source = HttpRangeSource::new("http://127.0.0.1:1/nothing");
        assert_eq!(
            source.read_range(2, 1),
            Err(DownloadError::InvalidRange {
                start: 2,
                end_exclusive: 1,
            })
        );
    }

    #[test]
    fn a_verified_cached_range_skips_the_network_and_reports_progress() {
        let root = temp_dir("hit");
        let observed = Arc::new(AtomicU64::new(0));
        let progress_observed = Arc::clone(&observed);
        let progress: ByteProgressCallback = Arc::new(move |bytes| {
            progress_observed.fetch_add(bytes, Ordering::Relaxed);
        });
        let source = HttpRangeSource::with_progress("http://127.0.0.1:1/nothing", progress)
            .with_cache_dir(&root);
        seed_cache(&source, 0, b"cached bytes");
        assert_eq!(
            source.read_range(0, 12).expect("cache hit"),
            b"cached bytes"
        );
        assert_eq!(observed.load(Ordering::Relaxed), 12);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_corrupt_cached_range_is_removed_instead_of_trusted() {
        let root = temp_dir("corrupt");
        let source = HttpRangeSource::new("http://127.0.0.1:1/nothing").with_cache_dir(&root);
        seed_cache(&source, 0, b"good");
        let path = source.cache_path(0, 4).expect("cache path");
        fs::write(&path, b"bad").expect("corrupt cache");
        let mut out = [0u8; 4];
        assert!(!source.read_cached_chunk(0, 4, &mut out));
        assert!(!path.exists(), "corrupt cache entry must be discarded");
        let _ = fs::remove_dir_all(root);
    }

    /// Partial download files left in `dir`, whatever their process and id.
    fn partials(dir: &std::path::Path) -> usize {
        fs::read_dir(dir)
            .expect("download directory")
            .filter(|entry| {
                let name = entry.as_ref().expect("directory entry").file_name();
                name.to_string_lossy().ends_with(".partial")
            })
            .count()
    }

    #[test]
    fn a_cached_complete_file_is_published_from_a_partial_file() {
        let root = temp_dir("file");
        let destination = root.join("model.safetensors");
        let cache = root.join("cache");
        let source = HttpRangeSource::new("http://127.0.0.1:1/nothing").with_cache_dir(&cache);
        seed_cache(&source, 0, b"complete file");
        assert_eq!(
            source
                .download_to(&destination, 13)
                .expect("cache download"),
            13
        );
        assert_eq!(
            fs::read(&destination).expect("published file"),
            b"complete file"
        );
        assert_eq!(partials(&root), 0, "the partial file was renamed");
        let _ = fs::remove_dir_all(root);
    }

    /// A loopback server answering each request with `respond(path, range)`,
    /// where `range` is the `start-end` of its `Range` header. The thread is
    /// left waiting in `accept` when the test ends, like the process's others.
    fn serve(
        respond: impl Fn(&str, &str) -> Vec<u8> + Send + Sync + 'static,
    ) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let log = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&log);
        let respond = Arc::new(respond);
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                let (Ok(mut socket), seen, respond) =
                    (socket, Arc::clone(&seen), Arc::clone(&respond))
                else {
                    return;
                };
                std::thread::spawn(move || {
                    let mut request = Vec::new();
                    let mut byte = [0u8; 1];
                    while !request.ends_with(b"\r\n\r\n") {
                        if socket.read(&mut byte).unwrap_or(0) == 0 {
                            return;
                        }
                        request.push(byte[0]);
                    }
                    let request = String::from_utf8(request).unwrap().to_ascii_lowercase();
                    let path = request.split(' ').nth(1).unwrap().to_string();
                    let range = request
                        .lines()
                        .find_map(|line| line.strip_prefix("range: bytes="))
                        .unwrap()
                        .to_string();
                    seen.lock().unwrap().push(path.clone());
                    let _ = socket.write_all(&respond(&path, &range));
                });
            }
        });
        (base, log)
    }

    fn status(line: &str) -> Vec<u8> {
        format!("HTTP/1.1 {line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").into_bytes()
    }

    fn partial(body: &[u8]) -> Vec<u8> {
        let mut out = format!(
            "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        )
        .into_bytes();
        out.extend(body);
        out
    }

    /// Waits until `log` holds a request for `path`, so a server can order
    /// two files' answers.
    fn wait_for(log: &Mutex<Vec<String>>, path: &str) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !log.lock().unwrap().iter().any(|seen| seen == path) {
            assert!(Instant::now() < deadline, "no request for {path}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// The defect: every range of the file was still requested after the
    /// first answer had already lost the download.
    #[test]
    fn a_fatal_range_stops_the_batch_from_starting_more() {
        let root = temp_dir("batch-fatal");
        let (base, log) = serve(|_, _| status("404 Not Found"));
        let source = HttpRangeSource::new(format!("{base}/a"));
        let error = source
            .download_to(&root.join("a"), 64 * super::MAX_RANGE_BYTES)
            .expect_err("every range is missing");
        assert_eq!(
            error,
            DownloadError::UnexpectedStatus {
                status: 404,
                retry_after: None
            }
        );
        // One each at most: a worker that failed takes no second range.
        let requests = log.lock().unwrap().len();
        assert!(requests <= super::RANGE_CONCURRENCY, "{requests} requests");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0, "partial removed");
        let _ = fs::remove_dir_all(root);
    }

    /// A range waiting out a rate limit is the EARLIER dispatched one here,
    /// so reporting its 503 would blame a file that had not failed. With and
    /// without a cancel flag, because the two wait differently.
    #[test]
    fn a_fatal_range_ends_another_files_backoff_and_is_the_error_reported() {
        for cancel in [None, Some(CancelFlag::new())] {
            let root = temp_dir("batch-backoff");
            let log_cell: Arc<std::sync::OnceLock<Arc<Mutex<Vec<String>>>>> = Arc::default();
            let log = Arc::clone(&log_cell);
            let (base, seen) = serve(move |path, _| {
                if path == "/throttled" {
                    return status("503 Service Unavailable\r\nRetry-After: 10");
                }
                wait_for(log.wait(), "/throttled");
                // Time for the 503 to be read and its backoff to begin.
                std::thread::sleep(Duration::from_millis(300));
                status("404 Not Found")
            });
            log_cell.set(seen).unwrap();
            let source = |path: &str| {
                let source = HttpRangeSource::new(format!("{base}{path}"));
                match &cancel {
                    Some(flag) => source.with_cancel(flag.clone()),
                    None => source,
                }
            };
            let (throttled, missing) = (source("/throttled"), source("/missing"));
            let started = Instant::now();
            let (index, error) = HttpRangeSource::download_batch(&[
                (&throttled, &root.join("throttled"), 8),
                (&missing, &root.join("missing"), 8),
            ])
            .expect_err("one file is missing");
            assert_eq!(index, 1);
            assert_eq!(
                error,
                DownloadError::UnexpectedStatus {
                    status: 404,
                    retry_after: None
                }
            );
            let elapsed = started.elapsed();
            assert!(elapsed < Duration::from_secs(8), "{elapsed:?}");
            let _ = fs::remove_dir_all(root);
        }
    }

    /// A range already on the wire when the batch fails is finished and
    /// cached, so the retry does not fetch it again.
    #[test]
    fn a_range_in_flight_when_the_batch_fails_is_cached_for_the_retry() {
        let root = temp_dir("batch-cache");
        let (base, log) = serve(|path, _| {
            if path == "/missing" {
                return status("404 Not Found");
            }
            std::thread::sleep(Duration::from_millis(400));
            partial(b"complete")
        });
        let good = HttpRangeSource::new(format!("{base}/good")).with_cache_dir(root.join("cache"));
        let missing = HttpRangeSource::new(format!("{base}/missing"));
        let destination = root.join("good");
        let (index, _) = HttpRangeSource::download_batch(&[
            (&good, &destination, 8),
            (&missing, &root.join("missing"), 8),
        ])
        .expect_err("one file is missing");
        assert_eq!(index, 1);
        assert!(!destination.exists(), "a failed batch publishes nothing");

        good.download_to(&destination, 8).expect("the retry");
        assert_eq!(fs::read(&destination).unwrap(), b"complete");
        let requests = log.lock().unwrap();
        assert_eq!(requests.iter().filter(|path| *path == "/good").count(), 1);
        let _ = fs::remove_dir_all(root);
    }

    #[test]
    fn a_cancel_during_a_batch_backoff_is_reported_as_a_cancel() {
        let root = temp_dir("batch-cancel");
        let (base, log) = serve(|_, _| status("503 Service Unavailable\r\nRetry-After: 10"));
        let flag = CancelFlag::new();
        let source = HttpRangeSource::new(format!("{base}/a")).with_cancel(flag.clone());
        let started = Instant::now();
        let result = std::thread::scope(|scope| {
            scope.spawn(|| {
                wait_for(&log, "/a");
                flag.cancel();
            });
            source.download_to(&root.join("a"), 8)
        });
        assert_eq!(result, Err(DownloadError::Cancelled));
        assert!(started.elapsed() < Duration::from_secs(8));
        assert_eq!(partials(&root), 0, "a cancelled download leaves nothing");
        let _ = fs::remove_dir_all(root);
    }

    fn response(status: &str, headers: &[(&str, String)], body: &[u8]) -> Vec<u8> {
        let mut out = format!("HTTP/1.1 {status}\r\nConnection: close\r\n");
        for (name, value) in headers {
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        out.push_str(&format!("Content-Length: {}\r\n\r\n", body.len()));
        let mut out = out.into_bytes();
        out.extend(body);
        out
    }

    /// Eight bytes at `range` of a `total`-byte file with this `ETag`.
    fn eight_bytes(range: &str, total: u64, etag: &str) -> Vec<u8> {
        let headers = [
            ("Content-Range", format!("bytes {range}/{total}")),
            ("ETag", etag.to_string()),
        ];
        response("206 Partial Content", &headers, b"weights!")
    }

    /// Reads the same file twice, the second time after `second` replaced it.
    fn read_before_and_after(
        first: (u64, &'static str),
        second: (u64, &'static str),
    ) -> Result<Vec<u8>, DownloadError> {
        let (base, _) = serve(move |_, range| {
            let (total, etag) = if range.starts_with("0-") {
                first
            } else {
                second
            };
            eight_bytes(range, total, etag)
        });
        let source = HttpRangeSource::new(format!("{base}/model.gguf"));
        source.read_range(0, 8).expect("the first range");
        source.read_range(8, 16)
    }

    #[test]
    fn a_file_replaced_during_a_walk_is_refused() {
        assert!(matches!(
            read_before_and_after((100, "\"a\""), (101, "\"a\"")),
            Err(DownloadError::SourceIdentity(_))
        ));
        assert!(matches!(
            read_before_and_after((100, "\"a\""), (100, "\"b\"")),
            Err(DownloadError::SourceIdentity(_))
        ));
        assert!(read_before_and_after((100, "\"a\""), (100, "\"a\"")).is_ok());
        // A weak validator does not promise equal bytes, so it proves nothing.
        assert!(read_before_and_after((100, "W/\"a\""), (100, "W/\"b\"")).is_ok());
    }

    /// The Hub names the file's own hash on its redirect, which is what tells
    /// a re-upload from the same file served by another store.
    fn read_through_two_redirects(
        linked: [&'static str; 2],
        stored: [&'static str; 2],
    ) -> Result<Vec<u8>, DownloadError> {
        let resolved = AtomicU64::new(0);
        let (base, _) = serve(move |path, range| match (path, range) {
            ("/cdn/0", "0-7") => eight_bytes(range, 100, stored[0]),
            ("/cdn/0", _) => status("403 Forbidden"),
            ("/cdn/1", _) => eight_bytes(range, 100, stored[1]),
            _ => {
                let n = resolved.fetch_add(1, Ordering::SeqCst).min(1);
                let headers = [
                    ("Location", format!("/cdn/{n}")),
                    ("X-Linked-ETag", linked[n as usize].to_string()),
                ];
                response("302 Found", &headers, b"")
            }
        });
        let source = HttpRangeSource::new(format!("{base}/resolve/main/model.gguf"));
        source.read_range(0, 8).expect("the first range");
        source.read_range(8, 16)
    }

    #[test]
    fn a_re_resolved_redirect_must_name_the_same_file() {
        assert!(matches!(
            read_through_two_redirects(["\"a\"", "\"b\""], ["\"x\"", "\"x\""]),
            Err(DownloadError::SourceIdentity(_))
        ));
        assert!(read_through_two_redirects(["\"a\"", "\"a\""], ["\"x\"", "\"y\""]).is_ok());
    }

    /// Most ranges of a walk go straight to the redirect target kept from an
    /// earlier one, and those are held to the same file too.
    #[test]
    fn a_file_replaced_behind_a_cached_redirect_is_refused() {
        let (base, log) = serve(move |path, range| match (path, range) {
            ("/cdn", "0-7") => eight_bytes(range, 100, "\"a\""),
            ("/cdn", _) => eight_bytes(range, 101, "\"a\""),
            _ => response("302 Found", &[("Location", "/cdn".to_string())], b""),
        });
        let source = HttpRangeSource::new(format!("{base}/model.gguf"));
        source.read_range(0, 8).expect("the first range");
        assert!(matches!(
            source.read_range(8, 16),
            Err(DownloadError::SourceIdentity(_))
        ));
        assert_eq!(*log.lock().unwrap(), ["/model.gguf", "/cdn", "/cdn"]);
    }

    #[test]
    fn a_cancel_during_a_cached_redirect_request_does_not_ask_the_origin_again() {
        let flag = CancelFlag::new();
        let fired = flag.clone();
        let (base, log) = serve(move |path, range| match (path, range) {
            ("/cdn", "0-7") => eight_bytes(range, 100, "\"a\""),
            ("/cdn", _) => {
                fired.cancel();
                status("403 Forbidden")
            }
            _ => response("302 Found", &[("Location", "/cdn".to_string())], b""),
        });
        let source = HttpRangeSource::new(format!("{base}/model.gguf")).with_cancel(flag);
        source.read_range(0, 8).expect("the first range");
        assert_eq!(source.read_range(8, 16), Err(DownloadError::Cancelled));
        assert_eq!(*log.lock().unwrap(), ["/model.gguf", "/cdn", "/cdn"]);
    }

    /// A server that answers with headers for eight bytes, then sends one
    /// byte per `pause` for `bytes` of them, then nothing. The connection
    /// stays open, so only this side's timeout can end the read.
    fn stalling_server(bytes: usize, pause: Duration) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for socket in listener.incoming() {
                std::thread::spawn(move || {
                    let mut socket = socket.unwrap();
                    let _ = socket.read(&mut [0u8; 4096]);
                    // Closed after one answer, since this thread takes no second.
                    let _ = socket.write_all(
                        b"HTTP/1.1 206 Partial Content\r\nConnection: close\r\n\
                          Content-Length: 8\r\n\r\n",
                    );
                    for _ in 0..bytes {
                        std::thread::sleep(pause);
                        let _ = socket.write_all(b"x");
                    }
                    std::thread::sleep(Duration::from_secs(120));
                });
            }
        });
        base
    }

    /// How long a cancel takes to end `source`'s read once it has stalled.
    fn cancel_a_stalled_read(source: HttpRangeSource, limit: Duration) -> Duration {
        let flag = CancelFlag::new();
        let source = source.with_cancel(flag.clone());
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || done.send(source.read_range(0, 8)));
        std::thread::sleep(Duration::from_millis(100));
        let cancelled = Instant::now();
        flag.cancel();
        assert_eq!(
            finished.recv_timeout(limit).expect("the read ended"),
            Err(DownloadError::Cancelled)
        );
        cancelled.elapsed()
    }

    #[test]
    fn a_cancel_ends_a_stalled_read_within_the_read_timeout() {
        let mut source = HttpRangeSource::new(stalling_server(0, Duration::ZERO));
        source.client = super::new_client(Duration::from_millis(300));
        cancel_a_stalled_read(source, Duration::from_secs(5));
        assert!(super::READ_TIMEOUT <= Duration::from_secs(30));
    }

    /// The read timeout is per read: a slow transfer that keeps moving is only
    /// ended by the chunk deadline.
    #[test]
    fn a_slow_chunk_is_ended_by_the_deadline_and_not_by_the_read_timeout() {
        let mut source = HttpRangeSource::new(stalling_server(8, Duration::from_millis(100)));
        source.client = super::new_client(Duration::from_millis(500));
        let mut out = [0u8; 8];
        source.read_chunk(0, 8, &mut out).expect("a slow chunk");
        assert_eq!(&out, b"xxxxxxxx");

        source.chunk_deadline = Duration::from_millis(300);
        match source.read_chunk(0, 8, &mut out) {
            Err(DownloadError::Request(text)) => assert!(text.contains("took longer"), "{text}"),
            other => panic!("{other:?}"),
        }
    }

    /// The shipped timeouts, so it takes half a minute.
    #[test]
    #[ignore = "waits out the real read timeout (about 30 s)"]
    fn a_cancel_ends_a_stalled_read_within_the_shipped_timeout() {
        let source = HttpRangeSource::new(stalling_server(0, Duration::ZERO));
        cancel_a_stalled_read(source, Duration::from_secs(45));
    }

    #[test]
    fn a_batch_reports_what_stopped_it_first() {
        let failed = |n: u64| DownloadError::Request(format!("failure {n}"));
        let cancelled = || DownloadError::Cancelled;
        assert_eq!(root_failure(Vec::new()), None);
        assert_eq!(
            root_failure(vec![
                (7, 1, failed(7)),
                (3, 2, failed(3)),
                (1, 0, cancelled())
            ]),
            Some((2, failed(3))),
            "a cancel after a failure does not hide it"
        );
        assert_eq!(
            root_failure(vec![(5, 1, cancelled()), (2, 0, failed(2))]),
            Some((1, cancelled())),
            "a failure after a cancel does not turn it into an error"
        );
    }

    /// A fired flag aborts `read_range` BEFORE any request: the port here
    /// (:1) is unreachable, so a probe that reached the network would fail
    /// with `Request`, not `Cancelled`. That distinction IS the test --
    /// cancellation is the walk's own decision, not a transport failure,
    /// and the retry ladder must never see it.
    #[test]
    fn a_fired_cancel_flag_aborts_read_range_before_any_request() {
        let flag = CancelFlag::new();
        let source = HttpRangeSource::new("http://127.0.0.1:1/nothing").with_cancel(flag.clone());
        assert!(!flag.is_cancelled());
        assert!(
            !matches!(source.read_range(0, 64), Err(DownloadError::Cancelled)),
            "before cancel() the walk must still try to read"
        );
        flag.cancel();
        assert!(flag.is_cancelled());
        assert_eq!(
            source.read_range(0, 64),
            Err(DownloadError::Cancelled),
            "after cancel() the flag must stop the walk before any request"
        );
    }

    /// A flag attached to no source must not lose its identity: the guard
    /// that deregisters a finished walk compares by `Arc` identity, so a
    /// clone and its original are the same flag and two fresh flags are
    /// not.
    #[test]
    fn clones_share_state_and_fresh_flags_are_distinct() {
        let flag = CancelFlag::new();
        let clone = flag.clone();
        let other = CancelFlag::new();
        assert!(flag.same_flag(&clone));
        assert!(clone.same_flag(&flag));
        assert!(!flag.same_flag(&other));
        clone.cancel();
        assert!(flag.is_cancelled(), "state must flow through the clone");
        assert!(!other.is_cancelled());
    }

    /// 429 retries and 404 does not, which is the whole correction.
    ///
    /// The old ladder returned on ANY non-206, so a rate limit killed a
    /// twenty-minute unresumable walk on its first occurrence. Both directions
    /// are asserted, because widening the rule until everything retries would
    /// make a 404 cost eight backoffs and is the same mistake mirrored.
    #[test]
    fn a_rate_limit_is_throttled_and_a_missing_range_is_fatal() {
        assert!(
            throttled_status(429),
            "429 is the canonical back-off status"
        );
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

    /// The server's own window wins over this side's guess.
    #[test]
    fn retry_after_overrides_the_backoff_and_both_are_capped() {
        assert_eq!(throttle_backoff(0, Some(7)).as_secs(), 7);
        assert_eq!(
            throttle_backoff(5, Some(3)).as_secs(),
            3,
            "the header wins even late"
        );
        // Capped, so a server naming an hour cannot park a walk for one.
        assert_eq!(throttle_backoff(0, Some(3600)).as_secs(), 30);
    }

    /// Without a header the wait grows, and starts a full second rather than
    /// the transport ladder's 250ms.
    ///
    /// Re-hammering a rate limiter four times a second spends every retry
    /// before the window moves, which is exactly how eight attempts can fail
    /// in under three seconds and read as a permanent refusal.
    #[test]
    fn the_default_backoff_grows_from_one_second_and_saturates() {
        let secs: Vec<u64> = (0..8)
            .map(|a| throttle_backoff(a, None).as_secs())
            .collect();
        assert_eq!(secs, vec![1, 2, 4, 8, 16, 30, 30, 30]);
        assert!(
            secs[0] >= 1,
            "starting below a second re-hammers the limiter"
        );
        // Bounded: eight attempts span about two minutes, against a walk that
        // already takes twenty.
        assert!(
            secs.iter().sum::<u64>() < 150,
            "the ladder must stay bounded"
        );
    }

    fn spawn_range_server(
        payload: Vec<u8>,
        redirect_hits: Arc<std::sync::atomic::AtomicUsize>,
        cdn_hits: Arc<std::sync::atomic::AtomicUsize>,
        expire_cdn_on_hit: Option<usize>,
    ) -> (String, std::thread::JoinHandle<()>) {
        use std::io::{BufRead as _, BufReader, Write as _};
        use std::net::TcpListener;

        let cdn = TcpListener::bind("127.0.0.1:0").expect("bind cdn");
        let cdn_addr = cdn.local_addr().unwrap();
        let origin = TcpListener::bind("127.0.0.1:0").expect("bind origin");
        let origin_addr = origin.local_addr().unwrap();

        let cdn_payload = Arc::new(payload);
        let cdn_hits_thread = Arc::clone(&cdn_hits);
        std::thread::spawn(move || {
            for stream in cdn.incoming().flatten() {
                let cdn_payload = Arc::clone(&cdn_payload);
                let cdn_hits_thread = Arc::clone(&cdn_hits_thread);
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut stream = stream;
                    loop {
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                            break;
                        }
                        let mut range = None;
                        let mut saw_auth = false;
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                break;
                            }
                            let lower = line.to_ascii_lowercase();
                            if let Some(rest) = lower.strip_prefix("range: bytes=") {
                                let rest = rest.trim();
                                if let Some((a, b)) = rest.split_once('-') {
                                    if let (Ok(s), Ok(e)) = (a.parse::<usize>(), b.parse::<usize>())
                                    {
                                        range = Some((s, e));
                                    }
                                }
                            }
                            if lower.starts_with("authorization:") {
                                saw_auth = true;
                            }
                        }
                        let hit = cdn_hits_thread.fetch_add(1, Ordering::SeqCst) + 1;
                        assert!(!saw_auth, "bearer token must never be forwarded to CDN");
                        if expire_cdn_on_hit == Some(hit) {
                            let resp = "HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n";
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        let (start, end_incl) = range.unwrap_or((0, cdn_payload.len() - 1));
                        let slice = &cdn_payload[start..=end_incl];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\n\
                             Content-Range: bytes {start}-{end_incl}/{}\r\n\
                             Content-Length: {}\r\n\r\n",
                            cdn_payload.len(),
                            slice.len()
                        );
                        if stream.write_all(header.as_bytes()).is_err()
                            || stream.write_all(slice).is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });

        let handle = std::thread::spawn(move || {
            for stream in origin.incoming().flatten() {
                let redirect_hits = Arc::clone(&redirect_hits);
                std::thread::spawn(move || {
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut stream = stream;
                    loop {
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                            break;
                        }
                        loop {
                            let mut line = String::new();
                            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                                break;
                            }
                        }
                        let hit = redirect_hits.fetch_add(1, Ordering::SeqCst) + 1;
                        let resp = format!(
                            "HTTP/1.1 302 Found\r\n\
                             Location: http://{cdn_addr}/blob?v={hit}&X-Amz-Expires=3600\r\n\
                             Content-Length: 0\r\n\r\n"
                        );
                        if stream.write_all(resp.as_bytes()).is_err() {
                            break;
                        }
                    }
                });
            }
        });

        (
            format!("http://{origin_addr}/resolve/main/model.bin"),
            handle,
        )
    }

    #[test]
    fn redirect_is_cached_across_ranges_and_refreshed_on_expiry() {
        use std::sync::atomic::AtomicUsize;

        let payload: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        let origin_hits = Arc::new(AtomicUsize::new(0));
        let cdn_hits = Arc::new(AtomicUsize::new(0));
        // Expire the cached CDN URL on its 3rd hit to prove automatic fallback.
        let (url, _handle) = spawn_range_server(
            payload.clone(),
            Arc::clone(&origin_hits),
            Arc::clone(&cdn_hits),
            Some(3),
        );
        let source = HttpRangeSource::new(url).with_token("secret-token");

        assert_eq!(source.read_range(0, 16).unwrap(), payload[0..16]);
        assert_eq!(origin_hits.load(Ordering::SeqCst), 1);

        // Second read uses the cached CDN URL without hitting origin again.
        assert_eq!(source.read_range(16, 48).unwrap(), payload[16..48]);
        assert_eq!(origin_hits.load(Ordering::SeqCst), 1);

        // Third read hits the expired 403 on CDN, clears cache, re-resolves via origin, and succeeds.
        assert_eq!(source.read_range(48, 80).unwrap(), payload[48..80]);
        assert_eq!(origin_hits.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn read_ranges_coalesces_nearby_ranges_and_preserves_caller_order() {
        use std::sync::atomic::AtomicUsize;

        let payload: Vec<u8> = (0..200_000).map(|i| (i % 251) as u8).collect();
        let origin_hits = Arc::new(AtomicUsize::new(0));
        let cdn_hits = Arc::new(AtomicUsize::new(0));
        let (url, _handle) = spawn_range_server(
            payload.clone(),
            Arc::clone(&origin_hits),
            Arc::clone(&cdn_hits),
            None,
        );
        let source = HttpRangeSource::new(url);
        // Warm redirect once so only coalesced CDN hits are counted below.
        let _ = source.read_range(0, 8).unwrap();
        cdn_hits.store(0, Ordering::SeqCst);

        // Three adjacent ranges (coalesced into 1 span) + one far range (> 64 KiB gap).
        let ranges = vec![
            (150_000, 150_500),
            (100, 200),
            (200, 350),
            (400, 500),
            (500, 500), // empty
        ];
        let results = source.read_ranges(&ranges).unwrap();
        assert_eq!(results.len(), 5);
        assert_eq!(results[0], payload[150_000..150_500]);
        assert_eq!(results[1], payload[100..200]);
        assert_eq!(results[2], payload[200..350]);
        assert_eq!(results[3], payload[400..500]);
        assert!(results[4].is_empty());
        // Four non-empty ranges turned into exactly 2 HTTP requests (not 4).
        assert_eq!(cdn_hits.load(Ordering::SeqCst), 2);
        // Zero additional origin hits after the initial redirect.
        assert_eq!(origin_hits.load(Ordering::SeqCst), 1);
    }
}

/// Whether a Hugging Face token may be sent to `url`.
///
/// Only https URLs on `huggingface.co` or `hf.co` (or a subdomain of either)
/// qualify. A configured mirror (`HF_ENDPOINT`, `--hf-endpoint`) or a
/// redirect target must never receive the user's token: it is a credential for
/// Hugging Face, not for whoever runs the mirror. The match is anchored on a
/// dot so `huggingface.co.evil.test` and `evilhuggingface.co` do not pass, and
/// a URL with userinfo (`https://huggingface.co@evil.test/`) is refused.
///
/// The host is read twice, from the text and with the parser the HTTP client
/// uses, and both must be official. They can disagree: the client ends an
/// https host at a backslash, so `https://evil.test\.huggingface.co` goes to
/// `evil.test`.
pub fn hf_token_allowed_for_url(url: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        // An IPv6 literal is never an official host.
        let _ = bracketed;
        return false;
    } else {
        authority.split(':').next().unwrap_or("")
    };
    is_official_hf_host(host)
        && reqwest::Url::parse(url).is_ok_and(|url| url.host_str().is_some_and(is_official_hf_host))
}

fn is_official_hf_host(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    ["huggingface.co", "hf.co"]
        .iter()
        .any(|official| host == *official || host.ends_with(&format!(".{official}")))
}

#[cfg(test)]
mod hf_token_host_tests {
    use super::hf_token_allowed_for_url as allowed;

    #[test]
    fn official_hosts_over_https_are_allowed() {
        assert!(allowed("https://huggingface.co/api/whoami-v2"));
        assert!(allowed("https://cdn-lfs.huggingface.co/repos/x"));
        assert!(allowed("https://hf.co/owner/name"));
        assert!(allowed("https://HuggingFace.co:443/x"));
        assert!(allowed("https://huggingface.co./x"));
    }

    #[test]
    fn mirrors_lookalikes_and_plain_http_are_refused() {
        assert!(!allowed("http://huggingface.co/x"));
        assert!(!allowed("https://hf-mirror.com/x"));
        assert!(!allowed("https://huggingface.co.evil.test/x"));
        assert!(!allowed("https://evilhuggingface.co/x"));
        assert!(!allowed("https://huggingface.co@evil.test/x"));
        assert!(!allowed("https://[::1]/x"));
        assert!(!allowed("https:///x"));
        assert!(!allowed("huggingface.co/x"));
    }

    /// The HTTP client ends an https host at a backslash, so the text before
    /// it is where the request would go.
    #[test]
    fn a_url_the_client_reads_as_another_host_is_refused() {
        assert!(!allowed(r"https://evil.test\.huggingface.co/x"));
        assert!(!allowed(r"https://evil.test\@huggingface.co/x"));
        assert!(!allowed(r"https://evil.test\huggingface.co/x"));
        assert!(!allowed("https://evil.test\\.hf.co"));
        assert!(!allowed("https://evil.test%2f.huggingface.co/x"));
        assert!(!allowed("https://evil.test%5c.huggingface.co/x"));
        // Forms this check already refused stay refused.
        assert!(!allowed("https:///huggingface.co/x"));
        assert!(!allowed("https://@huggingface.co/x"));
        assert!(!allowed("https://hugging\tface.co/x"));
    }
}
