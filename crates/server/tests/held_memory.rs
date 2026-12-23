//! What requests hold in memory while they wait or before they are refused.
//! Its own binary, one test at a time: the byte count is process-wide.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::atomic::{AtomicIsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use runtime::{LogitProducer, RawDecodeResult, RuntimeError};
use serde_json::{json, Value};
use tokenizer::MfTokenizer;
use turbospark_server::vision::{RequestImages, VisionInfo};
use turbospark_server::{build_router, ChatModel, GenerationQueue};

static LIVE: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
static ONE_AT_A_TIME: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Counting;

fn grew(bytes: usize) {
    let live = LIVE.fetch_add(bytes as isize, Ordering::Relaxed) + bytes as isize;
    PEAK.fetch_max(live, Ordering::Relaxed);
}

// SAFETY: every call goes to `System` unchanged; only counters are touched.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        grew(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size() as isize, Ordering::Relaxed);
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const TINY_PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// The side the 1x1 picture is scaled up to, and the bytes its patch rows
/// take: two frames of three `f32` channels per pixel.
const SIDE: usize = 512;
const PIXELS: isize = (SIDE * SIDE * 2 * 3 * 4) as isize;

struct Constant(usize);

impl LogitProducer for Constant {
    fn reset(&mut self) {}

    fn produce(
        &mut self,
        _token: i32,
        _position: usize,
        logits: &mut [foundation::LogitValue],
    ) -> Result<(), String> {
        logits.fill(foundation::LogitValue::from_f32(0.0));
        logits[self.0] = foundation::LogitValue::from_f32(1.0);
        Ok(())
    }
}

/// A model with a vision tower's preprocessing and a gate, whose generations
/// wait until [`Model::release`].
struct Model {
    tokenizer: MfTokenizer,
    vision: VisionInfo,
    queue: Arc<GenerationQueue>,
    released: (Mutex<bool>, Condvar),
    /// Patch-row bytes each generation was given.
    seen: Mutex<Vec<usize>>,
}

impl Model {
    /// `template` installs the checkpoint's own chat template, which may not
    /// render over 1 MiB. Without it the built-in one is used, which may.
    fn new(name: &str, template: bool) -> Arc<Self> {
        let fixture =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/ChatMLTokenizer");
        let dir =
            std::env::temp_dir().join(format!("turbospark-held-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        if template {
            let file = "chat_template.jinja";
            std::fs::copy(fixture.join(file), dir.join(file)).unwrap();
        }
        let json = std::fs::read_to_string(fixture.join("tokenizer.json")).unwrap();
        let mut json: Value = serde_json::from_str(&json).unwrap();
        let added = json["added_tokens"].as_array_mut().unwrap();
        for (id, content) in [
            (248_100, "<|vision_start|>"),
            (248_101, "<|vision_end|>"),
            (248_102, "<|image_pad|>"),
        ] {
            added.push(json!({
                "id": id, "content": content, "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }));
        }
        std::fs::write(dir.join("tokenizer.json"), json.to_string()).unwrap();
        let tokenizer = MfTokenizer::load_from_dir(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let id = |token: &str| tokenizer.token_to_id(token).unwrap();
        let vision = VisionInfo::Qwen {
            params: turbospark_vision_io::PreprocessParams {
                patch_size: 16,
                temporal_patch_size: 2,
                merge_size: 2,
                in_channels: 3,
                min_pixels: SIDE * SIDE,
                max_pixels: SIDE * SIDE,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                rescale_factor: 1.0 / 255.0,
                resize: Default::default(),
            },
            specials: turbospark_vision_io::VisionSpecialIds {
                vision_start: id("<|vision_start|>"),
                image_pad: id("<|image_pad|>"),
            },
            wrap_end: None,
        };
        Arc::new(Self {
            tokenizer,
            vision,
            queue: GenerationQueue::shared(),
            released: Default::default(),
            seen: Mutex::default(),
        })
    }

    fn release(&self) {
        *self.released.0.lock().unwrap() = true;
        self.released.1.notify_all();
    }
}

impl ChatModel for Model {
    fn tokenizer(&self) -> &MfTokenizer {
        &self.tokenizer
    }
    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size
    }
    fn max_context(&self) -> u32 {
        4096
    }
    fn model_id(&self) -> &str {
        "held"
    }
    fn vision(&self) -> Option<VisionInfo> {
        Some(self.vision.clone())
    }
    fn generation_queue(&self) -> Option<Arc<GenerationQueue>> {
        Some(Arc::clone(&self.queue))
    }
    fn with_producer(
        &self,
        f: &mut dyn FnMut(&mut dyn LogitProducer) -> Result<RawDecodeResult, RuntimeError>,
    ) -> Result<RawDecodeResult, RuntimeError> {
        f(&mut Constant(
            self.tokenizer.token_to_id("h").unwrap() as usize
        ))
    }
    fn run_completion(
        &self,
        prompt_ids: &[foundation::TokenId],
        config: &runtime::GenerationConfig,
        images: Option<&RequestImages>,
        cancel: runtime::CancelFlag<'_>,
        on_progress: &mut dyn FnMut(runtime::RawDecodeProgress),
    ) -> Result<RawDecodeResult, RuntimeError> {
        let bytes = match images {
            Some(RequestImages::Qwen { images, .. }) => {
                images.iter().map(|i| i.patch_rows.len() * 4).sum()
            }
            _ => 0,
        };
        self.seen.lock().unwrap().push(bytes);
        // Bounded, so a broken gate fails the test instead of hanging it.
        let _ = self
            .released
            .1
            .wait_timeout_while(
                self.released.0.lock().unwrap(),
                Duration::from_secs(60),
                |released| !*released,
            )
            .unwrap();
        self.with_producer(&mut |producer| {
            runtime::run_raw_completion_cancellable(
                producer,
                self.tokenizer(),
                prompt_ids,
                config,
                self.max_context(),
                self.vocab_size(),
                cancel,
                &mut *on_progress,
            )
        })
    }
}

async fn serve(model: Arc<Model>) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, build_router(model as Arc<dyn ChatModel>))
            .await
            .unwrap()
    });
    base
}

async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !done() {
        assert!(tokio::time::Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Every wire format that takes images, streaming and not: the requests waiting at the gate
/// hold no pixels, and each generation still gets its picture.
#[tokio::test(flavor = "multi_thread")]
async fn image_requests_waiting_at_the_gate_hold_no_pixels() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let model = Model::new("images", true);
    let base = serve(Arc::clone(&model)).await;
    let url = format!("data:image/png;base64,{TINY_PNG}");
    let openai = json!([
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "hi"}
    ]);
    let anthropic = json!([
        {"type": "image", "source":
            {"type": "base64", "media_type": "image/png", "data": TINY_PNG}},
        {"type": "text", "text": "hi"}
    ]);
    let mut requests = Vec::new();
    for stream in [true, false] {
        requests.push((
            "/v1/chat/completions",
            json!({"model": "held", "max_tokens": 2, "stream": stream,
                "messages": [{"role": "user", "content": openai}]}),
        ));
        requests.push((
            "/v1/messages",
            json!({"model": "held", "max_tokens": 2, "stream": stream,
                "messages": [{"role": "user", "content": anthropic}]}),
        ));
    }

    let client = reqwest::Client::new();
    let send = |path: &str, body: &Value| {
        let request = client.post(format!("{base}{path}")).json(body);
        tokio::spawn(async move {
            let response = request.send().await.unwrap();
            let status = response.status();
            (status, response.text().await.unwrap())
        })
    };
    let mut running = vec![send(requests[0].0, &requests[0].1)];
    until("the first generation starts", || {
        model.seen.lock().unwrap().len() == 1
    })
    .await;
    let before = LIVE.load(Ordering::Relaxed);
    running.extend(requests.iter().map(|(path, body)| send(path, body)));
    until("every request waits", || {
        if let Some(early) = running.iter().position(|r| r.is_finished()) {
            panic!("request {early} was answered without waiting");
        }
        model.queue.queued() == requests.len()
    })
    .await;
    // A request is counted as waiting just before it gives up its pixels.
    let held = || LIVE.load(Ordering::Relaxed) - before;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
    while held() > PIXELS && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let held = held();
    model.release();
    for request in running {
        let (status, body) = request.await.unwrap();
        assert_eq!(status, 200, "{body}");
        assert!(!body.contains("\"error\""), "{body}");
    }
    assert_eq!(
        *model.seen.lock().unwrap(),
        vec![PIXELS as usize; requests.len() + 1],
        "every generation gets its picture"
    );
    assert!(
        held < PIXELS,
        "{} waiting requests hold {held} bytes; one picture is {PIXELS}",
        requests.len()
    );
}

/// A prompt far past the context is refused without the token array, offsets
/// and word pieces an encode of it would allocate.
#[tokio::test(flavor = "multi_thread")]
async fn a_hopeless_prompt_is_refused_before_it_is_tokenized() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let base = serve(Model::new("prompt", false)).await;
    let templated = serve(Model::new("prompt-tools", true)).await;
    const BYTES: usize = 8 << 20;
    let text = "word ".repeat(BYTES / 5);
    let tool = json!({"type": "function", "function": {"name": "f", "parameters": {}}});
    let user = json!([{"role": "user", "content": text}]);
    let less = json!([{"role": "user", "content": &text[..512 << 10]}]);
    for (base, path, body) in [
        (
            &base,
            "/v1/chat/completions",
            json!({"model": "held", "messages": user}),
        ),
        (
            &templated,
            "/v1/chat/completions",
            json!({"model": "held", "messages": less, "tools": [tool]}),
        ),
        (
            &base,
            "/v1/completions",
            json!({"model": "held", "prompt": text}),
        ),
        (
            &base,
            "/v1/completions",
            json!({"model": "held", "prompt": text, "stream": true}),
        ),
        (
            &base,
            "/v1/messages",
            json!({"model": "held", "max_tokens": 2, "messages": user}),
        ),
        (
            &base,
            "/v1/messages/count_tokens",
            json!({"model": "held", "messages": user}),
        ),
        (
            &base,
            "/v1/responses",
            json!({"model": "held", "input": text}),
        ),
        (
            &base,
            "/api/chat",
            json!({"model": "held", "messages": user}),
        ),
        (
            &base,
            "/api/generate",
            json!({"model": "held", "prompt": text}),
        ),
    ] {
        let request = reqwest::Client::new()
            .post(format!("{base}{path}"))
            .json(&body);
        drop(body);
        let before = LIVE.load(Ordering::Relaxed);
        PEAK.store(before, Ordering::Relaxed);
        let response = request.send().await.unwrap();
        let status = response.status();
        let message = response.text().await.unwrap();
        let peak = PEAK.load(Ordering::Relaxed) - before;
        eprintln!("{path}: peak {} MiB", peak >> 20);
        assert_eq!(status, 400, "{path}: {message}");
        assert!(message.contains("4096-token context"), "{path}: {message}");
        // Parsing, translating and rendering copy the text a few times over;
        // encoding costs over 100 bytes per byte of it.
        assert!(
            peak < 16 * BYTES as isize,
            "{path} peaked at {peak} bytes for a {BYTES}-byte prompt"
        );
    }
}

/// Over the context is not hopeless to count: the count is what tells a
/// client how much to cut.
#[tokio::test(flavor = "multi_thread")]
async fn a_prompt_merely_over_the_context_is_still_counted() {
    let _alone = ONE_AT_A_TIME.lock().await;
    let base = serve(Model::new("count", true)).await;
    let response = reqwest::Client::new()
        .post(format!("{base}/v1/messages/count_tokens"))
        .json(&json!({"model": "held",
            "messages": [{"role": "user", "content": "word ".repeat(20_000)}]}))
        .send()
        .await
        .unwrap();
    let status = response.status();
    let body: Value = response.json().await.unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(body["input_tokens"].as_u64().unwrap() > 4096, "{body}");
}
