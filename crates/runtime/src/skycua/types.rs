//! The request and the result of one action, in upstream's v1 JSON form
//! (`serving/types.py`, `serving/wire.py`).

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use turbospark_vision_io::{decode_image_bytes, Rgb8Image};

use super::actions::Domain;

/// Screenshots one prompt can hold, the current one included. Upstream allows
/// ten; the server's own limit is eight.
pub const MAX_IMAGES: usize = 8;
const MAX_PIXELS: u64 = 16_777_216;
const MAX_HISTORY_FRAMES: usize = 9;
const MAX_NEW_TOKENS: u32 = 16_384;
const MAX_PROFILE_PIXELS: usize = 4_194_304;

/// Why no result came back. A model that answered badly is not one of these:
/// that is a result whose status is `error`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CuaError {
    /// The request cannot be served as written.
    Invalid(String),
    /// The caller's cancel flag was set.
    Cancelled,
    /// The engine failed.
    Engine(String),
}

impl std::fmt::Display for CuaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CuaError::Invalid(why) => write!(f, "invalid request: {why}"),
            CuaError::Cancelled => f.write_str("cancelled"),
            CuaError::Engine(why) => f.write_str(why),
        }
    }
}

impl std::error::Error for CuaError {}

pub(crate) fn invalid<T>(why: impl Into<String>) -> Result<T, CuaError> {
    Err(CuaError::Invalid(why.into()))
}

/// Which routes may answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Mode {
    /// The action heads only.
    #[default]
    #[serde(rename = "skycua_fast")]
    Fast,
    /// The action heads, then the trunk's own reasoning when they are unsure.
    #[serde(rename = "skycua_dual")]
    Dual,
    /// The trunk's own reasoning only.
    #[serde(rename = "native_think")]
    Think,
    /// The trunk without reasoning.
    #[serde(rename = "native_no_think")]
    NoThink,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Fast, Mode::Dual, Mode::Think, Mode::NoThink];

    pub fn name(self) -> &'static str {
        match self {
            Mode::Fast => "skycua_fast",
            Mode::Dual => "skycua_dual",
            Mode::Think => "native_think",
            Mode::NoThink => "native_no_think",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|mode| mode.name() == name)
    }

    /// Whether the heads never run.
    pub(crate) fn is_native(self) -> bool {
        matches!(self, Mode::Think | Mode::NoThink)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Encoding {
    Png,
    Jpeg,
    Rgb,
}

fn png() -> Encoding {
    Encoding::Png
}

fn three() -> u64 {
    3
}

fn uint8() -> String {
    "uint8".into()
}

/// One screenshot, still encoded.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    #[serde(default = "png")]
    pub encoding: Encoding,
    #[serde(deserialize_with = "base64_bytes")]
    pub data: Vec<u8>,
    #[serde(default = "three")]
    channels: u64,
    #[serde(default = "uint8")]
    dtype: String,
    #[serde(default)]
    stride: Option<usize>,
    /// Part of the wire form. The pixels themselves are compared instead.
    #[serde(default, rename = "pixel_sha256")]
    _pixel_sha256: Option<String>,
    /// Present so that it can be refused: a caller must not name a file here.
    #[serde(default)]
    path: Option<Value>,
}

impl Frame {
    /// A PNG or JPEG file. The size comes from its own header.
    pub fn encoded(data: Vec<u8>) -> Result<Self, CuaError> {
        let (width, height) = turbospark_vision_io::image_dimensions(&data)
            .map_err(|e| CuaError::Invalid(e.to_string()))?;
        let encoding = match data.starts_with(b"\xff\xd8") {
            true => Encoding::Jpeg,
            false => Encoding::Png,
        };
        let frame = Self {
            width,
            height,
            encoding,
            data,
            channels: three(),
            dtype: uint8(),
            stride: None,
            _pixel_sha256: None,
            path: None,
        };
        frame.check()?;
        Ok(frame)
    }

    fn check(&self) -> Result<(), CuaError> {
        let (w, h) = (u64::from(self.width), u64::from(self.height));
        if self.path.is_some() {
            return invalid("an image must be sent as data, not as a path");
        }
        if w == 0 || h == 0 || w * h > MAX_PIXELS || self.channels != 3 || self.dtype != "uint8" {
            return invalid("an image must be 8-bit RGB of at most 16 megapixels");
        }
        let signed = match self.encoding {
            Encoding::Rgb => {
                let stride = self.stride.unwrap_or(3 * w as usize);
                let fits = stride >= 3 * w as usize
                    && stride.checked_mul(h as usize) == Some(self.data.len());
                return match fits {
                    true => Ok(()),
                    false => invalid("the RGB stride or byte count does not match the size"),
                };
            }
            Encoding::Png => self.data.starts_with(b"\x89PNG\r\n\x1a\n"),
            Encoding::Jpeg => self.data.starts_with(b"\xff\xd8"),
        };
        if !signed || self.stride.is_some() {
            return invalid("the image data is not in the stated encoding");
        }
        Ok(())
    }

    pub(crate) fn decode(&self) -> Result<Rgb8Image, CuaError> {
        let (w, h) = (self.width as usize, self.height as usize);
        let image = if self.encoding == Encoding::Rgb {
            let stride = self.stride.unwrap_or(3 * w);
            let rows = self.data.chunks_exact(stride);
            Rgb8Image::new(w, h, rows.flat_map(|row| &row[..3 * w]).copied().collect())
        } else {
            decode_image_bytes(&self.data)
        };
        let image = image.map_err(|e| CuaError::Invalid(e.to_string()))?;
        if (image.width, image.height) != (w, h) {
            return invalid("the image is not the stated size");
        }
        Ok(image)
    }
}

/// Standard alphabet, padded, and nothing else.
fn base64_bytes<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
    let text = std::borrow::Cow::<str>::deserialize(deserializer)?;
    decode_base64(text.as_bytes()).ok_or_else(|| serde::de::Error::custom("invalid base64 data"))
}

fn decode_base64(text: &[u8]) -> Option<Vec<u8>> {
    let digit = |c: u8| {
        Some(u32::from(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        }))
    };
    let (groups, rest) = text.as_chunks::<4>();
    if !rest.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(groups.len() * 3);
    for (i, group) in groups.iter().enumerate() {
        let digits = match group {
            [_, _, b'=', b'='] => 2,
            [_, _, _, b'='] => 3,
            _ => 4,
        };
        if digits < 4 && i + 1 < groups.len() {
            return None;
        }
        let mut bits = 0;
        for &c in &group[..digits] {
            bits = bits << 6 | digit(c)?;
        }
        bits <<= 6 * (4 - digits);
        out.extend_from_slice(&bits.to_be_bytes()[1..digits]);
    }
    Some(out)
}

/// One step of a plan. Coordinates run from 0 to 1.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtomicAction {
    pub kind: String,
    #[serde(default)]
    pub point: Option<[f64; 2]>,
    #[serde(default)]
    pub end_point: Option<[f64; 2]>,
    #[serde(default)]
    pub text: Option<String>,
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub keys: Vec<String>,
    #[serde(default)]
    pub direction: Option<String>,
    #[serde(default)]
    pub amount: Option<i64>,
    #[serde(default = "one")]
    pub repeat: i64,
    #[serde(default)]
    pub duration_ms: Option<i64>,
    #[serde(default)]
    pub enter: bool,
    #[serde(default)]
    pub clear: bool,
    #[serde(default)]
    pub select: bool,
    #[serde(default)]
    pub app: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub index: Option<i64>,
    #[serde(default)]
    pub button: Option<String>,
    /// What the route itself produced, before it was put in this form.
    #[serde(default)]
    pub raw_args: Map<String, Value>,
}

fn one() -> i64 {
    1
}

impl AtomicAction {
    pub(crate) fn new(kind: &str) -> Self {
        Self {
            kind: kind.into(),
            point: None,
            end_point: None,
            text: None,
            key: None,
            keys: Vec::new(),
            direction: None,
            amount: None,
            repeat: 1,
            duration_ms: None,
            enter: false,
            clear: false,
            select: false,
            app: None,
            url: None,
            index: None,
            button: None,
            raw_args: Map::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Terminal {
    Finished,
    Infeasible,
    NeedsUser,
    GroundingRefusal,
}

fn normalized() -> String {
    "normalized_0_1".into()
}

/// What to do next: actions in order, then perhaps the end of the episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ActionPlan {
    #[serde(default)]
    pub actions: Vec<AtomicAction>,
    #[serde(default)]
    pub terminal: Option<Terminal>,
    #[serde(default)]
    pub terminal_message: String,
    #[serde(default)]
    pub raw_text: Option<String>,
    #[serde(default = "normalized")]
    pub coordinate_protocol: String,
}

impl ActionPlan {
    pub(crate) fn new(raw_text: Option<String>) -> Self {
        Self {
            actions: Vec::new(),
            terminal: None,
            terminal_message: String::new(),
            raw_text,
            coordinate_protocol: normalized(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RouteName {
    Fast,
    Native,
}

/// An earlier step that was carried out.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HistoryItem {
    #[serde(rename = "step")]
    _step: u64,
    pub accepted_route: RouteName,
    pub plan: ActionPlan,
    #[serde(default)]
    pub feedback: Option<String>,
    #[serde(default)]
    pub native_response: Option<String>,
    #[serde(default)]
    pub frame_ref: Option<String>,
}

impl HistoryItem {
    /// The slow route's own text, when it took the step.
    pub(crate) fn response(&self) -> Option<&str> {
        let text = |t: &'_ Option<String>| t.as_ref().is_some_and(|t| !t.is_empty());
        let raw = match text(&self.native_response) {
            true => &self.native_response,
            false => &self.plan.raw_text,
        };
        match self.accepted_route {
            RouteName::Native if text(raw) => raw.as_deref(),
            _ => None,
        }
    }
}

/// How the episode has gone so far, for the choice of route.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Routing {
    pub escalations_used: u64,
    pub sticky_remaining: u64,
    pub stall_detected: bool,
    #[serde(rename = "stall_count")]
    _stall_count: u64,
    #[serde(rename = "repeat_action_count")]
    _repeat_action_count: u64,
    #[serde(rename = "same_frame_count")]
    _same_frame_count: u64,
    pub verify_before_finish: bool,
    /// Slow turns allowed in the episode. Zero means no limit.
    pub max_slow_steps_per_ep: u64,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// 0 and -1 both mean no limit.
    pub top_k: Option<i64>,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProfileOverride {
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    pub max_images: Option<usize>,
    pub fast_max_images: Option<usize>,
    pub history_max_pixels: Option<usize>,
    pub recent_history_frames: Option<usize>,
    pub far_history_max_pixels: Option<usize>,
}

/// The optional settings. Keys this port has no use for are ignored, as
/// upstream does.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct Context {
    /// What the desktop prompt gives as the computer's password. "unavailable"
    /// unless the caller says otherwise.
    pub sudo_password: Option<String>,
    pub feedback: Option<String>,
    #[serde(default)]
    pub notes: Vec<String>,
    /// `low` leaves the history out.
    pub instruction_mode: Option<String>,
    #[serde(default)]
    pub sampling: Sampling,
    #[serde(default)]
    pub preserve_thinking: bool,
    pub slow_plan_handoff: Option<bool>,
    #[serde(default)]
    pub visual_profile: ProfileOverride,
    /// `web`, `game`, `mobile` or `desktop`: what that kind of executor does.
    pub platform: Option<String>,
    #[serde(default)]
    pub terminal: bool,
    pub can_go_back: Option<bool>,
    pub can_type: Option<bool>,
    /// Refuse a slow prompt that does not encode to these ids.
    pub expected_prompt_ids: Option<Vec<i32>>,
    teacher_format: Option<Value>,
    routing_policy: Option<Value>,
}

fn version() -> u32 {
    1
}

fn profile() -> String {
    "default".into()
}

/// One step to decide.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActRequest {
    pub task: String,
    #[serde(deserialize_with = "domain")]
    pub domain: Domain,
    /// The screen now.
    pub observation: Frame,
    #[serde(default)]
    pub mode: Mode,
    #[serde(default)]
    pub request_id: String,
    #[serde(default, rename = "episode_id")]
    _episode_id: String,
    #[serde(default, rename = "step")]
    _step: u64,
    #[serde(default)]
    pub history: Vec<HistoryItem>,
    /// The screens before the last steps of `history`, oldest first.
    #[serde(default)]
    pub history_frames: Vec<Frame>,
    #[serde(default)]
    pub context: Context,
    #[serde(default)]
    pub routing: Routing,
    /// The action kinds the caller can carry out. All of them by default.
    #[serde(default)]
    pub capabilities: Option<Vec<String>>,
    #[serde(default = "profile")]
    pub profile: String,
    #[serde(default)]
    pub max_new_tokens: Option<u32>,
    #[serde(default = "version")]
    version: u32,
    #[serde(default)]
    pub return_token_ids: bool,
}

fn domain<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Domain, D::Error> {
    let name = String::deserialize(deserializer)?;
    Domain::parse(&name).ok_or_else(|| serde::de::Error::custom("unknown domain"))
}

impl ActRequest {
    /// A first step, with every option at its default.
    pub fn new(task: String, domain: Domain, observation: Frame) -> Self {
        Self {
            task,
            domain,
            observation,
            mode: Mode::default(),
            request_id: String::new(),
            _episode_id: String::new(),
            _step: 0,
            history: Vec::new(),
            history_frames: Vec::new(),
            context: Context::default(),
            routing: Routing::default(),
            capabilities: None,
            profile: profile(),
            max_new_tokens: None,
            version: version(),
            return_token_ids: false,
        }
    }

    pub fn from_json(body: Value) -> Result<Self, CuaError> {
        let request: Self =
            serde_json::from_value(body).map_err(|e| CuaError::Invalid(e.to_string()))?;
        request.validate()?;
        Ok(request)
    }

    pub(crate) fn validate(&self) -> Result<(), CuaError> {
        if self.version != 1 {
            return invalid("only version 1 is supported");
        }
        if self.task.trim().is_empty() {
            return invalid("the task is empty");
        }
        if self
            .max_new_tokens
            .is_some_and(|n| !(1..=MAX_NEW_TOKENS).contains(&n))
        {
            return invalid(format!("max_new_tokens must be 1 to {MAX_NEW_TOKENS}"));
        }
        if self.routing.max_slow_steps_per_ep > 0 && self.mode.is_native() {
            return invalid("max_slow_steps_per_ep needs a mode with a fast route");
        }
        if self.history_frames.len() > MAX_HISTORY_FRAMES.min(self.history.len()) {
            return invalid(format!(
                "at most {MAX_HISTORY_FRAMES} earlier screenshots, and one per step"
            ));
        }
        for frame in self.history_frames.iter().chain([&self.observation]) {
            frame.check()?;
        }
        for plan in self.history.iter().map(|item| &item.plan) {
            let points = plan.actions.iter().flat_map(|a| [a.point, a.end_point]);
            if plan.coordinate_protocol != "normalized_0_1"
                || points
                    .flatten()
                    .flatten()
                    .any(|x| !(0.0..=1.0).contains(&x))
            {
                return invalid("history points must run from 0 to 1");
            }
        }
        self.context.validate()
    }
}

impl Context {
    fn validate(&self) -> Result<(), CuaError> {
        if self.teacher_format.is_some() || self.routing_policy.is_some() {
            return invalid("teacher formats and learned routing are not supported");
        }
        let s = &self.sampling;
        if s.temperature.is_some_and(|t| !t.is_finite() || t < 0.0)
            || s.top_p.is_some_and(|p| !(p > 0.0 && p <= 1.0))
            || s.top_k
                .is_some_and(|k| k < -1 || u32::try_from(k.max(0)).is_err())
            || s.seed.is_some_and(|seed| seed > i64::MAX as u64)
        {
            return invalid("the sampling options are out of range");
        }
        let p = &self.visual_profile;
        let pixels = [
            p.min_pixels,
            p.max_pixels,
            p.history_max_pixels,
            p.far_history_max_pixels,
        ];
        if pixels
            .into_iter()
            .flatten()
            .any(|n| !(1..=MAX_PROFILE_PIXELS).contains(&n))
            || p.recent_history_frames
                .is_some_and(|n| n > MAX_HISTORY_FRAMES)
        {
            return invalid("the visual profile is out of range");
        }
        if [p.max_images, p.fast_max_images]
            .into_iter()
            .flatten()
            .any(|n| !(1..=MAX_IMAGES).contains(&n))
        {
            return invalid(format!("a prompt holds 1 to {MAX_IMAGES} images"));
        }
        Ok(())
    }
}

/// Why a route's answer could not be used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Failure {
    InvalidModelOutput,
    UnsupportedAction,
    TruncatedOutput,
}

impl Failure {
    pub fn name(self) -> &'static str {
        match self {
            Failure::InvalidModelOutput => "invalid_model_output",
            Failure::UnsupportedAction => "unsupported_action",
            Failure::TruncatedOutput => "truncated_output",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Ok,
    Error,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Route {
    pub attempted: Vec<RouteName>,
    pub accepted: RouteName,
    pub reason: String,
    /// The slow route failed and the fast one's action is returned instead.
    pub fallback: bool,
    pub entropy: Option<f64>,
    pub uncertainty: Option<f64>,
}

/// Tokens, summed over every attempt. `input_tokens` repeats `prompt_tokens`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub writer_tokens: u64,
    pub native_tokens: u64,
    pub decode_tokens: u64,
    pub thinking_tokens: u64,
    pub prompt_tokens: Option<u64>,
}

impl Usage {
    pub(crate) fn plus(self, other: Self) -> Self {
        let prompt = self.prompt_tokens.zip(other.prompt_tokens);
        let prompt = prompt.map(|(a, b)| a + b);
        Self {
            input_tokens: prompt,
            writer_tokens: self.writer_tokens + other.writer_tokens,
            native_tokens: self.native_tokens + other.native_tokens,
            decode_tokens: self.decode_tokens + other.decode_tokens,
            thinking_tokens: self.thinking_tokens + other.thinking_tokens,
            prompt_tokens: prompt,
        }
    }
}

/// Milliseconds. Upstream's remaining fields are always null here, as they
/// are there without a CUDA device.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize)]
pub struct Timing {
    queue: Option<f64>,
    /// Reading the images and building the prompt.
    pub preprocess: Option<f64>,
    vision: Option<f64>,
    prefill: Option<f64>,
    head: Option<f64>,
    decode: Option<f64>,
    pub model_total: Option<f64>,
    pub server_total: Option<f64>,
}

impl Timing {
    pub(crate) fn plus(self, other: Self) -> Self {
        let sum = |a: Option<f64>, b: Option<f64>| a.zip(b).map(|(a, b)| a + b);
        Self {
            preprocess: sum(self.preprocess, other.preprocess),
            model_total: sum(self.model_total, other.model_total),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ActResult {
    pub status: Status,
    pub plan: ActionPlan,
    pub route: Route,
    pub usage: Usage,
    pub timing_ms: Timing,
    pub request_id: String,
    pub profile_id: String,
    /// On a fallback, why the slow route was rejected.
    pub failure_kind: Option<Failure>,
    pub error_message: Option<String>,
    pub version: u32,
    pub raw_model_output: Option<String>,
    pub finish_reason: String,
    /// Present when the request asked for them.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generated_ids: Option<Vec<i32>>,
    pub metadata: Map<String, Value>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn body() -> Value {
        json!({
            "task": "Open Settings",
            "domain": "desktop",
            "observation": {"width": 1, "height": 1, "encoding": "rgb", "data": "AAEC"},
        })
    }

    fn with(path: &str, value: Value) -> Result<ActRequest, CuaError> {
        let mut body = body();
        let (parent, leaf) = path.rsplit_once('/').unwrap();
        for part in parent.split('/').filter(|p| !p.is_empty()) {
            if body.pointer(&format!("/{part}")).is_none() {
                body[part] = json!({});
            }
        }
        body.pointer_mut(parent).unwrap()[leaf] = value;
        ActRequest::from_json(body)
    }

    #[test]
    fn a_short_request_takes_the_defaults() {
        let request = ActRequest::from_json(body()).unwrap();
        assert_eq!(request.mode, Mode::Fast);
        assert_eq!(request.observation.decode().unwrap().data, [0, 1, 2]);
    }

    #[test]
    fn what_cannot_be_served_as_written_is_refused() {
        let frame = |w: u32, h: u32, encoding: &str, data: &str| json!({"width": w, "height": h, "encoding": encoding, "data": data});
        for (path, value) in [
            ("/task", json!("  ")),
            ("/task", json!(5)),
            ("/domain", json!("game")),
            ("/mode", json!("slow")),
            ("/version", json!(2)),
            ("/surprise", json!(1)),
            ("/step", json!(-1)),
            ("/max_new_tokens", json!(0)),
            ("/max_new_tokens", json!(16385)),
            ("/observation/path", json!("/etc/passwd")),
            ("/observation/data", json!("AAE")),
            ("/observation/data", json!("AA=C")),
            ("/observation/data", json!("AAE*")),
            ("/observation/data", json!("AAECAAEC")),
            ("/observation/stride", json!(2)),
            ("/observation/stride", json!(4)),
            ("/observation/channels", json!(4)),
            ("/observation/dtype", json!("float32")),
            ("/observation", frame(1, 1, "png", "AAEC")),
            ("/observation", frame(1, 1, "jpeg", "AAEC")),
            ("/observation", frame(1, 1, "gif", "AAEC")),
            ("/observation", frame(0, 1, "rgb", "")),
            ("/observation", frame(4097, 4096, "rgb", "AAEC")),
            ("/history_frames", json!([frame(1, 1, "rgb", "AAEC")])),
            ("/context/sampling", json!({"temperature": -1.0})),
            ("/context/sampling", json!({"top_p": 0.0})),
            ("/context/sampling", json!({"top_k": -2})),
            ("/context/notes", json!("one")),
            ("/context/preserve_thinking", json!("yes")),
            ("/context/visual_profile", json!({"max_images": 9})),
            ("/context/visual_profile", json!({"max_pixels": 0})),
            ("/context/visual_profile", json!({"zoom": 1})),
            ("/context/routing_policy", json!("learned_gate")),
            ("/routing/escalations_used", json!(-1)),
            ("/routing/surprise", json!(1)),
            ("/capabilities", json!("click")),
        ] {
            let got = with(path, value.clone());
            assert!(matches!(got, Err(CuaError::Invalid(_))), "{path} = {value}");
        }
        let mut capped = body();
        capped["mode"] = json!("native_think");
        capped["routing"] = json!({"max_slow_steps_per_ep": 1});
        assert!(ActRequest::from_json(capped).is_err());
    }

    #[test]
    fn history_is_checked_too() {
        let item = |plan: Value| json!([{"step": 0, "accepted_route": "fast", "plan": plan}]);
        let click = |x: f64| json!({"actions": [{"kind": "click", "point": [x, 0.5]}]});
        assert!(with("/history", item(click(1.0))).is_ok());
        assert!(with("/history", item(click(1.5))).is_err());
        let pixels = json!({"actions": [], "coordinate_protocol": "pixels"});
        assert!(with("/history", item(pixels)).is_err());
    }

    #[test]
    fn an_image_of_another_size_is_refused() {
        // A 1x1 PNG.
        let png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        let sized = |width: u32| {
            let frame = json!({"width": width, "height": 1, "encoding": "png", "data": png});
            with("/observation", frame).unwrap().observation.decode()
        };
        assert!(sized(1).is_ok());
        assert!(matches!(sized(2), Err(CuaError::Invalid(why)) if why.contains("stated size")));
    }

    #[test]
    fn base64_is_read_strictly() {
        let mut small = Vec::new();
        for (len, text) in [(1, "AA=="), (2, "AAE="), (3, "AAEC")] {
            small.push(decode_base64(text.as_bytes()).unwrap().len());
            assert_eq!(small.last(), Some(&len));
        }
        assert_eq!(decode_base64(b"AA==AAEC"), None);
    }
}
