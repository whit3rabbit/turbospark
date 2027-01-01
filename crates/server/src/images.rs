//! Prompt-to-PNG Images API. The generator lives in the embedding host.

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use base64::Engine;
use serde::{Deserialize, Serialize};

use crate::ServerState;

static NEXT_SEED: AtomicU64 = AtomicU64::new(1);

/// Largest accepted image prompt. Text-to-image prompts are short; the shared
/// 25 MiB chat body limit exists for base64 photos and must not apply here,
/// because every accepted prompt is cloned into the host bridge queue.
pub const MAX_IMAGE_PROMPT_BYTES: usize = 32 * 1024;

/// Route-level body cap, enforced while the body is read. It leaves room for
/// JSON framing and escaping around a maximum-size prompt.
pub(crate) const MAX_IMAGE_REQUEST_BODY_BYTES: usize = 4 * MAX_IMAGE_PROMPT_BYTES;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageGenerateRequest {
    pub model: String,
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub seed: u64,
    /// Empty for a plain image. The host looks the names up.
    #[serde(default)]
    pub loras: Vec<ImageLora>,
}

/// A LoRA the host has imported, by name. Never a path: a client must not be
/// able to make the host open a file of its choosing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageLora {
    pub name: String,
    #[serde(default = "full_strength")]
    pub strength: f32,
}

fn full_strength() -> f32 {
    1.0
}

/// The engine's own limits (`LoRAInput` in the app), checked here so a bad
/// request is a 400 and never reaches the queue.
const MAX_IMAGE_LORAS: usize = 8;
const MAX_LORA_STRENGTH: f32 = 4.0;
const MAX_LORA_NAME_BYTES: usize = 255;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageError {
    Busy,
    Cancelled,
    Failed(String),
}

pub trait ImageProvider: Send + Sync {
    fn models(&self) -> Vec<String>;
    fn generate(
        &self,
        request: ImageGenerateRequest,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, ImageError>> + Send + '_>>;
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImageCreateRequest {
    model: String,
    prompt: String,
    n: Option<u8>,
    size: Option<String>,
    seed: Option<u64>,
    stream: Option<bool>,
    response_format: Option<String>,
    output_format: Option<String>,
    quality: Option<String>,
    #[serde(default)]
    loras: Vec<ImageLora>,
}

fn error(status: StatusCode, message: impl Into<String>, param: Option<&str>) -> Response {
    (
        status,
        Json(serde_json::json!({"error": {
            "message": message.into(),
            "type": "invalid_request_error",
            "param": param,
        }})),
    )
        .into_response()
}

fn size(raw: Option<&str>) -> Result<(u32, u32), &'static str> {
    let raw = raw.unwrap_or("1024x1024");
    let raw = if raw == "auto" { "1024x1024" } else { raw };
    let Some((width, height)) = raw.split_once('x') else {
        return Err("size must be WIDTHxHEIGHT");
    };
    let (Ok(width), Ok(height)) = (width.parse::<u32>(), height.parse::<u32>()) else {
        return Err("size must be WIDTHxHEIGHT");
    };
    if !(512..=1024).contains(&width)
        || !(512..=1024).contains(&height)
        || width % 16 != 0
        || height % 16 != 0
        || u64::from(width) * u64::from(height) > 1024 * 1024
    {
        return Err("unsupported image size");
    }
    Ok((width, height))
}

fn check_loras(loras: &[ImageLora]) -> Result<(), String> {
    if loras.len() > MAX_IMAGE_LORAS {
        return Err(format!("at most {MAX_IMAGE_LORAS} loras can be used"));
    }
    for lora in loras {
        if lora.name.trim().is_empty()
            || lora.name.len() > MAX_LORA_NAME_BYTES
            || lora.name.contains(['/', '\\', '\0'])
        {
            return Err("loras takes the names of imported LoRAs, not paths".to_string());
        }
        // Written so that NaN fails too.
        if !(-MAX_LORA_STRENGTH..=MAX_LORA_STRENGTH).contains(&lora.strength) {
            return Err(format!(
                "lora strength must be between -{MAX_LORA_STRENGTH} and {MAX_LORA_STRENGTH}"
            ));
        }
    }
    Ok(())
}

pub async fn edits_unsupported() -> Response {
    error(
        StatusCode::NOT_IMPLEMENTED,
        "image edits are unsupported; use /v1/images/generations",
        None,
    )
}

pub async fn generations(
    State(state): State<ServerState>,
    Json(input): Json<serde_json::Value>,
) -> Response {
    let input: ImageCreateRequest = match serde_json::from_value(input) {
        Ok(input) => input,
        Err(err) => return error(StatusCode::BAD_REQUEST, err.to_string(), None),
    };
    let Some(provider) = state.image_provider else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "image generation is unavailable",
            None,
        );
    };
    let models = provider.models();
    if models.is_empty() {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no image model is attached",
            Some("model"),
        );
    }
    if !models.contains(&input.model) {
        return error(
            StatusCode::NOT_FOUND,
            "image model is not attached",
            Some("model"),
        );
    }
    if input.prompt.trim().is_empty() {
        return error(
            StatusCode::BAD_REQUEST,
            "prompt must not be empty",
            Some("prompt"),
        );
    }
    if input.prompt.len() > MAX_IMAGE_PROMPT_BYTES {
        return error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("prompt must not exceed {MAX_IMAGE_PROMPT_BYTES} bytes"),
            Some("prompt"),
        );
    }
    let n = input.n.unwrap_or(1);
    if !(1..=4).contains(&n) {
        return error(
            StatusCode::BAD_REQUEST,
            "n must be between 1 and 4",
            Some("n"),
        );
    }
    let (width, height) = match size(input.size.as_deref()) {
        Ok(size) => size,
        Err(message) => return error(StatusCode::BAD_REQUEST, message, Some("size")),
    };
    if input.stream == Some(true) {
        return error(
            StatusCode::BAD_REQUEST,
            "streaming images are unsupported",
            Some("stream"),
        );
    }
    if input
        .response_format
        .as_deref()
        .is_some_and(|format| format != "b64_json")
    {
        return error(
            StatusCode::BAD_REQUEST,
            "only b64_json is supported",
            Some("response_format"),
        );
    }
    if input
        .output_format
        .as_deref()
        .is_some_and(|format| format != "png")
    {
        return error(
            StatusCode::BAD_REQUEST,
            "only PNG output is supported",
            Some("output_format"),
        );
    }
    if input.quality.is_some() {
        return error(
            StatusCode::BAD_REQUEST,
            "quality is selected by the installed model",
            Some("quality"),
        );
    }
    if let Err(message) = check_loras(&input.loras) {
        return error(StatusCode::BAD_REQUEST, message, Some("loras"));
    }
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let seed = input
        .seed
        .unwrap_or_else(|| (created.as_nanos() as u64) ^ NEXT_SEED.fetch_add(1, Ordering::Relaxed));
    let mut data = Vec::with_capacity(n as usize);
    for index in 0..n {
        let request = ImageGenerateRequest {
            model: input.model.clone(),
            prompt: input.prompt.clone(),
            width,
            height,
            seed: seed.wrapping_add(u64::from(index)),
            loras: input.loras.clone(),
        };
        match provider.generate(request).await {
            Ok(png) if png.starts_with(b"\x89PNG\r\n\x1a\n") => data.push(serde_json::json!({
                "b64_json": base64::engine::general_purpose::STANDARD.encode(png)
            })),
            Ok(_) => {
                return error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "image generator returned invalid PNG data",
                    None,
                )
            }
            Err(ImageError::Busy) => {
                return error(StatusCode::TOO_MANY_REQUESTS, "image queue is full", None)
            }
            Err(ImageError::Cancelled) => {
                return error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "image generation was cancelled",
                    None,
                )
            }
            Err(ImageError::Failed(message)) => {
                return error(StatusCode::INTERNAL_SERVER_ERROR, message, None)
            }
        }
    }
    let mut response =
        Json(serde_json::json!({"created": created.as_secs(), "data": data})).into_response();
    response.headers_mut().insert(
        "x-turbospark-seed",
        HeaderValue::from_str(&seed.to_string()).expect("integer header"),
    );
    response
}
