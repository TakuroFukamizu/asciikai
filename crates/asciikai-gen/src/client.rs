//! Nano Banana 3（Gemini API）直接 HTTP 呼び出しクライアントと透過 PNG 検証。
//!
//! ComfyUI は使用せず（ADR-0002）、`reqwest` で Gemini API (`v1beta/models/{model}:generateContent`) を直接呼び出す。

use std::future::Future;
use std::io::Cursor;
use std::pin::Pin;
use std::time::Duration;

use asciikai_core::traits::{GeneratedTachie, GenerationInput};
use asciikai_core::{CoreError, GenerationConfig, Result, RgbaImage, ThinkingLevel};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use image::ImageFormat;
use serde_json::{Value, json};
use tracing::{error, warn};

use crate::{NanoBananaRequest, has_png_signature};

/// Gemini API v1beta ベース URL。
pub const DEFAULT_GEMINI_API_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// 透過 PNG バイト列のヘッダ・画像妥当性を検証し、`RgbaImage` へデコードする。
pub fn decode_and_validate_png(png_bytes: &[u8]) -> Result<RgbaImage> {
    if !has_png_signature(png_bytes) {
        return Err(CoreError::Generation(
            "response bytes do not have a valid PNG signature".to_string(),
        ));
    }
    let dyn_img = image::load_from_memory_with_format(png_bytes, ImageFormat::Png)
        .map_err(|e| CoreError::Generation(format!("failed to decode PNG response: {e}")))?;
    let rgba = dyn_img.to_rgba8();
    RgbaImage::new(rgba.width(), rgba.height(), rgba.into_raw())
}

/// 非同期立ち絵生成クライアント境界（実 API クライアント／合成クライアント切替用）。
pub trait AsyncTachieClient: Send + Sync {
    /// 新規個体に対して透過 PNG 立ち絵を非同期生成する。
    fn generate_async<'a>(
        &'a self,
        input: &'a GenerationInput,
    ) -> Pin<Box<dyn Future<Output = Result<GeneratedTachie>> + Send + 'a>>;
}

/// `reqwest` を用いた Gemini API (`gemini-nano-banana-3`) 直接呼び出しクライアント。
#[derive(Clone)]
pub struct NanoBananaClient {
    http: reqwest::Client,
    api_key: String,
    base_url: String,
    config: GenerationConfig,
    max_retries: u32,
}

impl NanoBananaClient {
    /// API キー・設定・ベース URL（任意）からクライアントを作成する。
    pub fn new(
        api_key: impl Into<String>,
        config: GenerationConfig,
        base_url: Option<String>,
    ) -> Result<Self> {
        let api_key = api_key.into();
        if api_key.trim().is_empty() {
            return Err(CoreError::InvalidInput(
                "GEMINI_API_KEY must not be empty".to_string(),
            ));
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_secs.max(1)))
            .build()
            .map_err(|e| CoreError::Generation(format!("failed to build reqwest client: {e}")))?;

        Ok(Self {
            http,
            api_key,
            base_url: base_url
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_GEMINI_API_BASE_URL.to_string()),
            config,
            max_retries: 3,
        })
    }

    /// 環境変数 `GEMINI_API_KEY`（および任意の `GEMINI_API_BASE_URL`）から初期化する。
    pub fn from_env(config: GenerationConfig) -> Result<Self> {
        let api_key = std::env::var("GEMINI_API_KEY").map_err(|_| {
            CoreError::InvalidInput("environment variable GEMINI_API_KEY is not set".to_string())
        })?;
        let base_url = std::env::var("GEMINI_API_BASE_URL").ok();
        Self::new(api_key, config, base_url)
    }

    /// 呼び出し先の `generateContent` 完全エンドポイント URL を組み立てる。
    pub fn endpoint_url(&self) -> String {
        let trimmed = self.base_url.trim_end_matches('/');
        if trimmed.ends_with(":generateContent") {
            trimmed.to_string()
        } else {
            let model = self.config.model.trim_start_matches("models/");
            format!("{trimmed}/models/{model}:generateContent")
        }
    }

    /// Gemini API v1beta (`generateContent`) 準拠の Nano Banana 3 リクエスト JSON を構築する。
    pub fn build_request_json(req: &NanoBananaRequest) -> Value {
        let mut parts = vec![
            json!({
                "text": req.prompt,
            }),
            json!({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": BASE64_STANDARD.encode(&req.face_crop_jpeg),
                }
            }),
        ];

        if let Some(body) = &req.body_crop_jpeg
            && !body.is_empty()
        {
            parts.push(json!({
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": BASE64_STANDARD.encode(body),
                }
            }));
        }

        let thinking_level = match req.thinking_level {
            ThinkingLevel::Minimal => "MINIMAL",
            ThinkingLevel::Medium => "MEDIUM",
            ThinkingLevel::High => "HIGH",
        };

        let mut image_config = json!({
            "aspectRatio": "3:4",
            "imageSize": req.image_size,
        });
        if req.transparent_background {
            image_config["background"] = json!("TRANSPARENT");
        }

        json!({
            "contents": [
                {
                    "role": "user",
                    "parts": parts,
                }
            ],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "thinkingConfig": {
                    "thinkingLevel": thinking_level,
                },
                "imageConfig": image_config,
            }
        })
    }

    /// API レスポンス（直接 PNG バイナリ、または `generateContent` / Interactions JSON）から透過 PNG を抽出する。
    pub fn parse_response_bytes(content_type: Option<&str>, body: &[u8]) -> Result<Vec<u8>> {
        if has_png_signature(body)
            || content_type.is_some_and(|ct| ct.to_ascii_lowercase().starts_with("image/png"))
        {
            let _ = decode_and_validate_png(body)?;
            return Ok(body.to_vec());
        }

        let json: Value = serde_json::from_slice(body).map_err(|e| {
            CoreError::Generation(format!("failed to parse Nano Banana 3 JSON response: {e}"))
        })?;

        let b64 = extract_base64_image(&json).ok_or_else(|| {
            CoreError::Generation("no image data found in Nano Banana 3 response JSON".to_string())
        })?;
        let raw_bytes = BASE64_STANDARD
            .decode(b64.trim())
            .map_err(|e| CoreError::Generation(format!("invalid base64 image payload: {e}")))?;

        if has_png_signature(&raw_bytes) {
            let _ = decode_and_validate_png(&raw_bytes)?;
            return Ok(raw_bytes);
        }

        // 万一 JPEG 等で返った場合も RGBA PNG へ正規化して下流パイプラインを維持する
        let dyn_img = image::load_from_memory(&raw_bytes).map_err(|e| {
            CoreError::Generation(format!("failed to decode generated image bytes: {e}"))
        })?;
        let mut png_out = Cursor::new(Vec::new());
        dyn_img
            .to_rgba8()
            .write_to(&mut png_out, ImageFormat::Png)
            .map_err(|e| CoreError::Generation(format!("failed to normalize image to PNG: {e}")))?;
        Ok(png_out.into_inner())
    }

    fn is_retryable_status(status: reqwest::StatusCode, body_preview: &str) -> bool {
        // Free Tier の quota limit: 0 はリトライしても回復しないため即座に失敗させる
        if status == reqwest::StatusCode::TOO_MANY_REQUESTS && body_preview.contains("limit: 0") {
            return false;
        }
        status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
    }

    async fn send_with_retry(&self, input: &GenerationInput) -> Result<GeneratedTachie> {
        let req = NanoBananaRequest::from_input(&self.config, input)?;
        let payload = Self::build_request_json(&req);
        let url = self.endpoint_url();

        let mut last_err = String::new();
        for attempt in 0..self.max_retries {
            let response = self
                .http
                .post(&url)
                .header("x-goog-api-key", &self.api_key)
                .json(&payload)
                .send()
                .await;

            match response {
                Ok(resp) => {
                    let status = resp.status();
                    let content_type = resp
                        .headers()
                        .get(reqwest::header::CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .map(ToOwned::to_owned);
                    let bytes = resp.bytes().await.map_err(|e| {
                        CoreError::Generation(format!("failed to read API response body: {e}"))
                    })?;

                    if status.is_success() {
                        let png_bytes =
                            Self::parse_response_bytes(content_type.as_deref(), &bytes)?;
                        return Ok(GeneratedTachie {
                            person_id: input.person_id.clone(),
                            png_bytes,
                        });
                    }

                    let preview = String::from_utf8_lossy(&bytes[..bytes.len().min(400)]);
                    if status == reqwest::StatusCode::TOO_MANY_REQUESTS
                        && preview.contains("limit: 0")
                    {
                        error!(
                            model = %self.config.model,
                            "Gemini API quota limit is 0 (Free Tier). Enable billing on your Google AI Studio project for image generation."
                        );
                    }

                    last_err = format!("Gemini API HTTP {status}: {preview}");
                    if !Self::is_retryable_status(status, &preview) {
                        return Err(CoreError::Generation(last_err));
                    }
                    warn!(
                        attempt,
                        status = status.as_u16(),
                        "retryable Gemini API error"
                    );
                }
                Err(err) => {
                    last_err = format!("Gemini API request failed: {err}");
                    warn!(attempt, error = %err, "transient Gemini API network error");
                }
            }

            if attempt + 1 < self.max_retries {
                let backoff_ms = 250_u64 * (1_u64 << attempt);
                tokio::time::sleep(Duration::from_millis(backoff_ms)).await;
            }
        }

        Err(CoreError::Generation(last_err))
    }
}

impl AsyncTachieClient for NanoBananaClient {
    fn generate_async<'a>(
        &'a self,
        input: &'a GenerationInput,
    ) -> Pin<Box<dyn Future<Output = Result<GeneratedTachie>> + Send + 'a>> {
        Box::pin(self.send_with_retry(input))
    }
}

/// JSON レスポンス内の各スキーマ形式から Base64 画像文字列を探索する。
fn extract_base64_image(val: &Value) -> Option<&str> {
    // 1. generateContent API: { "candidates": [ { "content": { "parts": [ { "inlineData": { "data": "..." } } ] } } ] }
    if let Some(candidates) = val.get("candidates").and_then(Value::as_array) {
        for cand in candidates {
            if let Some(parts) = cand.pointer("/content/parts").and_then(Value::as_array) {
                for part in parts {
                    if let Some(data) = part.pointer("/inlineData/data").and_then(Value::as_str) {
                        return Some(data);
                    }
                    if let Some(data) = part.pointer("/inline_data/data").and_then(Value::as_str) {
                        return Some(data);
                    }
                }
            }
        }
    }
    // 2. Interactions API: { "outputs": [ { "type": "image", "data": "..." } ] }
    if let Some(outputs) = val.get("outputs").and_then(Value::as_array) {
        for item in outputs {
            if let Some(data) = item.get("data").and_then(Value::as_str) {
                return Some(data);
            }
        }
    }
    // 3. フラット形式: { "data": "..." }
    val.get("data").and_then(Value::as_str)
}

/// API キー未設定環境・オフラインテスト用の透過 PNG 立ち絵合成クライアント。
#[derive(Debug, Clone)]
pub struct SyntheticTachieClient {
    config: GenerationConfig,
    simulated_delay: Duration,
}

impl SyntheticTachieClient {
    /// 設定と任意遅延（非同期遷移の検証用）で初期化する。
    pub fn new(config: GenerationConfig, simulated_delay: Duration) -> Self {
        Self {
            config,
            simulated_delay,
        }
    }

    /// 決定論的な透過背景 PNG 立ち絵を生成する（幅 64 x 高さ 128）。
    pub fn render_synthetic_png(person_id: &str, theme_key: &str) -> Result<Vec<u8>> {
        let w = 64_u32;
        let h = 128_u32;
        let mut rgba = image::RgbaImage::from_pixel(w, h, image::Rgba([0, 0, 0, 0]));

        let hash = person_id
            .bytes()
            .chain(theme_key.bytes())
            .fold(0x811c_9dc5_u32, |acc, b| {
                acc.wrapping_mul(0x0100_0193) ^ u32::from(b)
            });
        let outfit_r = 90 + ((hash & 0xFF) as u8 / 2);
        let outfit_g = 90 + (((hash >> 8) & 0xFF) as u8 / 2);
        let outfit_b = 110 + (((hash >> 16) & 0xFF) as u8 / 2);

        let cx = 32.0_f32;
        let head_cy = 26.0_f32;
        for y in 6..46_u32 {
            for x in 12..52_u32 {
                let dx = (x as f32 - cx) / 17.0;
                let dy = (y as f32 - head_cy) / 18.0;
                if dx * dx + dy * dy <= 1.0 {
                    let shade = (1.0 - (dx * dx + dy * dy) * 0.25).clamp(0.7, 1.0);
                    rgba.put_pixel(
                        x,
                        y,
                        image::Rgba([
                            (250.0 * shade) as u8,
                            (220.0 * shade) as u8,
                            (195.0 * shade) as u8,
                            255,
                        ]),
                    );
                }
            }
        }

        for y in 44..122_u32 {
            let t = (y - 44) as f32 / 78.0;
            let half_w = (12.0 + t * 14.0) as i32;
            for x in (32 - half_w).max(0)..=(32 + half_w).min((w - 1) as i32) {
                let highlight = if (x - 32).abs() < 4 { 35 } else { 0 };
                rgba.put_pixel(
                    x as u32,
                    y,
                    image::Rgba([
                        outfit_r.saturating_add(highlight),
                        outfit_g.saturating_add(highlight),
                        outfit_b.saturating_add(highlight),
                        255,
                    ]),
                );
            }
        }

        let mut buf = Cursor::new(Vec::new());
        rgba.write_to(&mut buf, ImageFormat::Png)
            .map_err(|e| CoreError::Generation(format!("failed to encode synthetic PNG: {e}")))?;
        Ok(buf.into_inner())
    }
}

impl AsyncTachieClient for SyntheticTachieClient {
    fn generate_async<'a>(
        &'a self,
        input: &'a GenerationInput,
    ) -> Pin<Box<dyn Future<Output = Result<GeneratedTachie>> + Send + 'a>> {
        Box::pin(async move {
            let _req = NanoBananaRequest::from_input(&self.config, input)?;
            if !self.simulated_delay.is_zero() {
                tokio::time::sleep(self.simulated_delay).await;
            }
            let png_bytes =
                Self::render_synthetic_png(input.person_id.as_str(), &self.config.theme.key)?;
            Ok(GeneratedTachie {
                person_id: input.person_id.clone(),
                png_bytes,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use asciikai_core::PersonId;

    use super::*;

    #[test]
    fn endpoint_and_request_json_match_gemini_v1beta_generate_content() {
        let cfg = GenerationConfig {
            include_body_crop: true,
            ..GenerationConfig::default()
        };
        let client = NanoBananaClient::new("test-key", cfg.clone(), None).unwrap();
        assert_eq!(
            client.endpoint_url(),
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent"
        );

        let input = GenerationInput {
            person_id: PersonId::new("p-1"),
            face_crop_jpeg: vec![0xFF, 0xD8, 0xFF, 0xE0],
            body_crop_jpeg: Some(vec![0xFF, 0xD8, 0xFF, 0xE1]),
        };
        let req = NanoBananaRequest::from_input(&cfg, &input).unwrap();
        let body = NanoBananaClient::build_request_json(&req);

        assert_eq!(body["contents"][0]["role"], "user");
        // text + face_crop + body_crop = 3 parts
        assert_eq!(body["contents"][0]["parts"].as_array().unwrap().len(), 3);
        assert_eq!(body["generationConfig"]["responseModalities"][0], "IMAGE");
        assert_eq!(
            body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
            "MINIMAL"
        );
        assert_eq!(
            body["generationConfig"]["imageConfig"]["background"],
            "TRANSPARENT"
        );
        assert_eq!(body["generationConfig"]["imageConfig"]["imageSize"], "2K");
    }

    #[test]
    fn parse_response_bytes_handles_raw_png_and_json_formats() {
        let png = SyntheticTachieClient::render_synthetic_png("p-1", "isekai-fantasy").unwrap();

        let parsed_raw = NanoBananaClient::parse_response_bytes(Some("image/png"), &png).unwrap();
        let img = decode_and_validate_png(&parsed_raw).unwrap();
        assert_eq!(img.pixel(0, 0), Some([0, 0, 0, 0]));

        let b64 = BASE64_STANDARD.encode(&png);
        let gc_json = serde_json::to_vec(&json!({
            "candidates": [{
                "content": { "parts": [{ "inlineData": { "mimeType": "image/png", "data": b64 } }] }
            }]
        }))
        .unwrap();
        let parsed_gc =
            NanoBananaClient::parse_response_bytes(Some("application/json"), &gc_json).unwrap();
        assert_eq!(parsed_gc, png);

        let interactions_json =
            serde_json::to_vec(&json!({ "outputs": [{ "type": "image", "data": b64 }] })).unwrap();
        let parsed_inter =
            NanoBananaClient::parse_response_bytes(Some("application/json"), &interactions_json)
                .unwrap();
        assert_eq!(parsed_inter, png);
    }

    #[test]
    fn free_tier_zero_quota_fails_fast_without_retry() {
        assert!(!NanoBananaClient::is_retryable_status(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            "Quota exceeded for metric ... limit: 0"
        ));
        assert!(NanoBananaClient::is_retryable_status(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            "Resource exhausted, please retry shortly"
        ));
    }
}
