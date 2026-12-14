//! Nano Banana 3（Gemini API）直接 HTTP 呼び出しクライアントと透過 PNG 検証。
//!
//! ComfyUI は使用せず（ADR-0002）、`reqwest` で Gemini API を直接呼び出す。

use std::future::Future;
use std::io::Cursor;
use std::pin::Pin;
use std::time::Duration;

use asciikai_core::traits::{GeneratedTachie, GenerationInput};
use asciikai_core::{CoreError, GenerationConfig, Result, RgbaImage};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use image::ImageFormat;
use serde_json::{Value, json};
use tracing::warn;

use crate::{NanoBananaRequest, has_png_signature};

/// Gemini Interactions API デフォルトエンドポイント。
pub const DEFAULT_GEMINI_API_BASE_URL: &str =
    "https://generativelanguage.googleapis.com/v1beta/interactions";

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
    endpoint_url: String,
    config: GenerationConfig,
    max_retries: u32,
}

impl NanoBananaClient {
    /// API キー・設定・エンドポイント URL（任意）からクライアントを作成する。
    pub fn new(
        api_key: impl Into<String>,
        config: GenerationConfig,
        endpoint_url: Option<String>,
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
            endpoint_url: endpoint_url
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

    /// 設計書 5.2 に準拠した Nano Banana 3 向け JSON リクエストボディを構築する。
    pub fn build_request_json(req: &NanoBananaRequest) -> Value {
        let mut inputs = vec![
            json!({
                "type": "text",
                "text": req.prompt,
            }),
            json!({
                "type": "image",
                "data": BASE64_STANDARD.encode(&req.face_crop_jpeg),
                "mime_type": "image/jpeg",
            }),
        ];

        if let Some(body) = &req.body_crop_jpeg
            && !body.is_empty()
        {
            inputs.push(json!({
                "type": "image",
                "data": BASE64_STANDARD.encode(body),
                "mime_type": "image/jpeg",
            }));
        }

        json!({
            "model": req.model,
            "input": inputs,
            "thinking_level": req.thinking_level.as_str(),
            "response_format": {
                "type": "image",
                "background": if req.transparent_background { "transparent" } else { "opaque" },
                "mime_type": "image/png",
                "image_size": req.image_size,
            }
        })
    }

    /// API レスポンス（直接 PNG バイナリ、または Interactions / generateContent JSON）から透過 PNG を抽出する。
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
        let png_bytes = BASE64_STANDARD
            .decode(b64.trim())
            .map_err(|e| CoreError::Generation(format!("invalid base64 image payload: {e}")))?;
        let _ = decode_and_validate_png(&png_bytes)?;
        Ok(png_bytes)
    }

    fn is_retryable_status(status: reqwest::StatusCode) -> bool {
        status == reqwest::StatusCode::TOO_MANY_REQUESTS || status.is_server_error()
    }

    async fn send_with_retry(&self, input: &GenerationInput) -> Result<GeneratedTachie> {
        let req = NanoBananaRequest::from_input(&self.config, input)?;
        let payload = Self::build_request_json(&req);

        let mut last_err = String::new();
        for attempt in 0..self.max_retries {
            let response = self
                .http
                .post(&self.endpoint_url)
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

                    last_err = format!(
                        "Gemini API HTTP {status}: {}",
                        String::from_utf8_lossy(&bytes[..bytes.len().min(240)])
                    );
                    if !Self::is_retryable_status(status) {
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
    // 1. Interactions API: { "outputs": [ { "type": "image", "data": "..." } ] }
    if let Some(outputs) = val.get("outputs").and_then(Value::as_array) {
        for item in outputs {
            if let Some(data) = item.get("data").and_then(Value::as_str) {
                return Some(data);
            }
        }
    }
    // 2. generateContent API: { "candidates": [ { "content": { "parts": [ { "inlineData": { "data": "..." } } ] } } ] }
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
    // 3. フラット形式: { "data": "..." }
    val.get("data").and_then(Value::as_str)
}

/// API キー未設定環境・オフラインデモ・テスト用の透過 PNG 立ち絵合成クライアント。
///
/// 有効な透過背景 PNG（周囲アルファ=0、中央にキャラクター立ち絵シルエット＋顔・衣装配色）を生成する。
#[derive(Debug, Clone)]
pub struct SyntheticTachieClient {
    config: GenerationConfig,
    simulated_delay: Duration,
}

impl SyntheticTachieClient {
    /// 設定と任意遅延（非同期プレースホルダー遷移の検証用）で初期化する。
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

        // 個体 ID ＋ テーマから安定したアクセントカラーを導出
        let hash = person_id
            .bytes()
            .chain(theme_key.bytes())
            .fold(0x811c_9dc5_u32, |acc, b| {
                acc.wrapping_mul(0x0100_0193) ^ u32::from(b)
            });
        let outfit_r = 90 + ((hash & 0xFF) as u8 / 2);
        let outfit_g = 90 + (((hash >> 8) & 0xFF) as u8 / 2);
        let outfit_b = 110 + (((hash >> 16) & 0xFF) as u8 / 2);

        // デフォルメ頭部（楕円）
        let cx = 32.0_f32;
        let head_cy = 26.0_f32;
        for y in 6..46_u32 {
            for x in 12..52_u32 {
                let dx = (x as f32 - cx) / 17.0;
                let dy = (y as f32 - head_cy) / 18.0;
                if dx * dx + dy * dy <= 1.0 {
                    // 肌色＋簡易陰影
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

        // テーマ服装ボディ（マント・チュニック風台形）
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
    fn build_request_json_matches_nano_banana_spec() {
        let cfg = GenerationConfig {
            include_body_crop: true,
            ..GenerationConfig::default()
        };
        let input = GenerationInput {
            person_id: PersonId::new("p-1"),
            face_crop_jpeg: vec![0xFF, 0xD8, 0xFF, 0xE0],
            body_crop_jpeg: Some(vec![0xFF, 0xD8, 0xFF, 0xE1]),
        };
        let req = NanoBananaRequest::from_input(&cfg, &input).unwrap();
        let body = NanoBananaClient::build_request_json(&req);

        assert_eq!(body["model"], "gemini-nano-banana-3");
        assert_eq!(body["thinking_level"], "minimal");
        assert_eq!(body["response_format"]["background"], "transparent");
        assert_eq!(body["response_format"]["mime_type"], "image/png");
        assert_eq!(body["response_format"]["image_size"], "2K");
        // text + face_crop + body_crop = 3 inputs
        assert_eq!(body["input"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn parse_response_bytes_handles_raw_png_and_json_formats() {
        let png = SyntheticTachieClient::render_synthetic_png("p-1", "isekai-fantasy").unwrap();

        // 1. 直接 PNG バイナリ
        let parsed_raw = NanoBananaClient::parse_response_bytes(Some("image/png"), &png).unwrap();
        let img = decode_and_validate_png(&parsed_raw).unwrap();
        assert_eq!(img.pixel(0, 0), Some([0, 0, 0, 0])); // 四隅は透過

        // 2. Interactions API JSON
        let b64 = BASE64_STANDARD.encode(&png);
        let interactions_json =
            serde_json::to_vec(&json!({ "outputs": [{ "type": "image", "data": b64 }] })).unwrap();
        let parsed_inter =
            NanoBananaClient::parse_response_bytes(Some("application/json"), &interactions_json)
                .unwrap();
        assert_eq!(parsed_inter, png);

        // 3. generateContent API JSON
        let gc_json = serde_json::to_vec(&json!({
            "candidates": [{
                "content": { "parts": [{ "inlineData": { "mimeType": "image/png", "data": b64 } }] }
            }]
        }))
        .unwrap();
        let parsed_gc =
            NanoBananaClient::parse_response_bytes(Some("application/json"), &gc_json).unwrap();
        assert_eq!(parsed_gc, png);
    }
}
