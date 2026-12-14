//! `asciikai-gen` — Nano Banana 3（Gemini API）直接呼び出し、透過 PNG 検証、非同期生成ワーカー。
//!
//! ComfyUI は使用せず（ADR-0002）、`reqwest` + `tokio` で Gemini API を直接呼び出す。

pub mod client;
pub mod worker;

use asciikai_core::traits::{GeneratedTachie, GenerationInput, TachieGenerator};
use asciikai_core::{CoreError, GenerationConfig, Result, ThinkingLevel};

pub use client::{
    AsyncTachieClient, DEFAULT_GEMINI_API_BASE_URL, NanoBananaClient, SyntheticTachieClient,
    decode_and_validate_png,
};
pub use worker::{GenerationManager, SubmitStatus, TachieState};

/// PNG ファイルの先頭 8 バイトシグネチャ。
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// テーマ設定から立ち絵生成用の最終プロンプト文字列を組み立てる。
pub fn build_tachie_prompt(config: &GenerationConfig) -> String {
    format!(
        "{}, {}, {}",
        config.base_style.trim(),
        config.theme.outfit_prompt.trim(),
        config.background_directive.trim()
    )
}

/// Nano Banana 3 直接 API 呼び出しの論理リクエスト表現（設計書 5.1〜5.2 準拠）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NanoBananaRequest {
    /// モデル名（デフォルト: `gemini-nano-banana-3`）。
    pub model: String,
    /// 合成済みプロンプト。
    pub prompt: String,
    /// 出力解像度（例: `"2K"`）。
    pub image_size: String,
    /// 推論レベル（`minimal` / `medium` / `high`）。
    pub thinking_level: ThinkingLevel,
    /// 透過背景フラグ（Nano Banana 3 では常に `true`）。
    pub transparent_background: bool,
    /// 顔クロップ JPEG バイト列（必須）。
    pub face_crop_jpeg: Vec<u8>,
    /// 全身クロップ JPEG バイト列（任意）。
    pub body_crop_jpeg: Option<Vec<u8>>,
}

impl NanoBananaRequest {
    /// 設定と入力クロップからリクエストを構築する。顔クロップが空の場合はエラーを返す。
    pub fn from_input(config: &GenerationConfig, input: &GenerationInput) -> Result<Self> {
        if input.face_crop_jpeg.is_empty() {
            return Err(CoreError::InvalidInput(
                "face_crop_jpeg must not be empty".to_string(),
            ));
        }

        Ok(Self {
            model: config.model.clone(),
            prompt: build_tachie_prompt(config),
            image_size: config.image_size.clone(),
            thinking_level: config.thinking_level,
            transparent_background: true,
            face_crop_jpeg: input.face_crop_jpeg.clone(),
            body_crop_jpeg: if config.include_body_crop {
                input.body_crop_jpeg.clone()
            } else {
                None
            },
        })
    }
}

/// レスポンスバイト列が PNG シグネチャを持つか検証する。
pub fn has_png_signature(bytes: &[u8]) -> bool {
    bytes.len() >= PNG_SIGNATURE.len() && bytes[..PNG_SIGNATURE.len()] == PNG_SIGNATURE
}

/// API キーなしで同期テストを行うためのモック立ち絵生成器。
#[derive(Debug, Clone)]
pub struct MockTachieGenerator {
    config: GenerationConfig,
}

impl MockTachieGenerator {
    /// 指定設定でモック生成器を作成する。
    pub fn new(config: GenerationConfig) -> Self {
        Self { config }
    }
}

impl TachieGenerator for MockTachieGenerator {
    fn generate(&self, input: &GenerationInput) -> Result<GeneratedTachie> {
        let _req = NanoBananaRequest::from_input(&self.config, input)?;
        let png_bytes = SyntheticTachieClient::render_synthetic_png(
            input.person_id.as_str(),
            &self.config.theme.key,
        )?;
        Ok(GeneratedTachie {
            person_id: input.person_id.clone(),
            png_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use asciikai_core::PersonId;

    use super::*;

    #[test]
    fn prompt_contains_style_theme_and_transparent_background() {
        let cfg = GenerationConfig::default();
        let prompt = build_tachie_prompt(&cfg);
        assert!(prompt.contains("anime style"));
        assert!(prompt.contains("isekai fantasy outfit"));
        assert!(prompt.contains("transparent background"));
    }

    #[test]
    fn request_rejects_empty_face_crop() {
        let cfg = GenerationConfig::default();
        let input = GenerationInput {
            person_id: PersonId::new("p-1"),
            face_crop_jpeg: vec![],
            body_crop_jpeg: None,
        };
        assert!(NanoBananaRequest::from_input(&cfg, &input).is_err());
    }

    #[test]
    fn mock_generator_returns_valid_transparent_png() {
        let generator = MockTachieGenerator::new(GenerationConfig::default());
        let input = GenerationInput {
            person_id: PersonId::new("p-1"),
            face_crop_jpeg: vec![0xFF, 0xD8, 0xFF],
            body_crop_jpeg: None,
        };
        let out = generator.generate(&input).unwrap();
        assert_eq!(out.person_id.as_str(), "p-1");
        assert!(has_png_signature(&out.png_bytes));
        assert!(decode_and_validate_png(&out.png_bytes).is_ok());
    }
}
