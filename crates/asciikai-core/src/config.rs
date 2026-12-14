//! アプリケーション設定（`config/default.toml`）とテーマ服装プリセット（`config/themes.toml`）定義。

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};
use crate::types::TitleMask;

/// カメラ入力設定（`[camera]`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    /// カメラデバイスインデックス。
    pub device_index: u32,
    /// キャプチャ解像度幅。
    pub width: u32,
    /// キャプチャ解像度高さ。
    pub height: u32,
    /// 目標フレームレート。
    pub target_fps: u32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            width: 1280,
            height: 720,
            target_fps: 30,
        }
    }
}

/// 人物・顔検出モデル設定（`[detection]`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DetectionConfig {
    /// 手前優先（バウンディングボックス面積降順）で追跡する最大人数（設計書: 1〜4人）。
    pub max_persons: usize,
    /// 最小検出信頼度。
    pub min_confidence: f32,
    /// NMS の IoU しきい値。
    pub nms_iou_threshold: f32,
    /// 人物検出 YOLO ONNX モデルパス。
    pub person_model_path: String,
    /// 顔 embedding ONNX モデルパス。
    pub face_model_path: String,
    /// 任意の軽量 body embedding ONNX モデルパス（空文字なら無効）。
    pub body_model_path: String,
}

impl Default for DetectionConfig {
    fn default() -> Self {
        Self {
            max_persons: 4,
            min_confidence: 0.50,
            nms_iou_threshold: 0.45,
            person_model_path: "models/yolo_person.onnx".to_string(),
            face_model_path: "models/face_embedding.onnx".to_string(),
            body_model_path: String::new(),
        }
    }
}

/// ByteTrack 短期追跡設定（`[tracking]`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackingConfig {
    /// 第 1 段マッチングに用いる高信頼度しきい値。
    pub high_score_threshold: f32,
    /// 第 2 段マッチング（一時遮蔽回復）に用いる低信頼度下限。
    pub low_score_threshold: f32,
    /// IoU マッチングしきい値。
    pub match_iou_threshold: f32,
    /// 検出欠損後にトラックを保持する最大フレーム数。
    pub max_lost_frames: u32,
}

impl Default for TrackingConfig {
    fn default() -> Self {
        Self {
            high_score_threshold: 0.45,
            low_score_threshold: 0.15,
            match_iou_threshold: 0.25,
            max_lost_frames: 45,
        }
    }
}

/// Nano Banana 3 呼び出し時の推論レベル設定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ThinkingLevel {
    /// 展示リアルタイム性優先（推奨）。
    Minimal,
    /// バランス重視。
    Medium,
    /// 品質重視（レイテンシ増）。
    High,
}

impl ThinkingLevel {
    /// API ペイロード向けの文字列表現を返す。
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }
}

/// 服装テーマの定義（`config/themes.toml` の 1 エントリ）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThemePreset {
    /// テーマ識別キー（例: `isekai-fantasy`）。
    #[serde(default)]
    pub key: String,
    /// 表示名（例: `異世界ファンタジー`）。
    pub display_name: String,
    /// テーマ固有の服装プロンプト。
    pub outfit_prompt: String,
}

impl Default for ThemePreset {
    fn default() -> Self {
        Self::isekai_fantasy()
    }
}

impl ThemePreset {
    /// デフォルトの異世界ファンタジーテーマを返す。
    pub fn isekai_fantasy() -> Self {
        Self {
            key: "isekai-fantasy".to_string(),
            display_name: "異世界ファンタジー".to_string(),
            outfit_prompt:
                "isekai fantasy outfit, adventurer cloak, ornate tunic, leather belt, boots"
                    .to_string(),
        }
    }
}

/// `config/themes.toml` 全体のカタログ定義。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ThemeCatalog {
    /// ベーススタイルプロンプト。
    pub base_style: String,
    /// 透過背景指定プロンプト。
    pub background_directive: String,
    /// テーマキー -> テーマ定義のマップ。
    pub themes: BTreeMap<String, ThemePreset>,
}

impl Default for ThemeCatalog {
    fn default() -> Self {
        let mut themes = BTreeMap::new();
        let default_theme = ThemePreset::isekai_fantasy();
        themes.insert(default_theme.key.clone(), default_theme);
        Self {
            base_style:
                "anime style, deformed cute face, standing full body, symmetrical A-pose, arms slightly away from body, legs slightly apart, clean silhouette, front-facing"
                    .to_string(),
            background_directive: "transparent background".to_string(),
            themes,
        }
    }
}

impl ThemeCatalog {
    /// 指定キーのテーマを解決し、`key` フィールドを埋めて返す。
    pub fn resolve(&self, key: &str) -> Result<ThemePreset> {
        let mut preset = self
            .themes
            .get(key)
            .cloned()
            .ok_or_else(|| CoreError::InvalidInput(format!("unknown theme: {key}")))?;
        preset.key = key.to_string();
        Ok(preset)
    }
}

/// 個体識別（ReID）に関するパラメータ（`[reid]`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ReIdConfig {
    /// 手前優先で検出・追跡する最大人数（設計書: 1〜4人）。
    pub max_persons: usize,
    /// 安定フレームとみなす最小連続検出フレーム数。
    pub min_stable_frames: u32,
    /// 顔 embedding のマルチフレーム平均ウィンドウサイズ。
    pub embedding_avg_window: usize,
    /// 安定フレームとみなす最小顔サイズ（ピクセル）。
    pub min_face_px: u32,
    /// 他個体との重なり許容上限 IoU。
    pub max_overlap_iou: f32,
    /// 位置・速度フィルタの最大許容移動速度（正規化座標 / 秒）。
    pub max_velocity_per_sec: f32,
    /// 再識別の最大許容経過秒数。
    pub max_reid_gap_secs: i64,
    /// 顔 embedding 類似度の重み。
    pub weight_face: f32,
    /// 軽量 body embedding 類似度の重み。
    pub weight_body: f32,
    /// 相対高さ・アスペクト比類似度の重み。
    pub weight_geometry: f32,
    /// 同一個体とみなす総合スコアしきい値。
    pub match_threshold: f32,
}

impl Default for ReIdConfig {
    fn default() -> Self {
        Self {
            max_persons: 4,
            min_stable_frames: 5,
            embedding_avg_window: 8,
            min_face_px: 48,
            max_overlap_iou: 0.35,
            max_velocity_per_sec: 1.5,
            max_reid_gap_secs: 600,
            weight_face: 0.70,
            weight_body: 0.20,
            weight_geometry: 0.10,
            match_threshold: 0.72,
        }
    }
}

/// Redis 接続・キャッシュ設定（`[redis]`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RedisConfig {
    /// Redis 接続 URL。
    pub url: String,
    /// キープレフィックス。
    pub key_prefix: String,
    /// 接続プールサイズ。
    pub pool_size: usize,
    /// 個体レコードの TTL（秒）。
    pub person_ttl_secs: u64,
    /// 再識別時の候補取得上限（全履歴総当たり防止）。
    pub max_candidates: usize,
}

impl Default for RedisConfig {
    fn default() -> Self {
        Self {
            url: "redis://127.0.0.1:6379".to_string(),
            key_prefix: "asciikai".to_string(),
            pool_size: 8,
            person_ttl_secs: 86_400,
            max_candidates: 32,
        }
    }
}

/// Nano Banana 3（Gemini API）立ち絵生成の設定（`[generation]`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationConfig {
    /// 呼び出すモデル名。
    pub model: String,
    /// 選択中のテーマキー（`config/themes.toml` のキー）。
    #[serde(rename = "theme")]
    pub theme_key: String,
    /// ベーススタイルプロンプト。
    pub base_style: String,
    /// 透過背景指定プロンプト。
    pub background_directive: String,
    /// 解決済み服装テーマ。
    #[serde(skip)]
    pub theme: ThemePreset,
    /// 出力解像度指定（例: `"2K"`）。
    pub image_size: String,
    /// `thinking_level` 指定。
    pub thinking_level: ThinkingLevel,
    /// 同時実行可能な生成リクエスト上限。
    pub max_concurrent_generations: usize,
    /// API タイムアウト（秒）。
    pub timeout_secs: u64,
    /// 全身クロップも補助参照画像として添付するか。
    pub include_body_crop: bool,
    /// 1 セッションあたりの最大生成回数上限（コスト安全弁、0 は無制限）。
    pub max_generations_per_session: usize,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        let theme = ThemePreset::isekai_fantasy();
        Self {
            model: "gemini-nano-banana-3".to_string(),
            theme_key: theme.key.clone(),
            base_style:
                "anime style, deformed cute face, standing full body, symmetrical A-pose, arms slightly away from body, legs slightly apart, clean silhouette, front-facing"
                    .to_string(),
            background_directive: "transparent background".to_string(),
            theme,
            image_size: "2K".to_string(),
            thinking_level: ThinkingLevel::Minimal,
            max_concurrent_generations: 2,
            timeout_secs: 30,
            include_body_crop: false,
            max_generations_per_session: 200,
        }
    }
}

impl GenerationConfig {
    /// `ThemeCatalog` を使って `theme_key` の服装テーマとベーススタイルを適用する。
    pub fn apply_catalog(&mut self, catalog: &ThemeCatalog) -> Result<()> {
        self.base_style = catalog.base_style.clone();
        self.background_directive = catalog.background_directive.clone();
        self.theme = catalog.resolve(&self.theme_key)?;
        Ok(())
    }
}

/// ASCII 描画カラーモード。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorMode {
    /// 元画像の RGB 色をそのまま保持。
    Rgb,
    /// モノクロ（輝度グレースケール）。
    Monochrome,
    /// テーマカラー着色（シアン・ネオン調）。
    ThemeTint,
}

/// ASCII レンダリング設定（`[render]`）。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderConfig {
    /// ASCII グリッド横幅（セル数）。
    pub grid_width: usize,
    /// ASCII グリッド縦幅（セル数）。
    pub grid_height: usize,
    /// 暗→明 の ASCII 文字ランプ。
    pub ascii_ramp: String,
    /// 不透明とみなす最小アルファ値 (`0..=255`)。
    pub alpha_threshold: u8,
    /// カラーモード。
    pub color_mode: ColorMode,
    /// イベントタイトル回避用の矩形マスク一覧。
    pub title_masks: Vec<TitleMask>,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            grid_width: 160,
            grid_height: 60,
            // 不透明ピクセルの暗部（黒髪・黒服・輪郭線）が空白抜けしないよう '.' から開始する
            ascii_ramp: ".:-=+*#%@".to_string(),
            alpha_threshold: 32,
            color_mode: ColorMode::Rgb,
            title_masks: vec![],
        }
    }
}

/// アプリケーション全体の設定ルート（`config/default.toml` に 1 対 1 対応）。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    /// カメラ入力設定。
    pub camera: CameraConfig,
    /// 人物・顔検出設定。
    pub detection: DetectionConfig,
    /// ByteTrack 追跡設定。
    pub tracking: TrackingConfig,
    /// 個体識別・トラッキング設定。
    pub reid: ReIdConfig,
    /// Redis 接続・キャッシュ設定。
    pub redis: RedisConfig,
    /// 立ち絵生成設定。
    pub generation: GenerationConfig,
    /// ASCII 描画設定。
    pub render: RenderConfig,
}
