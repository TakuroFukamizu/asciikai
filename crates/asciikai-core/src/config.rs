//! アプリケーション設定とテーマ服装プリセット定義。

use crate::types::TitleMask;

/// Nano Banana 3 呼び出し時の推論レベル設定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

/// 服装テーマの定義（`config/themes.toml` に対応）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThemePreset {
    /// テーマ識別キー（例: `isekai-fantasy`）。
    pub key: String,
    /// 表示名（例: `異世界ファンタジー`）。
    pub display_name: String,
    /// テーマ固有の服装プロンプト。
    pub outfit_prompt: String,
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

/// 個体識別（ReID）に関するパラメータ。
#[derive(Debug, Clone, PartialEq)]
pub struct ReIdConfig {
    /// 手前優先で検出・追跡する最大人数（設計書: 1〜4人）。
    pub max_persons: usize,
    /// 安定フレームとみなす最小連続検出フレーム数。
    pub min_stable_frames: u32,
    /// 顔 embedding のマルチフレーム平均ウィンドウサイズ。
    pub embedding_avg_window: usize,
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
            max_velocity_per_sec: 1.5,
            max_reid_gap_secs: 600,
            weight_face: 0.70,
            weight_body: 0.20,
            weight_geometry: 0.10,
            match_threshold: 0.72,
        }
    }
}

/// Nano Banana 3（Gemini API）立ち絵生成の設定。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationConfig {
    /// 呼び出すモデル名。
    pub model: String,
    /// ベーススタイルプロンプト。
    pub base_style: String,
    /// 透過背景指定プロンプト。
    pub background_directive: String,
    /// 選択中の服装テーマ。
    pub theme: ThemePreset,
    /// 出力解像度指定（例: `"2K"`）。
    pub image_size: String,
    /// `thinking_level` 指定。
    pub thinking_level: ThinkingLevel,
    /// 同時実行可能な生成リクエスト上限。
    pub max_concurrent_generations: usize,
    /// 全身クロップも補助参照画像として添付するか。
    pub include_body_crop: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            model: "gemini-nano-banana-3".to_string(),
            base_style:
                "anime style, deformed cute face, standing full body, clean silhouette, front-facing"
                    .to_string(),
            background_directive: "transparent background".to_string(),
            theme: ThemePreset::isekai_fantasy(),
            image_size: "2K".to_string(),
            thinking_level: ThinkingLevel::Minimal,
            max_concurrent_generations: 2,
            include_body_crop: false,
        }
    }
}

/// ASCII レンダリング設定。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderConfig {
    /// ASCII グリッド横幅（セル数）。
    pub grid_width: usize,
    /// ASCII グリッド縦幅（セル数）。
    pub grid_height: usize,
    /// 暗→明 の ASCII 文字ランプ。
    pub ascii_ramp: String,
    /// 不透明とみなす最小アルファ値 (`0..=255`)。
    pub alpha_threshold: u8,
    /// イベントタイトル回避用の矩形マスク一覧。
    pub title_masks: Vec<TitleMask>,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            grid_width: 160,
            grid_height: 60,
            ascii_ramp: " .:-=+*#%@".to_string(),
            alpha_threshold: 32,
            title_masks: vec![TitleMask {
                x: 45,
                y: 2,
                width: 70,
                height: 6,
            }],
        }
    }
}

/// アプリケーション全体の設定ルート。
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AppConfig {
    /// 個体識別・トラッキング設定。
    pub reid: ReIdConfig,
    /// 立ち絵生成設定。
    pub generation: GenerationConfig,
    /// ASCII 描画設定。
    pub render: RenderConfig,
}
