//! サブシステム間の抽象境界（trait 定義）。
//!
//! I/O や外部モデル推論を trait で分離することで、カメラ・Redis・Gemini API なしでも
//! 単体テストと AI 駆動開発を高速に回せる設計とする。

use crate::error::Result;
use crate::types::{
    AsciiGrid, BoundingBox, Detection, Embedding, PersonId, PersonPose, PersonRecord, RgbaImage,
    Track,
};

/// カメラや録画ファイル等からフレームを取得するソース境界。
pub trait FrameSource {
    /// 次のフレームを RGBA8 画像として取得する。
    fn next_frame(&mut self) -> Result<RgbaImage>;
}

/// 画像フレームから人物を検出する推論境界（YOLO ONNX 等）。
pub trait PersonDetector {
    /// 人物バウンディングボックス一覧を返す。
    fn detect(&mut self, frame: &RgbaImage) -> Result<Vec<Detection>>;
}

/// 検出結果をフレーム間で連続追跡するトラッカー境界（ByteTrack 相当）。
pub trait Tracker {
    /// 現フレームの検出結果からトラック一覧を更新して返す。
    fn update(&mut self, detections: &[Detection]) -> Vec<Track>;
}

/// 顔アライメント・特徴量抽出境界（InsightFace / 軽量 OSNet 等）。
pub trait FeatureExtractor {
    /// 顔クロップから正規化済み顔 embedding を抽出する。
    fn extract_face_embedding(&mut self, face_crop: &RgbaImage) -> Result<Embedding>;

    /// 任意の全身クロップから軽量 body embedding を抽出する（未有効時は `Ok(None)`）。
    fn extract_body_embedding(&mut self, _body_crop: &RgbaImage) -> Result<Option<Embedding>> {
        Ok(None)
    }
}

/// 個体状態および立ち絵キャッシュの永続ストア境界（Redis / テスト用 InMemory）。
pub trait PersonStore {
    /// 個体レコードを保存または更新する。
    fn upsert_person(&mut self, record: PersonRecord) -> Result<()>;

    /// 個体 ID からレコードを取得する。
    fn get_person(&self, id: &PersonId) -> Result<Option<PersonRecord>>;

    /// 位置・経過時間フィルタで絞り込んだ近傍候補のみを取得する（全件総当たり禁止）。
    fn find_nearby_candidates(
        &self,
        bbox: BoundingBox,
        now_ts_ms: i64,
        max_velocity_per_sec: f32,
        max_gap_secs: i64,
        limit: usize,
    ) -> Result<Vec<PersonRecord>>;

    /// 指定個体の生成済み立ち絵（透過 PNG）を保存する。
    fn save_tachie(&mut self, id: &PersonId, png_bytes: Vec<u8>) -> Result<()>;
}

/// 立ち絵生成リクエスト入力。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerationInput {
    /// 対象個体 ID。
    pub person_id: PersonId,
    /// 顔クロップ JPEG バイト列（必須）。
    pub face_crop_jpeg: Vec<u8>,
    /// 全身クロップ JPEG バイト列（任意）。
    pub body_crop_jpeg: Option<Vec<u8>>,
}

/// 立ち絵生成出力（透過 PNG）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedTachie {
    /// 対象個体 ID。
    pub person_id: PersonId,
    /// 透過背景 PNG バイト列。
    pub png_bytes: Vec<u8>,
}

/// 立ち絵生成境界（Nano Banana 3 直接呼び出し / テスト用モック）。
pub trait TachieGenerator {
    /// 新規個体に対して透過 PNG 立ち絵を生成する。
    fn generate(&self, input: &GenerationInput) -> Result<GeneratedTachie>;
}

/// レンダリング対象の 1 人物レイヤー。
#[derive(Debug, Clone, PartialEq)]
pub struct RenderLayer<'a> {
    /// 画面内の配置バウンディングボックス（面積の大きい順が手前）。
    pub bbox: BoundingBox,
    /// 透過立ち絵の RGBA 画像（生成中の場合は `None` でプレースホルダー描画）。
    pub sprite: Option<&'a RgbaImage>,
    /// ライブ人物の 2D 骨格（正規化画面座標。指定時は 2D スキニングで頭・手足を同期）。
    pub live_pose: Option<&'a PersonPose>,
    /// 立ち絵側の基準骨格（トリミング済みローカル `[0..1]` 座標。`None` なら標準 A-pose を使用）。
    pub rest_pose: Option<&'a PersonPose>,
}

/// ASCII レンダリング境界。
pub trait AsciiRenderer {
    /// 複数人物レイヤーを手前優先で合成し、タイトル領域を回避した `AsciiGrid` を生成する。
    fn render(&self, layers: &[RenderLayer<'_>]) -> AsciiGrid;
}
