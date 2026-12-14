//! パイプライン全体で共有されるドメイン型定義。

use serde::{Deserialize, Serialize};

use crate::error::{CoreError, Result};

/// 永続的な個体識別子（Redis キー `asciikai:person:{id}` の `{id}`）。
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PersonId(pub String);

impl PersonId {
    /// 新しい `PersonId` を生成する。
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// 文字列表現を参照する。
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// 短期トラッカー（ByteTrack 等）が割り当てる一時トラック ID。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TrackId(pub u64);

/// 短期トラックのライフサイクル状態。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrackState {
    /// 現フレームで検出と一致し、正常に追跡中。
    Tracked,
    /// 一時的に検出欠損中（`max_lost_frames` 以内なら復帰可能）。
    Lost,
    /// 追跡終了済み。
    Removed,
}

/// 正規化座標 (`0.0..=1.0`) で表現されたバウンディングボックス。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    /// 左上 X 座標（正規化）。
    pub x: f32,
    /// 左上 Y 座標（正規化）。
    pub y: f32,
    /// 幅（正規化）。
    pub width: f32,
    /// 高さ（正規化）。
    pub height: f32,
}

impl BoundingBox {
    /// バウンディングボックスを作成する。
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// 面積（手前優先ソートの基準）。
    pub fn area(&self) -> f32 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    /// 中心座標 `(cx, cy)` を返す。
    pub fn center(&self) -> (f32, f32) {
        (self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    /// アスペクト比（`width / height`）。高さが 0 以下の場合は 0.0。
    pub fn aspect_ratio(&self) -> f32 {
        if self.height > f32::EPSILON {
            self.width / self.height
        } else {
            0.0
        }
    }

    /// `[0.0, 1.0]` 範囲へクランプしたバウンディングボックスを返す。
    pub fn clamped(&self) -> Self {
        let x1 = self.x.clamp(0.0, 1.0);
        let y1 = self.y.clamp(0.0, 1.0);
        let x2 = (self.x + self.width).clamp(x1, 1.0);
        let y2 = (self.y + self.height).clamp(y1, 1.0);
        Self {
            x: x1,
            y: y1,
            width: x2 - x1,
            height: y2 - y1,
        }
    }

    /// 2 つのバウンディングボックス間の IoU (Intersection over Union) を算出する。
    pub fn iou(&self, other: &Self) -> f32 {
        let x1 = self.x.max(other.x);
        let y1 = self.y.max(other.y);
        let x2 = (self.x + self.width).min(other.x + other.width);
        let y2 = (self.y + self.height).min(other.y + other.height);

        let inter_w = (x2 - x1).max(0.0);
        let inter_h = (y2 - y1).max(0.0);
        let inter_area = inter_w * inter_h;
        let union_area = self.area() + other.area() - inter_area;

        if union_area > f32::EPSILON {
            inter_area / union_area
        } else {
            0.0
        }
    }
}

/// COCO 17 点 2D 骨格キーポイントの総数。
pub const COCO_KEYPOINT_COUNT: usize = 17;

/// COCO 17 点キーポイントのインデックス定数。
pub mod kp {
    /// 鼻。
    pub const NOSE: usize = 0;
    /// 左目（被写体基準）。
    pub const LEFT_EYE: usize = 1;
    /// 右目（被写体基準）。
    pub const RIGHT_EYE: usize = 2;
    /// 左耳。
    pub const LEFT_EAR: usize = 3;
    /// 右耳。
    pub const RIGHT_EAR: usize = 4;
    /// 左肩。
    pub const LEFT_SHOULDER: usize = 5;
    /// 右肩。
    pub const RIGHT_SHOULDER: usize = 6;
    /// 左肘。
    pub const LEFT_ELBOW: usize = 7;
    /// 右肘。
    pub const RIGHT_ELBOW: usize = 8;
    /// 左手首。
    pub const LEFT_WRIST: usize = 9;
    /// 右手首。
    pub const RIGHT_WRIST: usize = 10;
    /// 左腰。
    pub const LEFT_HIP: usize = 11;
    /// 右腰。
    pub const RIGHT_HIP: usize = 12;
    /// 左膝。
    pub const LEFT_KNEE: usize = 13;
    /// 右膝。
    pub const RIGHT_KNEE: usize = 14;
    /// 左足首。
    pub const LEFT_ANKLE: usize = 15;
    /// 右足首。
    pub const RIGHT_ANKLE: usize = 16;
}

/// 正規化座標 (`0.0..=1.0`) における 1 点の 2D 骨格キーポイント。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Keypoint2D {
    /// X 座標（正規化）。
    pub x: f32,
    /// Y 座標（正規化）。
    pub y: f32,
    /// 検出信頼度 (`0.0..=1.0`)。
    pub confidence: f32,
}

impl Keypoint2D {
    /// 新しいキーポイントを作成する。
    pub const fn new(x: f32, y: f32, confidence: f32) -> Self {
        Self { x, y, confidence }
    }
}

/// COCO 17 点の 2D 人物骨格。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PersonPose {
    /// COCO 順（`kp::NOSE..=kp::RIGHT_ANKLE`）の 17 キーポイント。
    pub keypoints: [Keypoint2D; COCO_KEYPOINT_COUNT],
}

impl PersonPose {
    /// アニメ立ち絵（正面 A-pose・透過余白トリミング後のローカル `[0..1]` 座標系）の標準基準骨格を返す。
    pub const fn default_a_pose_local() -> Self {
        Self {
            keypoints: [
                Keypoint2D::new(0.50, 0.22, 1.0), // 0: NOSE
                Keypoint2D::new(0.56, 0.18, 1.0), // 1: LEFT_EYE
                Keypoint2D::new(0.44, 0.18, 1.0), // 2: RIGHT_EYE
                Keypoint2D::new(0.64, 0.20, 1.0), // 3: LEFT_EAR
                Keypoint2D::new(0.36, 0.20, 1.0), // 4: RIGHT_EAR
                Keypoint2D::new(0.64, 0.37, 1.0), // 5: LEFT_SHOULDER
                Keypoint2D::new(0.36, 0.37, 1.0), // 6: RIGHT_SHOULDER
                Keypoint2D::new(0.76, 0.49, 1.0), // 7: LEFT_ELBOW
                Keypoint2D::new(0.24, 0.49, 1.0), // 8: RIGHT_ELBOW
                Keypoint2D::new(0.84, 0.60, 1.0), // 9: LEFT_WRIST
                Keypoint2D::new(0.16, 0.60, 1.0), // 10: RIGHT_WRIST
                Keypoint2D::new(0.58, 0.62, 1.0), // 11: LEFT_HIP
                Keypoint2D::new(0.42, 0.62, 1.0), // 12: RIGHT_HIP
                Keypoint2D::new(0.60, 0.78, 1.0), // 13: LEFT_KNEE
                Keypoint2D::new(0.40, 0.78, 1.0), // 14: RIGHT_KNEE
                Keypoint2D::new(0.62, 0.94, 1.0), // 15: LEFT_ANKLE
                Keypoint2D::new(0.38, 0.94, 1.0), // 16: RIGHT_ANKLE
            ],
        }
    }

    /// 指定キーポイントが `min_conf` 以上なら `(x, y)` を返す。
    pub fn get(&self, idx: usize, min_conf: f32) -> Option<(f32, f32)> {
        let k = self.keypoints.get(idx)?;
        if k.confidence >= min_conf {
            Some((k.x, k.y))
        } else {
            None
        }
    }

    /// 2 点が共に `min_conf` 以上なら中点 `(mx, my)` を返す。
    pub fn midpoint(&self, a: usize, b: usize, min_conf: f32) -> Option<(f32, f32)> {
        let (ax, ay) = self.get(a, min_conf)?;
        let (bx, by) = self.get(b, min_conf)?;
        Some(((ax + bx) * 0.5, (ay + by) * 0.5))
    }
}

/// 人物検出器（YOLO 等）の 1 件の検出結果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    /// 検出された人物の正規化バウンディングボックス。
    pub bbox: BoundingBox,
    /// 検出信頼度 (`0.0..=1.0`)。
    pub confidence: f32,
    /// YOLO-pose 使用時に同時抽出された 2D 骨格（検出専用モデル時は `None`）。
    #[serde(default)]
    pub pose: Option<PersonPose>,
}

/// 短期トラッカーが維持する追跡中の人物状態。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Track {
    /// 短期トラック ID。
    pub track_id: TrackId,
    /// 紐付け済みの永続個体 ID（未確定の場合は `None`）。
    pub person_id: Option<PersonId>,
    /// 最新のバウンディングボックス。
    pub bbox: BoundingBox,
    /// 最新の検出信頼度。
    pub confidence: f32,
    /// 安定して連続検出されたフレーム数。
    pub stable_frames: u32,
    /// 最新の 2D 骨格（YOLO-pose 使用時）。
    #[serde(default)]
    pub pose: Option<PersonPose>,
}

/// L2 正規化を前提とした特徴ベクトル（顔 embedding / 軽量 body embedding）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Embedding(pub Vec<f32>);

impl Embedding {
    /// 次元数を返す。
    pub fn dim(&self) -> usize {
        self.0.len()
    }

    /// L2 正規化した新しいベクトルを返す（ゼロベクトルの場合はそのまま）。
    pub fn normalized(&self) -> Self {
        let norm_sq: f32 = self.0.iter().map(|v| v * v).sum();
        let norm = norm_sq.sqrt();
        if norm > f32::EPSILON {
            Self(self.0.iter().map(|v| v / norm).collect())
        } else {
            self.clone()
        }
    }

    /// コサイン類似度（`-1.0..=1.0`）を計算する。次元不一致またはゼロベクトル時は `0.0`。
    pub fn cosine_similarity(&self, other: &Self) -> f32 {
        if self.0.len() != other.0.len() || self.0.is_empty() {
            return 0.0;
        }
        let dot: f32 = self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum();
        let norm_a: f32 = self.0.iter().map(|v| v * v).sum::<f32>().sqrt();
        let norm_b: f32 = other.0.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm_a > f32::EPSILON && norm_b > f32::EPSILON {
            dot / (norm_a * norm_b)
        } else {
            0.0
        }
    }
}

/// Redis スキーマ（設計書 4.5）に対応する永続個体レコード。
#[derive(Debug, Clone, PartialEq)]
pub struct PersonRecord {
    /// 個体 ID。
    pub person_id: PersonId,
    /// 数フレーム平均済みの顔 embedding（主キー）。
    pub face_embedding_avg: Embedding,
    /// 軽い外観 embedding（補助、安定時のみ更新）。
    pub body_embedding: Option<Embedding>,
    /// 相対高さ（フレーム高さ比）。
    pub relative_height: f32,
    /// バウンディングボックスのアスペクト比（`width / height`）。
    pub bbox_aspect_ratio: f32,
    /// 最終検知時刻（Unix epoch ミリ秒）。
    pub last_seen_ts: i64,
    /// 最終バウンディングボックス（位置・速度フィルタ用）。
    pub last_bbox: BoundingBox,
    /// 生成済み立ち絵（透過 PNG バイト列）。生成中は `None`。
    pub tachie_png: Option<Vec<u8>>,
}

/// 生の RGBA8 画像バッファ（外部クレート非依存）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbaImage {
    /// 画像幅（ピクセル）。
    pub width: u32,
    /// 画像高さ（ピクセル）。
    pub height: u32,
    /// RGBA8 ピクセル列（長さは `width * height * 4`）。
    pub pixels: Vec<u8>,
}

impl RgbaImage {
    /// バッファ長を検証して `RgbaImage` を生成する。
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<Self> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| CoreError::InvalidImage("image dimensions overflow".to_string()))?;

        if pixels.len() != expected {
            return Err(CoreError::InvalidImage(format!(
                "expected {expected} bytes for {width}x{height} RGBA image, got {}",
                pixels.len()
            )));
        }

        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// 指定座標の RGBA ピクセルを取得する。範囲外なら `None`。
    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
        Some([
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ])
    }

    /// 正規化バウンディングボックス領域をクロップして新しい `RgbaImage` を返す。
    pub fn crop_normalized(&self, bbox: BoundingBox) -> Result<Self> {
        if self.width == 0 || self.height == 0 {
            return Err(CoreError::InvalidImage(
                "cannot crop an empty image".to_string(),
            ));
        }
        let clamped = bbox.clamped();
        let x0 = ((clamped.x * self.width as f32).floor() as u32).min(self.width - 1);
        let y0 = ((clamped.y * self.height as f32).floor() as u32).min(self.height - 1);
        let x1 = (((clamped.x + clamped.width) * self.width as f32).ceil() as u32)
            .clamp(x0 + 1, self.width);
        let y1 = (((clamped.y + clamped.height) * self.height as f32).ceil() as u32)
            .clamp(y0 + 1, self.height);

        let out_w = x1 - x0;
        let out_h = y1 - y0;
        let mut out = Vec::with_capacity((out_w as usize) * (out_h as usize) * 4);

        for y in y0..y1 {
            let row_start = ((y as usize) * (self.width as usize) + (x0 as usize)) * 4;
            let row_end = row_start + (out_w as usize) * 4;
            out.extend_from_slice(&self.pixels[row_start..row_end]);
        }

        Self::new(out_w, out_h, out)
    }
}

/// タイムスタンプと連番が付与された 1 フレーム。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    /// フレーム連番（0 始まり）。
    pub index: u64,
    /// 取得時刻（Unix epoch ミリ秒）。
    pub timestamp_ms: i64,
    /// RGBA8 画像データ。
    pub image: RgbaImage,
}

/// イベントタイトル領域を表す矩形マスク（ASCII グリッド座標）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TitleMask {
    /// 左上列インデックス。
    pub x: usize,
    /// 左上行インデックス。
    pub y: usize,
    /// マスク幅（セル数）。
    pub width: usize,
    /// マスク高さ（セル数）。
    pub height: usize,
}

impl TitleMask {
    /// 指定セル `(col, row)` がタイトル領域内に含まれるかを返す。
    pub const fn contains(&self, col: usize, row: usize) -> bool {
        col >= self.x && col < self.x + self.width && row >= self.y && row < self.y + self.height
    }
}

/// ASCII 描画グリッドの 1 セル。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsciiCell {
    /// 表示する文字。
    pub ch: char,
    /// 前景色 RGB。
    pub color: [u8; 3],
}

impl AsciiCell {
    /// 空白セル（背景・タイトル回避用）。
    pub const BLANK: Self = Self {
        ch: ' ',
        color: [0, 0, 0],
    };
}

/// 1 フレーム分の ASCII 描画グリッド。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsciiGrid {
    /// 横方向セル数。
    pub width: usize,
    /// 縦方向セル数。
    pub height: usize,
    /// 行優先のセル配列（長さ `width * height`）。
    pub cells: Vec<AsciiCell>,
}

impl AsciiGrid {
    /// すべて空白で初期化されたグリッドを作成する。
    pub fn blank(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            cells: vec![AsciiCell::BLANK; width * height],
        }
    }

    /// 指定座標 `(col, row)` のセルを参照する。
    pub fn get(&self, col: usize, row: usize) -> Option<AsciiCell> {
        if col < self.width && row < self.height {
            Some(self.cells[row * self.width + col])
        } else {
            None
        }
    }

    /// 指定座標 `(col, row)` のセルを更新する。
    pub fn set(&mut self, col: usize, row: usize, cell: AsciiCell) {
        if col < self.width && row < self.height {
            self.cells[row * self.width + col] = cell;
        }
    }
}

/// 前フレームから変化した 1 セル分の差分情報。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CellDiff {
    /// 列インデックス。
    pub col: usize,
    /// 行インデックス。
    pub row: usize,
    /// 新しいセル内容。
    pub cell: AsciiCell,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bbox_area_and_iou() {
        let a = BoundingBox::new(0.0, 0.0, 0.5, 0.5);
        let b = BoundingBox::new(0.25, 0.25, 0.5, 0.5);
        assert!((a.area() - 0.25).abs() < 1e-6);
        assert!((a.iou(&b) - (0.0625 / 0.4375)).abs() < 1e-6);
    }

    #[test]
    fn embedding_cosine_similarity() {
        let a = Embedding(vec![1.0, 0.0, 0.0]);
        let b = Embedding(vec![1.0, 0.0, 0.0]);
        let c = Embedding(vec![0.0, 1.0, 0.0]);
        assert!((a.cosine_similarity(&b) - 1.0).abs() < 1e-6);
        assert!(a.cosine_similarity(&c).abs() < 1e-6);
    }

    #[test]
    fn title_mask_contains_bounds() {
        let mask = TitleMask {
            x: 10,
            y: 2,
            width: 20,
            height: 4,
        };
        assert!(mask.contains(10, 2));
        assert!(mask.contains(29, 5));
        assert!(!mask.contains(30, 2));
        assert!(!mask.contains(10, 6));
    }

    #[test]
    fn rgba_crop_normalized_extracts_subregion() {
        let mut pixels = Vec::new();
        for y in 0..4_u8 {
            for x in 0..4_u8 {
                pixels.extend_from_slice(&[x * 50, y * 50, 100, 255]);
            }
        }
        let img = RgbaImage::new(4, 4, pixels).unwrap();
        let crop = img
            .crop_normalized(BoundingBox::new(0.5, 0.5, 0.5, 0.5))
            .unwrap();
        assert_eq!(crop.width, 2);
        assert_eq!(crop.height, 2);
        assert_eq!(crop.pixel(0, 0), Some([100, 100, 100, 255]));
    }
}
