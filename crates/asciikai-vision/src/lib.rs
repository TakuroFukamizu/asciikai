//! `asciikai-vision` — カメラ取得・YOLO ONNX 人物検出・ByteTrack 短期追跡・ReID 特徴処理。

pub mod camera;
pub mod detector;
pub mod face;
pub mod pose_filter;
pub mod reid;
pub mod tracker;

use std::collections::VecDeque;

use asciikai_core::{BoundingBox, Detection, Embedding, ReIdConfig};

pub use camera::{ImageSequenceFrameSource, SyntheticActor, SyntheticFrameSource};
pub use detector::{
    COCO_PERSON_CLASS_ID, DEFAULT_YOLO_INPUT_SIZE, LetterboxInfo, ScriptedDetector,
    SyntheticColorDetector, YOLO_POSE_CHANNELS, YoloOnnxDetector, apply_nms,
    decode_yolo_person_detections, extract_sprite_rest_pose, preprocess_yolo_letterbox,
};
pub use face::{
    ALIGNED_FACE_SIZE, ARCFACE_REF_LANDMARKS_112, DeterministicFeatureExtractor, FaceLandmarks,
    OnnxFeatureExtractor, SimilarityTransform2D, align_face_112, encode_rgba_to_jpeg,
    estimate_face_from_person_bbox, estimate_similarity_transform,
};
pub use pose_filter::PoseSmoother;
pub use reid::{ReIdCoordinator, ReIdEvent, StabilityGate};
pub use tracker::{ByteTracker, solve_linear_assignment};

/// 検出結果を信頼度でフィルタし、手前優先（バウンディングボックス面積が大きい順）で最大 `max_persons` 人まで抽出する。
pub fn select_foreground_persons(
    detections: &[Detection],
    min_confidence: f32,
    max_persons: usize,
) -> Vec<Detection> {
    let mut filtered: Vec<Detection> = detections
        .iter()
        .filter(|d| d.confidence >= min_confidence)
        .cloned()
        .collect();

    filtered.sort_by(|a, b| {
        b.bbox
            .area()
            .total_cmp(&a.bbox.area())
            .then_with(|| b.confidence.total_cmp(&a.confidence))
    });
    filtered.truncate(max_persons);
    filtered
}

/// 位置・速度フィルタ: 前回検知位置と経過時間から、物理的に妥当な移動範囲内か判定する。
///
/// 「遠くにワープした人」を計算コストほぼゼロで ReID 候補から除外するために使用する。
pub fn is_within_velocity_gate(
    prev: BoundingBox,
    curr: BoundingBox,
    elapsed_ms: i64,
    max_velocity_per_sec: f32,
    max_gap_secs: i64,
) -> bool {
    if elapsed_ms < 0 {
        return false;
    }
    let elapsed_secs = elapsed_ms as f32 / 1000.0;
    if elapsed_secs > max_gap_secs as f32 {
        return false;
    }

    let (px, py) = prev.center();
    let (cx, cy) = curr.center();
    let dist = ((cx - px).powi(2) + (cy - py).powi(2)).sqrt();

    // 同一フレーム〜極短時間での微小ジッターを許容する最小半径
    let min_jitter_radius = 0.15_f32;
    let allowed_dist = (elapsed_secs * max_velocity_per_sec).max(min_jitter_radius);
    dist <= allowed_dist
}

/// マルチフレーム平均化による顔 embedding アキュムレータ。
///
/// 安定フレームのみを選択的に投入することで、単発ノイズや表情変化の影響を抑える。
#[derive(Debug, Clone)]
pub struct EmbeddingAverager {
    window_size: usize,
    samples: VecDeque<Embedding>,
}

impl EmbeddingAverager {
    /// 指定ウィンドウサイズでアキュムレータを作成する（最小 1）。
    pub fn new(window_size: usize) -> Self {
        let cap = window_size.max(1);
        Self {
            window_size: cap,
            samples: VecDeque::with_capacity(cap),
        }
    }

    /// 安定フレームの embedding を追加する（内部で L2 正規化）。
    /// 次元が既存サンプルと不一致の場合は無視する。
    pub fn push(&mut self, embedding: Embedding) {
        if embedding.0.is_empty() {
            return;
        }
        if let Some(first) = self.samples.front()
            && first.dim() != embedding.dim()
        {
            return;
        }
        if self.samples.len() == self.window_size {
            self.samples.pop_front();
        }
        self.samples.push_back(embedding.normalized());
    }

    /// 保持しているサンプル数を返す。
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// サンプルが空かどうかを返す。
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// 保持している全サンプルを要素平均し、L2 正規化した代表 embedding を返す。
    pub fn average(&self) -> Option<Embedding> {
        let first = self.samples.front()?;
        let dim = first.dim();
        let mut sum = vec![0.0_f32; dim];

        for emb in &self.samples {
            for (acc, v) in sum.iter_mut().zip(&emb.0) {
                *acc += *v;
            }
        }
        let count = self.samples.len() as f32;
        for acc in &mut sum {
            *acc /= count;
        }

        Some(Embedding(sum).normalized())
    }
}

/// ReID 照合に用いる 1 個体分の複合特徴セット。
#[derive(Debug, Clone, Copy)]
pub struct ReIdFeatures<'a> {
    /// マルチフレーム平均済みの顔 embedding（主キー）。
    pub face: &'a Embedding,
    /// 軽量 body embedding（補助・任意）。
    pub body: Option<&'a Embedding>,
    /// フレーム高さに対する相対高さ。
    pub relative_height: f32,
    /// バウンディングボックスのアスペクト比 (`width / height`)。
    pub aspect_ratio: f32,
}

/// 顔 embedding（主キー）＋ 任意 body embedding ＋ 相対高さ・アスペクト比から複合 ReID スコアを算出する。
pub fn composite_reid_score(
    query: &ReIdFeatures<'_>,
    candidate: &ReIdFeatures<'_>,
    cfg: &ReIdConfig,
) -> f32 {
    let face_sim = query.face.cosine_similarity(candidate.face).clamp(0.0, 1.0);

    let height_diff = (query.relative_height - candidate.relative_height).abs();
    let aspect_diff = (query.aspect_ratio - candidate.aspect_ratio).abs();
    let geom_sim = (1.0 - (height_diff + aspect_diff * 0.5)).clamp(0.0, 1.0);

    match (query.body, candidate.body) {
        (Some(qb), Some(cb)) if cfg.weight_body > 0.0 => {
            let body_sim = qb.cosine_similarity(cb).clamp(0.0, 1.0);
            let total_w =
                (cfg.weight_face + cfg.weight_body + cfg.weight_geometry).max(f32::EPSILON);
            (cfg.weight_face * face_sim
                + cfg.weight_body * body_sim
                + cfg.weight_geometry * geom_sim)
                / total_w
        }
        _ => {
            let total_w = (cfg.weight_face + cfg.weight_geometry).max(f32::EPSILON);
            (cfg.weight_face * face_sim + cfg.weight_geometry * geom_sim) / total_w
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreground_selection_sorts_by_area_and_caps_to_four() {
        let detections = vec![
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 0.1, 0.1),
                confidence: 0.9,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 0.5, 0.5),
                confidence: 0.8,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 0.4, 0.4),
                confidence: 0.85,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 0.3, 0.3),
                confidence: 0.95,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 0.2, 0.2),
                confidence: 0.7,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.0, 0.0, 0.8, 0.8),
                confidence: 0.2,
                pose: None,
            },
        ];

        let selected = select_foreground_persons(&detections, 0.5, 4);
        assert_eq!(selected.len(), 4);
        assert!((selected[0].bbox.area() - 0.25).abs() < 1e-6);
        assert!((selected[1].bbox.area() - 0.16).abs() < 1e-6);
        assert!((selected[2].bbox.area() - 0.09).abs() < 1e-6);
        assert!((selected[3].bbox.area() - 0.04).abs() < 1e-6);
    }

    #[test]
    fn velocity_gate_rejects_teleport_and_expired_gap() {
        let prev = BoundingBox::new(0.1, 0.1, 0.2, 0.4);
        let nearby = BoundingBox::new(0.15, 0.12, 0.2, 0.4);
        let far = BoundingBox::new(0.75, 0.6, 0.2, 0.4);

        assert!(is_within_velocity_gate(prev, nearby, 100, 1.5, 600));
        assert!(!is_within_velocity_gate(prev, far, 100, 1.5, 600));
        assert!(!is_within_velocity_gate(prev, nearby, 601_000, 1.5, 600));
    }

    #[test]
    fn embedding_averager_normalizes_window() {
        let mut avg = EmbeddingAverager::new(2);
        avg.push(Embedding(vec![1.0, 0.0]));
        avg.push(Embedding(vec![0.0, 1.0]));
        let mean = avg.average().unwrap();
        let expected = std::f32::consts::FRAC_1_SQRT_2;
        assert!((mean.0[0] - expected).abs() < 1e-5);
        assert!((mean.0[1] - expected).abs() < 1e-5);

        avg.push(Embedding(vec![0.0, 1.0]));
        let mean2 = avg.average().unwrap();
        assert!(mean2.0[0].abs() < 1e-5);
        assert!((mean2.0[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn composite_reid_score_prefers_matching_person() {
        let cfg = ReIdConfig::default();
        let face_a = Embedding(vec![1.0, 0.0, 0.0]);
        let face_b = Embedding(vec![0.0, 1.0, 0.0]);
        let bbox = BoundingBox::new(0.2, 0.1, 0.2, 0.6);

        let feat_a = ReIdFeatures {
            face: &face_a,
            body: None,
            relative_height: bbox.height,
            aspect_ratio: bbox.aspect_ratio(),
        };
        let feat_b = ReIdFeatures {
            face: &face_b,
            body: None,
            relative_height: bbox.height,
            aspect_ratio: bbox.aspect_ratio(),
        };

        let same = composite_reid_score(&feat_a, &feat_a, &cfg);
        let diff = composite_reid_score(&feat_a, &feat_b, &cfg);
        assert!(same >= cfg.match_threshold);
        assert!(diff < cfg.match_threshold);
    }
}
