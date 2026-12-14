//! YOLO ONNX 人物検出（前処理・推論・後処理・NMS・手前優先 Top-K 選択）。

use std::path::Path;

use asciikai_core::traits::PersonDetector;
use asciikai_core::{
    BoundingBox, COCO_KEYPOINT_COUNT, CoreError, Detection, DetectionConfig, Keypoint2D,
    PersonPose, Result, RgbaImage,
};
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;

use crate::select_foreground_persons;

/// YOLO 入力の標準解像度（640x640）。
pub const DEFAULT_YOLO_INPUT_SIZE: u32 = 640;

/// COCO クラス ID における `person` クラス番号。
pub const COCO_PERSON_CLASS_ID: usize = 0;

/// YOLO11n-pose / YOLOv8n-pose の出力チャンネル数 (`4 bbox + 1 conf + 17 * 3 keypoints`)。
pub const YOLO_POSE_CHANNELS: usize = 5 + COCO_KEYPOINT_COUNT * 3;

/// Letterbox リサイズ時の座標逆変換パラメータ。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LetterboxInfo {
    /// 元画像幅。
    pub orig_width: u32,
    /// 元画像高さ。
    pub orig_height: u32,
    /// モデル入力サイズ（正方形）。
    pub input_size: u32,
    /// 適用したスケール係数。
    pub scale: f32,
    /// 左パディング量（ピクセル）。
    pub pad_x: f32,
    /// 上パディング量（ピクセル）。
    pub pad_y: f32,
}

impl LetterboxInfo {
    /// モデル入力座標系（`px, py` ピクセル）を元画像の正規化座標 `(nx, ny)` へ逆変換する。
    pub fn unletterbox_point(&self, px: f32, py: f32) -> (f32, f32) {
        let nx = (((px - self.pad_x) / self.scale) / self.orig_width.max(1) as f32).clamp(0.0, 1.0);
        let ny =
            (((py - self.pad_y) / self.scale) / self.orig_height.max(1) as f32).clamp(0.0, 1.0);
        (nx, ny)
    }

    /// モデル入力座標系（`cx, cy, w, h` ピクセル）を元画像の正規化 `BoundingBox` へ逆変換する。
    pub fn unletterbox_cxcywh(&self, cx: f32, cy: f32, w: f32, h: f32) -> BoundingBox {
        let x1_in = cx - w * 0.5;
        let y1_in = cy - h * 0.5;
        let x2_in = cx + w * 0.5;
        let y2_in = cy + h * 0.5;

        let x1 = ((x1_in - self.pad_x) / self.scale) / self.orig_width.max(1) as f32;
        let y1 = ((y1_in - self.pad_y) / self.scale) / self.orig_height.max(1) as f32;
        let x2 = ((x2_in - self.pad_x) / self.scale) / self.orig_width.max(1) as f32;
        let y2 = ((y2_in - self.pad_y) / self.scale) / self.orig_height.max(1) as f32;

        BoundingBox::new(x1, y1, (x2 - x1).max(0.0), (y2 - y1).max(0.0)).clamped()
    }
}

/// RGBA 画像を YOLO 向け NCHW (`[1, 3, S, S]`, RGB `0.0..=1.0`, パディング値 `114/255`) へ前処理する。
pub fn preprocess_yolo_letterbox(
    frame: &RgbaImage,
    input_size: u32,
) -> Result<(Array4<f32>, LetterboxInfo)> {
    if frame.width == 0 || frame.height == 0 || input_size == 0 {
        return Err(CoreError::InvalidImage(
            "frame and input_size must be non-zero".to_string(),
        ));
    }

    let scale =
        (input_size as f32 / frame.width as f32).min(input_size as f32 / frame.height as f32);
    let new_w = ((frame.width as f32 * scale).round() as u32).clamp(1, input_size);
    let new_h = ((frame.height as f32 * scale).round() as u32).clamp(1, input_size);
    let pad_x = (input_size - new_w) / 2;
    let pad_y = (input_size - new_h) / 2;

    let pad_val = 114.0_f32 / 255.0_f32;
    let s = input_size as usize;
    let mut tensor = Array4::<f32>::from_elem((1, 3, s, s), pad_val);

    let inv_w = frame.width as f32 / new_w as f32;
    let inv_h = frame.height as f32 / new_h as f32;

    for dy in 0..new_h {
        let sy = ((dy as f32 + 0.5) * inv_h).floor() as u32;
        let sy = sy.min(frame.height - 1);
        let out_y = (pad_y + dy) as usize;

        for dx in 0..new_w {
            let sx = ((dx as f32 + 0.5) * inv_w).floor() as u32;
            let sx = sx.min(frame.width - 1);
            let out_x = (pad_x + dx) as usize;

            if let Some([r, g, b, _]) = frame.pixel(sx, sy) {
                tensor[[0, 0, out_y, out_x]] = f32::from(r) / 255.0;
                tensor[[0, 1, out_y, out_x]] = f32::from(g) / 255.0;
                tensor[[0, 2, out_y, out_x]] = f32::from(b) / 255.0;
            }
        }
    }

    let info = LetterboxInfo {
        orig_width: frame.width,
        orig_height: frame.height,
        input_size,
        scale,
        pad_x: pad_x as f32,
        pad_y: pad_y as f32,
    };

    Ok((tensor, info))
}

/// 信頼度降順の Greedy NMS を実行する。
pub fn apply_nms(detections: &[Detection], iou_threshold: f32) -> Vec<Detection> {
    let mut sorted: Vec<Detection> = detections.to_vec();
    sorted.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));

    let mut kept: Vec<Detection> = Vec::with_capacity(sorted.len());
    for det in sorted {
        let suppressed = kept.iter().any(|k| k.bbox.iou(&det.bbox) > iou_threshold);
        if !suppressed {
            kept.push(det);
        }
    }
    kept
}

/// YOLOv8 / YOLO11 出力テンソル（`[1, 4+C, N]` または `[1, N, 4+C]`）から人物検出結果をデコードする。
///
/// 1. クラス 0（person）のスコアが `min_confidence` 以上の候補を抽出
/// 2. Letterbox 逆変換で正規化 `BoundingBox` を復元
/// 3. Greedy NMS を適用
/// 4. バウンディングボックス面積降順で最大 `max_persons` 人（設計書: 1〜4 人）に制限
pub fn decode_yolo_person_detections(
    shape: &[usize],
    data: &[f32],
    letterbox: LetterboxInfo,
    min_confidence: f32,
    nms_iou_threshold: f32,
    max_persons: usize,
) -> Result<Vec<Detection>> {
    if shape.len() != 3 || shape[0] != 1 {
        return Err(CoreError::Vision(format!(
            "unsupported YOLO output shape: {shape:?} (expected [1, D1, D2])"
        )));
    }
    let expected_len = shape[0] * shape[1] * shape[2];
    if data.len() < expected_len {
        return Err(CoreError::Vision(format!(
            "YOLO output data too short: expected {expected_len}, got {}",
            data.len()
        )));
    }

    let d1 = shape[1];
    let d2 = shape[2];

    // YOLOv8/11 標準は [1, 4+C, N] (例: [1, 84, 8400] / [1, 56, 8400])。
    // 転置出力 [1, N, 4+C] の場合は d1 > d2 かつ d2 >= 5 として自動判別する。
    let channel_first = d1 <= d2 || d2 < 5;
    let (channels, num_boxes) = if channel_first { (d1, d2) } else { (d2, d1) };
    if channels < 5 {
        return Err(CoreError::Vision(format!(
            "YOLO output requires at least 5 channels (cx,cy,w,h,person), got {channels}"
        )));
    }

    let mut raw = Vec::new();
    let is_pose_model = channels == YOLO_POSE_CHANNELS;
    let person_channel = 4 + COCO_PERSON_CLASS_ID;

    for i in 0..num_boxes {
        let read = |c: usize| -> f32 {
            if channel_first {
                data[c * num_boxes + i]
            } else {
                data[i * channels + c]
            }
        };

        let score = read(person_channel);
        if score < min_confidence {
            continue;
        }

        let cx = read(0);
        let cy = read(1);
        let w = read(2);
        let h = read(3);

        // 一部エクスポートでは正規化座標 (0..=1) で出力されるため自動スケール補正
        let scale_mul = if w <= 1.5 && h <= 1.5 && cx <= 1.5 && cy <= 1.5 {
            letterbox.input_size as f32
        } else {
            1.0
        };

        let bbox = letterbox.unletterbox_cxcywh(
            cx * scale_mul,
            cy * scale_mul,
            w * scale_mul,
            h * scale_mul,
        );
        if bbox.area() > 1e-5 {
            let pose = if is_pose_model {
                let mut keypoints = [Keypoint2D::default(); COCO_KEYPOINT_COUNT];
                for (k_idx, slot) in keypoints.iter_mut().enumerate() {
                    let base = 5 + k_idx * 3;
                    let kx = read(base) * scale_mul;
                    let ky = read(base + 1) * scale_mul;
                    let kc = read(base + 2).clamp(0.0, 1.0);
                    let (nx, ny) = letterbox.unletterbox_point(kx, ky);
                    *slot = Keypoint2D::new(nx, ny, kc);
                }
                Some(PersonPose { keypoints })
            } else {
                None
            };

            raw.push(Detection {
                bbox,
                confidence: score.clamp(0.0, 1.0),
                pose,
            });
        }
    }

    let nms_kept = apply_nms(&raw, nms_iou_threshold);
    Ok(select_foreground_persons(
        &nms_kept,
        min_confidence,
        max_persons,
    ))
}

/// `ort`（ONNX Runtime）を用いた実 YOLO 人物検出器。
pub struct YoloOnnxDetector {
    session: Session,
    config: DetectionConfig,
    input_size: u32,
    /// ByteTrack Stage 2 救済用に検出器から出力する最小信頼度。
    emit_min_confidence: f32,
}

impl YoloOnnxDetector {
    /// 指定された ONNX モデルファイルを読み込み、検出器を初期化する。
    pub fn from_file(model_path: impl AsRef<Path>, config: DetectionConfig) -> Result<Self> {
        let model_path = model_path.as_ref();
        if !model_path.exists() {
            return Err(CoreError::Vision(format!(
                "YOLO ONNX model not found: {}",
                model_path.display()
            )));
        }
        let session = Session::builder()
            .map_err(|e| CoreError::Vision(format!("failed to create ort session builder: {e}")))?
            .commit_from_file(model_path)
            .map_err(|e| {
                CoreError::Vision(format!(
                    "failed to load ONNX model {}: {e}",
                    model_path.display()
                ))
            })?;

        let emit_min_confidence = config.min_confidence;
        Ok(Self {
            session,
            config,
            input_size: DEFAULT_YOLO_INPUT_SIZE,
            emit_min_confidence,
        })
    }

    /// モデル入力サイズを変更する（例: 320 / 640）。
    pub fn with_input_size(mut self, input_size: u32) -> Self {
        self.input_size = input_size.max(64);
        self
    }

    /// ByteTrack の Stage 2（低信頼度救済）へ候補を渡すための最小出力信頼度を設定する。
    pub fn with_emit_min_confidence(mut self, min_conf: f32) -> Self {
        self.emit_min_confidence = min_conf.clamp(0.05, self.config.min_confidence);
        self
    }
}

impl PersonDetector for YoloOnnxDetector {
    fn detect(&mut self, frame: &RgbaImage) -> Result<Vec<Detection>> {
        let (input_tensor, letterbox) = preprocess_yolo_letterbox(frame, self.input_size)?;
        let input_ref = TensorRef::from_array_view(&input_tensor)
            .map_err(|e| CoreError::Vision(format!("failed to create ort tensor view: {e}")))?;
        let outputs = self
            .session
            .run(ort::inputs![input_ref])
            .map_err(|e| CoreError::Vision(format!("YOLO ONNX inference failed: {e}")))?;

        let (_name, output_value) = outputs
            .iter()
            .next()
            .ok_or_else(|| CoreError::Vision("YOLO ONNX returned no output tensors".to_string()))?;

        let (raw_shape, raw_data) = output_value
            .try_extract_tensor::<f32>()
            .map_err(|e| CoreError::Vision(format!("failed to extract f32 output tensor: {e}")))?;

        let shape: Vec<usize> = raw_shape.iter().map(|&d| d as usize).collect();
        // 低信頼度候補も含めるため、トラッカーへ渡す候補枠は max_persons * 2 まで保持する
        let candidate_cap = (self.config.max_persons * 2).max(self.config.max_persons);
        decode_yolo_person_detections(
            &shape,
            raw_data,
            letterbox,
            self.emit_min_confidence,
            self.config.nms_iou_threshold,
            candidate_cap,
        )
    }
}

/// テスト・オフラインデモ用の合成シーン向け色領域ベース検出器。
///
/// `SyntheticFrameSource` が描画した非背景矩形領域（連結矩形）を高速に検出し、
/// 実 ONNX モデルなしでも Phase 1〜5 のパイプライン全体を実行・検証できる。
#[derive(Debug, Clone)]
pub struct SyntheticColorDetector {
    config: DetectionConfig,
    background: [u8; 3],
}

impl SyntheticColorDetector {
    /// 設定から検出器を作成する。
    pub fn new(config: DetectionConfig) -> Self {
        Self {
            config,
            background: [18, 22, 30],
        }
    }
}

impl PersonDetector for SyntheticColorDetector {
    fn detect(&mut self, frame: &RgbaImage) -> Result<Vec<Detection>> {
        use std::collections::HashMap;

        // 色キーごとに外接矩形を集計（SyntheticFrameSource のアクター色を再現）
        let mut bounds: HashMap<[u8; 3], (u32, u32, u32, u32, u32)> = HashMap::new();
        let step_x = (frame.width / 160).max(1);
        let step_y = (frame.height / 90).max(1);

        let mut y = 0;
        while y < frame.height {
            let mut x = 0;
            while x < frame.width {
                if let Some([r, g, b, a]) = frame.pixel(x, y)
                    && a > 128
                    && [r, g, b] != self.background
                {
                    let entry = bounds.entry([r, g, b]).or_insert((x, y, x, y, 0));
                    entry.0 = entry.0.min(x);
                    entry.1 = entry.1.min(y);
                    entry.2 = entry.2.max(x);
                    entry.3 = entry.3.max(y);
                    entry.4 += 1;
                }
                x += step_x;
            }
            y += step_y;
        }

        let w = frame.width.max(1) as f32;
        let h = frame.height.max(1) as f32;
        let raw: Vec<Detection> = bounds
            .into_values()
            .filter(|(_, _, _, _, count)| *count >= 4)
            .map(|(min_x, min_y, max_x, max_y, _)| {
                let bbox = BoundingBox::new(
                    min_x as f32 / w,
                    min_y as f32 / h,
                    (max_x + step_x - min_x) as f32 / w,
                    (max_y + step_y - min_y) as f32 / h,
                )
                .clamped();
                Detection {
                    bbox,
                    confidence: 0.92,
                    pose: None,
                }
            })
            .collect();

        Ok(select_foreground_persons(
            &raw,
            self.config.min_confidence,
            self.config.max_persons,
        ))
    }
}

/// 生成済み透過立ち絵 PNG に対して 1 回だけ `detector`（YOLO11n-pose）を実行し、
/// 透過余白トリミング後のローカル `[0..1]` 座標系における基準骨格（Rest Pose）を自動抽出する。
///
/// 検出専用モデル時や一部キーポイントの信頼度が低い箇所は、標準 A-pose テンプレートで補完する。
pub fn extract_sprite_rest_pose(
    detector: &mut dyn PersonDetector,
    sprite: &RgbaImage,
    alpha_threshold: u8,
) -> PersonPose {
    let fallback = PersonPose::default_a_pose_local();
    if sprite.width == 0 || sprite.height == 0 {
        return fallback;
    }

    // 1. 透過余白の外接矩形（asciikai-render の opaque_content_bounds と同一座標系）を算出
    let step = (sprite.width.min(sprite.height) / 128).max(1);
    let mut min_x = sprite.width;
    let mut min_y = sprite.height;
    let mut max_x = 0_u32;
    let mut max_y = 0_u32;
    let mut found = false;

    let mut y = 0;
    while y < sprite.height {
        let mut x = 0;
        while x < sprite.width {
            if let Some([_, _, _, a]) = sprite.pixel(x, y)
                && a >= alpha_threshold
            {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
            x += step;
        }
        y += step;
    }
    if !found {
        return fallback;
    }

    let pad = step.saturating_sub(1);
    let tx0 = min_x.saturating_sub(pad) as f32 / sprite.width as f32;
    let ty0 = min_y.saturating_sub(pad) as f32 / sprite.height as f32;
    let tx1 = (max_x + pad + 1).min(sprite.width) as f32 / sprite.width as f32;
    let ty1 = (max_y + pad + 1).min(sprite.height) as f32 / sprite.height as f32;
    let tw = (tx1 - tx0).max(1e-4);
    let th = (ty1 - ty0).max(1e-4);

    // 2. 透過部分を中間グレーへ合成した画像で YOLO11n-pose 推論を 1 回だけ実行
    let mut composited = Vec::with_capacity(sprite.pixels.len());
    for px in sprite.pixels.chunks_exact(4) {
        let a = f32::from(px[3]) / 255.0;
        let bg = 128.0 * (1.0 - a);
        composited.push((f32::from(px[0]) * a + bg) as u8);
        composited.push((f32::from(px[1]) * a + bg) as u8);
        composited.push((f32::from(px[2]) * a + bg) as u8);
        composited.push(255);
    }
    let Ok(flat_img) = RgbaImage::new(sprite.width, sprite.height, composited) else {
        return fallback;
    };

    let Ok(dets) = detector.detect(&flat_img) else {
        return fallback;
    };
    let Some(pose) = dets.into_iter().find_map(|d| d.pose) else {
        return fallback;
    };

    // 3. 検出できた高信頼度キーポイントをトリミング済みローカル [0..1] 空間へ写像
    //    アニメ立ち絵への片側誤検出で目・肩ラインが斜めにならないよう、左右対称ペアを検証・水平化する。
    let map_kp = |k: Keypoint2D| -> Keypoint2D {
        let lx = ((k.x - tx0) / tw).clamp(0.0, 1.0);
        let ly = ((k.y - ty0) / th).clamp(0.0, 1.0);
        Keypoint2D::new(lx, ly, k.confidence)
    };
    let min_rest_conf = 0.45_f32;
    let mut out = fallback.keypoints;

    // 鼻（単独点）
    let nose_raw = pose.keypoints[asciikai_core::kp::NOSE];
    if nose_raw.confidence >= min_rest_conf {
        out[asciikai_core::kp::NOSE] = map_kp(nose_raw);
    }

    // 左右対称ペア（目・耳・肩・腰）は両方高信頼度・左右順序正常・ほぼ水平な場合のみ採用し y を水平平均化
    for (left_idx, right_idx) in [
        (asciikai_core::kp::LEFT_EYE, asciikai_core::kp::RIGHT_EYE),
        (asciikai_core::kp::LEFT_EAR, asciikai_core::kp::RIGHT_EAR),
        (
            asciikai_core::kp::LEFT_SHOULDER,
            asciikai_core::kp::RIGHT_SHOULDER,
        ),
        (asciikai_core::kp::LEFT_HIP, asciikai_core::kp::RIGHT_HIP),
    ] {
        let l_raw = pose.keypoints[left_idx];
        let r_raw = pose.keypoints[right_idx];
        if l_raw.confidence >= min_rest_conf && r_raw.confidence >= min_rest_conf {
            let l = map_kp(l_raw);
            let r = map_kp(r_raw);
            if l.x > r.x + 0.02 && (l.y - r.y).abs() <= 0.08 {
                let mid_y = (l.y + r.y) * 0.5;
                out[left_idx] = Keypoint2D::new(l.x, mid_y, l.confidence);
                out[right_idx] = Keypoint2D::new(r.x, mid_y, r.confidence);
            }
        }
    }

    // 四肢の肘・手首・膝・足首
    for idx in [
        asciikai_core::kp::LEFT_ELBOW,
        asciikai_core::kp::RIGHT_ELBOW,
        asciikai_core::kp::LEFT_WRIST,
        asciikai_core::kp::RIGHT_WRIST,
        asciikai_core::kp::LEFT_KNEE,
        asciikai_core::kp::RIGHT_KNEE,
        asciikai_core::kp::LEFT_ANKLE,
        asciikai_core::kp::RIGHT_ANKLE,
    ] {
        let k = pose.keypoints[idx];
        if k.confidence >= min_rest_conf {
            out[idx] = map_kp(k);
        }
    }

    // 鼻が肩より下に来るなどの上下逆転・破綻を検出した場合は安全にテンプレートへフォールバック
    let shoulder_y =
        (out[asciikai_core::kp::LEFT_SHOULDER].y + out[asciikai_core::kp::RIGHT_SHOULDER].y) * 0.5;
    if out[asciikai_core::kp::NOSE].y >= shoulder_y - 0.04 {
        return fallback;
    }

    PersonPose { keypoints: out }
}

/// 事前に定義したフレームごとの検出結果列を返すテスト用検出器。
#[derive(Debug, Default)]
pub struct ScriptedDetector {
    frames: Vec<Vec<Detection>>,
    cursor: usize,
}

impl ScriptedDetector {
    /// フレームごとの検出列で初期化する。
    pub fn new(frames: Vec<Vec<Detection>>) -> Self {
        Self { frames, cursor: 0 }
    }
}

impl PersonDetector for ScriptedDetector {
    fn detect(&mut self, _frame: &RgbaImage) -> Result<Vec<Detection>> {
        let out = self.frames.get(self.cursor).cloned().unwrap_or_default();
        self.cursor += 1;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::SyntheticFrameSource;
    use asciikai_core::traits::FrameSource;

    #[test]
    fn letterbox_roundtrip_preserves_normalized_bbox() {
        let frame = RgbaImage::new(1280, 720, vec![255; 1280 * 720 * 4]).unwrap();
        let (_tensor, info) = preprocess_yolo_letterbox(&frame, 640).unwrap();
        // scale = 0.5, new_w = 640, new_h = 360, pad_x = 0, pad_y = 140
        assert!((info.scale - 0.5).abs() < 1e-5);
        assert!((info.pad_y - 140.0).abs() < 1e-5);

        // 元画像の中央 (0.25..0.75, 0.25..0.75) は入力画像上で cx=320, cy=320, w=320, h=180
        let bbox = info.unletterbox_cxcywh(320.0, 320.0, 320.0, 180.0);
        assert!((bbox.x - 0.25).abs() < 1e-3);
        assert!((bbox.y - 0.25).abs() < 1e-3);
        assert!((bbox.width - 0.50).abs() < 1e-3);
        assert!((bbox.height - 0.50).abs() < 1e-3);
    }

    #[test]
    fn decode_yolo_applies_nms_and_top_k_foreground_priority() {
        let letterbox = LetterboxInfo {
            orig_width: 640,
            orig_height: 640,
            input_size: 640,
            scale: 1.0,
            pad_x: 0.0,
            pad_y: 0.0,
        };

        // 6 候補: 2 つは重なる重複検出、残り 5 つは面積の異なる独立人物 → 上位 4 人のみ残る
        let boxes: [(f32, f32, f32, f32, f32); 6] = [
            (100.0, 100.0, 80.0, 160.0, 0.90),  // area = 12800
            (102.0, 102.0, 80.0, 160.0, 0.85),  // 上と重複 → NMS で除外
            (250.0, 200.0, 120.0, 240.0, 0.88), // area = 28800 (最大)
            (400.0, 300.0, 100.0, 200.0, 0.80), // area = 20000
            (520.0, 400.0, 90.0, 180.0, 0.75),  // area = 16200
            (580.0, 580.0, 40.0, 80.0, 0.95),   // area = 3200 (5位なので除外)
        ];

        let num_boxes = boxes.len();
        let channels = 5; // cx, cy, w, h, person_score
        let mut data = vec![0.0_f32; channels * num_boxes];
        for (i, &(cx, cy, w, h, score)) in boxes.iter().enumerate() {
            data[i] = cx;
            data[num_boxes + i] = cy;
            data[2 * num_boxes + i] = w;
            data[3 * num_boxes + i] = h;
            data[4 * num_boxes + i] = score;
        }

        let dets = decode_yolo_person_detections(
            &[1, channels, num_boxes],
            &data,
            letterbox,
            0.5,
            0.45,
            4,
        )
        .unwrap();
        assert_eq!(dets.len(), 4);
        // 面積降順になっていること
        for pair in dets.windows(2) {
            assert!(pair[0].bbox.area() >= pair[1].bbox.area());
        }
    }

    #[test]
    fn synthetic_detector_finds_top_four_actors() {
        let mut src = SyntheticFrameSource::default_demo(320, 180);
        let frame = src.next_frame().unwrap();
        let mut detector = SyntheticColorDetector::new(DetectionConfig::default());
        let dets = detector.detect(&frame).unwrap();
        // 5 アクター描画されているが max_persons=4 で上位 4 人に絞られる
        assert_eq!(dets.len(), 4);
        for pair in dets.windows(2) {
            assert!(pair[0].bbox.area() >= pair[1].bbox.area());
        }
    }

    #[test]
    fn decode_yolo_pose_56_channels_extracts_17_keypoints() {
        let letterbox = LetterboxInfo {
            orig_width: 1280,
            orig_height: 720,
            input_size: 640,
            scale: 0.5,
            pad_x: 0.0,
            pad_y: 140.0,
        };
        let num_boxes = 2;
        let channels = YOLO_POSE_CHANNELS; // 56
        let mut data = vec![0.0_f32; channels * num_boxes];

        // 候補 0: 中央の人物 (orig: cx=0.5, cy=0.5, w=0.5, h=0.5)
        data[0] = 320.0;
        data[num_boxes] = 320.0;
        data[2 * num_boxes] = 320.0;
        data[3 * num_boxes] = 180.0;
        data[4 * num_boxes] = 0.92;
        // NOSE (index 0): 入力画像 (320, 230) → 元画像 (0.5, 0.25)
        data[5 * num_boxes] = 320.0;
        data[6 * num_boxes] = 230.0;
        data[7 * num_boxes] = 0.95;
        // LEFT_WRIST (index 9): 入力画像 (480, 230) → 元画像 (0.75, 0.25)
        let lw_base = 5 + 9 * 3;
        data[lw_base * num_boxes] = 480.0;
        data[(lw_base + 1) * num_boxes] = 230.0;
        data[(lw_base + 2) * num_boxes] = 0.88;

        // 候補 1: 低信頼度 → 除外
        data[4 * num_boxes + 1] = 0.1;

        let dets = decode_yolo_person_detections(
            &[1, channels, num_boxes],
            &data,
            letterbox,
            0.5,
            0.45,
            4,
        )
        .unwrap();
        assert_eq!(dets.len(), 1);
        let pose = dets[0]
            .pose
            .expect("YOLO11n-pose 56ch should decode PersonPose");
        let nose = pose.keypoints[asciikai_core::kp::NOSE];
        assert!((nose.x - 0.5).abs() < 1e-3);
        assert!((nose.y - 0.25).abs() < 1e-3);
        assert!((nose.confidence - 0.95).abs() < 1e-5);
        let lw = pose.keypoints[asciikai_core::kp::LEFT_WRIST];
        assert!((lw.x - 0.75).abs() < 1e-3);
        assert!((lw.y - 0.25).abs() < 1e-3);
    }

    #[test]
    fn extract_sprite_rest_pose_maps_into_trimmed_opaque_bounds() {
        // 100x100 画像のうち x=[20..80), y=[10..90) が不透明
        let mut pixels = vec![0_u8; 100 * 100 * 4];
        for y in 10..90 {
            for x in 20..80 {
                let idx = (y * 100 + x) * 4;
                pixels[idx] = 200;
                pixels[idx + 1] = 180;
                pixels[idx + 2] = 160;
                pixels[idx + 3] = 255;
            }
        }
        let sprite = RgbaImage::new(100, 100, pixels).unwrap();

        let mut pose = PersonPose {
            keypoints: [Keypoint2D::default(); asciikai_core::COCO_KEYPOINT_COUNT],
        };
        // 元画像座標 (0.50, 0.26) → トリミング空間 ((0.50-0.20)/0.60, (0.26-0.10)/0.80) = (0.50, 0.20)
        pose.keypoints[asciikai_core::kp::NOSE] = Keypoint2D::new(0.50, 0.26, 0.95);
        // 片目だけ高信頼度で検出されても、対称ペアが揃わないため傾いた目ラインにはならない
        pose.keypoints[asciikai_core::kp::LEFT_EYE] = Keypoint2D::new(0.54, 0.30, 0.90);
        // 低信頼度キーポイントは default_a_pose_local で補完される
        pose.keypoints[asciikai_core::kp::LEFT_ANKLE] = Keypoint2D::new(0.1, 0.1, 0.05);

        let mut detector = ScriptedDetector::new(vec![vec![Detection {
            bbox: BoundingBox::new(0.2, 0.1, 0.6, 0.8),
            confidence: 0.9,
            pose: Some(pose),
        }]]);

        let rest = extract_sprite_rest_pose(&mut detector, &sprite, 32);
        let nose = rest.keypoints[asciikai_core::kp::NOSE];
        assert!((nose.x - 0.50).abs() < 0.02);
        assert!((nose.y - 0.20).abs() < 0.02);
        // 左右の目は水平を保つこと
        let le = rest.keypoints[asciikai_core::kp::LEFT_EYE];
        let re = rest.keypoints[asciikai_core::kp::RIGHT_EYE];
        assert!((le.y - re.y).abs() < 1e-4);
        let fallback_ankle =
            PersonPose::default_a_pose_local().keypoints[asciikai_core::kp::LEFT_ANKLE];
        assert!((rest.keypoints[asciikai_core::kp::LEFT_ANKLE].y - fallback_ankle.y).abs() < 1e-4);
    }
}
