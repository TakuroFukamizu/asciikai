//! 顔アライメント（5 点ランドマーク Similarity Transform）と特徴抽出（InsightFace / 軽量 OSNet）。

use std::io::Cursor;
use std::path::Path;

use asciikai_core::traits::FeatureExtractor;
use asciikai_core::{BoundingBox, CoreError, Embedding, Result, RgbaImage};
use image::ImageFormat;
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;

/// InsightFace / ArcFace 標準アライメント出力サイズ（112x112）。
pub const ALIGNED_FACE_SIZE: u32 = 112;

/// 軽量 OSNet 向け入力サイズ（幅 128 x 高さ 256）。
pub const BODY_INPUT_WIDTH: u32 = 128;
/// 軽量 OSNet 向け入力高さ。
pub const BODY_INPUT_HEIGHT: u32 = 256;

/// ArcFace / InsightFace 標準の 112x112 テンプレート上 5 点ランドマーク座標。
/// 順: `[左目, 右目, 鼻先, 左口角, 右口角]`。
pub const ARCFACE_REF_LANDMARKS_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// 画像ピクセル座標系における 5 点顔ランドマーク。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceLandmarks {
    /// `[左目, 右目, 鼻先, 左口角, 右口角]` の `(x, y)` ピクセル座標。
    pub points: [[f32; 2]; 5],
}

/// 2D 相似変換（回転＋等方スケーリング＋平行移動）:
/// `x' = a * x - b * y + tx`, `y' = b * x + a * y + ty`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimilarityTransform2D {
    /// `s * cos(theta)`。
    pub a: f32,
    /// `s * sin(theta)`。
    pub b: f32,
    /// X 平行移動。
    pub tx: f32,
    /// Y 平行移動。
    pub ty: f32,
}

impl SimilarityTransform2D {
    /// 変換を点 `(x, y)` に適用する。
    pub fn apply(&self, x: f32, y: f32) -> [f32; 2] {
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    /// 逆変換（出力座標 → 入力座標サンプリング用）を返す。
    pub fn inverse(&self) -> Option<Self> {
        let det = self.a * self.a + self.b * self.b;
        if det <= f32::EPSILON {
            return None;
        }
        let inv_a = self.a / det;
        let inv_b = -self.b / det;
        let inv_tx = -(inv_a * self.tx - inv_b * self.ty);
        let inv_ty = -(inv_b * self.tx + inv_a * self.ty);
        Some(Self {
            a: inv_a,
            b: inv_b,
            tx: inv_tx,
            ty: inv_ty,
        })
    }
}

/// 5 点対応から Umeyama（2D 最小二乗相似変換）を解析的に推定する。
pub fn estimate_similarity_transform(
    src: &[[f32; 2]; 5],
    dst: &[[f32; 2]; 5],
) -> Result<SimilarityTransform2D> {
    let n = src.len() as f32;
    let mut mean_sx = 0.0_f32;
    let mut mean_sy = 0.0_f32;
    let mut mean_dx = 0.0_f32;
    let mut mean_dy = 0.0_f32;

    for i in 0..5 {
        mean_sx += src[i][0];
        mean_sy += src[i][1];
        mean_dx += dst[i][0];
        mean_dy += dst[i][1];
    }
    mean_sx /= n;
    mean_sy /= n;
    mean_dx /= n;
    mean_dy /= n;

    let mut denom = 0.0_f32;
    let mut num_a = 0.0_f32;
    let mut num_b = 0.0_f32;

    for i in 0..5 {
        let sx = src[i][0] - mean_sx;
        let sy = src[i][1] - mean_sy;
        let dx = dst[i][0] - mean_dx;
        let dy = dst[i][1] - mean_dy;

        denom += sx * sx + sy * sy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
    }

    if denom <= 1e-6 {
        return Err(CoreError::Vision("degenerate facial landmarks".to_string()));
    }

    let a = num_a / denom;
    let b = num_b / denom;
    let tx = mean_dx - (a * mean_sx - b * mean_sy);
    let ty = mean_dy - (b * mean_sx + a * mean_sy);
    Ok(SimilarityTransform2D { a, b, tx, ty })
}

/// 5 点ランドマークを用いて顔を標準 112x112 テンプレートへアライメント（バイリニア補間）する。
pub fn align_face_112(frame: &RgbaImage, landmarks: &FaceLandmarks) -> Result<RgbaImage> {
    if frame.width == 0 || frame.height == 0 {
        return Err(CoreError::InvalidImage(
            "cannot align face on empty frame".to_string(),
        ));
    }
    let forward = estimate_similarity_transform(&landmarks.points, &ARCFACE_REF_LANDMARKS_112)?;
    let inv = forward
        .inverse()
        .ok_or_else(|| CoreError::Vision("non-invertible face alignment transform".to_string()))?;

    let size = ALIGNED_FACE_SIZE;
    let mut out = vec![0_u8; (size as usize) * (size as usize) * 4];
    let max_x = (frame.width - 1) as f32;
    let max_y = (frame.height - 1) as f32;

    for y in 0..size {
        for x in 0..size {
            let [sx, sy] = inv.apply(x as f32, y as f32);
            let dst_idx = ((y as usize) * (size as usize) + (x as usize)) * 4;

            if sx < 0.0 || sy < 0.0 || sx > max_x || sy > max_y {
                out[dst_idx + 3] = 255;
                continue;
            }

            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let x1 = (x0 + 1).min(frame.width - 1);
            let y1 = (y0 + 1).min(frame.height - 1);
            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let p00 = frame.pixel(x0, y0).unwrap_or([0, 0, 0, 255]);
            let p10 = frame.pixel(x1, y0).unwrap_or([0, 0, 0, 255]);
            let p01 = frame.pixel(x0, y1).unwrap_or([0, 0, 0, 255]);
            let p11 = frame.pixel(x1, y1).unwrap_or([0, 0, 0, 255]);

            for c in 0..4 {
                let top = f32::from(p00[c]) * (1.0 - fx) + f32::from(p10[c]) * fx;
                let bot = f32::from(p01[c]) * (1.0 - fx) + f32::from(p11[c]) * fx;
                let val = top * (1.0 - fy) + bot * fy;
                out[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbaImage::new(size, size, out)
}

/// 人物バウンディングボックスの上部領域から、簡易顔バウンディングボックスおよび 5 点ランドマークを推定する。
///
/// 専用顔検出モデルがない場合のフォールバックおよび安定フレームサイズ計算に使用する。
pub fn estimate_face_from_person_bbox(
    person_bbox: BoundingBox,
    frame_width: u32,
    frame_height: u32,
) -> (BoundingBox, FaceLandmarks) {
    // 立位人物の上部約 28%、中央 60% を顔領域と推定
    let face_w = (person_bbox.width * 0.60).clamp(0.01, 1.0);
    let face_h = (person_bbox.height * 0.28).clamp(0.01, 1.0);
    let face_x = (person_bbox.x + (person_bbox.width - face_w) * 0.5).clamp(0.0, 1.0);
    let face_y = (person_bbox.y + person_bbox.height * 0.03).clamp(0.0, 1.0);
    let face_bbox = BoundingBox::new(face_x, face_y, face_w, face_h).clamped();

    let fx0 = face_bbox.x * frame_width as f32;
    let fy0 = face_bbox.y * frame_height as f32;
    let fw = (face_bbox.width * frame_width as f32).max(2.0);
    let fh = (face_bbox.height * frame_height as f32).max(2.0);

    let landmarks = FaceLandmarks {
        points: [
            [fx0 + fw * 0.34, fy0 + fh * 0.44],
            [fx0 + fw * 0.66, fy0 + fh * 0.44],
            [fx0 + fw * 0.50, fy0 + fh * 0.62],
            [fx0 + fw * 0.37, fy0 + fh * 0.80],
            [fx0 + fw * 0.63, fy0 + fh * 0.80],
        ],
    };

    (face_bbox, landmarks)
}

/// `RgbaImage` を JPEG バイト列へエンコードする（Nano Banana 3 参照画像用）。
pub fn encode_rgba_to_jpeg(img: &RgbaImage) -> Result<Vec<u8>> {
    let mut rgb = Vec::with_capacity((img.width as usize) * (img.height as usize) * 3);
    for px in img.pixels.chunks_exact(4) {
        rgb.extend_from_slice(&px[..3]);
    }
    let rgb_img = image::RgbImage::from_raw(img.width, img.height, rgb).ok_or_else(|| {
        CoreError::InvalidImage("failed to create RGB buffer for JPEG".to_string())
    })?;

    let mut out = Cursor::new(Vec::new());
    rgb_img
        .write_to(&mut out, ImageFormat::Jpeg)
        .map_err(|e| CoreError::InvalidImage(format!("JPEG encode failed: {e}")))?;
    Ok(out.into_inner())
}

/// InsightFace (112x112) ＋ 任意軽量 OSNet (128x256) の `ort` ONNX 特徴抽出器。
pub struct OnnxFeatureExtractor {
    face_session: Session,
    body_session: Option<Session>,
}

impl OnnxFeatureExtractor {
    /// 顔モデル必須・body モデル任意（空パスなら無効）でセッションを初期化する。
    pub fn from_files(
        face_model_path: impl AsRef<Path>,
        body_model_path: Option<&Path>,
    ) -> Result<Self> {
        let face_path = face_model_path.as_ref();
        if !face_path.exists() {
            return Err(CoreError::Vision(format!(
                "face ONNX model not found: {}",
                face_path.display()
            )));
        }
        let face_session = Session::builder()
            .map_err(|e| CoreError::Vision(format!("failed to create face ort builder: {e}")))?
            .commit_from_file(face_path)
            .map_err(|e| {
                CoreError::Vision(format!(
                    "failed to load face model {}: {e}",
                    face_path.display()
                ))
            })?;

        let body_session = match body_model_path {
            Some(path) if !path.as_os_str().is_empty() && path.exists() => {
                let s = Session::builder()
                    .map_err(|e| {
                        CoreError::Vision(format!("failed to create body ort builder: {e}"))
                    })?
                    .commit_from_file(path)
                    .map_err(|e| {
                        CoreError::Vision(format!(
                            "failed to load body model {}: {e}",
                            path.display()
                        ))
                    })?;
                Some(s)
            }
            _ => None,
        };

        Ok(Self {
            face_session,
            body_session,
        })
    }

    fn preprocess_nchw(
        img: &RgbaImage,
        target_w: u32,
        target_h: u32,
        mean: [f32; 3],
        std: [f32; 3],
    ) -> Result<Array4<f32>> {
        if img.width == 0 || img.height == 0 {
            return Err(CoreError::InvalidImage(
                "cannot preprocess empty crop".to_string(),
            ));
        }
        let mut tensor = Array4::<f32>::zeros((1, 3, target_h as usize, target_w as usize));
        let inv_w = img.width as f32 / target_w as f32;
        let inv_h = img.height as f32 / target_h as f32;

        for y in 0..target_h {
            let sy = (((y as f32 + 0.5) * inv_h).floor() as u32).min(img.height - 1);
            for x in 0..target_w {
                let sx = (((x as f32 + 0.5) * inv_w).floor() as u32).min(img.width - 1);
                if let Some([r, g, b, _]) = img.pixel(sx, sy) {
                    tensor[[0, 0, y as usize, x as usize]] = (f32::from(r) - mean[0]) / std[0];
                    tensor[[0, 1, y as usize, x as usize]] = (f32::from(g) - mean[1]) / std[1];
                    tensor[[0, 2, y as usize, x as usize]] = (f32::from(b) - mean[2]) / std[2];
                }
            }
        }
        Ok(tensor)
    }

    fn run_embedding(session: &mut Session, tensor: &Array4<f32>) -> Result<Embedding> {
        let input_ref = TensorRef::from_array_view(tensor)
            .map_err(|e| CoreError::Vision(format!("failed to create ort tensor view: {e}")))?;
        let outputs = session
            .run(ort::inputs![input_ref])
            .map_err(|e| CoreError::Vision(format!("embedding ONNX inference failed: {e}")))?;
        let (_name, val) = outputs
            .iter()
            .next()
            .ok_or_else(|| CoreError::Vision("embedding ONNX returned no output".to_string()))?;
        let (_shape, slice) = val
            .try_extract_tensor::<f32>()
            .map_err(|e| CoreError::Vision(format!("failed to extract embedding f32: {e}")))?;
        Ok(Embedding(slice.to_vec()).normalized())
    }
}

impl FeatureExtractor for OnnxFeatureExtractor {
    fn extract_face_embedding(&mut self, face_crop: &RgbaImage) -> Result<Embedding> {
        // InsightFace 標準正規化: (x - 127.5) / 128.0
        let tensor = Self::preprocess_nchw(
            face_crop,
            ALIGNED_FACE_SIZE,
            ALIGNED_FACE_SIZE,
            [127.5, 127.5, 127.5],
            [128.0, 128.0, 128.0],
        )?;
        Self::run_embedding(&mut self.face_session, &tensor)
    }

    fn extract_body_embedding(&mut self, body_crop: &RgbaImage) -> Result<Option<Embedding>> {
        let Some(session) = self.body_session.as_mut() else {
            return Ok(None);
        };
        // ImageNet 正規化（OSNet 標準）
        let tensor = Self::preprocess_nchw(
            body_crop,
            BODY_INPUT_WIDTH,
            BODY_INPUT_HEIGHT,
            [0.485 * 255.0, 0.456 * 255.0, 0.406 * 255.0],
            [0.229 * 255.0, 0.224 * 255.0, 0.225 * 255.0],
        )?;
        Ok(Some(Self::run_embedding(session, &tensor)?))
    }
}

/// ONNX モデル未配置環境・単体テスト・合成デモ用の空間記述子ベース特徴抽出器。
///
/// 4x4 グリッドの空間 RGB + 勾配パターンから 64 次元の L2 正規化特徴を生成する。
#[derive(Debug, Default, Clone)]
pub struct DeterministicFeatureExtractor {
    enable_body: bool,
}

impl DeterministicFeatureExtractor {
    /// `enable_body` で軽量 body 記述子の出力有無を指定して初期化する。
    pub const fn new(enable_body: bool) -> Self {
        Self { enable_body }
    }

    fn spatial_descriptor(img: &RgbaImage) -> Result<Embedding> {
        if img.width == 0 || img.height == 0 {
            return Err(CoreError::InvalidImage(
                "cannot extract feature from empty image".to_string(),
            ));
        }
        const GRID: usize = 4;
        let mut feat = vec![0.0_f32; GRID * GRID * 4];

        for gy in 0..GRID {
            let y0 = (gy * img.height as usize) / GRID;
            let y1 = (((gy + 1) * img.height as usize) / GRID)
                .max(y0 + 1)
                .min(img.height as usize);
            for gx in 0..GRID {
                let x0 = (gx * img.width as usize) / GRID;
                let x1 = (((gx + 1) * img.width as usize) / GRID)
                    .max(x0 + 1)
                    .min(img.width as usize);

                let mut sum_r = 0.0_f32;
                let mut sum_g = 0.0_f32;
                let mut sum_b = 0.0_f32;
                let mut sum_luma_sq = 0.0_f32;
                let mut count = 0.0_f32;

                for y in y0..y1 {
                    for x in x0..x1 {
                        if let Some([r, g, b, _]) = img.pixel(x as u32, y as u32) {
                            let rf = f32::from(r) / 255.0;
                            let gf = f32::from(g) / 255.0;
                            let bf = f32::from(b) / 255.0;
                            let luma = 0.2126 * rf + 0.7152 * gf + 0.0722 * bf;
                            sum_r += rf;
                            sum_g += gf;
                            sum_b += bf;
                            sum_luma_sq += luma * luma;
                            count += 1.0;
                        }
                    }
                }

                let denom = count.max(1.0);
                let base = (gy * GRID + gx) * 4;
                feat[base] = sum_r / denom;
                feat[base + 1] = sum_g / denom;
                feat[base + 2] = sum_b / denom;
                feat[base + 3] = (sum_luma_sq / denom).sqrt();
            }
        }

        Ok(Embedding(feat).normalized())
    }
}

impl FeatureExtractor for DeterministicFeatureExtractor {
    fn extract_face_embedding(&mut self, face_crop: &RgbaImage) -> Result<Embedding> {
        Self::spatial_descriptor(face_crop)
    }

    fn extract_body_embedding(&mut self, body_crop: &RgbaImage) -> Result<Option<Embedding>> {
        if self.enable_body {
            Ok(Some(Self::spatial_descriptor(body_crop)?))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn similarity_transform_recovers_rotated_and_scaled_landmarks() {
        // 15度回転 + 1.5倍スケール + 平行移動した顔ランドマークを作成
        let angle = 15.0_f32.to_radians();
        let scale = 1.5_f32;
        let cos_a = angle.cos() * scale;
        let sin_a = angle.sin() * scale;
        let tx = 80.0_f32;
        let ty = 40.0_f32;

        let mut src = [[0.0_f32; 2]; 5];
        for (i, &[rx, ry]) in ARCFACE_REF_LANDMARKS_112.iter().enumerate() {
            src[i] = [cos_a * rx - sin_a * ry + tx, sin_a * rx + cos_a * ry + ty];
        }

        let tf = estimate_similarity_transform(&src, &ARCFACE_REF_LANDMARKS_112).unwrap();
        for (i, &p) in src.iter().enumerate() {
            let mapped = tf.apply(p[0], p[1]);
            assert!((mapped[0] - ARCFACE_REF_LANDMARKS_112[i][0]).abs() < 1e-3);
            assert!((mapped[1] - ARCFACE_REF_LANDMARKS_112[i][1]).abs() < 1e-3);
        }
    }

    #[test]
    fn align_face_112_produces_expected_dimensions_and_jpeg() {
        let frame = RgbaImage::new(200, 200, vec![180; 200 * 200 * 4]).unwrap();
        let (_face_bbox, landmarks) =
            estimate_face_from_person_bbox(BoundingBox::new(0.2, 0.1, 0.5, 0.8), 200, 200);
        let aligned = align_face_112(&frame, &landmarks).unwrap();
        assert_eq!(aligned.width, ALIGNED_FACE_SIZE);
        assert_eq!(aligned.height, ALIGNED_FACE_SIZE);

        let jpeg = encode_rgba_to_jpeg(&aligned).unwrap();
        // JPEG SOI マーカー (0xFF, 0xD8)
        assert!(jpeg.len() > 2 && jpeg[0] == 0xFF && jpeg[1] == 0xD8);
    }
}
