//! カメラおよびテスト用映像フレームソース。
//!
//! - `SyntheticFrameSource` — カメラ実機なしで動作・ベンチマークできるアニメーション生成ソース
//! - `ImageSequenceFrameSource` — PNG / JPEG 画像ファイル群をフレームとして順次読み込むソース
//! - `NokhwaCameraSource` (`camera-native` feature) — `nokhwa` による実カメラキャプチャ

use std::path::{Path, PathBuf};

use asciikai_core::traits::FrameSource;
use asciikai_core::{BoundingBox, CoreError, Result, RgbaImage};

/// 合成シーン上の動く仮想人物（デモ・ヘッドレスベンチマーク・結合テスト用）。
#[derive(Debug, Clone, Copy)]
pub struct SyntheticActor {
    /// 初期 X 位置（正規化）。
    pub start_x: f32,
    /// 初期 Y 位置（正規化）。
    pub start_y: f32,
    /// 幅（正規化）。
    pub width: f32,
    /// 高さ（正規化）。
    pub height: f32,
    /// 1 フレームあたりの X 移動量。
    pub vx: f32,
    /// 描画色 RGB（検出器・顔特徴モック識別用）。
    pub color: [u8; 3],
    /// 出現開始フレーム（含む）。
    pub appear_frame: u64,
    /// 退出フレーム（このフレーム以降は非表示、0 なら常時表示）。
    pub disappear_frame: u64,
}

impl SyntheticActor {
    /// 指定フレームにおける正規化バウンディングボックスを返す（非表示フレームなら `None`）。
    pub fn bbox_at(&self, frame_idx: u64) -> Option<BoundingBox> {
        if frame_idx < self.appear_frame {
            return None;
        }
        if self.disappear_frame > 0 && frame_idx >= self.disappear_frame {
            return None;
        }
        let t = (frame_idx - self.appear_frame) as f32;
        // 画面端で折り返す三角波移動
        let max_x = (1.0 - self.width).max(0.01);
        let raw_x = self.start_x + self.vx * t;
        let period = max_x * 2.0;
        let wrapped = raw_x.rem_euclid(period);
        let x = if wrapped <= max_x {
            wrapped
        } else {
            period - wrapped
        };
        Some(BoundingBox::new(x, self.start_y, self.width, self.height).clamped())
    }
}

/// カメラ実機なしで複数人の動きを再現できる合成フレームソース。
#[derive(Debug, Clone)]
pub struct SyntheticFrameSource {
    width: u32,
    height: u32,
    actors: Vec<SyntheticActor>,
    frame_index: u64,
}

impl SyntheticFrameSource {
    /// 解像度とアクター一覧を指定してソースを作成する。
    pub fn new(width: u32, height: u32, actors: Vec<SyntheticActor>) -> Self {
        Self {
            width,
            height,
            actors,
            frame_index: 0,
        }
    }

    /// 4〜5 人が交差・手前奥で動く標準デモシーンを作成する。
    pub fn default_demo(width: u32, height: u32) -> Self {
        let actors = vec![
            SyntheticActor {
                start_x: 0.10,
                start_y: 0.15,
                width: 0.28,
                height: 0.72,
                vx: 0.008,
                color: [230, 90, 90],
                appear_frame: 0,
                disappear_frame: 0,
            },
            SyntheticActor {
                start_x: 0.62,
                start_y: 0.22,
                width: 0.22,
                height: 0.60,
                vx: -0.006,
                color: [90, 190, 240],
                appear_frame: 0,
                disappear_frame: 0,
            },
            SyntheticActor {
                start_x: 0.38,
                start_y: 0.30,
                width: 0.16,
                height: 0.45,
                vx: 0.005,
                color: [110, 220, 130],
                appear_frame: 0,
                disappear_frame: 0,
            },
            SyntheticActor {
                start_x: 0.78,
                start_y: 0.34,
                width: 0.13,
                height: 0.38,
                vx: -0.004,
                color: [240, 200, 80],
                appear_frame: 0,
                disappear_frame: 0,
            },
            // 5 人目（最奥・最小面積 → max_persons=4 の手前優先で除外される検証用）
            SyntheticActor {
                start_x: 0.48,
                start_y: 0.42,
                width: 0.08,
                height: 0.22,
                vx: 0.003,
                color: [190, 120, 240],
                appear_frame: 0,
                disappear_frame: 0,
            },
        ];
        Self::new(width, height, actors)
    }

    /// 現在のフレーム番号（次に返されるフレームの連番）を返す。
    pub fn current_frame_index(&self) -> u64 {
        self.frame_index
    }

    /// 指定フレームにおける各アクターの真値バウンディングボックス一覧を返す。
    pub fn ground_truth_bboxes(&self, frame_idx: u64) -> Vec<(BoundingBox, [u8; 3])> {
        self.actors
            .iter()
            .filter_map(|actor| actor.bbox_at(frame_idx).map(|bbox| (bbox, actor.color)))
            .collect()
    }
}

impl FrameSource for SyntheticFrameSource {
    fn next_frame(&mut self) -> Result<RgbaImage> {
        let mut pixels = vec![16_u8; (self.width as usize) * (self.height as usize) * 4];
        for px in pixels.chunks_exact_mut(4) {
            px[0] = 18;
            px[1] = 22;
            px[2] = 30;
            px[3] = 255;
        }

        // 奥から手前へ描画（面積昇順）
        let mut active: Vec<(BoundingBox, [u8; 3])> = self.ground_truth_bboxes(self.frame_index);
        active.sort_by(|a, b| a.0.area().total_cmp(&b.0.area()));

        for (bbox, color) in active {
            let x0 = ((bbox.x * self.width as f32).floor() as u32).min(self.width);
            let y0 = ((bbox.y * self.height as f32).floor() as u32).min(self.height);
            let x1 = (((bbox.x + bbox.width) * self.width as f32).ceil() as u32).min(self.width);
            let y1 = (((bbox.y + bbox.height) * self.height as f32).ceil() as u32).min(self.height);

            for y in y0..y1 {
                for x in x0..x1 {
                    let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 4;
                    pixels[idx] = color[0];
                    pixels[idx + 1] = color[1];
                    pixels[idx + 2] = color[2];
                    pixels[idx + 3] = 255;
                }
            }
        }

        self.frame_index += 1;
        RgbaImage::new(self.width, self.height, pixels)
    }
}

/// 静止画ファイルまたはディレクトリ内の連番画像（PNG / JPEG）をフレームとして返すソース。
#[derive(Debug, Clone)]
pub struct ImageSequenceFrameSource {
    paths: Vec<PathBuf>,
    cursor: usize,
}

impl ImageSequenceFrameSource {
    /// 単一画像またはディレクトリから画像一覧を読み込んで初期化する。
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut paths = Vec::new();

        if path.is_file() {
            paths.push(path.to_path_buf());
        } else if path.is_dir() {
            let entries = std::fs::read_dir(path).map_err(|e| {
                CoreError::Vision(format!("failed to read image dir {}: {e}", path.display()))
            })?;
            for entry in entries {
                let entry = entry.map_err(|e| CoreError::Vision(e.to_string()))?;
                let p = entry.path();
                if let Some(ext) = p.extension().and_then(|e| e.to_str())
                    && matches!(ext.to_ascii_lowercase().as_str(), "png" | "jpg" | "jpeg")
                {
                    paths.push(p);
                }
            }
            paths.sort();
        } else {
            return Err(CoreError::InvalidInput(format!(
                "image source path does not exist: {}",
                path.display()
            )));
        }

        if paths.is_empty() {
            return Err(CoreError::InvalidInput(format!(
                "no PNG/JPEG images found at {}",
                path.display()
            )));
        }

        Ok(Self { paths, cursor: 0 })
    }

    /// 登録されている画像ファイル数を返す。
    pub fn len(&self) -> usize {
        self.paths.len()
    }

    /// 登録ファイルが空かどうかを返す。
    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }
}

impl FrameSource for ImageSequenceFrameSource {
    fn next_frame(&mut self) -> Result<RgbaImage> {
        let path = &self.paths[self.cursor % self.paths.len()];
        self.cursor = self.cursor.wrapping_add(1);

        let dynamic = image::open(path).map_err(|e| {
            CoreError::InvalidImage(format!("failed to decode {}: {e}", path.display()))
        })?;
        let rgba = dynamic.to_rgba8();
        RgbaImage::new(rgba.width(), rgba.height(), rgba.into_raw())
    }
}

/// `nokhwa` を用いた実カメラフレームソース（`camera-native` feature 有効時）。
#[cfg(feature = "camera-native")]
pub struct NokhwaCameraSource {
    camera: nokhwa::Camera,
}

#[cfg(feature = "camera-native")]
impl NokhwaCameraSource {
    /// `CameraConfig` に基づいてローカルカメラをオープンし、ストリームを開始する。
    pub fn open(config: &asciikai_core::CameraConfig) -> Result<Self> {
        use nokhwa::Camera;
        use nokhwa::pixel_format::RgbFormat;
        use nokhwa::utils::{CameraIndex, RequestedFormat, RequestedFormatType};

        let index = CameraIndex::Index(config.device_index);
        let requested =
            RequestedFormat::new::<RgbFormat>(RequestedFormatType::AbsoluteHighestFrameRate);
        let mut camera = Camera::new(index, requested)
            .map_err(|e| CoreError::Vision(format!("failed to open camera: {e}")))?;
        camera
            .open_stream()
            .map_err(|e| CoreError::Vision(format!("failed to start camera stream: {e}")))?;

        Ok(Self { camera })
    }
}

#[cfg(feature = "camera-native")]
impl FrameSource for NokhwaCameraSource {
    fn next_frame(&mut self) -> Result<RgbaImage> {
        use nokhwa::pixel_format::RgbFormat;

        let buffer = self
            .camera
            .frame()
            .map_err(|e| CoreError::Vision(format!("failed to capture camera frame: {e}")))?;
        let rgb = buffer
            .decode_image::<RgbFormat>()
            .map_err(|e| CoreError::InvalidImage(format!("failed to decode camera frame: {e}")))?;
        let width = rgb.width();
        let height = rgb.height();
        let mut rgba = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for chunk in rgb.as_raw().chunks_exact(3) {
            rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]);
        }
        RgbaImage::new(width, height, rgba)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_frame_source_renders_actors_and_advances() {
        let mut src = SyntheticFrameSource::default_demo(160, 90);
        let f0 = src.next_frame().unwrap();
        let f1 = src.next_frame().unwrap();
        assert_eq!(f0.width, 160);
        assert_eq!(f0.height, 90);
        assert_ne!(f0.pixels, f1.pixels);
    }

    #[test]
    fn image_sequence_source_loads_png_file() {
        let dir = std::env::temp_dir().join("asciikai_test_img_seq");
        let _ = std::fs::create_dir_all(&dir);
        let file = dir.join("frame_001.png");
        let img = image::RgbaImage::from_pixel(16, 12, image::Rgba([200, 100, 50, 255]));
        img.save(&file).unwrap();

        let mut src = ImageSequenceFrameSource::from_path(&dir).unwrap();
        assert_eq!(src.len(), 1);
        let frame = src.next_frame().unwrap();
        assert_eq!(frame.width, 16);
        assert_eq!(frame.height, 12);
        assert_eq!(frame.pixel(0, 0), Some([200, 100, 50, 255]));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
