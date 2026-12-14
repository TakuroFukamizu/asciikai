//! `asciikai-core` — `asciikai` の共通ドメイン型・設定・エラー・trait 境界。
//!
//! 本クレートは OS 固有 API やネットワーク I/O を持たない純粋 Rust 実装を維持し、
//! オフライン単体テストおよび将来的な Wasm 展開の基盤となる。

pub mod config;
pub mod error;
pub mod traits;
pub mod types;

pub use config::{
    AppConfig, CameraConfig, ColorMode, DetectionConfig, GenerationConfig, ReIdConfig, RedisConfig,
    RenderConfig, ThemeCatalog, ThemePreset, ThinkingLevel, TrackingConfig,
};
pub use error::{CoreError, Result};
pub use types::{
    AsciiCell, AsciiGrid, BoundingBox, COCO_KEYPOINT_COUNT, CellDiff, Detection, Embedding, Frame,
    Keypoint2D, PersonId, PersonPose, PersonRecord, RgbaImage, TitleMask, Track, TrackId,
    TrackState, kp,
};
