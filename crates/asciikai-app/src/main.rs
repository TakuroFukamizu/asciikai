//! `asciikai-app` — Live-ASCII メディアアート作品のバイナリエントリポイント。
//!
//! Phase 1 では設定ファイル読み込み、カメラ / 画像 / 合成ソース取得、YOLO ONNX（または合成）検出、
//! ByteTrack 短期追跡のリアルタイムプロトタイプを実行する。

use std::path::{Path, PathBuf};
use std::time::Instant;

use asciikai_core::traits::{AsciiRenderer, FrameSource, PersonDetector, RenderLayer, Tracker};
use asciikai_core::{AppConfig, CoreError, Result, ThemeCatalog};
use asciikai_gen::build_tachie_prompt;
use asciikai_render::{LiveAsciiRenderer, diff_grids};
use asciikai_store::RedisKeys;
use asciikai_vision::{
    ByteTracker, ImageSequenceFrameSource, SyntheticColorDetector, SyntheticFrameSource,
    YoloOnnxDetector,
};
use clap::{Parser, ValueEnum};
use tracing::{info, warn};

/// 映像入力ソース種別。
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SourceKind {
    /// テスト・ベンチマーク用の合成マルチ人物アニメーション。
    Synthetic,
    /// PNG / JPEG ファイルまたはディレクトリ連番画像。
    Image,
    /// ローカルカメラ（`--features camera-native` 有効時）。
    Camera,
}

/// CLI 引数定義。
#[derive(Debug, Parser)]
#[command(name = "asciikai", version, about = "Live-ASCII interactive media art")]
struct Cli {
    /// 設定ファイルパス。
    #[arg(long, default_value = "config/default.toml")]
    config: PathBuf,
    /// テーマ定義ファイルパス。
    #[arg(long, default_value = "config/themes.toml")]
    themes: PathBuf,
    /// 服装テーマの上書きキー（例: isekai-fantasy）。
    #[arg(long)]
    theme: Option<String>,
    /// 映像入力ソース。
    #[arg(long, value_enum, default_value_t = SourceKind::Synthetic)]
    source: SourceKind,
    /// `--source image` 指定時の画像ファイルまたはディレクトリパス。
    #[arg(long)]
    input: Option<PathBuf>,
    /// 処理フレーム数（プロトタイプ実行用）。
    #[arg(long, default_value_t = 30)]
    frames: u64,
    /// 追跡する最大人数（手前優先、1〜4人）。
    #[arg(long)]
    max_persons: Option<usize>,
}

/// `config/default.toml` と `config/themes.toml` を読み込み、`AppConfig` を構築する。
fn load_app_config(
    config_path: &Path,
    themes_path: &Path,
    theme_override: Option<&str>,
) -> Result<AppConfig> {
    let mut cfg = if config_path.exists() {
        let raw = std::fs::read_to_string(config_path).map_err(|e| {
            CoreError::InvalidInput(format!("failed to read {}: {e}", config_path.display()))
        })?;
        toml::from_str::<AppConfig>(&raw).map_err(|e| {
            CoreError::InvalidInput(format!("failed to parse {}: {e}", config_path.display()))
        })?
    } else {
        AppConfig::default()
    };

    if let Some(theme_key) = theme_override {
        cfg.generation.theme_key = theme_key.to_string();
    }

    if themes_path.exists() {
        let raw = std::fs::read_to_string(themes_path).map_err(|e| {
            CoreError::InvalidInput(format!("failed to read {}: {e}", themes_path.display()))
        })?;
        let catalog = toml::from_str::<ThemeCatalog>(&raw).map_err(|e| {
            CoreError::InvalidInput(format!("failed to parse {}: {e}", themes_path.display()))
        })?;
        cfg.generation.apply_catalog(&catalog)?;
    }

    Ok(cfg)
}

fn build_frame_source(cli: &Cli, cfg: &AppConfig) -> Result<Box<dyn FrameSource>> {
    match cli.source {
        SourceKind::Synthetic => Ok(Box::new(SyntheticFrameSource::default_demo(
            cfg.camera.width,
            cfg.camera.height,
        ))),
        SourceKind::Image => {
            let path = cli.input.as_deref().ok_or_else(|| {
                CoreError::InvalidInput(
                    "--input <path> is required when --source image".to_string(),
                )
            })?;
            Ok(Box::new(ImageSequenceFrameSource::from_path(path)?))
        }
        SourceKind::Camera => {
            #[cfg(feature = "camera-native")]
            {
                Ok(Box::new(asciikai_vision::camera::NokhwaCameraSource::open(
                    &cfg.camera,
                )?))
            }
            #[cfg(not(feature = "camera-native"))]
            {
                Err(CoreError::Vision(
                    "camera source requires building with `--features camera-native`".to_string(),
                ))
            }
        }
    }
}

fn build_detector(cfg: &AppConfig) -> Box<dyn PersonDetector> {
    let model_path = Path::new(&cfg.detection.person_model_path);
    if model_path.exists() {
        match YoloOnnxDetector::from_file(model_path, cfg.detection.clone()) {
            Ok(det) => {
                info!(path = %model_path.display(), "YOLO ONNX detector initialized");
                return Box::new(det);
            }
            Err(err) => {
                warn!(error = %err, "failed to load YOLO ONNX model; falling back to SyntheticColorDetector");
            }
        }
    } else {
        info!(
            path = %model_path.display(),
            "YOLO ONNX model not found; using SyntheticColorDetector for prototype run"
        );
    }
    Box::new(SyntheticColorDetector::new(cfg.detection.clone()))
}

/// Phase 1 パイプライン実行結果サマリー。
#[derive(Debug, Clone)]
struct PrototypeStats {
    frames_processed: u64,
    avg_detect_ms: f64,
    avg_track_ms: f64,
    avg_total_ms: f64,
    last_track_count: usize,
    total_diff_cells: usize,
}

fn run_phase1_prototype(
    cfg: &AppConfig,
    source: &mut dyn FrameSource,
    detector: &mut dyn PersonDetector,
    frames: u64,
) -> Result<PrototypeStats> {
    let mut tracker = ByteTracker::new(cfg.tracking.clone(), cfg.detection.max_persons);
    let renderer = LiveAsciiRenderer::new(cfg.render.clone());
    let mut prev_grid = renderer.render(&[]);

    let mut sum_detect_ms = 0.0_f64;
    let mut sum_track_ms = 0.0_f64;
    let mut sum_total_ms = 0.0_f64;
    let mut last_track_count = 0_usize;
    let mut total_diff_cells = 0_usize;

    for frame_idx in 0..frames {
        let t0 = Instant::now();
        let frame = source.next_frame()?;

        let t_det = Instant::now();
        let detections = detector.detect(&frame)?;
        let detect_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let t_trk = Instant::now();
        let tracks = tracker.update(&detections);
        let track_ms = t_trk.elapsed().as_secs_f64() * 1000.0;

        let layers: Vec<RenderLayer<'_>> = tracks
            .iter()
            .map(|t| RenderLayer {
                bbox: t.bbox,
                sprite: None,
            })
            .collect();
        let grid = renderer.render(&layers);
        let diffs = diff_grids(&prev_grid, &grid);
        prev_grid = grid;

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        sum_detect_ms += detect_ms;
        sum_track_ms += track_ms;
        sum_total_ms += total_ms;
        last_track_count = tracks.len();
        total_diff_cells += diffs.len();

        if frame_idx == 0 || (frame_idx + 1) % 10 == 0 {
            let ids: Vec<u64> = tracks.iter().map(|t| t.track_id.0).collect();
            info!(
                frame = frame_idx,
                tracks = tracks.len(),
                track_ids = ?ids,
                detect_ms = format_args!("{detect_ms:.2}"),
                track_ms = format_args!("{track_ms:.2}"),
                diff_cells = diffs.len(),
                "frame processed"
            );
        }
    }

    let denom = frames.max(1) as f64;
    Ok(PrototypeStats {
        frames_processed: frames,
        avg_detect_ms: sum_detect_ms / denom,
        avg_track_ms: sum_track_ms / denom,
        avg_total_ms: sum_total_ms / denom,
        last_track_count,
        total_diff_cells,
    })
}

fn main() -> std::process::ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    let mut cfg = match load_app_config(&cli.config, &cli.themes, cli.theme.as_deref()) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("configuration error: {err}");
            return std::process::ExitCode::FAILURE;
        }
    };
    if let Some(max_p) = cli.max_persons {
        cfg.detection.max_persons = max_p.clamp(1, 4);
        cfg.reid.max_persons = cfg.detection.max_persons;
    }

    let mut source = match build_frame_source(&cli, &cfg) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("frame source error: {err}");
            return std::process::ExitCode::FAILURE;
        }
    };
    let mut detector = build_detector(&cfg);

    let prompt = build_tachie_prompt(&cfg.generation);
    let keys = RedisKeys::new(&cfg.redis.key_prefix);

    match run_phase1_prototype(&cfg, source.as_mut(), detector.as_mut(), cli.frames) {
        Ok(stats) => {
            println!(
                "asciikai v{} (Phase 1 vision + ByteTrack prototype)",
                env!("CARGO_PKG_VERSION")
            );
            println!("  model          : {}", cfg.generation.model);
            println!(
                "  theme          : {} ({})",
                cfg.generation.theme.display_name, cfg.generation.theme.key
            );
            println!("  prompt         : {prompt}");
            println!("  redis_index    : {}", keys.active_index_key());
            println!("  frames         : {}", stats.frames_processed);
            println!(
                "  active_tracks  : {} (max {})",
                stats.last_track_count, cfg.detection.max_persons
            );
            println!("  avg_detect_ms  : {:.3} ms", stats.avg_detect_ms);
            println!("  avg_track_ms   : {:.3} ms", stats.avg_track_ms);
            println!("  avg_total_ms   : {:.3} ms", stats.avg_total_ms);
            println!("  total_diffs    : {} cells", stats.total_diff_cells);
            std::process::ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("pipeline error: {err}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_repo_default_and_themes_toml() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let cfg = load_app_config(
            &root.join("config/default.toml"),
            &root.join("config/themes.toml"),
            Some("cyberpunk-tokyo"),
        )
        .unwrap();

        assert_eq!(cfg.detection.max_persons, 4);
        assert_eq!(cfg.generation.model, "gemini-nano-banana-3");
        assert_eq!(cfg.generation.theme.key, "cyberpunk-tokyo");
        assert_eq!(cfg.generation.theme.display_name, "サイバーパンク");
        assert_eq!(cfg.render.title_masks.len(), 1);
    }

    #[test]
    fn phase1_prototype_runs_30_frames_within_latency_budget() {
        let cfg = AppConfig::default();
        let mut src = SyntheticFrameSource::default_demo(320, 180);
        let mut detector = SyntheticColorDetector::new(cfg.detection.clone());

        let stats = run_phase1_prototype(&cfg, &mut src, &mut detector, 30).unwrap();
        assert_eq!(stats.frames_processed, 30);
        assert_eq!(stats.last_track_count, 4);
        // 検出 + 追跡が設計書バジェット (15ms) を余裕をもって下回ること
        assert!(stats.avg_detect_ms + stats.avg_track_ms < 15.0);
        assert!(stats.total_diff_cells > 0);
    }
}
