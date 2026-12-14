//! `asciikai-app` — Live-ASCII メディアアート作品のバイナリエントリポイント。
//!
//! Phase 2 では、カメラ / 画像 / 合成ソース取得 → YOLO ONNX（または合成）検出 →
//! ByteTrack 短期追跡 → 顔アライメント・embedding 平均化・Redis 耐障害ストア連携 ReID を統合実行する。

use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use asciikai_core::traits::{
    AsciiRenderer, FeatureExtractor, FrameSource, PersonDetector, PersonStore, RenderLayer, Tracker,
};
use asciikai_core::{AppConfig, CoreError, Result, ThemeCatalog};
use asciikai_gen::build_tachie_prompt;
use asciikai_render::{LiveAsciiRenderer, diff_grids};
use asciikai_store::{RedisKeys, ResilientPersonStore};
use asciikai_vision::{
    ByteTracker, DeterministicFeatureExtractor, ImageSequenceFrameSource, OnnxFeatureExtractor,
    ReIdCoordinator, ReIdEvent, SyntheticColorDetector, SyntheticFrameSource, YoloOnnxDetector,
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
    /// 処理フレーム数。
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
            "YOLO ONNX model not found; using SyntheticColorDetector"
        );
    }
    Box::new(SyntheticColorDetector::new(cfg.detection.clone()))
}

fn build_feature_extractor(cfg: &AppConfig) -> Box<dyn FeatureExtractor> {
    let face_path = Path::new(&cfg.detection.face_model_path);
    let body_path = (!cfg.detection.body_model_path.is_empty())
        .then(|| Path::new(&cfg.detection.body_model_path));

    if face_path.exists() {
        match OnnxFeatureExtractor::from_files(face_path, body_path) {
            Ok(ext) => {
                info!(path = %face_path.display(), "ONNX face/body feature extractor initialized");
                return Box::new(ext);
            }
            Err(err) => {
                warn!(error = %err, "failed to load face ONNX model; falling back to DeterministicFeatureExtractor");
            }
        }
    } else {
        info!(
            path = %face_path.display(),
            "face ONNX model not found; using DeterministicFeatureExtractor"
        );
    }
    Box::new(DeterministicFeatureExtractor::new(body_path.is_some()))
}

/// Phase 2 統合パイプライン実行結果サマリー。
#[derive(Debug, Clone)]
struct PipelineStats {
    frames_processed: u64,
    avg_detect_ms: f64,
    avg_track_ms: f64,
    avg_reid_ms: f64,
    avg_total_ms: f64,
    last_track_count: usize,
    new_persons: usize,
    reidentified_persons: usize,
    total_diff_cells: usize,
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn run_vision_reid_pipeline(
    cfg: &AppConfig,
    source: &mut dyn FrameSource,
    detector: &mut dyn PersonDetector,
    extractor: &mut dyn FeatureExtractor,
    store: &mut dyn PersonStore,
    frames: u64,
) -> Result<PipelineStats> {
    let mut tracker = ByteTracker::new(cfg.tracking.clone(), cfg.detection.max_persons);
    let mut reid = ReIdCoordinator::new(
        cfg.reid.clone(),
        cfg.detection.min_confidence,
        cfg.redis.max_candidates,
        cfg.generation.include_body_crop,
    );
    let renderer = LiveAsciiRenderer::new(cfg.render.clone());
    let mut prev_grid = renderer.render(&[]);

    let mut sum_detect_ms = 0.0_f64;
    let mut sum_track_ms = 0.0_f64;
    let mut sum_reid_ms = 0.0_f64;
    let mut sum_total_ms = 0.0_f64;
    let mut last_track_count = 0_usize;
    let mut new_persons = 0_usize;
    let mut reidentified_persons = 0_usize;
    let mut total_diff_cells = 0_usize;

    let base_ts = now_epoch_ms();
    let frame_step_ms = (1000 / cfg.camera.target_fps.max(1)) as i64;

    for frame_idx in 0..frames {
        let t0 = Instant::now();
        let frame = source.next_frame()?;

        let t_det = Instant::now();
        let detections = detector.detect(&frame)?;
        let detect_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let t_trk = Instant::now();
        let mut tracks = tracker.update(&detections);
        let track_ms = t_trk.elapsed().as_secs_f64() * 1000.0;

        let t_reid = Instant::now();
        let ts_ms = base_ts + (frame_idx as i64) * frame_step_ms;
        let events = reid.process_frame(&frame, &mut tracks, ts_ms, extractor, store)?;
        for ev in &events {
            match ev {
                ReIdEvent::NewPerson {
                    track_id,
                    person_id,
                    ..
                } => {
                    new_persons += 1;
                    tracker.assign_person_id(*track_id, person_id.clone());
                    info!(
                        track_id = track_id.0,
                        person_id = person_id.as_str(),
                        "new person registered"
                    );
                }
                ReIdEvent::Reidentified {
                    track_id,
                    person_id,
                    score,
                    has_tachie,
                } => {
                    reidentified_persons += 1;
                    tracker.assign_person_id(*track_id, person_id.clone());
                    info!(
                        track_id = track_id.0,
                        person_id = person_id.as_str(),
                        score = format_args!("{score:.3}"),
                        has_tachie,
                        "person reidentified"
                    );
                }
                ReIdEvent::Refreshed { .. } => {}
            }
        }
        let reid_ms = t_reid.elapsed().as_secs_f64() * 1000.0;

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
        sum_reid_ms += reid_ms;
        sum_total_ms += total_ms;
        last_track_count = tracks.len();
        total_diff_cells += diffs.len();
    }

    let denom = frames.max(1) as f64;
    Ok(PipelineStats {
        frames_processed: frames,
        avg_detect_ms: sum_detect_ms / denom,
        avg_track_ms: sum_track_ms / denom,
        avg_reid_ms: sum_reid_ms / denom,
        avg_total_ms: sum_total_ms / denom,
        last_track_count,
        new_persons,
        reidentified_persons,
        total_diff_cells,
    })
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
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
    let mut extractor = build_feature_extractor(&cfg);
    let mut store = ResilientPersonStore::connect_or_fallback(&cfg.redis).await;

    let prompt = build_tachie_prompt(&cfg.generation);
    let keys = RedisKeys::new(&cfg.redis.key_prefix);

    match run_vision_reid_pipeline(
        &cfg,
        source.as_mut(),
        detector.as_mut(),
        extractor.as_mut(),
        &mut store,
        cli.frames,
    ) {
        Ok(stats) => {
            println!(
                "asciikai v{} (Phase 2 vision + ReID + Redis)",
                env!("CARGO_PKG_VERSION")
            );
            println!("  model          : {}", cfg.generation.model);
            println!(
                "  theme          : {} ({})",
                cfg.generation.theme.display_name, cfg.generation.theme.key
            );
            println!("  prompt         : {prompt}");
            println!(
                "  redis          : {} (degraded_fallback={})",
                keys.active_index_key(),
                store.is_degraded()
            );
            println!("  frames         : {}", stats.frames_processed);
            println!(
                "  active_tracks  : {} (max {})",
                stats.last_track_count, cfg.detection.max_persons
            );
            println!(
                "  reid_events    : new={}, reidentified={}",
                stats.new_persons, stats.reidentified_persons
            );
            println!("  avg_detect_ms  : {:.3} ms", stats.avg_detect_ms);
            println!("  avg_track_ms   : {:.3} ms", stats.avg_track_ms);
            println!("  avg_reid_ms    : {:.3} ms", stats.avg_reid_ms);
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
    use asciikai_vision::SyntheticActor;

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
    fn phase2_pipeline_registers_and_reidentifies_returning_person() {
        let mut cfg = AppConfig::default();
        cfg.reid.min_stable_frames = 3;
        cfg.reid.min_face_px = 16;
        cfg.tracking.max_lost_frames = 3;

        // 人物 A が 0..10 で出現 → 10..20 で退出（ByteTrack が破棄）→ 20..32 で再出現
        let actors = vec![
            SyntheticActor {
                start_x: 0.25,
                start_y: 0.15,
                width: 0.26,
                height: 0.68,
                vx: 0.002,
                color: [220, 80, 90],
                appear_frame: 0,
                disappear_frame: 10,
            },
            SyntheticActor {
                start_x: 0.27,
                start_y: 0.15,
                width: 0.26,
                height: 0.68,
                vx: 0.002,
                color: [220, 80, 90],
                appear_frame: 20,
                disappear_frame: 0,
            },
        ];

        let mut src = SyntheticFrameSource::new(320, 240, actors);
        let mut detector = SyntheticColorDetector::new(cfg.detection.clone());
        let mut extractor = DeterministicFeatureExtractor::new(true);
        let mut store = ResilientPersonStore::in_memory();

        let stats = run_vision_reid_pipeline(
            &cfg,
            &mut src,
            &mut detector,
            &mut extractor,
            &mut store,
            32,
        )
        .unwrap();

        assert_eq!(stats.new_persons, 1);
        assert_eq!(stats.reidentified_persons, 1);
        assert!(stats.avg_detect_ms + stats.avg_track_ms + stats.avg_reid_ms < 20.0);
    }
}
