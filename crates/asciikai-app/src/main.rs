//! `asciikai-app` — Live-ASCII メディアアート作品のバイナリエントリポイント。
//!
//! Phase 3 では、Vision + ByteTrack + ReID + Redis 耐障害ストアに加え、
//! Nano Banana 3 非同期立ち絵生成・透過 PNG キャッシュ・プレースホルダー遷移を統合する。

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use asciikai_core::traits::{
    AsciiRenderer, FeatureExtractor, FrameSource, GenerationInput, PersonDetector, PersonStore,
    RenderLayer, Tracker,
};
use asciikai_core::{AppConfig, CoreError, Result, ThemeCatalog};
use asciikai_gen::{
    AsyncTachieClient, GenerationManager, NanoBananaClient, SyntheticTachieClient,
    build_tachie_prompt,
};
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

    if let Some(theme_key) = theme_override.map(ToOwned::to_owned).or_else(|| {
        std::env::var("ASCIIKAI_THEME")
            .ok()
            .filter(|s| !s.is_empty())
    }) {
        cfg.generation.theme_key = theme_key;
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

fn build_tachie_client(cfg: &AppConfig) -> Arc<dyn AsyncTachieClient> {
    match NanoBananaClient::from_env(cfg.generation.clone()) {
        Ok(client) => {
            info!(model = %cfg.generation.model, "Nano Banana 3 direct Gemini API client ready");
            Arc::new(client)
        }
        Err(_) => {
            info!("GEMINI_API_KEY not set; using SyntheticTachieClient for offline mode");
            Arc::new(SyntheticTachieClient::new(
                cfg.generation.clone(),
                Duration::from_millis(20),
            ))
        }
    }
}

/// パイプライン実行結果サマリー。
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
    api_submitted: usize,
    api_succeeded: usize,
    cache_hits: usize,
    total_diff_cells: usize,
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

struct PipelineComponents<'a> {
    source: &'a mut dyn FrameSource,
    detector: &'a mut dyn PersonDetector,
    extractor: &'a mut dyn FeatureExtractor,
    store: &'a mut dyn PersonStore,
    tachie_client: Arc<dyn AsyncTachieClient>,
}

async fn run_pipeline_with_generation(
    cfg: &AppConfig,
    comp: PipelineComponents<'_>,
    frames: u64,
    yield_per_frame: bool,
) -> Result<PipelineStats> {
    let mut tracker = ByteTracker::new(cfg.tracking.clone(), cfg.detection.max_persons);
    let mut reid = ReIdCoordinator::new(
        cfg.reid.clone(),
        cfg.detection.min_confidence,
        cfg.redis.max_candidates,
        cfg.generation.include_body_crop,
    );
    let mut gen_manager = GenerationManager::new(
        comp.tachie_client,
        cfg.generation.max_concurrent_generations,
        cfg.generation.max_generations_per_session,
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
        let frame = comp.source.next_frame()?;

        let t_det = Instant::now();
        let detections = comp.detector.detect(&frame)?;
        let detect_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let t_trk = Instant::now();
        let mut tracks = tracker.update(&detections);
        let track_ms = t_trk.elapsed().as_secs_f64() * 1000.0;

        let t_reid = Instant::now();
        let ts_ms = base_ts + (frame_idx as i64) * frame_step_ms;
        let events = reid.process_frame(&frame, &mut tracks, ts_ms, comp.extractor, comp.store)?;
        for ev in events {
            match ev {
                ReIdEvent::NewPerson {
                    track_id,
                    person_id,
                    face_crop_jpeg,
                    body_crop_jpeg,
                } => {
                    new_persons += 1;
                    tracker.assign_person_id(track_id, person_id.clone());
                    let status = gen_manager.submit_if_needed(GenerationInput {
                        person_id: person_id.clone(),
                        face_crop_jpeg,
                        body_crop_jpeg,
                    });
                    info!(
                        track_id = track_id.0,
                        person_id = person_id.as_str(),
                        gen_status = ?status,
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
                    tracker.assign_person_id(track_id, person_id.clone());
                    if has_tachie
                        && let Some(rec) = comp.store.get_person(&person_id)?
                        && let Some(png) = rec.tachie_png
                        && let Err(err) = gen_manager.hydrate_from_cache(&person_id, png)
                    {
                        warn!(person_id = person_id.as_str(), error = %err, "failed to hydrate cached PNG");
                    }
                    info!(
                        track_id = track_id.0,
                        person_id = person_id.as_str(),
                        score = format_args!("{score:.3}"),
                        has_tachie,
                        "person reidentified (cache reused)"
                    );
                }
                ReIdEvent::Refreshed { .. } => {}
            }
        }
        let reid_ms = t_reid.elapsed().as_secs_f64() * 1000.0;

        // 非同期生成の完了をノンブロッキングで回収し Redis / Store へキャッシュ保存
        for (pid, png_bytes) in gen_manager.poll_completed() {
            if let Err(err) = comp.store.save_tachie(&pid, png_bytes) {
                warn!(person_id = pid.as_str(), error = %err, "failed to persist generated tachie");
            }
        }

        // 生成中は sprite = None（プレースホルダー描画）、完了後は本立ち絵を描画
        let layers: Vec<RenderLayer<'_>> = tracks
            .iter()
            .map(|t| {
                let sprite = t
                    .person_id
                    .as_ref()
                    .and_then(|pid| gen_manager.sprite_for(pid));
                RenderLayer {
                    bbox: t.bbox,
                    sprite,
                }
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

        if yield_per_frame {
            tokio::task::yield_now().await;
        }
    }

    // テスト・プロトタイプ終了時に完了済みジョブを最終回収
    tokio::time::sleep(Duration::from_millis(40)).await;
    for (pid, png_bytes) in gen_manager.poll_completed() {
        let _ = comp.store.save_tachie(&pid, png_bytes);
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
        api_submitted: gen_manager.total_submitted(),
        api_succeeded: gen_manager.total_succeeded(),
        cache_hits: gen_manager.total_cache_hits(),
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
    let client = build_tachie_client(&cfg);

    let prompt = build_tachie_prompt(&cfg.generation);
    let keys = RedisKeys::new(&cfg.redis.key_prefix);

    match run_pipeline_with_generation(
        &cfg,
        PipelineComponents {
            source: source.as_mut(),
            detector: detector.as_mut(),
            extractor: extractor.as_mut(),
            store: &mut store,
            tachie_client: client,
        },
        cli.frames,
        true,
    )
    .await
    {
        Ok(stats) => {
            println!(
                "asciikai v{} (Phase 3 vision + ReID + Redis + Nano Banana 3)",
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
            println!(
                "  generation     : submitted={}, succeeded={}, cache_hits={}",
                stats.api_submitted, stats.api_succeeded, stats.cache_hits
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

    #[tokio::test]
    async fn phase3_generates_only_once_and_reuses_cache_on_reappearance() {
        let mut cfg = AppConfig::default();
        cfg.reid.min_stable_frames = 3;
        cfg.reid.min_face_px = 16;
        cfg.tracking.max_lost_frames = 3;

        // 人物 A: 0..10 で初出現 → 10..20 で退出 → 20..35 で再出現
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
        let client = Arc::new(SyntheticTachieClient::new(
            cfg.generation.clone(),
            Duration::ZERO,
        ));

        let stats = run_pipeline_with_generation(
            &cfg,
            PipelineComponents {
                source: &mut src,
                detector: &mut detector,
                extractor: &mut extractor,
                store: &mut store,
                tachie_client: client,
            },
            35,
            true,
        )
        .await
        .unwrap();

        assert_eq!(stats.new_persons, 1);
        assert_eq!(stats.reidentified_persons, 1);
        // 新規出現時の 1 回だけ生成され、再出現時はキャッシュ再利用（API 呼び出し増加なし）
        assert_eq!(stats.api_submitted, 1);
        assert_eq!(stats.api_succeeded, 1);
        assert!(stats.cache_hits >= 1);
    }
}
