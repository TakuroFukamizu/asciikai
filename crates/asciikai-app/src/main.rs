//! `asciikai-app` — Live-ASCII メディアアート作品のバイナリエントリポイント。
//!
//! Phase 4 では、Vision + ByteTrack + ReID + Redis + Nano Banana 3 非同期生成に加え、
//! 強化された Live-ASCII レンダラ（アスペクト比補正・複数タイトルマスク・プレースホルダーアニメーション・
//! 差分更新）と `winit`/`wgpu` ネイティブ表示／ANSI ターミナル表示／ヘッドレス表示を統合する。

mod display;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use asciikai_core::traits::{
    FeatureExtractor, FrameSource, GenerationInput, PersonDetector, PersonStore, RenderLayer,
    Tracker,
};
use asciikai_core::{AppConfig, CoreError, Result, ThemeCatalog};
use asciikai_gen::{
    AsyncTachieClient, GenerationManager, NanoBananaClient, SyntheticTachieClient,
    build_tachie_prompt,
};
use asciikai_render::{AsciiDiffTracker, LiveAsciiRenderer};
use asciikai_store::{RedisKeys, ResilientPersonStore};
use asciikai_vision::{
    ByteTracker, DeterministicFeatureExtractor, ImageSequenceFrameSource, OnnxFeatureExtractor,
    ReIdCoordinator, ReIdEvent, SyntheticColorDetector, SyntheticFrameSource, YoloOnnxDetector,
};
use clap::{Parser, ValueEnum};
use display::{CellInstanceBuffer, DisplayMode, present_terminal_frame, run_wgpu_window};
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
    /// 表示バックエンド（`wgpu` / `terminal` / `headless`）。
    #[arg(long, value_enum, default_value_t = DisplayMode::Headless)]
    display: DisplayMode,
    /// `wgpu` 表示時にフルスクリーン（プロジェクター投影向け）で起動する。
    #[arg(long, default_value_t = false)]
    fullscreen: bool,
    /// 処理フレーム数（`0` は無制限、`wgpu` 表示時のデフォルト用途）。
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
    avg_render_ms: f64,
    avg_total_ms: f64,
    last_track_count: usize,
    new_persons: usize,
    reidentified_persons: usize,
    api_submitted: usize,
    api_succeeded: usize,
    cache_hits: usize,
    total_diff_cells: usize,
    gpu_diff_bytes_ratio: f64,
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// 1 フレーム単位で実行可能な統合パイプラインエンジン。
struct LivePipeline<'a> {
    source: &'a mut dyn FrameSource,
    detector: &'a mut dyn PersonDetector,
    extractor: &'a mut dyn FeatureExtractor,
    store: &'a mut dyn PersonStore,
    tracker: ByteTracker,
    reid: ReIdCoordinator,
    gen_manager: GenerationManager,
    renderer: LiveAsciiRenderer,
    diff_tracker: AsciiDiffTracker,
    gpu_mirror: CellInstanceBuffer,
    base_ts_ms: i64,
    frame_step_ms: i64,
    frame_index: u64,
    sum_detect_ms: f64,
    sum_track_ms: f64,
    sum_reid_ms: f64,
    sum_render_ms: f64,
    sum_total_ms: f64,
    last_track_count: usize,
    new_persons: usize,
    reidentified_persons: usize,
    total_diff_cells: usize,
    total_uploaded_bytes: usize,
}

impl<'a> LivePipeline<'a> {
    fn new(
        cfg: &AppConfig,
        source: &'a mut dyn FrameSource,
        detector: &'a mut dyn PersonDetector,
        extractor: &'a mut dyn FeatureExtractor,
        store: &'a mut dyn PersonStore,
        tachie_client: Arc<dyn AsyncTachieClient>,
    ) -> Self {
        let tracker = ByteTracker::new(cfg.tracking.clone(), cfg.detection.max_persons);
        let reid = ReIdCoordinator::new(
            cfg.reid.clone(),
            cfg.detection.min_confidence,
            cfg.redis.max_candidates,
            cfg.generation.include_body_crop,
        );
        let gen_manager = GenerationManager::new(
            tachie_client,
            cfg.generation.max_concurrent_generations,
            cfg.generation.max_generations_per_session,
        );
        let renderer = LiveAsciiRenderer::new(cfg.render.clone());
        let diff_tracker = AsciiDiffTracker::new(cfg.render.grid_width, cfg.render.grid_height);
        let gpu_mirror = CellInstanceBuffer::new(cfg.render.grid_width, cfg.render.grid_height);
        let frame_step_ms = (1000 / cfg.camera.target_fps.max(1)) as i64;

        Self {
            source,
            detector,
            extractor,
            store,
            tracker,
            reid,
            gen_manager,
            renderer,
            diff_tracker,
            gpu_mirror,
            base_ts_ms: now_epoch_ms(),
            frame_step_ms,
            frame_index: 0,
            sum_detect_ms: 0.0,
            sum_track_ms: 0.0,
            sum_reid_ms: 0.0,
            sum_render_ms: 0.0,
            sum_total_ms: 0.0,
            last_track_count: 0,
            new_persons: 0,
            reidentified_persons: 0,
            total_diff_cells: 0,
            total_uploaded_bytes: 0,
        }
    }

    /// 1 フレーム分を実行し、差分セル一覧を返す。
    fn step(&mut self) -> Result<Vec<asciikai_core::CellDiff>> {
        let t0 = Instant::now();
        let frame = self.source.next_frame()?;

        let t_det = Instant::now();
        let detections = self.detector.detect(&frame)?;
        let detect_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let t_trk = Instant::now();
        let mut tracks = self.tracker.update(&detections);
        let track_ms = t_trk.elapsed().as_secs_f64() * 1000.0;

        let t_reid = Instant::now();
        let ts_ms = self.base_ts_ms + (self.frame_index as i64) * self.frame_step_ms;
        let events =
            self.reid
                .process_frame(&frame, &mut tracks, ts_ms, self.extractor, self.store)?;
        for ev in events {
            match ev {
                ReIdEvent::NewPerson {
                    track_id,
                    person_id,
                    face_crop_jpeg,
                    body_crop_jpeg,
                } => {
                    self.new_persons += 1;
                    self.tracker.assign_person_id(track_id, person_id.clone());
                    let status = self.gen_manager.submit_if_needed(GenerationInput {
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
                    self.reidentified_persons += 1;
                    self.tracker.assign_person_id(track_id, person_id.clone());
                    if has_tachie
                        && let Some(rec) = self.store.get_person(&person_id)?
                        && let Some(png) = rec.tachie_png
                        && let Err(err) = self.gen_manager.hydrate_from_cache(&person_id, png)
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

        for (pid, png_bytes) in self.gen_manager.poll_completed() {
            if let Err(err) = self.store.save_tachie(&pid, png_bytes) {
                warn!(person_id = pid.as_str(), error = %err, "failed to persist generated tachie");
            }
        }

        let t_rnd = Instant::now();
        let layers: Vec<RenderLayer<'_>> = tracks
            .iter()
            .map(|t| {
                let sprite = t
                    .person_id
                    .as_ref()
                    .and_then(|pid| self.gen_manager.sprite_for(pid));
                RenderLayer {
                    bbox: t.bbox,
                    sprite,
                }
            })
            .collect();
        let grid = self.renderer.render_frame(&layers, self.frame_index);
        let (diffs, _ranges) = self.diff_tracker.update(grid);
        let uploaded_ranges = self.gpu_mirror.apply_diffs(&diffs);
        for range in uploaded_ranges {
            let (_off, bytes) = self.gpu_mirror.range_bytes(range);
            self.total_uploaded_bytes += bytes.len();
        }
        let render_ms = t_rnd.elapsed().as_secs_f64() * 1000.0;

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.sum_detect_ms += detect_ms;
        self.sum_track_ms += track_ms;
        self.sum_reid_ms += reid_ms;
        self.sum_render_ms += render_ms;
        self.sum_total_ms += total_ms;
        self.last_track_count = tracks.len();
        self.total_diff_cells += diffs.len();
        self.frame_index += 1;

        Ok(diffs)
    }

    fn flush_completed_generations(&mut self) {
        for (pid, png_bytes) in self.gen_manager.poll_completed() {
            let _ = self.store.save_tachie(&pid, png_bytes);
        }
    }

    fn stats(&self) -> PipelineStats {
        let denom = self.frame_index.max(1) as f64;
        let full_frame_bytes = self.gpu_mirror.as_bytes().len().max(1) as f64;
        let gpu_diff_bytes_ratio = self.total_uploaded_bytes as f64 / (full_frame_bytes * denom);

        PipelineStats {
            frames_processed: self.frame_index,
            avg_detect_ms: self.sum_detect_ms / denom,
            avg_track_ms: self.sum_track_ms / denom,
            avg_reid_ms: self.sum_reid_ms / denom,
            avg_render_ms: self.sum_render_ms / denom,
            avg_total_ms: self.sum_total_ms / denom,
            last_track_count: self.last_track_count,
            new_persons: self.new_persons,
            reidentified_persons: self.reidentified_persons,
            api_submitted: self.gen_manager.total_submitted(),
            api_succeeded: self.gen_manager.total_succeeded(),
            cache_hits: self.gen_manager.total_cache_hits(),
            total_diff_cells: self.total_diff_cells,
            gpu_diff_bytes_ratio,
        }
    }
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
    let is_degraded = store.is_degraded();

    let mut pipeline = LivePipeline::new(
        &cfg,
        source.as_mut(),
        detector.as_mut(),
        extractor.as_mut(),
        &mut store,
        client,
    );

    let run_result: Result<()> = match cli.display {
        DisplayMode::Wgpu => {
            let max_frames = cli.frames;
            run_wgpu_window(
                cfg.render.grid_width,
                cfg.render.grid_height,
                cli.fullscreen,
                || {
                    if max_frames > 0 && pipeline.frame_index >= max_frames {
                        return Ok(None);
                    }
                    let diffs = pipeline.step()?;
                    Ok(Some(diffs))
                },
            )
        }
        DisplayMode::Terminal | DisplayMode::Headless => {
            let max_frames = if cli.frames == 0 { 30 } else { cli.frames };
            let mut outcome = Ok(());
            for _ in 0..max_frames {
                if let Err(err) = pipeline.step() {
                    outcome = Err(err);
                    break;
                }
                if cli.display == DisplayMode::Terminal
                    && let Err(err) = present_terminal_frame(pipeline.diff_tracker.current())
                {
                    outcome = Err(err);
                    break;
                }
                tokio::task::yield_now().await;
            }
            tokio::time::sleep(Duration::from_millis(40)).await;
            pipeline.flush_completed_generations();
            outcome
        }
    };

    match run_result {
        Ok(()) => {
            let stats = pipeline.stats();
            println!(
                "asciikai v{} (Phase 4 Live-ASCII + winit/wgpu display)",
                env!("CARGO_PKG_VERSION")
            );
            println!(
                "  display        : {:?} (fullscreen={})",
                cli.display, cli.fullscreen
            );
            println!("  model          : {}", cfg.generation.model);
            println!(
                "  theme          : {} ({})",
                cfg.generation.theme.display_name, cfg.generation.theme.key
            );
            println!("  prompt         : {prompt}");
            println!(
                "  redis          : {} (degraded_fallback={is_degraded})",
                keys.active_index_key(),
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
            println!("  avg_render_ms  : {:.3} ms", stats.avg_render_ms);
            println!("  avg_total_ms   : {:.3} ms", stats.avg_total_ms);
            println!(
                "  diff_upload    : {} cells (avg {:.1}% of full GPU buffer)",
                stats.total_diff_cells,
                stats.gpu_diff_bytes_ratio * 100.0
            );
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
    use asciikai_core::AsciiCell;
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
    async fn phase4_pipeline_preserves_title_masks_and_reduces_gpu_diff_bandwidth() {
        let mut cfg = AppConfig::default();
        cfg.reid.min_stable_frames = 3;
        cfg.reid.min_face_px = 16;
        cfg.tracking.max_lost_frames = 3;

        let actors = vec![
            SyntheticActor {
                start_x: 0.25,
                start_y: 0.02, // タイトルマスク領域に重なる配置
                width: 0.28,
                height: 0.80,
                vx: 0.002,
                color: [220, 80, 90],
                appear_frame: 0,
                disappear_frame: 10,
            },
            SyntheticActor {
                start_x: 0.27,
                start_y: 0.02,
                width: 0.28,
                height: 0.80,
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

        let mut pipeline = LivePipeline::new(
            &cfg,
            &mut src,
            &mut detector,
            &mut extractor,
            &mut store,
            client,
        );

        for _ in 0..35 {
            let _ = pipeline.step().unwrap();
            // 毎フレーム、タイトル矩形マスク領域に ASCII 文字が一切侵入しないことを検証
            let grid = pipeline.diff_tracker.current();
            for mask in &cfg.render.title_masks {
                for row in mask.y..(mask.y + mask.height) {
                    for col in mask.x..(mask.x + mask.width) {
                        assert_eq!(grid.get(col, row), Some(AsciiCell::BLANK));
                    }
                }
            }
            tokio::task::yield_now().await;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
        pipeline.flush_completed_generations();

        let stats = pipeline.stats();
        assert_eq!(stats.new_persons, 1);
        assert_eq!(stats.reidentified_persons, 1);
        assert_eq!(stats.api_submitted, 1);
        assert_eq!(stats.api_succeeded, 1);
        // 差分更新によりフル転送比を大幅に削減できていること
        assert!(stats.gpu_diff_bytes_ratio < 0.25);
        assert!(stats.avg_render_ms < 5.0);
    }
}
