//! `asciikai-app` — `asciikai` のバイナリエントリポイント。
//!
//! カメラ / 画像 / 合成ソース → YOLO ONNX 検出 → ByteTrack 短期追跡 →
//! 顔アライメント・選択的 embedding 平均化・Redis 耐障害 ReID → Nano Banana 3 非同期立ち絵生成 →
//! Live-ASCII 合成・タイトル回避・差分描画（`winit`/`wgpu` / ターミナル / ヘッドレス）を統合し、
//! 展示向け運用機能（デバッグオーバーレイ、テーマ切替・ホットリロード、Ctrl+C 安全終了、エラー自動復帰、
//! ステージ別 p50/p95/p99 ベンチマーク）を提供する。

mod display;
mod metrics;
mod overlay;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use asciikai_core::traits::{
    FeatureExtractor, FrameSource, GenerationInput, PersonDetector, PersonStore, RenderLayer,
    Tracker,
};
use asciikai_core::{
    AppConfig, CellDiff, CoreError, PersonId, PersonPose, Result, ThemeCatalog, Track, TrackId,
};
use asciikai_gen::{
    AsyncTachieClient, GenerationManager, NanoBananaClient, SyntheticTachieClient,
    build_tachie_prompt,
};
use asciikai_render::{AsciiDiffTracker, LiveAsciiRenderer};
use asciikai_store::{RedisKeys, ResilientPersonStore};
use asciikai_vision::{
    ByteTracker, DeterministicFeatureExtractor, ImageSequenceFrameSource, OnnxFeatureExtractor,
    PoseSmoother, ReIdCoordinator, ReIdEvent, SyntheticColorDetector, SyntheticFrameSource,
    YoloOnnxDetector, extract_sprite_rest_pose,
};
use clap::{Parser, ValueEnum};
use display::{
    CellInstanceBuffer, DisplayMode, RuntimeCommand, present_terminal_frame, run_wgpu_window,
};
use metrics::{FrameTiming, MetricsCollector};
use overlay::{
    DebugOverlayInfo, apply_api_error_banner, apply_debug_overlay, apply_generating_banner,
    apply_person_generating_tag,
};
use tracing::{info, warn};

/// 連続フレームエラーの自動復帰許容上限（展示運用時の瞬間カメラ抜け対策）。
const MAX_CONSECUTIVE_FRAME_ERRORS: u32 = 16;
/// 通常距離の人物が一瞬検出欠損した際に描画を保持する猶予フレーム数（約 0.27 秒 @ 30fps）。
const NORMAL_HOLD_FRAMES: u32 = 8;
/// カメラ近距離（bbox 面積 >= 0.30）で顔がアップになり検出が抜けた際の描画保持猶予（約 1.0 秒 @ 30fps）。
const CLOSEUP_HOLD_FRAMES: u32 = 30;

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
#[command(
    name = "asciikai",
    version,
    about = "Real-time Live-ASCII avatar renderer"
)]
struct Cli {
    /// 設定ファイルパス。
    #[arg(long, default_value = "config/default.toml")]
    config: PathBuf,
    /// テーマ定義ファイルパス。
    #[arg(long, default_value = "config/themes.toml")]
    themes: PathBuf,
    /// 服装テーマの上書きキー（例: isekai-fantasy, cyberpunk-tokyo）。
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
    /// 展示向けデバッグオーバーレイを初期表示する（`D` キーでも切替可能）。
    #[arg(long, default_value_t = false)]
    debug_overlay: bool,
    /// ステージ別 p50/p95/p99 ベンチマークレポートを出力する。
    #[arg(long, default_value_t = false)]
    benchmark: bool,
    /// 処理フレーム数（`0` は無制限）。
    #[arg(long, default_value_t = 30)]
    frames: u64,
    /// 追跡する最大人数（手前優先、1〜4人）。
    #[arg(long)]
    max_persons: Option<usize>,
}

/// `config/default.toml` と `config/themes.toml` を読み込み、`(AppConfig, ThemeCatalog)` を返す。
fn load_app_config(
    config_path: &Path,
    themes_path: &Path,
    theme_override: Option<&str>,
) -> Result<(AppConfig, ThemeCatalog)> {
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

    // 環境変数による上書き（REDIS_URL / ASCIIKAI_THEME）
    if let Ok(redis_url) = std::env::var("REDIS_URL")
        && !redis_url.trim().is_empty()
    {
        cfg.redis.url = redis_url;
    }

    if let Some(theme_key) = theme_override.map(ToOwned::to_owned).or_else(|| {
        std::env::var("ASCIIKAI_THEME")
            .ok()
            .filter(|s| !s.is_empty())
    }) {
        cfg.generation.theme_key = theme_key;
    }

    let catalog = if themes_path.exists() {
        let raw = std::fs::read_to_string(themes_path).map_err(|e| {
            CoreError::InvalidInput(format!("failed to read {}: {e}", themes_path.display()))
        })?;
        toml::from_str::<ThemeCatalog>(&raw).map_err(|e| {
            CoreError::InvalidInput(format!("failed to parse {}: {e}", themes_path.display()))
        })?
    } else {
        ThemeCatalog::default()
    };

    cfg.generation.apply_catalog(&catalog)?;
    Ok((cfg, catalog))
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
                // 近距離の顔アップ等で信頼度が下がった場合も ByteTrack Stage 2 で救済できるよう
                // low_score_threshold まで検出候補を通す
                let emit_conf = cfg
                    .tracking
                    .low_score_threshold
                    .min(cfg.detection.min_confidence);
                let det = det.with_emit_min_confidence(emit_conf);
                info!(
                    path = %model_path.display(),
                    emit_min_confidence = emit_conf,
                    "YOLO ONNX detector initialized"
                );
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

fn build_tachie_client(cfg: &AppConfig, simulated_delay: Duration) -> Arc<dyn AsyncTachieClient> {
    match NanoBananaClient::from_env(cfg.generation.clone()) {
        Ok(client) => {
            info!(model = %cfg.generation.model, "Nano Banana 3 direct Gemini API client ready");
            Arc::new(client)
        }
        Err(_) => {
            info!("GEMINI_API_KEY not set; using SyntheticTachieClient for offline mode");
            Arc::new(SyntheticTachieClient::new(
                cfg.generation.clone(),
                simulated_delay,
            ))
        }
    }
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn summarize_api_error(raw: &str) -> String {
    if raw.contains("limit: 0") || raw.contains("free_tier") {
        "QUOTA=0/BILLING".to_string()
    } else if raw.contains("401") || raw.contains("403") {
        "AUTH".to_string()
    } else if raw.contains("429") {
        "RATE-LIMIT".to_string()
    } else if raw.contains("400") {
        "BAD-REQ".to_string()
    } else {
        "API-ERR".to_string()
    }
}

/// 展示運用向けの全体統合パイプライン。
struct LivePipeline<'a> {
    cfg: AppConfig,
    catalog: ThemeCatalog,
    config_path: PathBuf,
    themes_path: PathBuf,
    source: &'a mut dyn FrameSource,
    detector: &'a mut dyn PersonDetector,
    extractor: &'a mut dyn FeatureExtractor,
    store: &'a mut dyn PersonStore,
    tracker: ByteTracker,
    pose_smoother: PoseSmoother,
    rest_poses: HashMap<PersonId, PersonPose>,
    /// 瞬間的な検出欠損（特に近距離の顔アップ）でキャラが点滅・消失するのを防ぐ描画保持キャッシュ。
    held_tracks: HashMap<TrackId, (Track, u32)>,
    reid: ReIdCoordinator,
    gen_manager: GenerationManager,
    renderer: LiveAsciiRenderer,
    diff_tracker: AsciiDiffTracker,
    gpu_mirror: CellInstanceBuffer,
    metrics: MetricsCollector,
    redis_degraded: bool,
    debug_overlay: bool,
    last_pose_active: bool,
    base_ts_ms: i64,
    frame_step_ms: i64,
    frame_index: u64,
    consecutive_errors: u32,
    last_track_count: usize,
    new_persons: usize,
    reidentified_persons: usize,
    total_diff_cells: usize,
    total_uploaded_bytes: usize,
}

struct PipelineInit<'a> {
    cfg: AppConfig,
    catalog: ThemeCatalog,
    config_path: PathBuf,
    themes_path: PathBuf,
    source: &'a mut dyn FrameSource,
    detector: &'a mut dyn PersonDetector,
    extractor: &'a mut dyn FeatureExtractor,
    store: &'a mut dyn PersonStore,
    tachie_client: Arc<dyn AsyncTachieClient>,
    redis_degraded: bool,
    debug_overlay: bool,
}

impl<'a> LivePipeline<'a> {
    fn new(init: PipelineInit<'a>) -> Self {
        let tracker = ByteTracker::new(init.cfg.tracking.clone(), init.cfg.detection.max_persons);
        let reid = ReIdCoordinator::new(
            init.cfg.reid.clone(),
            init.cfg.detection.min_confidence,
            init.cfg.redis.max_candidates,
            init.cfg.generation.include_body_crop,
        );
        let gen_manager = GenerationManager::new(
            init.tachie_client,
            init.cfg.generation.max_concurrent_generations,
            init.cfg.generation.max_generations_per_session,
        );
        let renderer = LiveAsciiRenderer::new(init.cfg.render.clone())
            .with_cell_aspect_ratio(0.67)
            .with_background_theme(Some(init.cfg.generation.theme.key.clone()));
        let diff_tracker =
            AsciiDiffTracker::new(init.cfg.render.grid_width, init.cfg.render.grid_height);
        let gpu_mirror =
            CellInstanceBuffer::new(init.cfg.render.grid_width, init.cfg.render.grid_height);
        let frame_step_ms = (1000 / init.cfg.camera.target_fps.max(1)) as i64;

        Self {
            cfg: init.cfg,
            catalog: init.catalog,
            config_path: init.config_path,
            themes_path: init.themes_path,
            source: init.source,
            detector: init.detector,
            extractor: init.extractor,
            store: init.store,
            tracker,
            pose_smoother: PoseSmoother::default(),
            rest_poses: HashMap::new(),
            held_tracks: HashMap::new(),
            reid,
            gen_manager,
            renderer,
            diff_tracker,
            gpu_mirror,
            metrics: MetricsCollector::new(1000),
            redis_degraded: init.redis_degraded,
            debug_overlay: init.debug_overlay,
            last_pose_active: false,
            base_ts_ms: now_epoch_ms(),
            frame_step_ms,
            frame_index: 0,
            consecutive_errors: 0,
            last_track_count: 0,
            new_persons: 0,
            reidentified_persons: 0,
            total_diff_cells: 0,
            total_uploaded_bytes: 0,
        }
    }

    /// 展示運用コマンド（デバッグ表示・テーマ切替・設定リロード）を即時反映する。
    fn handle_command(&mut self, cmd: RuntimeCommand) {
        match cmd {
            RuntimeCommand::ToggleDebugOverlay => {
                self.debug_overlay = !self.debug_overlay;
                info!(enabled = self.debug_overlay, "debug overlay toggled");
            }
            RuntimeCommand::CycleTheme => {
                let keys: Vec<String> = self.catalog.themes.keys().cloned().collect();
                if keys.len() > 1 {
                    let cur_idx = keys
                        .iter()
                        .position(|k| k == &self.cfg.generation.theme_key)
                        .unwrap_or(0);
                    let next_key = &keys[(cur_idx + 1) % keys.len()];
                    self.cfg.generation.theme_key = next_key.clone();
                    if let Err(err) = self.cfg.generation.apply_catalog(&self.catalog) {
                        warn!(error = %err, "failed to switch theme");
                    } else {
                        let new_client = build_tachie_client(&self.cfg, Duration::from_millis(20));
                        self.gen_manager.replace_client(new_client);
                        self.rest_poses.clear();
                        self.renderer
                            .set_background_theme(Some(self.cfg.generation.theme.key.clone()));
                        info!(
                            theme = %self.cfg.generation.theme.key,
                            display_name = %self.cfg.generation.theme.display_name,
                            "theme switched live (generation client & background updated)"
                        );
                    }
                }
            }
            RuntimeCommand::ReloadConfig => {
                let current_theme = self.cfg.generation.theme_key.clone();
                match load_app_config(
                    &self.config_path,
                    &self.themes_path,
                    Some(current_theme.as_str()),
                ) {
                    Ok((new_cfg, new_catalog)) => {
                        self.renderer = LiveAsciiRenderer::new(new_cfg.render.clone())
                            .with_cell_aspect_ratio(0.67)
                            .with_background_theme(Some(new_cfg.generation.theme.key.clone()));
                        self.cfg = new_cfg;
                        self.catalog = new_catalog;
                        info!("configuration hot-reloaded");
                    }
                    Err(err) => {
                        warn!(error = %err, "config hot-reload failed; keeping previous settings");
                    }
                }
            }
        }
    }

    /// 1 フレーム分を実行する。一時的なフレーム取得／推論失敗時は自動復帰を試みる。
    fn step(&mut self) -> Result<Vec<CellDiff>> {
        let t0 = Instant::now();

        let t_cap = Instant::now();
        let frame = match self.source.next_frame() {
            Ok(f) => {
                self.consecutive_errors = 0;
                f
            }
            Err(err) => {
                self.consecutive_errors += 1;
                self.metrics.record_recovered_error();
                warn!(
                    consecutive_errors = self.consecutive_errors,
                    error = %err,
                    "transient frame capture error; auto-recovering"
                );
                if self.consecutive_errors >= MAX_CONSECUTIVE_FRAME_ERRORS {
                    return Err(err);
                }
                return Ok(Vec::new());
            }
        };
        let capture_ms = t_cap.elapsed().as_secs_f64() * 1000.0;

        let t_det = Instant::now();
        let detections = self.detector.detect(&frame)?;
        let detect_ms = t_det.elapsed().as_secs_f64() * 1000.0;

        let t_trk = Instant::now();
        let mut tracks = self.tracker.update(&detections);
        let ts_ms = self.base_ts_ms + (self.frame_index as i64) * self.frame_step_ms;
        let active_track_ids: Vec<TrackId> = tracks.iter().map(|t| t.track_id).collect();
        self.pose_smoother.retain_tracks(&active_track_ids);
        let mut any_pose = false;
        for track in &mut tracks {
            if let Some(raw_pose) = track.pose {
                track.pose = Some(self.pose_smoother.smooth(track.track_id, &raw_pose, ts_ms));
                any_pose = true;
            }
        }
        self.last_pose_active = any_pose;
        let track_ms = t_trk.elapsed().as_secs_f64() * 1000.0;

        let t_reid = Instant::now();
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
                    face_crop_jpeg,
                    body_crop_jpeg,
                } => {
                    self.reidentified_persons += 1;
                    self.tracker.assign_person_id(track_id, person_id.clone());
                    if has_tachie
                        && let Some(rec) = self.store.get_person(&person_id)?
                        && let Some(png) = rec.tachie_png
                        && let Err(err) = self.gen_manager.hydrate_from_cache(&person_id, png)
                    {
                        warn!(person_id = person_id.as_str(), error = %err, "failed to hydrate cached PNG");
                    } else if !has_tachie && let Some(face_crop_jpeg) = face_crop_jpeg {
                        let status = self.gen_manager.submit_if_needed(GenerationInput {
                            person_id: person_id.clone(),
                            face_crop_jpeg,
                            body_crop_jpeg,
                        });
                        info!(
                            track_id = track_id.0,
                            person_id = person_id.as_str(),
                            gen_status = ?status,
                            "reidentified person had no cached tachie; submitted generation"
                        );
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

        // 検出が瞬間的に途切れたトラック（特に近距離の顔アップ）を短時間保持して描画消失を防ぐ
        for track in &tracks {
            if track.stable_frames >= 2 {
                self.held_tracks.insert(track.track_id, (track.clone(), 0));
            }
        }
        let mut render_tracks = tracks.clone();
        let mut expired_held = Vec::new();
        for (&tid, (held, missing)) in &mut self.held_tracks {
            if tracks.iter().any(|t| t.track_id == tid) {
                continue;
            }
            // 別トラックが同じ位置を引き継いだ場合は二重描画を避けて即座に破棄
            if tracks.iter().any(|t| t.bbox.iou(&held.bbox) >= 0.45) {
                expired_held.push(tid);
                continue;
            }
            *missing = missing.saturating_add(1);
            let grace = if held.bbox.area() >= 0.30 {
                CLOSEUP_HOLD_FRAMES
            } else {
                NORMAL_HOLD_FRAMES
            };
            if *missing <= grace {
                if render_tracks.len() < self.cfg.detection.max_persons {
                    render_tracks.push(held.clone());
                }
            } else {
                expired_held.push(tid);
            }
        }
        for tid in expired_held {
            self.held_tracks.remove(&tid);
        }

        // 立ち絵が準備できた個体について、基準骨格（Rest Pose）を初回のみ自動抽出してキャッシュ
        for track in &render_tracks {
            if let Some(pid) = &track.person_id
                && !self.rest_poses.contains_key(pid)
                && let Some(sprite) = self.gen_manager.sprite_for(pid)
            {
                let rest = extract_sprite_rest_pose(
                    self.detector,
                    sprite,
                    self.cfg.render.alpha_threshold,
                );
                self.rest_poses.insert(pid.clone(), rest);
            }
        }

        let t_rnd = Instant::now();
        // 生成待機中（または生成失敗時）は、幾何学シルエットではなくカメラ映像の本人クロップを
        // リアルタイム Live-ASCII プレビューとして描画し、立ち絵完了と同時に透過立ち絵へ切り替える。
        let live_crops: Vec<Option<asciikai_core::RgbaImage>> = render_tracks
            .iter()
            .map(|t| {
                let has_ready = t
                    .person_id
                    .as_ref()
                    .and_then(|pid| self.gen_manager.sprite_for(pid))
                    .is_some();
                if has_ready {
                    None
                } else {
                    frame.crop_normalized(t.bbox).ok()
                }
            })
            .collect();

        let layers: Vec<RenderLayer<'_>> = render_tracks
            .iter()
            .zip(&live_crops)
            .map(|(t, live_crop)| {
                if let Some(pid) = t.person_id.as_ref()
                    && let Some(sprite) = self.gen_manager.sprite_for(pid)
                {
                    RenderLayer {
                        bbox: t.bbox,
                        sprite: Some(sprite),
                        live_pose: t.pose.as_ref(),
                        rest_pose: self.rest_poses.get(pid),
                    }
                } else {
                    // ライブカメラ映像プレビュー中は既に本人が動いているため二重変形しない
                    RenderLayer {
                        bbox: t.bbox,
                        sprite: live_crop.as_ref(),
                        live_pose: None,
                        rest_pose: None,
                    }
                }
            })
            .collect();
        let mut grid = self.renderer.render_frame(&layers, self.frame_index);

        // Nano Banana 3 生成中（またはエラー発生時）は --debug-overlay の有無に関わらず画面に分かりやすく案内を表示
        let in_flight = self.gen_manager.in_flight_count();
        if in_flight > 0 {
            apply_generating_banner(
                &mut grid,
                in_flight,
                &self.cfg.generation.model,
                &self.cfg.generation.theme.key,
                self.frame_index,
                &self.cfg.render.title_masks,
            );
            for track in &render_tracks {
                if track
                    .person_id
                    .as_ref()
                    .is_some_and(|pid| self.gen_manager.is_generating(pid))
                {
                    apply_person_generating_tag(
                        &mut grid,
                        track.bbox,
                        self.frame_index,
                        &self.cfg.render.title_masks,
                    );
                }
            }
        } else if let Some(err_msg) = self.gen_manager.last_error() {
            apply_api_error_banner(
                &mut grid,
                err_msg,
                &self.cfg.generation.model,
                &self.cfg.render.title_masks,
            );
        }

        if self.debug_overlay {
            let gen_error_hint = self.gen_manager.last_error().map(summarize_api_error);
            let hud = DebugOverlayInfo {
                fps: self.metrics.effective_fps(),
                active_persons: render_tracks.len(),
                max_persons: self.cfg.detection.max_persons,
                theme_key: self.cfg.generation.theme.key.clone(),
                gen_succeeded: self.gen_manager.total_succeeded(),
                gen_submitted: self.gen_manager.total_submitted(),
                gen_failed: self.gen_manager.total_failed(),
                gen_error_hint,
                redis_degraded: self.redis_degraded,
                pose_active: self.last_pose_active,
                diff_ratio: self.gpu_diff_bytes_ratio(),
            };
            apply_debug_overlay(&mut grid, &hud, &self.cfg.render.title_masks);
        }

        let (diffs, _ranges) = self.diff_tracker.update(grid);
        let uploaded_ranges = self.gpu_mirror.apply_diffs(&diffs);
        for range in uploaded_ranges {
            let (_off, bytes) = self.gpu_mirror.range_bytes(range);
            self.total_uploaded_bytes += bytes.len();
        }
        let render_ms = t_rnd.elapsed().as_secs_f64() * 1000.0;

        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.metrics.record(FrameTiming {
            capture_ms,
            detect_ms,
            track_ms,
            reid_ms,
            render_ms,
            total_ms,
        });
        self.last_track_count = render_tracks.len();
        self.total_diff_cells += diffs.len();
        self.frame_index += 1;

        Ok(diffs)
    }

    fn flush_completed_generations(&mut self) {
        for (pid, png_bytes) in self.gen_manager.poll_completed() {
            let _ = self.store.save_tachie(&pid, png_bytes);
        }
    }

    fn gpu_diff_bytes_ratio(&self) -> f64 {
        let denom = self.frame_index.max(1) as f64;
        let full_frame_bytes = self.gpu_mirror.as_bytes().len().max(1) as f64;
        self.total_uploaded_bytes as f64 / (full_frame_bytes * denom)
    }

    fn print_summary(&self, display: DisplayMode, fullscreen: bool, benchmark: bool) {
        let prompt = build_tachie_prompt(&self.cfg.generation);
        let keys = RedisKeys::new(&self.cfg.redis.key_prefix);
        let cap = self.metrics.summary(|t| t.capture_ms);
        let det = self.metrics.summary(|t| t.detect_ms);
        let trk = self.metrics.summary(|t| t.track_ms);
        let reid = self.metrics.summary(|t| t.reid_ms);
        let rnd = self.metrics.summary(|t| t.render_ms);
        let tot = self.metrics.summary(|t| t.total_ms);

        println!("asciikai v{}", env!("CARGO_PKG_VERSION"));
        println!(
            "  display        : {display:?} (fullscreen={fullscreen}, debug_overlay={})",
            self.debug_overlay
        );
        println!("  model          : {}", self.cfg.generation.model);
        println!(
            "  theme          : {} ({})",
            self.cfg.generation.theme.display_name, self.cfg.generation.theme.key
        );
        println!("  prompt         : {prompt}");
        println!(
            "  redis          : {} (degraded_fallback={})",
            keys.active_index_key(),
            self.redis_degraded
        );
        println!(
            "  frames         : {} (recovered_errors={})",
            self.metrics.total_frames(),
            self.metrics.recovered_errors()
        );
        println!(
            "  active_tracks  : {} (max {})",
            self.last_track_count, self.cfg.detection.max_persons
        );
        println!(
            "  reid_events    : new={}, reidentified={}",
            self.new_persons, self.reidentified_persons
        );
        println!(
            "  generation     : submitted={}, succeeded={}, failed={}, cache_hits={}",
            self.gen_manager.total_submitted(),
            self.gen_manager.total_succeeded(),
            self.gen_manager.total_failed(),
            self.gen_manager.total_cache_hits()
        );
        println!(
            "  diff_upload    : {} cells (avg {:.1}% of full GPU buffer)",
            self.total_diff_cells,
            self.gpu_diff_bytes_ratio() * 100.0
        );
        println!("  effective_fps  : {:.1} fps", self.metrics.effective_fps());

        if benchmark {
            println!(
                "  --- Stage Latency Breakdown (ms, rolling window={} frames) ---",
                self.metrics.buffered_samples()
            );
            println!("  stage      |    avg |    p50 |    p95 |    p99 |    max");
            println!(
                "  capture    | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3}",
                cap.avg_ms, cap.p50_ms, cap.p95_ms, cap.p99_ms, cap.max_ms
            );
            println!(
                "  detect     | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3}",
                det.avg_ms, det.p50_ms, det.p95_ms, det.p99_ms, det.max_ms
            );
            println!(
                "  track      | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3}",
                trk.avg_ms, trk.p50_ms, trk.p95_ms, trk.p99_ms, trk.max_ms
            );
            println!(
                "  reid       | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3}",
                reid.avg_ms, reid.p50_ms, reid.p95_ms, reid.p99_ms, reid.max_ms
            );
            println!(
                "  render     | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3}",
                rnd.avg_ms, rnd.p50_ms, rnd.p95_ms, rnd.p99_ms, rnd.max_ms
            );
            println!(
                "  total      | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3}",
                tot.avg_ms, tot.p50_ms, tot.p95_ms, tot.p99_ms, tot.max_ms
            );
        } else {
            println!(
                "  latency_avg_ms : detect={:.3}, track={:.3}, reid={:.3}, render={:.3}, total={:.3}",
                det.avg_ms, trk.avg_ms, reid.avg_ms, rnd.avg_ms, tot.avg_ms
            );
        }
    }
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    let _ = dotenvy::dotenv();

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    // Ctrl+C による安全終了シグナル監視
    let shutdown = Arc::new(AtomicBool::new(false));
    let shutdown_flag = Arc::clone(&shutdown);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            info!("received Ctrl+C; initiating graceful shutdown");
            shutdown_flag.store(true, Ordering::Relaxed);
        }
    });

    let cli = Cli::parse();
    let (mut cfg, catalog) = match load_app_config(&cli.config, &cli.themes, cli.theme.as_deref()) {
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
    let is_degraded = store.is_degraded();
    let sim_delay = if cli.benchmark {
        Duration::ZERO
    } else {
        Duration::from_millis(20)
    };
    let client = build_tachie_client(&cfg, sim_delay);

    let grid_width = cfg.render.grid_width;
    let grid_height = cfg.render.grid_height;
    let mut pipeline = LivePipeline::new(PipelineInit {
        cfg,
        catalog,
        config_path: cli.config.clone(),
        themes_path: cli.themes.clone(),
        source: source.as_mut(),
        detector: detector.as_mut(),
        extractor: extractor.as_mut(),
        store: &mut store,
        tachie_client: client,
        redis_degraded: is_degraded,
        debug_overlay: cli.debug_overlay,
    });

    let run_result: Result<()> = match cli.display {
        DisplayMode::Wgpu => {
            let max_frames = cli.frames;
            let shutdown_ref = Arc::clone(&shutdown);
            let pipeline_cell = std::cell::RefCell::new(pipeline);
            let res = run_wgpu_window(
                grid_width,
                grid_height,
                cli.fullscreen,
                || {
                    if shutdown_ref.load(Ordering::Relaxed) {
                        return Ok(None);
                    }
                    let mut p = pipeline_cell.borrow_mut();
                    if max_frames > 0 && p.frame_index >= max_frames {
                        return Ok(None);
                    }
                    let diffs = p.step()?;
                    Ok(Some(diffs))
                },
                |cmd| {
                    pipeline_cell.borrow_mut().handle_command(cmd);
                },
            );
            pipeline = pipeline_cell.into_inner();
            res
        }
        DisplayMode::Terminal | DisplayMode::Headless => {
            let max_frames = if cli.frames == 0 { 30 } else { cli.frames };
            let mut outcome = Ok(());
            for _ in 0..max_frames {
                if shutdown.load(Ordering::Relaxed) {
                    break;
                }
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
            pipeline.print_summary(cli.display, cli.fullscreen, cli.benchmark);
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
    use asciikai_core::{AsciiCell, RgbaImage};
    use asciikai_vision::SyntheticActor;

    struct FlakyFrameSource {
        inner: SyntheticFrameSource,
        calls: u64,
    }

    impl FrameSource for FlakyFrameSource {
        fn next_frame(&mut self) -> Result<RgbaImage> {
            self.calls += 1;
            // 25 フレームごとに一時エラーを発生させて自動復帰を検証
            if self.calls % 25 == 0 {
                return Err(CoreError::Vision(
                    "simulated transient camera drop".to_string(),
                ));
            }
            self.inner.next_frame()
        }
    }

    #[test]
    fn loads_repo_default_and_themes_toml() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (cfg, catalog) = load_app_config(
            &root.join("config/default.toml"),
            &root.join("config/themes.toml"),
            Some("cyberpunk-tokyo"),
        )
        .unwrap();

        assert_eq!(cfg.detection.max_persons, 4);
        assert_eq!(cfg.generation.model, "gemini-nano-banana-3");
        assert_eq!(cfg.generation.theme.key, "cyberpunk-tokyo");
        assert_eq!(cfg.generation.theme.display_name, "サイバーパンク");
        assert!(catalog.themes.len() >= 4);
        assert_eq!(cfg.render.ascii_ramp, ".:-=+*#%@");
    }

    #[tokio::test]
    async fn phase5_soak_test_verifies_auto_recovery_theme_switch_overlay_and_title_masks() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (mut cfg, catalog) = load_app_config(
            &root.join("config/default.toml"),
            &root.join("config/themes.toml"),
            Some("isekai-fantasy"),
        )
        .unwrap();
        cfg.render.title_masks = vec![asciikai_core::TitleMask {
            x: 45,
            y: 2,
            width: 70,
            height: 6,
        }];
        cfg.reid.min_stable_frames = 3;
        cfg.reid.min_face_px = 16;
        cfg.tracking.max_lost_frames = 4;

        let actors = vec![
            SyntheticActor {
                start_x: 0.25,
                start_y: 0.02,
                width: 0.28,
                height: 0.80,
                vx: 0.004,
                color: [220, 80, 90],
                appear_frame: 0,
                disappear_frame: 30,
            },
            SyntheticActor {
                start_x: 0.27,
                start_y: 0.02,
                width: 0.28,
                height: 0.80,
                vx: 0.004,
                color: [220, 80, 90],
                appear_frame: 45,
                disappear_frame: 0,
            },
            SyntheticActor {
                start_x: 0.62,
                start_y: 0.18,
                width: 0.22,
                height: 0.65,
                vx: -0.003,
                color: [80, 180, 240],
                appear_frame: 0,
                disappear_frame: 0,
            },
        ];

        let mut src = FlakyFrameSource {
            inner: SyntheticFrameSource::new(320, 240, actors),
            calls: 0,
        };
        let mut detector = SyntheticColorDetector::new(cfg.detection.clone());
        let mut extractor = DeterministicFeatureExtractor::new(true);
        let mut store = ResilientPersonStore::in_memory();
        let client = Arc::new(SyntheticTachieClient::new(
            cfg.generation.clone(),
            Duration::ZERO,
        ));

        let mut pipeline = LivePipeline::new(PipelineInit {
            cfg: cfg.clone(),
            catalog,
            config_path: root.join("config/default.toml"),
            themes_path: root.join("config/themes.toml"),
            source: &mut src,
            detector: &mut detector,
            extractor: &mut extractor,
            store: &mut store,
            tachie_client: client,
            redis_degraded: true,
            debug_overlay: true,
        });

        for i in 0..120 {
            if i == 50 {
                pipeline.handle_command(RuntimeCommand::CycleTheme);
                assert_ne!(pipeline.cfg.generation.theme.key, "isekai-fantasy");
            }
            if i == 80 {
                pipeline.handle_command(RuntimeCommand::ReloadConfig);
            }
            let _ = pipeline.step().unwrap();

            // デバッグオーバーレイ ON でもタイトル矩形マスク内は毎フレーム空白を維持
            let grid = pipeline.diff_tracker.current();
            for mask in &pipeline.cfg.render.title_masks {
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

        // 一時エラー 4 回をクラッシュせずに自動復帰していること
        assert_eq!(pipeline.metrics.recovered_errors(), 4);
        // 2 人の新規登録＋1 人の再出現再識別が行われていること
        assert_eq!(pipeline.new_persons, 2);
        assert!(pipeline.reidentified_persons >= 1);
        // 新規 2 人分のみ API 発行され、再出現時はキャッシュ再利用
        assert_eq!(pipeline.gen_manager.total_submitted(), 2);
        assert_eq!(pipeline.gen_manager.total_succeeded(), 2);
        assert!(pipeline.gpu_diff_bytes_ratio() < 0.25);
    }

    #[tokio::test]
    async fn closeup_track_stays_rendered_during_brief_detection_dropout() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let (cfg, catalog) = load_app_config(
            &root.join("config/default.toml"),
            &root.join("config/themes.toml"),
            Some("isekai-fantasy"),
        )
        .unwrap();

        let mut src = SyntheticFrameSource::default_demo(320, 240);
        // Frame 0..4 は近距離の大きな bbox (面積 0.72)、Frame 5..14 は検出欠損（顔が近づきすぎた想定）
        let closeup_bbox = asciikai_core::BoundingBox::new(0.10, 0.05, 0.80, 0.90);
        let mut scripted_frames = Vec::new();
        for _ in 0..5 {
            scripted_frames.push(vec![asciikai_core::Detection {
                bbox: closeup_bbox,
                confidence: 0.88,
                pose: None,
            }]);
        }
        for _ in 0..10 {
            scripted_frames.push(vec![]);
        }
        let mut detector = asciikai_vision::ScriptedDetector::new(scripted_frames);
        let mut extractor = DeterministicFeatureExtractor::new(false);
        let mut store = ResilientPersonStore::in_memory();
        let client = Arc::new(SyntheticTachieClient::new(
            cfg.generation.clone(),
            Duration::ZERO,
        ));

        let mut pipeline = LivePipeline::new(PipelineInit {
            cfg,
            catalog,
            config_path: root.join("config/default.toml"),
            themes_path: root.join("config/themes.toml"),
            source: &mut src,
            detector: &mut detector,
            extractor: &mut extractor,
            store: &mut store,
            tachie_client: client,
            redis_degraded: true,
            debug_overlay: false,
        });

        for frame_i in 0..15 {
            let _ = pipeline.step().unwrap();
            if frame_i >= 2 {
                assert_eq!(
                    pipeline.last_track_count, 1,
                    "close-up person should stay rendered on dropout frame {frame_i}"
                );
            }
            tokio::task::yield_now().await;
        }
    }
}
