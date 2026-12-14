//! `asciikai-app` — Live-ASCII メディアアート作品のバイナリエントリポイント。
//!
//! Phase 0 の現段階では、ワークスペース全体の結線確認・デフォルト設定の可視化・
//! 純粋ロジックによる最小パイプラインスモーク実行を行う。

use asciikai_core::traits::{AsciiRenderer, RenderLayer};
use asciikai_core::{AppConfig, BoundingBox, Detection};
use asciikai_gen::build_tachie_prompt;
use asciikai_render::{LiveAsciiRenderer, diff_grids};
use asciikai_store::RedisKeys;
use asciikai_vision::select_foreground_persons;

fn main() {
    let config = AppConfig::default();
    let prompt = build_tachie_prompt(&config.generation);
    let keys = RedisKeys::new("asciikai");

    // 最小スモーク: 検出優先度付け → プレースホルダー ASCII 描画 → 差分算出
    let sample_detections = vec![Detection {
        bbox: BoundingBox::new(0.35, 0.20, 0.30, 0.70),
        confidence: 0.92,
    }];
    let selected = select_foreground_persons(&sample_detections, 0.5, config.reid.max_persons);

    let renderer = LiveAsciiRenderer::new(config.render.clone());
    let empty_frame = renderer.render(&[]);
    let layers: Vec<RenderLayer<'_>> = selected
        .iter()
        .map(|d| RenderLayer {
            bbox: d.bbox,
            sprite: None,
        })
        .collect();
    let rendered = renderer.render(&layers);
    let diffs = diff_grids(&empty_frame, &rendered);

    println!(
        "asciikai v{} (Phase 0 scaffold ready)",
        env!("CARGO_PKG_VERSION")
    );
    println!("  model        : {}", config.generation.model);
    println!(
        "  theme        : {} ({})",
        config.generation.theme.display_name, config.generation.theme.key
    );
    println!("  prompt       : {prompt}");
    println!("  max_persons  : {}", config.reid.max_persons);
    println!("  redis_index  : {}", keys.active_index_key());
    println!(
        "  grid         : {}x{} (title masks: {})",
        config.render.grid_width,
        config.render.grid_height,
        config.render.title_masks.len()
    );
    println!("  smoke_diffs  : {} cells updated", diffs.len());
}
