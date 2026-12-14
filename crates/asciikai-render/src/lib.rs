//! `asciikai-render` — 純粋 Rust による Live-ASCII 変換・手前優先合成・タイトル回避・差分抽出。
//!
//! OS 依存・GPU 依存を持たないため、ネイティブ表示（`winit`/`wgpu`）と将来の Wasm 表示の双方で共有できる。

pub mod background;
pub mod glyphs;
pub mod rig;

use std::fmt::Write;

use asciikai_core::traits::{AsciiRenderer, RenderLayer};
use asciikai_core::{
    AsciiCell, AsciiGrid, BoundingBox, COCO_KEYPOINT_COUNT, CellDiff, ColorMode, Keypoint2D,
    PersonPose, RenderConfig, RgbaImage,
};

pub use background::draw_theme_background;
pub use rig::PoseRig2D;

/// プレースホルダーアニメーションに用いる文字サイクル。
const PLACEHOLDER_RAMP: [char; 4] = ['.', ':', '-', '='];

/// 連続する変更セル区間（GPU バッファの部分更新 `queue.write_buffer` 最適化用）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DirtyRange {
    /// 1 次元セル配列上の開始インデックス（含む）。
    pub start_index: usize,
    /// 連続する変更セル数。
    pub len: usize,
}

/// Live-ASCII レンダラ実装（アスペクト比補正・3 カラーモード・手前優先合成・複数タイトルマスク回避対応）。
#[derive(Debug, Clone)]
pub struct LiveAsciiRenderer {
    config: RenderConfig,
    ramp: Vec<char>,
    /// 等幅フォントセルの縦横比補正（幅 / 高さ。標準 1:2 等幅フォントなら 0.5）。
    cell_aspect_ratio: f32,
    /// 背景として描画するテーマキー（`None` の場合は黒背景のみ）。
    background_theme: Option<String>,
}

impl LiveAsciiRenderer {
    /// 設定からレンダラを初期化する。ランプが空の場合はデフォルト文字 `'#'` を用いる。
    pub fn new(config: RenderConfig) -> Self {
        let mut ramp: Vec<char> = config.ascii_ramp.chars().collect();
        if ramp.is_empty() {
            ramp.push('#');
        }
        Self {
            config,
            ramp,
            cell_aspect_ratio: 0.5,
            background_theme: None,
        }
    }

    /// セル縦横比補正（幅 / 高さ）を上書きする（例: 8x8 正方グリフ表示なら `1.0`、8x16 等幅なら `0.5`）。
    pub fn with_cell_aspect_ratio(mut self, ratio: f32) -> Self {
        self.cell_aspect_ratio = ratio.clamp(0.25, 2.0);
        self
    }

    /// テーマ連動の Live-ASCII 背景を有効化する（例: `Some("isekai-fantasy".into())`）。
    pub fn with_background_theme(mut self, theme_key: Option<String>) -> Self {
        self.background_theme = theme_key;
        self
    }

    /// 実行時に背景テーマのみを差し替える。
    pub fn set_background_theme(&mut self, theme_key: Option<String>) {
        self.background_theme = theme_key;
    }

    /// 現在の `RenderConfig` を参照する。
    pub const fn config(&self) -> &RenderConfig {
        &self.config
    }

    /// RGB 輝度から ASCII 文字へマッピングする。
    pub fn map_luminance_to_char(&self, rgb: [u8; 3]) -> char {
        let y =
            0.2126 * f32::from(rgb[0]) + 0.7152 * f32::from(rgb[1]) + 0.0722 * f32::from(rgb[2]);
        let ratio = (y / 255.0).clamp(0.0, 1.0);
        let idx =
            ((ratio * (self.ramp.len() - 1) as f32).round() as usize).min(self.ramp.len() - 1);
        self.ramp[idx]
    }

    /// 設定された `ColorMode` に応じて表示 RGB 色を変換する。
    pub fn map_color(&self, rgb: [u8; 3]) -> [u8; 3] {
        match self.config.color_mode {
            ColorMode::Rgb => rgb,
            ColorMode::Monochrome => {
                let y = (0.2126 * f32::from(rgb[0])
                    + 0.7152 * f32::from(rgb[1])
                    + 0.0722 * f32::from(rgb[2]))
                .round()
                .clamp(0.0, 255.0) as u8;
                [y, y, y]
            }
            ColorMode::ThemeTint => {
                let y = 0.2126 * f32::from(rgb[0])
                    + 0.7152 * f32::from(rgb[1])
                    + 0.0722 * f32::from(rgb[2]);
                let r = (y * 0.35).round().clamp(0.0, 255.0) as u8;
                let g = (y * 0.90).round().clamp(0.0, 255.0) as u8;
                let b = (y * 1.10).round().clamp(0.0, 255.0) as u8;
                [r, g, b]
            }
        }
    }

    /// 指定セル `(col, row)` がいずれかのイベントタイトル領域に含まれるか判定する。
    pub fn is_masked_by_title(&self, col: usize, row: usize) -> bool {
        self.config
            .title_masks
            .iter()
            .any(|mask| mask.contains(col, row))
    }

    /// アニメーションフレーム番号を指定して 1 フレーム分の `AsciiGrid` を生成する。
    ///
    /// - 複数人物を手前優先（面積の小さい順 → 大きい順）で合成
    /// - 生成中 (`sprite: None`) はスキャンライン波紋付きシルエットプレースホルダーを描画
    /// - すべてのイベントタイトル矩形マスク領域には ASCII 文字を描画しない
    pub fn render_frame(&self, layers: &[RenderLayer<'_>], frame_index: u64) -> AsciiGrid {
        let mut grid = AsciiGrid::blank(self.config.grid_width, self.config.grid_height);

        // テーマ連動背景を最背面に描画（透過 PNG の背後から透けて見え、TitleMask は回避）
        if let Some(theme_key) = &self.background_theme {
            draw_theme_background(
                &mut grid,
                theme_key,
                frame_index,
                &self.config.title_masks,
                self.config.color_mode,
            );
        }

        // 奥から手前へ描画（Painter's Algorithm）: 面積の大きい手前の人物が上書きする
        let mut ordered: Vec<&RenderLayer<'_>> = layers.iter().collect();
        ordered.sort_by(|a, b| a.bbox.area().total_cmp(&b.bbox.area()));

        for layer in ordered {
            match layer.sprite {
                Some(sprite) => self.draw_sprite(&mut grid, layer, sprite, frame_index),
                None => self.draw_placeholder(&mut grid, layer.bbox, frame_index),
            }
        }

        grid
    }

    fn grid_bounds(&self, bbox: BoundingBox) -> Option<(usize, usize, usize, usize)> {
        let w = self.config.grid_width as f32;
        let h = self.config.grid_height as f32;

        let x0 = (bbox.x.clamp(0.0, 1.0) * w).floor() as usize;
        let y0 = (bbox.y.clamp(0.0, 1.0) * h).floor() as usize;
        let x1 = ((bbox.x + bbox.width).clamp(0.0, 1.0) * w).ceil() as usize;
        let y1 = ((bbox.y + bbox.height).clamp(0.0, 1.0) * h).ceil() as usize;

        let x1 = x1.min(self.config.grid_width);
        let y1 = y1.min(self.config.grid_height);

        if x0 < x1 && y0 < y1 {
            Some((x0, y0, x1, y1))
        } else {
            None
        }
    }

    /// 透過 PNG 内の不透明コンテンツ外接矩形 `(x0, y0, width, height)` を高速に求める。
    ///
    /// 2K 画像でも 30fps を落とさないよう最大 ~128 サンプル刻みで走査し、余白でキャラが縮むのを防ぐ。
    fn opaque_content_bounds(&self, sprite: &RgbaImage) -> Option<(u32, u32, u32, u32)> {
        if sprite.width == 0 || sprite.height == 0 {
            return None;
        }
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
                    && a >= self.config.alpha_threshold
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
            return None;
        }
        let pad = step.saturating_sub(1);
        let x0 = min_x.saturating_sub(pad);
        let y0 = min_y.saturating_sub(pad);
        let x1 = (max_x + pad + 1).min(sprite.width);
        let y1 = (max_y + pad + 1).min(sprite.height);
        Some((x0, y0, (x1 - x0).max(1), (y1 - y0).max(1)))
    }

    fn draw_sprite(
        &self,
        grid: &mut AsciiGrid,
        layer: &RenderLayer<'_>,
        sprite: &RgbaImage,
        frame_index: u64,
    ) {
        if sprite.width == 0 || sprite.height == 0 {
            return;
        }
        let bbox = layer.bbox;
        let Some((x0, y0, x1, y1)) = self.grid_bounds(bbox) else {
            return;
        };
        let Some((trim_x0, trim_y0, trim_w, trim_h)) = self.opaque_content_bounds(sprite) else {
            return;
        };

        let box_cols = (x1 - x0) as f32;
        let box_rows = (y1 - y0) as f32;
        let sprite_aspect = trim_w as f32 / trim_h as f32;
        let visual_box_w = box_cols * self.cell_aspect_ratio;
        let visual_box_h = box_rows;
        let visual_box_aspect = visual_box_w / visual_box_h;

        // 人物 bbox が画面下端に達し、かつ横幅比率が立ち絵より広い場合（肩から上・上半身のみ写っている状態）は、
        // 全身を小さく押し込めず、頭頂部を bbox.y・横幅を bbox.width に合わせた実スケールで描画し、
        // 下半身は画面下端で自然にクリップする。
        let bottom_clipped = (bbox.y + bbox.height) >= 0.92;
        let (fit_cols, fit_rows, offset_col, offset_row) =
            if bottom_clipped && visual_box_aspect > sprite_aspect {
                let target_rows = (visual_box_w / sprite_aspect).max(box_rows);
                (box_cols, target_rows, 0.0_f32, 0.0_f32)
            } else if visual_box_aspect > sprite_aspect {
                let target_cols =
                    (visual_box_h * sprite_aspect / self.cell_aspect_ratio).clamp(1.0, box_cols);
                (
                    target_cols,
                    box_rows,
                    (box_cols - target_cols) * 0.5,
                    0.0_f32,
                )
            } else {
                let target_rows = (visual_box_w / sprite_aspect).clamp(1.0, box_rows);
                (box_cols, target_rows, 0.0_f32, box_rows - target_rows)
            };

        let base_x0 = x0 as f32 + offset_col;
        let base_y0 = y0 as f32 + offset_row;

        if let Some(live_screen_pose) = layer.live_pose {
            let grid_w = self.config.grid_width as f32;
            let grid_h = self.config.grid_height as f32;
            let mut live_local_kps = [Keypoint2D::default(); COCO_KEYPOINT_COUNT];
            for (i, kp) in live_screen_pose.keypoints.iter().enumerate() {
                let u = ((kp.x * grid_w) - base_x0) / fit_cols;
                let v = ((kp.y * grid_h) - base_y0) / fit_rows;
                live_local_kps[i] = Keypoint2D::new(u, v, kp.confidence);
            }
            let live_local = PersonPose {
                keypoints: live_local_kps,
            };
            let default_rest = PersonPose::default_a_pose_local();
            let rest_local = layer.rest_pose.unwrap_or(&default_rest);
            let rig = PoseRig2D::from_poses(rest_local, &live_local, sprite_aspect, frame_index);

            let (min_u, min_v, max_u, max_v) = rig.posed_uv_bounds();
            let draw_x0 = (base_x0 + min_u * fit_cols).floor().clamp(0.0, grid_w) as usize;
            let draw_y0 = (base_y0 + min_v * fit_rows).floor().clamp(0.0, grid_h) as usize;
            let draw_x1 = (base_x0 + max_u * fit_cols).ceil().clamp(0.0, grid_w) as usize;
            let draw_y1 = (base_y0 + max_v * fit_rows).ceil().clamp(0.0, grid_h) as usize;

            for row in draw_y0..draw_y1 {
                let v = ((row as f32 + 0.5) - base_y0) / fit_rows;
                for col in draw_x0..draw_x1 {
                    if self.is_masked_by_title(col, row) {
                        continue;
                    }
                    let u = ((col as f32 + 0.5) - base_x0) / fit_cols;
                    let (src_u, src_v) = rig.inverse_skin(u, v);
                    if !(0.0..1.0).contains(&src_u) || !(0.0..1.0).contains(&src_v) {
                        continue;
                    }
                    let sx = trim_x0 + ((src_u * trim_w as f32).floor() as u32).min(trim_w - 1);
                    let sy = trim_y0 + ((src_v * trim_h as f32).floor() as u32).min(trim_h - 1);
                    self.plot_sprite_pixel(grid, sprite, col, row, sx, sy);
                }
            }
            return;
        }

        for row in y0..y1 {
            let local_r = (row - y0) as f32 - offset_row;
            if local_r < 0.0 || local_r >= fit_rows {
                continue;
            }
            let v = (local_r + 0.5) / fit_rows;
            let sy = trim_y0 + ((v * trim_h as f32).floor() as u32).min(trim_h - 1);

            for col in x0..x1 {
                if self.is_masked_by_title(col, row) {
                    continue;
                }
                let local_c = (col - x0) as f32 - offset_col;
                if local_c < 0.0 || local_c >= fit_cols {
                    continue;
                }
                let u = (local_c + 0.5) / fit_cols;
                let sx = trim_x0 + ((u * trim_w as f32).floor() as u32).min(trim_w - 1);
                self.plot_sprite_pixel(grid, sprite, col, row, sx, sy);
            }
        }
    }

    #[inline]
    fn plot_sprite_pixel(
        &self,
        grid: &mut AsciiGrid,
        sprite: &RgbaImage,
        col: usize,
        row: usize,
        sx: u32,
        sy: u32,
    ) {
        if let Some([r, g, b, a]) = sprite.pixel(sx, sy)
            && a >= self.config.alpha_threshold
        {
            let ch = self.map_luminance_to_char([r, g, b]);
            // 不透明ピクセルの極端な暗部（黒髪・黒輪郭）が背景黒に完全に溶けないよう最小視認下限を確保
            let lifted = [r.max(36), g.max(36), b.max(42)];
            let color = self.map_color(lifted);
            grid.set(col, row, AsciiCell { ch, color });
        }
    }

    fn draw_placeholder(&self, grid: &mut AsciiGrid, bbox: BoundingBox, frame_index: u64) {
        let Some((x0, y0, x1, y1)) = self.grid_bounds(bbox) else {
            return;
        };
        let span_w = (x1 - x0) as f32;
        let span_h = (y1 - y0) as f32;

        for row in y0..y1 {
            let v = ((row - y0) as f32 + 0.5) / span_h;
            for col in x0..x1 {
                if self.is_masked_by_title(col, row) {
                    continue;
                }
                let u = ((col - x0) as f32 + 0.5) / span_w;

                // 頭部楕円 + ボディ台形の簡易人物シルエット
                let in_head = {
                    let dx = (u - 0.5) / 0.24;
                    let dy = (v - 0.18) / 0.16;
                    dx * dx + dy * dy <= 1.0
                };
                let in_body = v >= 0.32 && (u - 0.5).abs() <= (0.24 + (v - 0.32) * 0.22);

                if in_head || in_body {
                    let wave = ((row + frame_index as usize) / 2) % PLACEHOLDER_RAMP.len();
                    let ch = PLACEHOLDER_RAMP[wave];
                    let pulse = 110 + ((wave as u8) * 30);
                    let color = self.map_color([pulse / 2, pulse, pulse.saturating_add(40)]);
                    grid.set(col, row, AsciiCell { ch, color });
                }
            }
        }
    }
}

impl AsciiRenderer for LiveAsciiRenderer {
    fn render(&self, layers: &[RenderLayer<'_>]) -> AsciiGrid {
        self.render_frame(layers, 0)
    }
}

/// 前フレームと現フレームの `AsciiGrid` を比較し、変化したセルのみを抽出する（差分更新用）。
pub fn diff_grids(prev: &AsciiGrid, curr: &AsciiGrid) -> Vec<CellDiff> {
    if prev.width != curr.width || prev.height != curr.height {
        let mut all = Vec::with_capacity(curr.cells.len());
        for row in 0..curr.height {
            for col in 0..curr.width {
                if let Some(cell) = curr.get(col, row) {
                    all.push(CellDiff { col, row, cell });
                }
            }
        }
        return all;
    }

    let mut diffs = Vec::new();
    for row in 0..curr.height {
        for col in 0..curr.width {
            let idx = row * curr.width + col;
            if prev.cells[idx] != curr.cells[idx] {
                diffs.push(CellDiff {
                    col,
                    row,
                    cell: curr.cells[idx],
                });
            }
        }
    }
    diffs
}

/// 変化セル一覧を連続する 1 次元インデックス区間へ結合し、GPU バッファの差分転送回数を削減する。
pub fn coalesce_dirty_ranges(diffs: &[CellDiff], grid_width: usize) -> Vec<DirtyRange> {
    if diffs.is_empty() || grid_width == 0 {
        return Vec::new();
    }

    let mut ranges: Vec<DirtyRange> = Vec::new();
    let mut start = diffs[0].row * grid_width + diffs[0].col;
    let mut len = 1_usize;

    for diff in &diffs[1..] {
        let idx = diff.row * grid_width + diff.col;
        if idx == start + len {
            len += 1;
        } else {
            ranges.push(DirtyRange {
                start_index: start,
                len,
            });
            start = idx;
            len = 1;
        }
    }
    ranges.push(DirtyRange {
        start_index: start,
        len,
    });
    ranges
}

/// ダブルバッファ形式で前フレームとの差分抽出を行うトラッカー。
#[derive(Debug, Clone)]
pub struct AsciiDiffTracker {
    prev: AsciiGrid,
}

impl AsciiDiffTracker {
    /// 指定グリッドサイズで空白初期化されたトラッカーを作成する。
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            prev: AsciiGrid::blank(width, height),
        }
    }

    /// 新フレームを受け取り、前フレームからの差分セルと連続区間を返しつつ内部バッファを更新する。
    pub fn update(&mut self, curr: AsciiGrid) -> (Vec<CellDiff>, Vec<DirtyRange>) {
        let diffs = diff_grids(&self.prev, &curr);
        let ranges = coalesce_dirty_ranges(&diffs, curr.width);
        self.prev = curr;
        (diffs, ranges)
    }

    /// 最新の `AsciiGrid` を参照する。
    pub const fn current(&self) -> &AsciiGrid {
        &self.prev
    }
}

/// 24-bit TrueColor ANSI エスケープシーケンス付きのターミナル表示文字列を生成する。
pub fn format_ansi_frame(grid: &AsciiGrid) -> String {
    let mut out = String::with_capacity(grid.width * grid.height * 4);
    out.push_str("\x1b[H");
    let mut last_color: Option<[u8; 3]> = None;

    for row in 0..grid.height {
        for col in 0..grid.width {
            let cell = grid.cells[row * grid.width + col];
            if cell.ch == ' ' {
                if last_color.is_some() {
                    out.push_str("\x1b[0m");
                    last_color = None;
                }
                out.push(' ');
            } else {
                if last_color != Some(cell.color) {
                    let [r, g, b] = cell.color;
                    let _ = write!(out, "\x1b[38;2;{r};{g};{b}m");
                    last_color = Some(cell.color);
                }
                out.push(cell.ch);
            }
        }
        if last_color.is_some() {
            out.push_str("\x1b[0m");
            last_color = None;
        }
        if row + 1 < grid.height {
            out.push('\n');
        }
    }
    out
}

/// 色情報を除いたプレーンテキスト表現（テスト・スナップショット確認用）。
pub fn format_plain_text(grid: &AsciiGrid) -> String {
    let mut out = String::with_capacity((grid.width + 1) * grid.height);
    for row in 0..grid.height {
        for col in 0..grid.width {
            out.push(grid.cells[row * grid.width + col].ch);
        }
        if row + 1 < grid.height {
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use asciikai_core::TitleMask;

    use super::*;

    fn solid_sprite(w: u32, h: u32, rgba: [u8; 4]) -> RgbaImage {
        RgbaImage::new(w, h, rgba.repeat((w * h) as usize)).unwrap()
    }

    #[test]
    fn title_mask_keeps_cells_blank_for_both_sprites_and_placeholders() {
        let masks = vec![
            TitleMask {
                x: 2,
                y: 1,
                width: 5,
                height: 2,
            },
            TitleMask {
                x: 1,
                y: 7,
                width: 8,
                height: 2,
            },
        ];
        let cfg = RenderConfig {
            grid_width: 10,
            grid_height: 10,
            ascii_ramp: " .#".to_string(),
            alpha_threshold: 32,
            title_masks: masks.clone(),
            ..RenderConfig::default()
        };
        let renderer = LiveAsciiRenderer::new(cfg).with_cell_aspect_ratio(1.0);
        let sprite = solid_sprite(4, 4, [255, 255, 255, 255]);

        // 本立ち絵でもプレースホルダーでも複数タイトルマスク内は必ず BLANK
        for layers in [
            vec![RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                sprite: Some(&sprite),
                live_pose: None,
                rest_pose: None,
            }],
            vec![RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                sprite: None,
                live_pose: None,
                rest_pose: None,
            }],
        ] {
            let grid = renderer.render_frame(&layers, 3);
            for mask in &masks {
                for row in mask.y..(mask.y + mask.height) {
                    for col in mask.x..(mask.x + mask.width) {
                        assert_eq!(grid.get(col, row), Some(AsciiCell::BLANK));
                    }
                }
            }
        }
    }

    #[test]
    fn foreground_person_overwrites_background_person() {
        let cfg = RenderConfig {
            grid_width: 10,
            grid_height: 10,
            ascii_ramp: " .#".to_string(),
            alpha_threshold: 32,
            title_masks: vec![],
            ..RenderConfig::default()
        };
        let renderer = LiveAsciiRenderer::new(cfg).with_cell_aspect_ratio(1.0);

        let bg_sprite = solid_sprite(4, 4, [128, 128, 128, 255]); // '.'
        let fg_sprite = solid_sprite(4, 4, [255, 255, 255, 255]); // '#'

        let grid = renderer.render(&[
            RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 0.8, 0.8),
                sprite: Some(&fg_sprite),
                live_pose: None,
                rest_pose: None,
            },
            RenderLayer {
                bbox: BoundingBox::new(0.2, 0.2, 0.4, 0.4),
                sprite: Some(&bg_sprite),
                live_pose: None,
                rest_pose: None,
            },
        ]);

        assert_eq!(grid.get(3, 3).unwrap().ch, '#');
        assert_eq!(grid.get(3, 3).unwrap().color, [255, 255, 255]);
    }

    #[test]
    fn transparent_pixels_do_not_overwrite_background() {
        let cfg = RenderConfig {
            grid_width: 4,
            grid_height: 4,
            ascii_ramp: " .#".to_string(),
            alpha_threshold: 32,
            title_masks: vec![],
            ..RenderConfig::default()
        };
        let renderer = LiveAsciiRenderer::new(cfg).with_cell_aspect_ratio(1.0);
        let bg = solid_sprite(2, 2, [255, 255, 255, 255]);
        let transparent_fg = solid_sprite(2, 2, [0, 0, 0, 0]);

        let grid = renderer.render(&[
            RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 0.5, 0.5),
                sprite: Some(&bg),
                live_pose: None,
                rest_pose: None,
            },
            RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                sprite: Some(&transparent_fg),
                live_pose: None,
                rest_pose: None,
            },
        ]);

        assert_eq!(grid.get(0, 0).unwrap().ch, '#');
    }

    #[test]
    fn color_modes_and_aspect_ratio_fit_work_correctly() {
        let mono_cfg = RenderConfig {
            grid_width: 20,
            grid_height: 10,
            color_mode: ColorMode::Monochrome,
            title_masks: vec![],
            ..RenderConfig::default()
        };
        let mono = LiveAsciiRenderer::new(mono_cfg);
        let mapped = mono.map_color([255, 0, 0]);
        assert_eq!(mapped[0], mapped[1]);
        assert_eq!(mapped[1], mapped[2]);

        let tint_cfg = RenderConfig {
            color_mode: ColorMode::ThemeTint,
            ..RenderConfig::default()
        };
        let tint = LiveAsciiRenderer::new(tint_cfg);
        let tc = tint.map_color([200, 200, 200]);
        assert!(tc[2] >= tc[1] && tc[1] >= tc[0]);

        // 全身枠（画面下端に達していない 1.0 x 0.8）へ縦長立ち絵 (1:2) を描く際、左右に余白を残して縦横比を維持する
        let tall_sprite = solid_sprite(16, 32, [255, 255, 255, 255]);
        let grid = mono.render(&[RenderLayer {
            bbox: BoundingBox::new(0.0, 0.0, 1.0, 0.8),
            sprite: Some(&tall_sprite),
            live_pose: None,
            rest_pose: None,
        }]);
        assert_eq!(grid.get(0, 4), Some(AsciiCell::BLANK));
        assert_ne!(grid.get(10, 4), Some(AsciiCell::BLANK));
    }

    #[test]
    fn transparent_margins_are_trimmed_and_bottom_clipped_upper_body_matches_real_scale() {
        let cfg = RenderConfig {
            grid_width: 40,
            grid_height: 20,
            ascii_ramp: ".:#".to_string(),
            title_masks: vec![],
            ..RenderConfig::default()
        };
        let renderer = LiveAsciiRenderer::new(cfg).with_cell_aspect_ratio(0.5);

        // 上半分が赤（頭・肩）、下半分が青（脚・ブーツ）、周囲に広い透過余白を持つ立ち絵 (40x80)
        let mut pixels = vec![0_u8; 40 * 80 * 4];
        for y in 20..60_u32 {
            for x in 10..30_u32 {
                let idx = ((y * 40 + x) * 4) as usize;
                if y < 40 {
                    pixels[idx..idx + 4].copy_from_slice(&[240, 80, 80, 255]); // 頭・肩（赤）
                } else {
                    pixels[idx..idx + 4].copy_from_slice(&[80, 100, 240, 255]); // 脚（青）
                }
            }
        }
        let sprite = RgbaImage::new(40, 80, pixels).unwrap();

        // 肩から上のみ画面下端で切れている bbox (x=0.20..0.80, y=0.50..1.00)
        // box_cols=24, box_rows=10, visual_w=12 → fit_rows=24 (上半身 42% のみが画面内に描画)
        let grid = renderer.render(&[RenderLayer {
            bbox: BoundingBox::new(0.20, 0.50, 0.60, 0.50),
            sprite: Some(&sprite),
            live_pose: None,
            rest_pose: None,
        }]);

        // 頭頂部が bbox.y (= row 10) に揃い、横幅も bbox.width (= col 8..32) いっぱいに描画されること
        assert_ne!(grid.get(8, 10), Some(AsciiCell::BLANK));
        assert_ne!(grid.get(31, 10), Some(AsciiCell::BLANK));
        // 上半身のみ表示され、最下行 (row 19) でも赤（上半身）側が表示され脚（青）に縮小されないこと
        let bottom_center = grid.get(20, 19).unwrap();
        assert!(bottom_center.color[0] > bottom_center.color[2]);
    }

    #[test]
    fn diff_grids_and_dirty_range_coalescing() {
        let mut tracker = AsciiDiffTracker::new(6, 2);
        let mut curr = AsciiGrid::blank(6, 2);
        curr.set(
            1,
            0,
            AsciiCell {
                ch: '#',
                color: [255, 255, 255],
            },
        );
        curr.set(
            2,
            0,
            AsciiCell {
                ch: '#',
                color: [255, 255, 255],
            },
        );
        curr.set(
            4,
            1,
            AsciiCell {
                ch: '@',
                color: [100, 200, 255],
            },
        );

        let (diffs, ranges) = tracker.update(curr.clone());
        assert_eq!(diffs.len(), 3);
        assert_eq!(
            ranges,
            vec![
                DirtyRange {
                    start_index: 1,
                    len: 2
                },
                DirtyRange {
                    start_index: 10,
                    len: 1
                }
            ]
        );

        // 同一フレーム再投入時は差分 0
        let (diffs2, ranges2) = tracker.update(curr);
        assert!(diffs2.is_empty());
        assert!(ranges2.is_empty());
    }

    #[test]
    fn render_four_persons_at_160x60_meets_realtime_budget() {
        let cfg = RenderConfig::default();
        let renderer = LiveAsciiRenderer::new(cfg);
        let sprite = solid_sprite(64, 128, [220, 180, 140, 255]);
        let layers = vec![
            RenderLayer {
                bbox: BoundingBox::new(0.05, 0.10, 0.25, 0.80),
                sprite: Some(&sprite),
                live_pose: None,
                rest_pose: None,
            },
            RenderLayer {
                bbox: BoundingBox::new(0.30, 0.15, 0.22, 0.72),
                sprite: Some(&sprite),
                live_pose: None,
                rest_pose: None,
            },
            RenderLayer {
                bbox: BoundingBox::new(0.55, 0.20, 0.18, 0.60),
                sprite: Some(&sprite),
                live_pose: None,
                rest_pose: None,
            },
            RenderLayer {
                bbox: BoundingBox::new(0.76, 0.25, 0.15, 0.50),
                sprite: Some(&sprite),
                live_pose: None,
                rest_pose: None,
            },
        ];

        let t0 = Instant::now();
        let grid = renderer.render_frame(&layers, 1);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert!(
            elapsed_ms < 15.0,
            "160x60 4-person render took {elapsed_ms:.2}ms"
        );
        let ansi = format_ansi_frame(&grid);
        assert!(ansi.contains("\x1b[38;2;"));
        assert!(!format_plain_text(&grid).trim().is_empty());
    }

    #[test]
    fn pose_deformed_sprite_moves_raised_arm_and_respects_title_mask() {
        let mask = TitleMask {
            x: 0,
            y: 0,
            width: 80,
            height: 4,
        };
        let cfg = RenderConfig {
            grid_width: 80,
            grid_height: 40,
            ascii_ramp: ".:#".to_string(),
            title_masks: vec![mask],
            ..RenderConfig::default()
        };
        let renderer = LiveAsciiRenderer::new(cfg).with_cell_aspect_ratio(0.5);

        // 80x160 の簡易人型立ち絵: 体幹 (u=0.35..0.65, v=0.05..0.95) + 左腕 (u=0.65..0.88, v=0.28..0.58)
        let mut pixels = vec![0_u8; 80 * 160 * 4];
        for y in 8..152_u32 {
            for x in 28..52_u32 {
                let idx = ((y * 80 + x) * 4) as usize;
                pixels[idx..idx + 4].copy_from_slice(&[180, 180, 220, 255]);
            }
        }
        // 左腕だけ明るい緑で塗る
        for y in 44..92_u32 {
            for x in 52..72_u32 {
                let idx = ((y * 80 + x) * 4) as usize;
                pixels[idx..idx + 4].copy_from_slice(&[60, 240, 80, 255]);
            }
        }
        let sprite = RgbaImage::new(80, 160, pixels).unwrap();

        let bbox = BoundingBox::new(0.25, 0.20, 0.40, 0.70);
        let rest_local = PersonPose::default_a_pose_local();

        // スクリーン座標へ変換した live_pose で左腕を肩より高く挙げる
        let mut live_screen = rest_local;
        for kp in &mut live_screen.keypoints {
            kp.x = bbox.x + kp.x * bbox.width;
            kp.y = bbox.y + kp.y * bbox.height;
        }
        let ls = live_screen.keypoints[asciikai_core::kp::LEFT_SHOULDER];
        live_screen.keypoints[asciikai_core::kp::LEFT_ELBOW] =
            Keypoint2D::new(ls.x + 0.08, ls.y - 0.12, 0.95);
        live_screen.keypoints[asciikai_core::kp::LEFT_WRIST] =
            Keypoint2D::new(ls.x + 0.14, ls.y - 0.24, 0.95);

        let grid = renderer.render_frame(
            &[RenderLayer {
                bbox,
                sprite: Some(&sprite),
                live_pose: Some(&live_screen),
                rest_pose: Some(&rest_local),
            }],
            1,
        );

        // タイトルマスク領域は腕を高く挙げても必ず BLANK のまま
        for row in 0..4 {
            for col in 0..80 {
                assert_eq!(grid.get(col, row), Some(AsciiCell::BLANK));
            }
        }

        // 肩より上（row 4..14, col 45..70）に緑色の腕ピクセルが出現していること
        let mut green_cells_above_shoulder = 0_usize;
        for row in 4..16 {
            for col in 45..75 {
                if let Some(cell) = grid.get(col, row)
                    && cell.ch != ' '
                    && cell.color[1] > cell.color[0] + 40
                {
                    green_cells_above_shoulder += 1;
                }
            }
        }
        assert!(
            green_cells_above_shoulder >= 4,
            "raised green arm should appear above shoulder, got {green_cells_above_shoulder} cells"
        );
    }
}
