//! `asciikai-render` — 純粋 Rust による Live-ASCII 変換・手前優先合成・タイトル回避・差分抽出。
//!
//! OS 依存・GPU 依存を持たないため、ネイティブ表示（`winit`/`wgpu`）と将来の Wasm 表示の双方で共有できる。

use asciikai_core::traits::{AsciiRenderer, RenderLayer};
use asciikai_core::{AsciiCell, AsciiGrid, BoundingBox, CellDiff, RenderConfig, RgbaImage};

/// 生成中プレースホルダー描画に用いる文字・色。
const PLACEHOLDER_CELL: AsciiCell = AsciiCell {
    ch: ':',
    color: [120, 170, 220],
};

/// Live-ASCII レンダラ実装。
#[derive(Debug, Clone)]
pub struct LiveAsciiRenderer {
    config: RenderConfig,
    ramp: Vec<char>,
}

impl LiveAsciiRenderer {
    /// 設定からレンダラを初期化する。ランプが空の場合はデフォルト文字 `'#'` を用いる。
    pub fn new(config: RenderConfig) -> Self {
        let mut ramp: Vec<char> = config.ascii_ramp.chars().collect();
        if ramp.is_empty() {
            ramp.push('#');
        }
        Self { config, ramp }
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

    /// 指定セル `(col, row)` がいずれかのイベントタイトル領域に含まれるか判定する。
    pub fn is_masked_by_title(&self, col: usize, row: usize) -> bool {
        self.config
            .title_masks
            .iter()
            .any(|mask| mask.contains(col, row))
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

    fn draw_sprite(&self, grid: &mut AsciiGrid, bbox: BoundingBox, sprite: &RgbaImage) {
        if sprite.width == 0 || sprite.height == 0 {
            return;
        }
        let Some((x0, y0, x1, y1)) = self.grid_bounds(bbox) else {
            return;
        };
        let span_w = (x1 - x0) as f32;
        let span_h = (y1 - y0) as f32;

        for row in y0..y1 {
            for col in x0..x1 {
                if self.is_masked_by_title(col, row) {
                    continue;
                }
                let u = ((col - x0) as f32 + 0.5) / span_w;
                let v = ((row - y0) as f32 + 0.5) / span_h;
                let sx = ((u * sprite.width as f32).floor() as u32).min(sprite.width - 1);
                let sy = ((v * sprite.height as f32).floor() as u32).min(sprite.height - 1);

                if let Some([r, g, b, a]) = sprite.pixel(sx, sy)
                    && a >= self.config.alpha_threshold
                {
                    let ch = self.map_luminance_to_char([r, g, b]);
                    grid.set(
                        col,
                        row,
                        AsciiCell {
                            ch,
                            color: [r, g, b],
                        },
                    );
                }
            }
        }
    }

    fn draw_placeholder(&self, grid: &mut AsciiGrid, bbox: BoundingBox) {
        let Some((x0, y0, x1, y1)) = self.grid_bounds(bbox) else {
            return;
        };
        for row in y0..y1 {
            for col in x0..x1 {
                if !self.is_masked_by_title(col, row) {
                    grid.set(col, row, PLACEHOLDER_CELL);
                }
            }
        }
    }
}

impl AsciiRenderer for LiveAsciiRenderer {
    fn render(&self, layers: &[RenderLayer<'_>]) -> AsciiGrid {
        let mut grid = AsciiGrid::blank(self.config.grid_width, self.config.grid_height);

        // 奥から手前へ描画（Painter's Algorithm）: 面積の大きい手前の人物が上書きする
        let mut ordered: Vec<&RenderLayer<'_>> = layers.iter().collect();
        ordered.sort_by(|a, b| a.bbox.area().total_cmp(&b.bbox.area()));

        for layer in ordered {
            match layer.sprite {
                Some(sprite) => self.draw_sprite(&mut grid, layer.bbox, sprite),
                None => self.draw_placeholder(&mut grid, layer.bbox),
            }
        }

        grid
    }
}

/// 前フレームと現フレームの `AsciiGrid` を比較し、変化したセルのみを抽出する（差分更新用）。
pub fn diff_grids(prev: &AsciiGrid, curr: &AsciiGrid) -> Vec<CellDiff> {
    if prev.width != curr.width || prev.height != curr.height {
        // グリッドサイズ変更時は全セル更新として返す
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

#[cfg(test)]
mod tests {
    use asciikai_core::TitleMask;

    use super::*;

    fn solid_sprite(rgba: [u8; 4]) -> RgbaImage {
        RgbaImage::new(2, 2, rgba.repeat(4)).unwrap()
    }

    #[test]
    fn title_mask_keeps_cells_blank() {
        let cfg = RenderConfig {
            grid_width: 10,
            grid_height: 10,
            ascii_ramp: " .#".to_string(),
            alpha_threshold: 32,
            title_masks: vec![TitleMask {
                x: 2,
                y: 2,
                width: 4,
                height: 3,
            }],
            ..RenderConfig::default()
        };
        let renderer = LiveAsciiRenderer::new(cfg);
        let sprite = solid_sprite([255, 255, 255, 255]);
        let grid = renderer.render(&[RenderLayer {
            bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0),
            sprite: Some(&sprite),
        }]);

        assert_eq!(grid.get(3, 3), Some(AsciiCell::BLANK));
        assert_eq!(grid.get(0, 0).unwrap().ch, '#');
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
        let renderer = LiveAsciiRenderer::new(cfg);

        let bg_sprite = solid_sprite([128, 128, 128, 255]); // '.'
        let fg_sprite = solid_sprite([255, 255, 255, 255]); // '#'

        // あえて手前（面積大）を先頭に渡しても、手前が勝つことを確認
        let grid = renderer.render(&[
            RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 0.8, 0.8),
                sprite: Some(&fg_sprite),
            },
            RenderLayer {
                bbox: BoundingBox::new(0.2, 0.2, 0.4, 0.4),
                sprite: Some(&bg_sprite),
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
        let renderer = LiveAsciiRenderer::new(cfg);
        let bg = solid_sprite([255, 255, 255, 255]);
        let transparent_fg = solid_sprite([0, 0, 0, 0]);

        let grid = renderer.render(&[
            RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 0.5, 0.5),
                sprite: Some(&bg),
            },
            RenderLayer {
                bbox: BoundingBox::new(0.0, 0.0, 1.0, 1.0),
                sprite: Some(&transparent_fg),
            },
        ]);

        assert_eq!(grid.get(0, 0).unwrap().ch, '#');
    }

    #[test]
    fn diff_grids_returns_only_changed_cells() {
        let mut prev = AsciiGrid::blank(4, 4);
        let mut curr = AsciiGrid::blank(4, 4);
        prev.set(
            1,
            1,
            AsciiCell {
                ch: '.',
                color: [10, 10, 10],
            },
        );
        curr.set(
            1,
            1,
            AsciiCell {
                ch: '#',
                color: [255, 255, 255],
            },
        );

        let diffs = diff_grids(&prev, &curr);
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].col, 1);
        assert_eq!(diffs[0].row, 1);
        assert_eq!(diffs[0].cell.ch, '#');
    }
}
