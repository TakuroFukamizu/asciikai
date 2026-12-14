//! テーマ連動の Live-ASCII アニメーション背景描画（純粋 Rust・Wasm 互換）。
//!
//! 前景の立ち絵やライブ人物が際立つよう、背景は落ち着いた低〜中輝度で描画し、
//! かつ `TitleMask` 領域には一切侵入しない。

use asciikai_core::{AsciiCell, AsciiGrid, ColorMode, TitleMask};

/// テーマキーに応じた Live-ASCII 背景をグリッドへ描画する。
///
/// 人物レイヤーを描画する**前**に呼び出すことで、透過 PNG の透過部分からテーマ背景が自然に透けて見える。
pub fn draw_theme_background(
    grid: &mut AsciiGrid,
    theme_key: &str,
    frame_index: u64,
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    if grid.width == 0 || grid.height == 0 {
        return;
    }

    match theme_key {
        "isekai-fantasy" => draw_isekai_fantasy(grid, frame_index, title_masks, color_mode),
        "cyberpunk-tokyo" => draw_cyberpunk_tokyo(grid, frame_index, title_masks, color_mode),
        "japanese-festival" => draw_japanese_festival(grid, frame_index, title_masks, color_mode),
        "sci-fi-explorer" => draw_sci_fi_explorer(grid, frame_index, title_masks, color_mode),
        _ => draw_default_starfield(grid, frame_index, title_masks, color_mode),
    }
}

fn put_bg(
    grid: &mut AsciiGrid,
    col: usize,
    row: usize,
    ch: char,
    rgb: [u8; 3],
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    if col >= grid.width || row >= grid.height {
        return;
    }
    if title_masks.iter().any(|m| m.contains(col, row)) {
        return;
    }
    let color = apply_color_mode(rgb, color_mode);
    grid.set(col, row, AsciiCell { ch, color });
}

fn apply_color_mode(rgb: [u8; 3], mode: ColorMode) -> [u8; 3] {
    match mode {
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
            [
                (y * 0.35).round().clamp(0.0, 255.0) as u8,
                (y * 0.90).round().clamp(0.0, 255.0) as u8,
                (y * 1.10).round().clamp(0.0, 255.0) as u8,
            ]
        }
    }
}

/// 決定論的な軽量ハッシュ（背景の星・粒子配置用）。
const fn hash2d(x: usize, y: usize) -> u32 {
    let mut h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263);
    h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
    h ^ (h >> 16)
}

/// 異世界ファンタジー: 深い夜空の星屑＋浮遊する魔力粒子＋遠景の山脈と城の尖塔。
fn draw_isekai_fantasy(
    grid: &mut AsciiGrid,
    frame_index: u64,
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    let w = grid.width;
    let h = grid.height;
    let horizon = (h * 72) / 100;
    let tick = (frame_index / 4) as usize;

    for row in 0..h {
        for col in 0..w {
            if row < horizon {
                // 星空 & 控えめな紫紺の大気ドット
                let hv = hash2d(col, row);
                if hv % 67 == 0 {
                    let phase = ((hv as usize) + tick) % 6;
                    let (ch, color) = match phase {
                        0 => ('*', [135, 118, 190]),
                        1 | 2 => ('+', [95, 84, 155]),
                        _ => ('.', [68, 62, 115]),
                    };
                    put_bg(grid, col, row, ch, color, title_masks, color_mode);
                } else if hv % 23 == 0 {
                    put_bg(grid, col, row, '.', [40, 36, 72], title_masks, color_mode);
                }
            } else {
                // 遠景の丘陵と大地のグラデーション
                let depth = row - horizon;
                let ch = if depth == 0 {
                    '~'
                } else if (col + row) % 5 == 0 {
                    ':'
                } else {
                    '.'
                };
                let lift = (depth * 2).min(24) as u8;
                let color = [
                    34_u8.saturating_add(lift / 2),
                    32_u8.saturating_add(lift / 2),
                    62_u8.saturating_add(lift),
                ];
                put_bg(grid, col, row, ch, color, title_masks, color_mode);
            }
        }
    }

    // 遠景のファンタジー山並みシルエット
    for col in 0..w {
        let wave1 = (((col as f32) * 0.08).sin() * 4.5 + 4.5) as usize;
        let wave2 = (((col as f32) * 0.19 + 1.3).cos() * 2.5 + 2.5) as usize;
        let peak_h = (wave1 + wave2).min(horizon.saturating_sub(2));
        let top = horizon.saturating_sub(peak_h);
        for row in top..horizon {
            let ch = if row == top {
                '^'
            } else if (col + row) % 2 == 0 {
                '/'
            } else {
                '\\'
            };
            put_bg(grid, col, row, ch, [54, 48, 96], title_masks, color_mode);
        }
    }

    // 立ち上る金色の魔法粒子（少数・低負荷アニメ）
    let particle_count = (w / 10).max(6);
    for i in 0..particle_count {
        let base_col = (i * 11 + 3) % w;
        let drift = ((tick / 2 + i) % 3) as isize - 1;
        let col = (base_col as isize + drift).rem_euclid(w as isize) as usize;
        let row = (h.saturating_sub(1) + h - ((tick + i * 7) % h)) % h;
        let ch = if (tick + i) % 2 == 0 { '+' } else { '.' };
        put_bg(grid, col, row, ch, [175, 145, 78], title_masks, color_mode);
    }
}

/// サイバーパンク: ネオン遠近グリッド＋高層ビルシルエット＋デジタルレイン。
fn draw_cyberpunk_tokyo(
    grid: &mut AsciiGrid,
    frame_index: u64,
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    let w = grid.width;
    let h = grid.height;
    let horizon = (h * 64) / 100;
    let tick = (frame_index / 3) as usize;

    // 1. 遠景ネオンスカイライン（ビル群）
    for col in 0..w {
        let block = col / 7;
        let b_height = ((hash2d(block, 99) as usize) % (h / 3).max(4)) + 3;
        let top = horizon.saturating_sub(b_height);
        for row in top..horizon {
            let is_edge = col % 7 == 0 || row == top;
            let is_window = (col % 2 == 1) && (row % 2 == 0) && hash2d(col, row) % 5 == 0;
            if is_window {
                let c = if hash2d(col, row + 1) % 2 == 0 {
                    [130, 50, 120]
                } else {
                    [45, 115, 130]
                };
                put_bg(grid, col, row, ':', c, title_masks, color_mode);
            } else if is_edge {
                put_bg(grid, col, row, '|', [42, 34, 72], title_masks, color_mode);
            }
        }
    }

    // 2. パースペクティブ・ネオン床グリッド（下半分）
    let cx = w as f32 * 0.5;
    for row in horizon..h {
        let depth = (row - horizon + 1) as f32;
        let is_h_line = (row - horizon) % 3 == 0;
        for col in 0..w {
            let dx = col as f32 - cx;
            let ray = (dx / (depth * 0.55)).round();
            let on_ray = ((dx - ray * depth * 0.55).abs()) < 0.65;
            if is_h_line {
                let ch = if on_ray { '+' } else { '-' };
                put_bg(grid, col, row, ch, [120, 42, 115], title_masks, color_mode);
            } else if on_ray {
                let ch = if dx < -2.0 {
                    '/'
                } else if dx > 2.0 {
                    '\\'
                } else {
                    '|'
                };
                put_bg(grid, col, row, ch, [38, 105, 130], title_masks, color_mode);
            } else if (col + row) % 6 == 0 {
                put_bg(grid, col, row, '.', [28, 34, 52], title_masks, color_mode);
            }
        }
    }

    // 3. デジタルレインの雨筋（控えめなシアン）
    let streams = (w / 9).max(8);
    for i in 0..streams {
        let col = (i * 9 + 4) % w;
        let head = (tick + (hash2d(i, 7) as usize % h)) % h;
        for tail in 0..4_usize {
            let row = (head + h - tail) % h;
            let (ch, c) = match tail {
                0 => ('|', [85, 175, 195]),
                1 => (':', [55, 125, 145]),
                _ => ('.', [35, 80, 98]),
            };
            put_bg(grid, col, row, ch, c, title_masks, color_mode);
        }
    }
}

/// 和風・祭: 深い藍と朱の青海波＋提灯の淡い灯り＋舞い散る桜の花びら。
fn draw_japanese_festival(
    grid: &mut AsciiGrid,
    frame_index: u64,
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    let w = grid.width;
    let h = grid.height;
    let tick = (frame_index / 4) as usize;

    // 1. 青海波風の穏やかな波紋パターン
    for row in 0..h {
        for col in 0..w {
            let phase = (col + (row % 2) * 4) % 8;
            if row % 4 == 0 && (phase == 2 || phase == 3 || phase == 4) {
                let ch = if phase == 3 { '~' } else { '.' };
                put_bg(grid, col, row, ch, [56, 42, 74], title_masks, color_mode);
            } else if row % 4 == 2 && phase == 0 {
                put_bg(grid, col, row, ':', [46, 36, 58], title_masks, color_mode);
            }
        }
    }

    // 2. 上部に並んだ祭提灯の淡い灯り
    let lantern_row = (h / 8).clamp(1, h.saturating_sub(2));
    for col in (6..w.saturating_sub(6)).step_by(14) {
        let glow = if (tick + col) % 4 == 0 {
            [175, 95, 58]
        } else {
            [135, 72, 46]
        };
        put_bg(
            grid,
            col,
            lantern_row.saturating_sub(1),
            '|',
            [95, 62, 46],
            title_masks,
            color_mode,
        );
        put_bg(grid, col, lantern_row, 'o', glow, title_masks, color_mode);
        if col > 0 {
            put_bg(
                grid,
                col - 1,
                lantern_row,
                '(',
                [110, 56, 44],
                title_masks,
                color_mode,
            );
        }
        if col + 1 < w {
            put_bg(
                grid,
                col + 1,
                lantern_row,
                ')',
                [110, 56, 44],
                title_masks,
                color_mode,
            );
        }
    }

    // 3. 斜めに舞い散る桜の花びら
    let petals = (w / 7).max(10);
    for i in 0..petals {
        let row = (tick + (hash2d(i, 3) as usize % h)) % h;
        let col = (w + (hash2d(i, 11) as usize % w) - ((tick + i) % w)) % w;
        let ch = if i % 2 == 0 { ',' } else { '*' };
        let color = if i % 3 == 0 {
            [185, 110, 138]
        } else {
            [140, 82, 108]
        };
        put_bg(grid, col, row, ch, color, title_masks, color_mode);
    }
}

/// SF 探検隊: 宇宙スターフィールド＋淡い軌道レーダーリング。
fn draw_sci_fi_explorer(
    grid: &mut AsciiGrid,
    frame_index: u64,
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    let w = grid.width;
    let h = grid.height;
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let radius = (h as f32 * 0.42).max(4.0);
    let tick = (frame_index / 3) as usize;

    for row in 0..h {
        for col in 0..w {
            let dx = (col as f32 - cx) * 0.65;
            let dy = row as f32 - cy;
            let r = (dx * dx + dy * dy).sqrt();

            if (r - radius).abs() < 0.45 || (r - radius * 0.55).abs() < 0.35 {
                put_bg(grid, col, row, '.', [48, 86, 132], title_masks, color_mode);
            } else if row == h / 2 && col % 6 == 0 {
                put_bg(grid, col, row, '-', [38, 68, 106], title_masks, color_mode);
            } else if col == w / 2 && row % 4 == 0 {
                put_bg(grid, col, row, '|', [38, 68, 106], title_masks, color_mode);
            } else {
                let hv = hash2d(col, row);
                if hv % 53 == 0 {
                    let twinkle = ((hv as usize) + tick) % 5 == 0;
                    let (ch, c) = if twinkle {
                        ('*', [130, 170, 220])
                    } else {
                        ('.', [60, 88, 130])
                    };
                    put_bg(grid, col, row, ch, c, title_masks, color_mode);
                }
            }
        }
    }
}

/// 汎用カスタムテーマ向けフォールバック背景（穏やかな星空）。
fn draw_default_starfield(
    grid: &mut AsciiGrid,
    frame_index: u64,
    title_masks: &[TitleMask],
    color_mode: ColorMode,
) {
    let tick = (frame_index / 4) as usize;
    for row in 0..grid.height {
        for col in 0..grid.width {
            let hv = hash2d(col, row);
            if hv % 47 == 0 {
                let ch = if ((hv as usize) + tick) % 6 == 0 {
                    '+'
                } else {
                    '.'
                };
                put_bg(grid, col, row, ch, [64, 78, 108], title_masks, color_mode);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_themes_render_distinct_non_blank_backgrounds_and_respect_title_masks() {
        let masks = vec![TitleMask {
            x: 10,
            y: 2,
            width: 20,
            height: 4,
        }];
        let mut grids = Vec::new();

        for theme in [
            "isekai-fantasy",
            "cyberpunk-tokyo",
            "japanese-festival",
            "sci-fi-explorer",
        ] {
            let mut g = AsciiGrid::blank(60, 24);
            draw_theme_background(&mut g, theme, 12, &masks, ColorMode::Rgb);

            let non_blank = g.cells.iter().filter(|c| **c != AsciiCell::BLANK).count();
            assert!(
                non_blank > 50,
                "theme {theme} should render visible ASCII background"
            );

            for row in 2..6 {
                for col in 10..30 {
                    assert_eq!(g.get(col, row), Some(AsciiCell::BLANK));
                }
            }
            grids.push(g);
        }

        // 各テーマで異なる背景パターンが生成されていること
        assert_ne!(grids[0], grids[1]);
        assert_ne!(grids[1], grids[2]);
        assert_ne!(grids[2], grids[3]);
    }
}
