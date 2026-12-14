//! 展示現場向けデバッグオーバーレイ描画（タイトル矩形マスク厳守）。

use asciikai_core::{AsciiCell, AsciiGrid, TitleMask};

/// デバッグオーバーレイに表示する稼働メトリクス。
#[derive(Debug, Clone)]
pub struct DebugOverlayInfo {
    /// 実効フレームレート。
    pub fps: f64,
    /// 現在追跡中の人物数。
    pub active_persons: usize,
    /// 最大人数上限。
    pub max_persons: usize,
    /// 現在の服装テーマキー。
    pub theme_key: String,
    /// 生成ジョブ完了数 / 投入数。
    pub gen_succeeded: usize,
    /// 生成ジョブ累計投入数。
    pub gen_submitted: usize,
    /// Redis が縮退（InMemory フォールバック）中か。
    pub redis_degraded: bool,
    /// GPU 差分転送比率 (`0.0..=1.0`)。
    pub diff_ratio: f64,
}

/// グリッド最下行へコンパクトなデバッグステータスバーを重ね描きする。
///
/// タイトル矩形マスク領域（`title_masks`）内のセルには一切書き込まない。
pub fn apply_debug_overlay(
    grid: &mut AsciiGrid,
    info: &DebugOverlayInfo,
    title_masks: &[TitleMask],
) {
    if grid.height == 0 || grid.width == 0 {
        return;
    }

    let redis_label = if info.redis_degraded {
        "MEM-FB"
    } else {
        "REDIS"
    };
    let line = format!(
        " FPS:{:>5.1} | PERS:{}/{} | THEME:{} | GEN:{}/{} | {} | DIFF:{:>4.1}% | [F]ull [D]bg [T]heme [R]eload [Q]uit ",
        info.fps,
        info.active_persons,
        info.max_persons,
        info.theme_key,
        info.gen_succeeded,
        info.gen_submitted,
        redis_label,
        info.diff_ratio * 100.0,
    );

    let row = grid.height - 1;
    let color = [110, 235, 180];
    for (col, ch) in line.chars().take(grid.width).enumerate() {
        let masked = title_masks.iter().any(|m| m.contains(col, row));
        if !masked {
            grid.set(col, row, AsciiCell { ch, color });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_overlay_never_draws_inside_title_masks() {
        let mut grid = AsciiGrid::blank(80, 10);
        let masks = vec![TitleMask {
            x: 0,
            y: 9,
            width: 15,
            height: 1,
        }];
        let info = DebugOverlayInfo {
            fps: 30.0,
            active_persons: 2,
            max_persons: 4,
            theme_key: "isekai-fantasy".to_string(),
            gen_succeeded: 2,
            gen_submitted: 2,
            redis_degraded: false,
            diff_ratio: 0.08,
        };

        apply_debug_overlay(&mut grid, &info, &masks);
        for col in 0..15 {
            assert_eq!(grid.get(col, 9), Some(AsciiCell::BLANK));
        }
        assert_ne!(grid.get(20, 9), Some(AsciiCell::BLANK));
    }
}
