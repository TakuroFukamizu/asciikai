//! 展示現場向けデバッグオーバーレイおよび API エラーバナー描画（タイトル矩形マスク厳守）。

use asciikai_core::{AsciiCell, AsciiGrid, BoundingBox, TitleMask};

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
    /// 生成ジョブ完了数。
    pub gen_succeeded: usize,
    /// 生成ジョブ累計投入数。
    pub gen_submitted: usize,
    /// 生成ジョブ失敗数。
    pub gen_failed: usize,
    /// 直近の生成失敗メッセージ要約（ある場合）。
    pub gen_error_hint: Option<String>,
    /// Redis が縮退（InMemory フォールバック）中か。
    pub redis_degraded: bool,
    /// YOLO11n-pose によるリアルタイム骨格同期が稼働中か。
    pub pose_active: bool,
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
    let err_part = if info.gen_failed > 0 {
        match info.gen_error_hint.as_deref() {
            Some(hint) => format!(" ERR:{}[{}]", info.gen_failed, hint),
            None => format!(" ERR:{}", info.gen_failed),
        }
    } else {
        String::new()
    };
    let pose_label = if info.pose_active {
        "POSE:ON"
    } else {
        "POSE:OFF"
    };
    let line = format!(
        " FPS:{:>5.1} | PERS:{}/{} | {} | THEME:{} | GEN:{}/{}{} | {} | DIFF:{:>4.1}% | [F]ull [D]bg [T]heme [R]eload [Q]uit ",
        info.fps,
        info.active_persons,
        info.max_persons,
        pose_label,
        info.theme_key,
        info.gen_succeeded,
        info.gen_submitted,
        err_part,
        redis_label,
        info.diff_ratio * 100.0,
    );

    let row = grid.height - 1;
    let color = if info.gen_failed > 0 {
        [255, 165, 95]
    } else {
        [110, 235, 180]
    };
    for (col, ch) in line.chars().take(grid.width).enumerate() {
        let masked = title_masks.iter().any(|m| m.contains(col, row));
        if !masked {
            grid.set(col, row, AsciiCell { ch, color });
        }
    }
}

/// Nano Banana 3 API 失敗時（特に HTTP 429 Free Tier `limit: 0`）に、
/// `--debug-overlay` の有無に関わらず画面上部へ明確な案内バナーを描画する。
///
/// 内蔵 8x8 ASCII グリフアトラスで確実に視認できるよう印字可能 ASCII で構成し、
/// `title_masks` 領域には侵入しない。
pub fn apply_api_error_banner(
    grid: &mut AsciiGrid,
    raw_error: &str,
    model: &str,
    title_masks: &[TitleMask],
) {
    if grid.width < 32 || grid.height < 8 {
        return;
    }

    let lines: Vec<String> = if raw_error.contains("limit: 0") || raw_error.contains("free_tier") {
        vec![
            "[!] GEMINI API ERROR: HTTP 429 (Free Tier limit: 0)".to_string(),
            format!("    Model '{model}' requires Paid Tier (Billing enabled)."),
            "    Please review billing at: https://aistudio.google.com/apikey".to_string(),
        ]
    } else if raw_error.contains("401") || raw_error.contains("403") {
        vec![
            "[!] GEMINI API AUTH ERROR (HTTP 401/403)".to_string(),
            "    Check GEMINI_API_KEY in .env and project permissions.".to_string(),
            "    API Keys: https://aistudio.google.com/apikey".to_string(),
        ]
    } else {
        let short: String = raw_error
            .chars()
            .filter(|c| c.is_ascii() && !c.is_control())
            .take(grid.width.saturating_sub(10).min(68))
            .collect();
        vec![
            "[!] GEMINI API GENERATION ERROR".to_string(),
            format!("    {short}"),
            "    Check terminal logs for full details.".to_string(),
        ]
    };

    let inner_w = lines
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(20)
        .min(grid.width.saturating_sub(4));
    let box_w = inner_w + 4;
    let start_col = (grid.width.saturating_sub(box_w)) / 2;
    let start_row = 1_usize;

    let border_color = [255, 110, 80];
    let text_color = [255, 220, 130];

    let horizontal = format!("+{}+", "-".repeat(inner_w + 2));
    draw_banner_line(
        grid,
        start_col,
        start_row,
        &horizontal,
        border_color,
        title_masks,
    );
    for (idx, content) in lines.iter().enumerate() {
        let clipped: String = content.chars().take(inner_w).collect();
        let padded = format!("| {:<width$} |", clipped, width = inner_w);
        draw_banner_line(
            grid,
            start_col,
            start_row + 1 + idx,
            &padded,
            text_color,
            title_masks,
        );
    }
    draw_banner_line(
        grid,
        start_col,
        start_row + 1 + lines.len(),
        &horizontal,
        border_color,
        title_masks,
    );
}

/// Nano Banana 3 で立ち絵を生成中の間、画面上部中央へアニメーション付きステータスバナーを表示する。
///
/// `--debug-overlay` の有無に関わらず表示され、生成完了と同時に自動で消える。
pub fn apply_generating_banner(
    grid: &mut AsciiGrid,
    in_flight: usize,
    model: &str,
    theme_key: &str,
    frame_index: u64,
    title_masks: &[TitleMask],
) {
    if in_flight == 0 || grid.width < 36 || grid.height < 6 {
        return;
    }

    const SPINNER: [char; 4] = ['|', '/', '-', '\\'];
    const DOTS: [&str; 4] = ["   ", ".  ", ".. ", "..."];
    let phase = ((frame_index / 4) as usize) % 4;
    let spin = SPINNER[phase];
    let dots = DOTS[phase];

    let lines = [
        format!("[{spin}] Nano Banana 3 Generating{dots} ({in_flight} in flight)"),
        format!("    Model: {model}  |  Theme: {theme_key}"),
    ];

    let inner_w = lines
        .iter()
        .map(String::len)
        .max()
        .unwrap_or(24)
        .min(grid.width.saturating_sub(4));
    let box_w = inner_w + 4;
    let start_col = (grid.width.saturating_sub(box_w)) / 2;
    let start_row = 1_usize;

    let border_color = [90, 210, 255];
    let text_color = [180, 245, 255];

    let horizontal = format!("+{}+", "-".repeat(inner_w + 2));
    draw_banner_line(
        grid,
        start_col,
        start_row,
        &horizontal,
        border_color,
        title_masks,
    );
    for (idx, content) in lines.iter().enumerate() {
        let clipped: String = content.chars().take(inner_w).collect();
        let padded = format!("| {:<width$} |", clipped, width = inner_w);
        draw_banner_line(
            grid,
            start_col,
            start_row + 1 + idx,
            &padded,
            text_color,
            title_masks,
        );
    }
    draw_banner_line(
        grid,
        start_col,
        start_row + 1 + lines.len(),
        &horizontal,
        border_color,
        title_masks,
    );
}

/// 生成中となっている個別の人物の頭上に `[ * GENERATING... ]` ラベルを重ね描きする。
pub fn apply_person_generating_tag(
    grid: &mut AsciiGrid,
    bbox: BoundingBox,
    frame_index: u64,
    title_masks: &[TitleMask],
) {
    if grid.width < 20 || grid.height < 4 {
        return;
    }

    const SPINNER: [char; 4] = ['|', '/', '-', '\\'];
    let spin = SPINNER[((frame_index / 4) as usize) % 4];
    let tag = format!("[ {spin} GENERATING... ]");

    let (cx_norm, _) = bbox.center();
    let center_col = (cx_norm.clamp(0.0, 1.0) * grid.width as f32).round() as usize;
    let start_col = center_col
        .saturating_sub(tag.len() / 2)
        .min(grid.width.saturating_sub(tag.len()));
    let head_row = (bbox.y.clamp(0.0, 1.0) * grid.height as f32).floor() as usize;
    let row = head_row
        .saturating_sub(1)
        .clamp(5.min(grid.height - 1), grid.height - 1);

    draw_banner_line(grid, start_col, row, &tag, [120, 235, 255], title_masks);
}

fn draw_banner_line(
    grid: &mut AsciiGrid,
    start_col: usize,
    row: usize,
    text: &str,
    color: [u8; 3],
    title_masks: &[TitleMask],
) {
    if row >= grid.height {
        return;
    }
    for (i, ch) in text.chars().enumerate() {
        let col = start_col + i;
        if col >= grid.width {
            break;
        }
        if !title_masks.iter().any(|m| m.contains(col, row)) {
            grid.set(col, row, AsciiCell { ch, color });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_overlay_never_draws_inside_title_masks() {
        let mut grid = AsciiGrid::blank(100, 10);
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
            gen_succeeded: 1,
            gen_submitted: 2,
            gen_failed: 1,
            gen_error_hint: Some("BILLING".to_string()),
            redis_degraded: false,
            pose_active: true,
            diff_ratio: 0.08,
        };

        apply_debug_overlay(&mut grid, &info, &masks);
        for col in 0..15 {
            assert_eq!(grid.get(col, 9), Some(AsciiCell::BLANK));
        }
        assert_ne!(grid.get(20, 9), Some(AsciiCell::BLANK));
    }

    #[test]
    fn api_error_banner_displays_billing_guidance_for_free_tier_429() {
        let mut grid = AsciiGrid::blank(100, 20);
        apply_api_error_banner(
            &mut grid,
            "Gemini API HTTP 429: Quota exceeded ... limit: 0, free_tier",
            "gemini-nano-banana-3",
            &[],
        );
        let text = asciikai_render::format_plain_text(&grid);
        assert!(text.contains("HTTP 429 (Free Tier limit: 0)"));
        assert!(text.contains("Paid Tier (Billing enabled)"));
        assert!(text.contains("https://aistudio.google.com/apikey"));
    }

    #[test]
    fn generating_banner_and_person_tag_render_when_in_flight() {
        let mut grid = AsciiGrid::blank(100, 24);
        apply_generating_banner(
            &mut grid,
            1,
            "gemini-nano-banana-3",
            "isekai-fantasy",
            8,
            &[],
        );
        apply_person_generating_tag(&mut grid, BoundingBox::new(0.3, 0.3, 0.4, 0.6), 8, &[]);
        let text = asciikai_render::format_plain_text(&grid);
        assert!(text.contains("Nano Banana 3 Generating"));
        assert!(text.contains("isekai-fantasy"));
        assert!(text.contains("GENERATING..."));
    }
}
