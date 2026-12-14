//! ステージ別レイテンシ計測（固定長リングバッファによる O(1) メモリ連続稼働対応）。

use std::collections::VecDeque;

/// 1 ステージ分のレイテンシ統計（ミリ秒）。
#[derive(Debug, Clone, Copy, Default)]
pub struct LatencySummary {
    /// 平均値（ms）。
    pub avg_ms: f64,
    /// 中央値 p50（ms）。
    pub p50_ms: f64,
    /// 95 パーセンタイル（ms）。
    pub p95_ms: f64,
    /// 99 パーセンタイル（ms）。
    pub p99_ms: f64,
    /// 最大値（ms）。
    pub max_ms: f64,
}

/// 1 フレーム分のステージ別計測値（ミリ秒）。
#[derive(Debug, Clone, Copy, Default)]
pub struct FrameTiming {
    /// カメラ / ソース取得時間。
    pub capture_ms: f64,
    /// 人物検出時間。
    pub detect_ms: f64,
    /// ByteTrack 追跡時間。
    pub track_ms: f64,
    /// 顔アライメント・ReID・ストア処理時間。
    pub reid_ms: f64,
    /// ASCII 変換・合成・差分抽出時間。
    pub render_ms: f64,
    /// 1 フレーム合計時間。
    pub total_ms: f64,
}

/// 固定ウィンドウ幅のリングバッファでステージ別レイテンシを集計するコレクタ。
///
/// 長時間展示（数時間〜終日稼働）でもメモリ使用量が一定上限（`window_capacity`）を超えない。
#[derive(Debug, Clone)]
pub struct MetricsCollector {
    window_capacity: usize,
    samples: VecDeque<FrameTiming>,
    total_frames: u64,
    recovered_errors: u64,
}

impl MetricsCollector {
    /// 最大保持サンプル数を指定して初期化する（例: 1000 フレーム）。
    pub fn new(window_capacity: usize) -> Self {
        let cap = window_capacity.max(1);
        Self {
            window_capacity: cap,
            samples: VecDeque::with_capacity(cap),
            total_frames: 0,
            recovered_errors: 0,
        }
    }

    /// 1 フレームの計測値を記録する。
    pub fn record(&mut self, timing: FrameTiming) {
        if self.samples.len() == self.window_capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(timing);
        self.total_frames += 1;
    }

    /// 自動復帰した一時エラー件数を加算する。
    pub fn record_recovered_error(&mut self) {
        self.recovered_errors += 1;
    }

    /// 累計処理フレーム数を返す。
    pub const fn total_frames(&self) -> u64 {
        self.total_frames
    }

    /// 現在バッファに保持中のサンプル数を返す。
    pub fn buffered_samples(&self) -> usize {
        self.samples.len()
    }

    /// 自動復帰したエラー累計を返す。
    pub const fn recovered_errors(&self) -> u64 {
        self.recovered_errors
    }

    /// 直近ウィンドウの平均処理時間から推定される実行可能 FPS を返す。
    pub fn effective_fps(&self) -> f64 {
        let total = self.summary(|t| t.total_ms);
        if total.avg_ms > 1e-6 {
            1000.0 / total.avg_ms
        } else {
            0.0
        }
    }

    /// 指定ステージの統計（avg / p50 / p95 / p99 / max）を算出する。
    pub fn summary<F>(&self, extractor: F) -> LatencySummary
    where
        F: Fn(&FrameTiming) -> f64,
    {
        if self.samples.is_empty() {
            return LatencySummary::default();
        }
        let mut vals: Vec<f64> = self.samples.iter().map(extractor).collect();
        vals.sort_by(f64::total_cmp);

        let sum: f64 = vals.iter().sum();
        let len = vals.len();
        LatencySummary {
            avg_ms: sum / len as f64,
            p50_ms: percentile(&vals, 0.50),
            p95_ms: percentile(&vals, 0.95),
            p99_ms: percentile(&vals, 0.99),
            max_ms: vals[len - 1],
        }
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * q.clamp(0.0, 1.0)).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collector_bounds_memory_and_computes_percentiles() {
        let mut collector = MetricsCollector::new(100);
        for i in 1..=250 {
            collector.record(FrameTiming {
                capture_ms: 0.5,
                detect_ms: 1.0,
                track_ms: 0.02,
                reid_ms: 2.0,
                render_ms: 0.4,
                total_ms: i as f64,
            });
        }
        // 250 フレーム投入してもバッファ上限 100 を超えない（O(1) メモリ保証）
        assert_eq!(collector.total_frames(), 250);
        assert_eq!(collector.buffered_samples(), 100);

        let s = collector.summary(|t| t.total_ms);
        assert!((s.p50_ms - 200.0).abs() <= 1.5);
        assert!(s.p95_ms >= 244.0);
        assert!((s.max_ms - 250.0).abs() < 1e-6);
    }
}
