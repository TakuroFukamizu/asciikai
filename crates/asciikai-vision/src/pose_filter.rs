//! One Euro Filter による 2D 骨格キーポイントの低遅延スムージング。
//!
//! 静止時の微細ジッター（手足のブルつき）を強力に抑えつつ、
//! 素早く手を振ったり首を傾げた時はカットオフ周波数を自動上昇させて遅延を最小化する。

use std::collections::HashMap;
use std::f32::consts::TAU;

use asciikai_core::{COCO_KEYPOINT_COUNT, Keypoint2D, PersonPose, TrackId};

/// 1 次元スカラー値向けの One Euro Filter。
#[derive(Debug, Clone)]
struct OneEuroScalar {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
}

impl OneEuroScalar {
    const fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
        }
    }

    fn alpha(dt: f32, cutoff: f32) -> f32 {
        let tau = 1.0 / (TAU * cutoff.max(1e-4));
        1.0 / (1.0 + tau / dt.max(1e-4))
    }

    fn filter(&mut self, value: f32, dt_secs: f32) -> f32 {
        let Some(prev) = self.x_prev else {
            self.x_prev = Some(value);
            self.dx_prev = 0.0;
            return value;
        };

        let dt = dt_secs.clamp(1.0 / 240.0, 0.5);
        let dx = (value - prev) / dt;
        let a_d = Self::alpha(dt, self.d_cutoff);
        let edx = a_d * dx + (1.0 - a_d) * self.dx_prev;
        self.dx_prev = edx;

        let cutoff = self.min_cutoff + self.beta * edx.abs();
        let a = Self::alpha(dt, cutoff);
        let filtered = a * value + (1.0 - a) * prev;
        self.x_prev = Some(filtered);
        filtered
    }

    fn reset(&mut self, value: f32) {
        self.x_prev = Some(value);
        self.dx_prev = 0.0;
    }
}

#[derive(Debug, Clone)]
struct TrackPoseFilter {
    fx: [OneEuroScalar; COCO_KEYPOINT_COUNT],
    fy: [OneEuroScalar; COCO_KEYPOINT_COUNT],
    last_ts_ms: i64,
}

impl TrackPoseFilter {
    fn new(min_cutoff: f32, beta: f32, d_cutoff: f32, ts_ms: i64) -> Self {
        Self {
            fx: std::array::from_fn(|_| OneEuroScalar::new(min_cutoff, beta, d_cutoff)),
            fy: std::array::from_fn(|_| OneEuroScalar::new(min_cutoff, beta, d_cutoff)),
            last_ts_ms: ts_ms,
        }
    }

    fn update(&mut self, pose: &PersonPose, ts_ms: i64, min_conf: f32) -> PersonPose {
        let dt_secs = ((ts_ms - self.last_ts_ms).max(1) as f32) / 1000.0;
        self.last_ts_ms = ts_ms;

        let mut out = [Keypoint2D::default(); COCO_KEYPOINT_COUNT];
        for (i, slot) in out.iter_mut().enumerate() {
            let kp = pose.keypoints[i];
            if kp.confidence >= min_conf {
                // 長時間途切れた関節が復帰した場合は過去値に引きずられないようリセット
                if dt_secs > 0.35 {
                    self.fx[i].reset(kp.x);
                    self.fy[i].reset(kp.y);
                }
                let sx = self.fx[i].filter(kp.x, dt_secs);
                let sy = self.fy[i].filter(kp.y, dt_secs);
                *slot = Keypoint2D::new(sx, sy, kp.confidence);
            } else {
                *slot = kp;
            }
        }
        PersonPose { keypoints: out }
    }
}

/// 複数トラックの 2D 骨格を One Euro Filter で平滑化するマネージャ。
#[derive(Debug, Clone)]
pub struct PoseSmoother {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    min_conf: f32,
    filters: HashMap<TrackId, TrackPoseFilter>,
}

impl Default for PoseSmoother {
    fn default() -> Self {
        // 30fps の人物トラッキングに最適化した既定パラメータ
        Self::new(1.8, 0.04, 1.0, 0.25)
    }
}

impl PoseSmoother {
    /// パラメータを指定してスムーサーを作成する。
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32, min_conf: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            min_conf,
            filters: HashMap::new(),
        }
    }

    /// 指定トラックの骨格を平滑化して返す。
    pub fn smooth(&mut self, track_id: TrackId, pose: &PersonPose, ts_ms: i64) -> PersonPose {
        let filter = self.filters.entry(track_id).or_insert_with(|| {
            TrackPoseFilter::new(self.min_cutoff, self.beta, self.d_cutoff, ts_ms)
        });
        filter.update(pose, ts_ms, self.min_conf)
    }

    /// アクティブでないトラックのフィルタ状態を破棄してメモリを一定に保つ。
    pub fn retain_tracks(&mut self, active_ids: &[TrackId]) {
        self.filters.retain(|tid, _| active_ids.contains(tid));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pose_smoother_dampens_jitter_and_tracks_fast_motion() {
        let mut smoother = PoseSmoother::default();
        let tid = TrackId(1);

        // 1. 静止中の微小ジッター (±0.01) が減衰すること
        let mut max_dev = 0.0_f32;
        for step in 0..20_i64 {
            let jitter = if step % 2 == 0 { 0.01 } else { -0.01 };
            let mut pose = PersonPose::default_a_pose_local();
            pose.keypoints[0].x = 0.50 + jitter;
            let smoothed = smoother.smooth(tid, &pose, step * 33);
            if step >= 5 {
                max_dev = max_dev.max((smoothed.keypoints[0].x - 0.50).abs());
            }
        }
        assert!(max_dev < 0.008, "expected jitter to dampen, got {max_dev}");

        // 2. 大きな動き（手を振る）へ素早く追従すること
        let mut last_x = 0.50;
        for step in 20..30_i64 {
            let mut pose = PersonPose::default_a_pose_local();
            pose.keypoints[9].x = 0.85;
            let smoothed = smoother.smooth(tid, &pose, step * 33);
            last_x = smoothed.keypoints[9].x;
        }
        assert!((last_x - 0.85).abs() < 0.05);
    }
}
