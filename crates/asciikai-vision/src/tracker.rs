//! ByteTrack 相当の短期マルチオブジェクトトラッカー。
//!
//! - 等速モデル 2D カルマンフィルタ (`[cx, cy, aspect, height, vx, vy, va, vh]`) による位置予測
//! - 二段階アソシエーション（高信頼度検出 → 低信頼度検出で一時遮蔽を救済）
//! - ハンガリアン法（Kuhn-Munkres）による最適 IoU マッチング
//! - トラックの `Tracked` / `Lost` / `Removed` ライフサイクル管理と `stable_frames` 計測

use asciikai_core::traits::Tracker;
use asciikai_core::{
    BoundingBox, Detection, PersonId, PersonPose, Track, TrackId, TrackState, TrackingConfig,
};

/// 等速 8 状態カルマンフィルタ（対角共分散近似による超高速・安定版）。
#[derive(Debug, Clone)]
struct KalmanBoxFilter {
    /// 状態ベクトル `[cx, cy, aspect, height, vx, vy, va, vh]`。
    state: [f32; 8],
    /// 各状態の推定分散。
    variance: [f32; 8],
}

impl KalmanBoxFilter {
    fn new(bbox: BoundingBox) -> Self {
        let (cx, cy) = bbox.center();
        let aspect = bbox.aspect_ratio().max(0.05);
        let height = bbox.height.max(1e-3);
        Self {
            state: [cx, cy, aspect, height, 0.0, 0.0, 0.0, 0.0],
            variance: [0.01, 0.01, 0.02, 0.01, 0.05, 0.05, 0.05, 0.05],
        }
    }

    /// 1 フレーム先の状態とバウンディングボックスを予測する。
    fn predict(&mut self) -> BoundingBox {
        // 位置 += 速度、速度には軽い減衰を掛けて長期ロスト時の暴走を防止
        for i in 0..4 {
            self.state[i] += self.state[i + 4];
            self.state[i + 4] *= 0.90;
            self.variance[i] += self.variance[i + 4] + 1e-4;
            self.variance[i + 4] += 5e-4;
        }
        self.state[2] = self.state[2].clamp(0.05, 10.0);
        self.state[3] = self.state[3].clamp(1e-3, 1.0);
        self.current_bbox()
    }

    /// 観測されたバウンディングボックスで状態と速度を更新する。
    fn update(&mut self, bbox: BoundingBox) {
        let (cx, cy) = bbox.center();
        let meas = [cx, cy, bbox.aspect_ratio().max(0.05), bbox.height.max(1e-3)];
        let meas_noise = [0.002, 0.002, 0.005, 0.002];

        for i in 0..4 {
            let innovation = meas[i] - self.state[i];
            let gain = self.variance[i] / (self.variance[i] + meas_noise[i]);
            self.state[i] += gain * innovation;
            self.variance[i] *= 1.0 - gain;

            // 観測残差から速度状態を滑らかに更新
            let vel_gain = 0.45;
            self.state[i + 4] = (1.0 - vel_gain) * self.state[i + 4] + vel_gain * innovation;
            self.variance[i + 4] = (self.variance[i + 4] * 0.75).max(1e-4);
        }
    }

    fn current_bbox(&self) -> BoundingBox {
        let height = self.state[3].clamp(1e-3, 1.0);
        let width = (self.state[2] * height).clamp(1e-3, 1.0);
        let x = self.state[0] - width * 0.5;
        let y = self.state[1] - height * 0.5;
        BoundingBox::new(x, y, width, height).clamped()
    }
}

/// 内部トラック管理構造体。
#[derive(Debug, Clone)]
struct InternalTrack {
    track_id: TrackId,
    person_id: Option<PersonId>,
    kalman: KalmanBoxFilter,
    bbox: BoundingBox,
    confidence: f32,
    pose: Option<PersonPose>,
    state: TrackState,
    stable_frames: u32,
    lost_frames: u32,
}

impl InternalTrack {
    fn to_public(&self) -> Track {
        Track {
            track_id: self.track_id,
            person_id: self.person_id.clone(),
            bbox: self.bbox,
            confidence: self.confidence,
            stable_frames: self.stable_frames,
            pose: self.pose,
        }
    }
}

/// コスト行列（`rows x cols`）の最小コスト割り当てをハンガリアン法（Kuhn-Munkres）で解く。
///
/// 返り値は `(row_idx, col_idx)` のペア一覧。
pub fn solve_linear_assignment(cost: &[Vec<f32>]) -> Vec<(usize, usize)> {
    let rows = cost.len();
    if rows == 0 {
        return Vec::new();
    }
    let cols = cost[0].len();
    if cols == 0 {
        return Vec::new();
    }

    let transposed = rows > cols;
    let (n, m) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };

    // 1-indexed Kuhn-Munkres (n <= m)
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; m + 1];
    let mut p = vec![0_usize; m + 1];
    let mut way = vec![0_usize; m + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0_usize;
        let mut minv = vec![f64::INFINITY; m + 1];
        let mut used = vec![false; m + 1];

        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0_usize;

            for j in 1..=m {
                if !used[j] {
                    let c = if transposed {
                        f64::from(cost[j - 1][i0 - 1])
                    } else {
                        f64::from(cost[i0 - 1][j - 1])
                    };
                    let cur = c - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }

            for j in 0..=m {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }

        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut assignments = Vec::with_capacity(n);
    for (j, &row_assigned) in p.iter().enumerate().skip(1) {
        if row_assigned > 0 {
            if transposed {
                assignments.push((j - 1, row_assigned - 1));
            } else {
                assignments.push((row_assigned - 1, j - 1));
            }
        }
    }
    assignments
}

/// ByteTrack 相当の二段階 IoU + カルマンフィルタ短期トラッカー。
#[derive(Debug, Clone)]
pub struct ByteTracker {
    config: TrackingConfig,
    max_persons: usize,
    next_track_id: u64,
    tracks: Vec<InternalTrack>,
}

impl ByteTracker {
    /// 設定と最大同時追跡人数（設計書: 1〜4人）を指定して初期化する。
    pub fn new(config: TrackingConfig, max_persons: usize) -> Self {
        Self {
            config,
            max_persons: max_persons.max(1),
            next_track_id: 1,
            tracks: Vec::new(),
        }
    }

    /// 指定トラックに永続 `PersonId` を紐付ける（Phase 2 の ReID 統合で使用）。
    pub fn assign_person_id(&mut self, track_id: TrackId, person_id: PersonId) -> bool {
        if let Some(track) = self.tracks.iter_mut().find(|t| t.track_id == track_id) {
            track.person_id = Some(person_id);
            true
        } else {
            false
        }
    }

    /// 現在保持しているアクティブ＋ロストトラック数を返す。
    pub fn total_track_count(&self) -> usize {
        self.tracks.len()
    }

    fn associate(
        track_indices: &[usize],
        det_indices: &[usize],
        tracks: &[InternalTrack],
        detections: &[Detection],
        min_iou: f32,
    ) -> (Vec<(usize, usize)>, Vec<usize>, Vec<usize>) {
        if track_indices.is_empty() || det_indices.is_empty() {
            return (Vec::new(), track_indices.to_vec(), det_indices.to_vec());
        }

        let cost: Vec<Vec<f32>> = track_indices
            .iter()
            .map(|&ti| {
                det_indices
                    .iter()
                    .map(|&di| 1.0 - tracks[ti].bbox.iou(&detections[di].bbox))
                    .collect()
            })
            .collect();

        let raw_matches = solve_linear_assignment(&cost);
        let mut matched = Vec::new();
        let mut matched_t = vec![false; track_indices.len()];
        let mut matched_d = vec![false; det_indices.len()];

        for (r, c) in raw_matches {
            let iou = 1.0 - cost[r][c];
            if iou >= min_iou {
                matched.push((track_indices[r], det_indices[c]));
                matched_t[r] = true;
                matched_d[c] = true;
            }
        }

        let unmatched_tracks = track_indices
            .iter()
            .enumerate()
            .filter_map(|(r, &ti)| (!matched_t[r]).then_some(ti))
            .collect();
        let unmatched_dets = det_indices
            .iter()
            .enumerate()
            .filter_map(|(c, &di)| (!matched_d[c]).then_some(di))
            .collect();

        (matched, unmatched_tracks, unmatched_dets)
    }
}

impl Tracker for ByteTracker {
    fn update(&mut self, detections: &[Detection]) -> Vec<Track> {
        // 1. 全トラックのカルマン予測を実行
        for track in &mut self.tracks {
            track.bbox = track.kalman.predict();
        }

        // 2. 検出を高信頼度と低信頼度に分割
        let mut high_dets = Vec::new();
        let mut low_dets = Vec::new();
        for (i, det) in detections.iter().enumerate() {
            if det.confidence >= self.config.high_score_threshold {
                high_dets.push(i);
            } else if det.confidence >= self.config.low_score_threshold {
                low_dets.push(i);
            }
        }

        // 3. Stage 1: 全 Tracked + Lost トラックと高信頼度検出をマッチング
        let candidate_tracks: Vec<usize> = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| (t.state != TrackState::Removed).then_some(i))
            .collect();

        let (stage1_matches, unmatched_tracks_1, unmatched_high_dets) = Self::associate(
            &candidate_tracks,
            &high_dets,
            &self.tracks,
            detections,
            self.config.match_iou_threshold,
        );

        for (ti, di) in stage1_matches {
            let det = &detections[di];
            let track = &mut self.tracks[ti];
            track.kalman.update(det.bbox);
            track.bbox = track.kalman.current_bbox();
            track.confidence = det.confidence;
            if det.pose.is_some() {
                track.pose = det.pose;
            }
            track.state = TrackState::Tracked;
            track.lost_frames = 0;
            track.stable_frames = track.stable_frames.saturating_add(1);
        }

        // 4. Stage 2: 未一致の Tracked および直近 Lost トラックと低信頼度検出をマッチング
        //    （一時遮蔽やカメラ近距離での顔アップによる信頼度低下を救済）
        let remaining_candidates: Vec<usize> = unmatched_tracks_1
            .iter()
            .copied()
            .filter(|&ti| {
                self.tracks[ti].state == TrackState::Tracked
                    || (self.tracks[ti].state == TrackState::Lost
                        && self.tracks[ti].lost_frames <= 15)
            })
            .collect();
        let stage2_min_iou = (self.config.match_iou_threshold * 0.50).max(0.10);

        let (stage2_matches, unmatched_tracks_2, _unmatched_low_dets) = Self::associate(
            &remaining_candidates,
            &low_dets,
            &self.tracks,
            detections,
            stage2_min_iou,
        );

        for (ti, di) in stage2_matches {
            let det = &detections[di];
            let track = &mut self.tracks[ti];
            track.kalman.update(det.bbox);
            track.bbox = track.kalman.current_bbox();
            track.confidence = det.confidence;
            if det.pose.is_some() {
                track.pose = det.pose;
            }
            track.state = TrackState::Tracked;
            track.lost_frames = 0;
            track.stable_frames = track.stable_frames.saturating_add(1);
        }

        // 5. マッチしなかったトラックを Lost へ遷移・期限切れを破棄
        let stage1_older_lost: Vec<usize> = unmatched_tracks_1
            .into_iter()
            .filter(|&ti| {
                self.tracks[ti].state == TrackState::Lost && self.tracks[ti].lost_frames > 15
            })
            .collect();

        for ti in unmatched_tracks_2.into_iter().chain(stage1_older_lost) {
            let track = &mut self.tracks[ti];
            track.state = TrackState::Lost;
            track.lost_frames = track.lost_frames.saturating_add(1);
            if track.lost_frames > self.config.max_lost_frames {
                track.state = TrackState::Removed;
            }
        }
        self.tracks.retain(|t| t.state != TrackState::Removed);

        // 6. 未一致の高信頼度検出から新規トラックを面積降順で生成
        let mut new_det_indices = unmatched_high_dets;
        new_det_indices.sort_by(|&a, &b| {
            detections[b]
                .bbox
                .area()
                .total_cmp(&detections[a].bbox.area())
        });

        for di in new_det_indices {
            let det = &detections[di];
            let id = TrackId(self.next_track_id);
            self.next_track_id += 1;
            self.tracks.push(InternalTrack {
                track_id: id,
                person_id: None,
                kalman: KalmanBoxFilter::new(det.bbox),
                bbox: det.bbox,
                confidence: det.confidence,
                pose: det.pose,
                state: TrackState::Tracked,
                stable_frames: 1,
                lost_frames: 0,
            });
        }

        // 7. 現在 Tracked なトラックを手前優先（面積降順）で最大 max_persons 人まで返す
        let mut active: Vec<Track> = self
            .tracks
            .iter()
            .filter(|t| t.state == TrackState::Tracked)
            .map(InternalTrack::to_public)
            .collect();
        active.sort_by(|a, b| b.bbox.area().total_cmp(&a.bbox.area()));
        active.truncate(self.max_persons);
        active
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracker_maintains_id_across_brief_occlusion_and_low_score_recovery() {
        let mut tracker = ByteTracker::new(TrackingConfig::default(), 4);

        // Frame 1: 高信頼度検出
        let t1 = tracker.update(&[Detection {
            bbox: BoundingBox::new(0.20, 0.20, 0.20, 0.50),
            confidence: 0.90,
            pose: None,
        }]);
        assert_eq!(t1.len(), 1);
        let id = t1[0].track_id;

        // Frame 2: 完全に検出欠損（一時オクルージョン）
        let t2 = tracker.update(&[]);
        assert!(t2.is_empty());

        // Frame 3: 高信頼度で再検出 → 同じ track_id を維持
        let t3 = tracker.update(&[Detection {
            bbox: BoundingBox::new(0.22, 0.20, 0.20, 0.50),
            confidence: 0.88,
            pose: None,
        }]);
        assert_eq!(t3.len(), 1);
        assert_eq!(t3[0].track_id, id);

        // Frame 4: 低信頼度 (0.35) に低下しても ByteTrack Stage 2 で救済される
        let t4 = tracker.update(&[Detection {
            bbox: BoundingBox::new(0.24, 0.20, 0.20, 0.50),
            confidence: 0.35,
            pose: None,
        }]);
        assert_eq!(t4.len(), 1);
        assert_eq!(t4[0].track_id, id);
        assert_eq!(t4[0].stable_frames, 3);
    }

    #[test]
    fn tracker_handles_crossing_persons_without_swapping_ids() {
        let mut tracker = ByteTracker::new(TrackingConfig::default(), 4);

        // 左から右へ動く A（手前・大きい）、右から左へ動く B（奥・小さい）
        let mut id_a = None;
        let mut id_b = None;

        for step in 0..10 {
            let ax = 0.10 + step as f32 * 0.05;
            let bx = 0.70 - step as f32 * 0.05;
            let dets = vec![
                Detection {
                    bbox: BoundingBox::new(ax, 0.15, 0.25, 0.65),
                    confidence: 0.92,
                    pose: None,
                },
                Detection {
                    bbox: BoundingBox::new(bx, 0.30, 0.14, 0.40),
                    confidence: 0.89,
                    pose: None,
                },
            ];
            let tracks = tracker.update(&dets);
            assert_eq!(tracks.len(), 2);
            // 手前優先ソートなので tracks[0] が常に面積の大きい A
            if step == 0 {
                id_a = Some(tracks[0].track_id);
                id_b = Some(tracks[1].track_id);
            } else {
                assert_eq!(Some(tracks[0].track_id), id_a);
                assert_eq!(Some(tracks[1].track_id), id_b);
            }
        }
    }

    #[test]
    fn tracker_caps_output_to_max_persons_by_foreground_area() {
        let mut tracker = ByteTracker::new(TrackingConfig::default(), 4);
        let dets = vec![
            Detection {
                bbox: BoundingBox::new(0.00, 0.10, 0.25, 0.70),
                confidence: 0.90,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.26, 0.15, 0.20, 0.60),
                confidence: 0.90,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.48, 0.20, 0.16, 0.50),
                confidence: 0.90,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.66, 0.25, 0.13, 0.42),
                confidence: 0.90,
                pose: None,
            },
            Detection {
                bbox: BoundingBox::new(0.82, 0.30, 0.08, 0.25),
                confidence: 0.90,
                pose: None,
            },
        ];
        let tracks = tracker.update(&dets);
        assert_eq!(tracks.len(), 4);
        for pair in tracks.windows(2) {
            assert!(pair[0].bbox.area() >= pair[1].bbox.area());
        }
    }

    #[test]
    fn tracker_prunes_lost_track_after_max_lost_frames() {
        let cfg = TrackingConfig {
            max_lost_frames: 2,
            ..TrackingConfig::default()
        };
        let mut tracker = ByteTracker::new(cfg, 4);

        let _ = tracker.update(&[Detection {
            bbox: BoundingBox::new(0.2, 0.2, 0.2, 0.5),
            confidence: 0.9,
            pose: None,
        }]);
        assert_eq!(tracker.total_track_count(), 1);

        let _ = tracker.update(&[]); // lost = 1
        let _ = tracker.update(&[]); // lost = 2
        assert_eq!(tracker.total_track_count(), 1);
        let _ = tracker.update(&[]); // lost = 3 > 2 → pruned
        assert_eq!(tracker.total_track_count(), 0);
    }

    #[test]
    fn tracker_rescues_recently_lost_closeup_track_with_low_score_detection() {
        let mut tracker = ByteTracker::new(TrackingConfig::default(), 4);

        // Frame 1: 近距離の顔アップ（大きな bbox）で高信頼度検出
        let t1 = tracker.update(&[Detection {
            bbox: BoundingBox::new(0.10, 0.05, 0.80, 0.90),
            confidence: 0.85,
            pose: None,
        }]);
        assert_eq!(t1.len(), 1);
        let id = t1[0].track_id;

        // Frame 2-3: 顔がさらに近づき一時的に検出欠損（Lost 状態）
        assert!(tracker.update(&[]).is_empty());
        assert!(tracker.update(&[]).is_empty());

        // Frame 4: 低信頼度 (0.22) で再検出されても Stage 2 で同一 track_id を復帰できること
        let t4 = tracker.update(&[Detection {
            bbox: BoundingBox::new(0.12, 0.02, 0.82, 0.95),
            confidence: 0.22,
            pose: None,
        }]);
        assert_eq!(t4.len(), 1);
        assert_eq!(t4[0].track_id, id);
    }
}
