//! 短期追跡 ＋ 選択的 embedding 更新 ＋ 位置絞り込み複合特徴 ReID コーディネータ。

use std::collections::HashMap;

use asciikai_core::traits::{FeatureExtractor, PersonStore};
use asciikai_core::{
    BoundingBox, Embedding, PersonId, PersonRecord, ReIdConfig, Result, RgbaImage, Track, TrackId,
};
use uuid::Uuid;

use crate::face::{align_face_112, encode_rgba_to_jpeg, estimate_face_from_person_bbox};
use crate::{EmbeddingAverager, ReIdFeatures, composite_reid_score};

/// ReID 処理によって発生したイベント。
#[derive(Debug, Clone)]
pub enum ReIdEvent {
    /// 既存個体として再識別された（Redis キャッシュ済み立ち絵を再利用可能）。
    Reidentified {
        /// 短期トラック ID。
        track_id: TrackId,
        /// 再識別された永続個体 ID。
        person_id: PersonId,
        /// 複合特徴スコア。
        score: f32,
        /// 既に立ち絵 PNG がキャッシュ済みか。
        has_tachie: bool,
        /// 未生成（`has_tachie == false`）時の再生成用顔クロップ JPEG。
        face_crop_jpeg: Option<Vec<u8>>,
        /// 未生成時の再生成用全身クロップ JPEG（任意）。
        body_crop_jpeg: Option<Vec<u8>>,
    },
    /// 新規個体として登録された（Phase 3 の Nano Banana 3 非同期生成トリガー）。
    NewPerson {
        /// 短期トラック ID。
        track_id: TrackId,
        /// 新規発番された永続個体 ID。
        person_id: PersonId,
        /// アライメント済み顔クロップ JPEG（必須参照画像）。
        face_crop_jpeg: Vec<u8>,
        /// 全身クロップ JPEG（任意参照画像）。
        body_crop_jpeg: Option<Vec<u8>>,
    },
    /// 既に紐付け済みの個体の特徴・最終位置を更新した。
    Refreshed {
        /// 短期トラック ID。
        track_id: TrackId,
        /// 永続個体 ID。
        person_id: PersonId,
    },
}

/// 選択的 embedding 更新の安定フレーム判定（設計書 4.3）。
#[derive(Debug, Clone)]
pub struct StabilityGate {
    min_confidence: f32,
    min_stable_frames: u32,
    min_face_px: u32,
    max_overlap_iou: f32,
}

impl StabilityGate {
    /// `ReIdConfig` と最小検出信頼度からゲートを構築する。
    pub const fn new(cfg: &ReIdConfig, min_confidence: f32) -> Self {
        Self {
            min_confidence,
            min_stable_frames: cfg.min_stable_frames,
            min_face_px: cfg.min_face_px,
            max_overlap_iou: cfg.max_overlap_iou,
        }
    }

    /// 対象トラックが embedding 更新に適した「安定フレーム」かどうかを判定する。
    pub fn is_stable(
        &self,
        track: &Track,
        all_tracks: &[Track],
        frame_width: u32,
        frame_height: u32,
    ) -> bool {
        if track.confidence < self.min_confidence || track.stable_frames < self.min_stable_frames {
            return false;
        }

        // 推定顔サイズが最小ピクセル要件を満たすか確認
        let (face_bbox, _) = estimate_face_from_person_bbox(track.bbox, frame_width, frame_height);
        let face_w_px = face_bbox.width * frame_width as f32;
        let face_h_px = face_bbox.height * frame_height as f32;
        if face_w_px < self.min_face_px as f32 || face_h_px < self.min_face_px as f32 {
            return false;
        }

        // 他個体と強く重なっているフレーム（遮蔽ノイズ）を除外
        for other in all_tracks {
            if other.track_id != track.track_id
                && track.bbox.iou(&other.bbox) > self.max_overlap_iou
            {
                return false;
            }
        }

        true
    }
}

/// トラック単位で保持する特徴平均化状態。
#[derive(Debug, Clone)]
struct TrackFeatureState {
    face_avg: EmbeddingAverager,
    body_avg: EmbeddingAverager,
    assigned_person: Option<PersonId>,
    last_refresh_ts_ms: i64,
}

/// 短期トラックと長期永続ストア（Redis / InMemory）を橋渡しするハイブリッド ReID エンジン。
pub struct ReIdCoordinator {
    config: ReIdConfig,
    gate: StabilityGate,
    max_candidates: usize,
    include_body_crop: bool,
    track_states: HashMap<TrackId, TrackFeatureState>,
}

impl ReIdCoordinator {
    /// 設定からコーディネータを初期化する。
    pub fn new(
        config: ReIdConfig,
        min_confidence: f32,
        max_candidates: usize,
        include_body_crop: bool,
    ) -> Self {
        let gate = StabilityGate::new(&config, min_confidence);
        Self {
            config,
            gate,
            max_candidates: max_candidates.max(1),
            include_body_crop,
            track_states: HashMap::new(),
        }
    }

    /// トラックに紐付け済みの `PersonId` を参照する。
    pub fn person_id_for_track(&self, track_id: TrackId) -> Option<&PersonId> {
        self.track_states
            .get(&track_id)
            .and_then(|s| s.assigned_person.as_ref())
    }

    /// 1 フレーム分のトラック群を処理し、安定フレームのみ特徴抽出・ReID・ストア更新を実行する。
    pub fn process_frame(
        &mut self,
        frame: &RgbaImage,
        tracks: &mut [Track],
        now_ts_ms: i64,
        extractor: &mut dyn FeatureExtractor,
        store: &mut dyn PersonStore,
    ) -> Result<Vec<ReIdEvent>> {
        let mut events = Vec::new();
        let snapshot: Vec<Track> = tracks.to_vec();

        // 既に消滅したトラックの状態を適宜掃除（現在アクティブな ID は保持）
        let active_ids: Vec<TrackId> = tracks.iter().map(|t| t.track_id).collect();
        self.track_states.retain(|tid, _| active_ids.contains(tid));

        for track in tracks.iter_mut() {
            // 既に紐付け済みの PersonId があれば Track へ反映
            if let Some(existing_pid) = self
                .track_states
                .get(&track.track_id)
                .and_then(|s| s.assigned_person.clone())
            {
                track.person_id = Some(existing_pid);
            }

            if !self
                .gate
                .is_stable(track, &snapshot, frame.width, frame.height)
            {
                continue;
            }

            let (_face_bbox, landmarks) =
                estimate_face_from_person_bbox(track.bbox, frame.width, frame.height);
            let aligned_face = align_face_112(frame, &landmarks)?;
            let face_emb = extractor.extract_face_embedding(&aligned_face)?;

            let body_crop = frame.crop_normalized(track.bbox)?;
            let body_emb = extractor.extract_body_embedding(&body_crop)?;

            let state =
                self.track_states
                    .entry(track.track_id)
                    .or_insert_with(|| TrackFeatureState {
                        face_avg: EmbeddingAverager::new(self.config.embedding_avg_window),
                        body_avg: EmbeddingAverager::new(self.config.embedding_avg_window),
                        assigned_person: track.person_id.clone(),
                        last_refresh_ts_ms: 0,
                    });

            state.face_avg.push(face_emb);
            if let Some(be) = body_emb {
                state.body_avg.push(be);
            }

            let Some(face_avg) = state.face_avg.average() else {
                continue;
            };
            let body_avg = state.body_avg.average();

            if let Some(pid) = state.assigned_person.clone() {
                // 既知個体: 一定間隔（500ms）ごとにストアの最終位置・平均特徴を更新
                if now_ts_ms - state.last_refresh_ts_ms >= 500 {
                    let existing_tachie = store.get_person(&pid)?.and_then(|r| r.tachie_png);
                    let record = build_record(
                        pid.clone(),
                        face_avg,
                        body_avg,
                        track.bbox,
                        now_ts_ms,
                        existing_tachie,
                    );
                    store.upsert_person(record)?;
                    state.last_refresh_ts_ms = now_ts_ms;
                    events.push(ReIdEvent::Refreshed {
                        track_id: track.track_id,
                        person_id: pid,
                    });
                }
                continue;
            }

            // 未紐付け安定トラック: 位置・速度フィルタ済みの近傍候補のみ取得して複合スコア照合
            let candidates = store.find_nearby_candidates(
                track.bbox,
                now_ts_ms,
                self.config.max_velocity_per_sec,
                self.config.max_reid_gap_secs,
                self.max_candidates,
            )?;

            let query_feat = ReIdFeatures {
                face: &face_avg,
                body: body_avg.as_ref(),
                relative_height: track.bbox.height,
                aspect_ratio: track.bbox.aspect_ratio(),
            };

            let mut best: Option<(f32, PersonRecord)> = None;
            for cand in candidates {
                let cand_feat = ReIdFeatures {
                    face: &cand.face_embedding_avg,
                    body: cand.body_embedding.as_ref(),
                    relative_height: cand.relative_height,
                    aspect_ratio: cand.bbox_aspect_ratio,
                };
                let score = composite_reid_score(&query_feat, &cand_feat, &self.config);
                if best.as_ref().is_none_or(|(best_s, _)| score > *best_s) {
                    best = Some((score, cand));
                }
            }

            if let Some((score, matched)) = best
                && score >= self.config.match_threshold
            {
                let pid = matched.person_id.clone();
                let has_tachie = matched.tachie_png.is_some();
                let (face_crop_jpeg, body_crop_jpeg) = if !has_tachie {
                    let face_jpg = encode_rgba_to_jpeg(&aligned_face)?;
                    let body_jpg = if self.include_body_crop {
                        Some(encode_rgba_to_jpeg(&body_crop)?)
                    } else {
                        None
                    };
                    (Some(face_jpg), body_jpg)
                } else {
                    (None, None)
                };
                let updated = build_record(
                    pid.clone(),
                    face_avg,
                    body_avg.or(matched.body_embedding),
                    track.bbox,
                    now_ts_ms,
                    matched.tachie_png,
                );
                store.upsert_person(updated)?;
                state.assigned_person = Some(pid.clone());
                state.last_refresh_ts_ms = now_ts_ms;
                track.person_id = Some(pid.clone());
                events.push(ReIdEvent::Reidentified {
                    track_id: track.track_id,
                    person_id: pid,
                    score,
                    has_tachie,
                    face_crop_jpeg,
                    body_crop_jpeg,
                });
            } else {
                // 新規個体登録 + 立ち絵生成用クロップ作成
                let pid = PersonId::new(format!("p-{}", Uuid::new_v4().simple()));
                let record =
                    build_record(pid.clone(), face_avg, body_avg, track.bbox, now_ts_ms, None);
                store.upsert_person(record)?;

                let face_crop_jpeg = encode_rgba_to_jpeg(&aligned_face)?;
                let body_crop_jpeg = if self.include_body_crop {
                    Some(encode_rgba_to_jpeg(&body_crop)?)
                } else {
                    None
                };

                state.assigned_person = Some(pid.clone());
                state.last_refresh_ts_ms = now_ts_ms;
                track.person_id = Some(pid.clone());
                events.push(ReIdEvent::NewPerson {
                    track_id: track.track_id,
                    person_id: pid,
                    face_crop_jpeg,
                    body_crop_jpeg,
                });
            }
        }

        Ok(events)
    }
}

fn build_record(
    person_id: PersonId,
    face_embedding_avg: Embedding,
    body_embedding: Option<Embedding>,
    bbox: BoundingBox,
    last_seen_ts: i64,
    tachie_png: Option<Vec<u8>>,
) -> PersonRecord {
    PersonRecord {
        person_id,
        face_embedding_avg,
        body_embedding,
        relative_height: bbox.height,
        bbox_aspect_ratio: bbox.aspect_ratio(),
        last_seen_ts,
        last_bbox: bbox,
        tachie_png,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::face::DeterministicFeatureExtractor;
    use asciikai_core::CoreError;
    use std::collections::HashMap;

    #[derive(Default)]
    struct LocalMockStore {
        map: HashMap<PersonId, PersonRecord>,
    }

    impl PersonStore for LocalMockStore {
        fn upsert_person(&mut self, record: PersonRecord) -> Result<()> {
            self.map.insert(record.person_id.clone(), record);
            Ok(())
        }
        fn get_person(&self, id: &PersonId) -> Result<Option<PersonRecord>> {
            Ok(self.map.get(id).cloned())
        }
        fn find_nearby_candidates(
            &self,
            bbox: BoundingBox,
            now_ts_ms: i64,
            max_velocity_per_sec: f32,
            max_gap_secs: i64,
            limit: usize,
        ) -> Result<Vec<PersonRecord>> {
            let mut out: Vec<PersonRecord> = self
                .map
                .values()
                .filter(|r| {
                    crate::is_within_velocity_gate(
                        r.last_bbox,
                        bbox,
                        now_ts_ms - r.last_seen_ts,
                        max_velocity_per_sec,
                        max_gap_secs,
                    )
                })
                .cloned()
                .collect();
            out.truncate(limit);
            Ok(out)
        }
        fn save_tachie(&mut self, id: &PersonId, png_bytes: Vec<u8>) -> Result<()> {
            let rec = self
                .map
                .get_mut(id)
                .ok_or_else(|| CoreError::Store("missing person".to_string()))?;
            rec.tachie_png = Some(png_bytes);
            Ok(())
        }
    }

    fn paint_person_frame(color: [u8; 3], bbox: BoundingBox) -> RgbaImage {
        let w = 320_u32;
        let h = 240_u32;
        let mut pixels = vec![10_u8; (w as usize) * (h as usize) * 4];
        let x0 = (bbox.x * w as f32) as u32;
        let y0 = (bbox.y * h as f32) as u32;
        let x1 = ((bbox.x + bbox.width) * w as f32).min(w as f32) as u32;
        let y1 = ((bbox.y + bbox.height) * h as f32).min(h as f32) as u32;
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * w + x) * 4) as usize;
                // 顔に空間変化を持たせて識別性を確保
                let grad = ((x - x0) as u8).wrapping_mul(2);
                pixels[idx] = color[0].saturating_sub(grad / 4);
                pixels[idx + 1] = color[1];
                pixels[idx + 2] = color[2].saturating_add(grad / 4);
                pixels[idx + 3] = 255;
            }
        }
        RgbaImage::new(w, h, pixels).unwrap()
    }

    #[test]
    fn stability_gate_rejects_overlapping_and_unstable_tracks() {
        let cfg = ReIdConfig {
            min_stable_frames: 3,
            min_face_px: 20,
            max_overlap_iou: 0.3,
            ..ReIdConfig::default()
        };
        let gate = StabilityGate::new(&cfg, 0.5);

        let unstable = Track {
            track_id: TrackId(1),
            person_id: None,
            bbox: BoundingBox::new(0.2, 0.1, 0.3, 0.7),
            confidence: 0.9,
            stable_frames: 2,
            pose: None,
        };
        assert!(!gate.is_stable(&unstable, std::slice::from_ref(&unstable), 640, 480));

        let stable_a = Track {
            stable_frames: 5,
            ..unstable.clone()
        };
        let overlapping_b = Track {
            track_id: TrackId(2),
            person_id: None,
            bbox: BoundingBox::new(0.25, 0.12, 0.3, 0.7),
            confidence: 0.9,
            stable_frames: 5,
            pose: None,
        };
        // 重なり IoU > 0.3 なので除外される
        assert!(!gate.is_stable(&stable_a, &[stable_a.clone(), overlapping_b], 640, 480));
        // 単独なら通過
        assert!(gate.is_stable(&stable_a, std::slice::from_ref(&stable_a), 640, 480));
    }

    #[test]
    fn reid_coordinator_reidentifies_returning_person_and_distinguishes_other() {
        let cfg = ReIdConfig {
            min_stable_frames: 2,
            min_face_px: 16,
            match_threshold: 0.85,
            ..ReIdConfig::default()
        };
        let mut coord = ReIdCoordinator::new(cfg, 0.5, 16, true);
        let mut extractor = DeterministicFeatureExtractor::new(true);
        let mut store = LocalMockStore::default();

        let bbox = BoundingBox::new(0.20, 0.10, 0.30, 0.75);
        let frame_a = paint_person_frame([240, 40, 40], bbox);

        // 1. 人物 A が初出現 → NewPerson
        let mut tracks1 = vec![Track {
            track_id: TrackId(1),
            person_id: None,
            bbox,
            confidence: 0.95,
            stable_frames: 3,
            pose: None,
        }];
        let ev1 = coord
            .process_frame(&frame_a, &mut tracks1, 10_000, &mut extractor, &mut store)
            .unwrap();
        let pid_a = match &ev1[0] {
            ReIdEvent::NewPerson {
                person_id,
                face_crop_jpeg,
                body_crop_jpeg,
                ..
            } => {
                assert!(!face_crop_jpeg.is_empty());
                assert!(body_crop_jpeg.is_some());
                person_id.clone()
            }
            other => panic!("expected NewPerson, got {other:?}"),
        };
        store
            .save_tachie(&pid_a, vec![0x89, b'P', b'N', b'G'])
            .unwrap();

        // 2. 人物 A が一旦画角外へ出て 2 秒後に新規 TrackId(2) で再出現 → 同一個体として Reidentified!
        let mut empty = vec![];
        let _ = coord
            .process_frame(&frame_a, &mut empty, 11_000, &mut extractor, &mut store)
            .unwrap();

        let bbox_return = BoundingBox::new(0.24, 0.11, 0.30, 0.74);
        let frame_a_return = paint_person_frame([240, 40, 40], bbox_return);
        let mut tracks2 = vec![Track {
            track_id: TrackId(2),
            person_id: None,
            bbox: bbox_return,
            confidence: 0.92,
            stable_frames: 3,
            pose: None,
        }];
        let ev2 = coord
            .process_frame(
                &frame_a_return,
                &mut tracks2,
                12_000,
                &mut extractor,
                &mut store,
            )
            .unwrap();
        match &ev2[0] {
            ReIdEvent::Reidentified {
                person_id,
                has_tachie,
                ..
            } => {
                assert_eq!(person_id, &pid_a);
                assert!(*has_tachie);
            }
            other => panic!("expected Reidentified, got {other:?}"),
        }

        // 3. 全く別の外観特徴を持つ人物 B が出現 → 別個体として NewPerson
        let frame_b = paint_person_frame([20, 40, 245], BoundingBox::new(0.22, 0.15, 0.25, 0.55));
        let mut tracks3 = vec![Track {
            track_id: TrackId(3),
            person_id: None,
            bbox: BoundingBox::new(0.22, 0.15, 0.25, 0.55),
            confidence: 0.92,
            stable_frames: 3,
            pose: None,
        }];
        let ev3 = coord
            .process_frame(&frame_b, &mut tracks3, 13_000, &mut extractor, &mut store)
            .unwrap();
        match &ev3[0] {
            ReIdEvent::NewPerson { person_id, .. } => {
                assert_ne!(person_id, &pid_a);
            }
            other => panic!("expected NewPerson for distinct person B, got {other:?}"),
        }
    }
}
