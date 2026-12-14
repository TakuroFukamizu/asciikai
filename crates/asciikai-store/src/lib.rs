//! `asciikai-store` — Redis スキーマ定義・接続プール実装・障害時フォールバック・テスト用 InMemory ストア。

pub mod codec;
pub mod redis_store;

use std::collections::HashMap;

use asciikai_core::traits::PersonStore;
use asciikai_core::{BoundingBox, CoreError, PersonId, PersonRecord, Result};

pub use codec::{
    decode_bbox_json, decode_embedding_le, decode_person_hash, encode_bbox_json,
    encode_embedding_le, encode_person_hash,
};
pub use redis_store::{RedisPersonStore, ResilientPersonStore};

/// Redis Hash フィールド名定数（設計書 4.5 準拠）。
pub mod fields {
    /// 数フレーム平均済み顔 embedding（主キー）。
    pub const FACE_EMBEDDING_AVG: &str = "face_embedding_avg";
    /// 軽い外観 embedding（補助、安定時のみ更新）。
    pub const BODY_EMBEDDING: &str = "body_embedding";
    /// 相対高さ。
    pub const RELATIVE_HEIGHT: &str = "relative_height";
    /// バウンディングボックスのアスペクト比。
    pub const BBOX_ASPECT_RATIO: &str = "bbox_aspect_ratio";
    /// 最終検知時刻（Unix epoch ミリ秒）。
    pub const LAST_SEEN_TS: &str = "last_seen_ts";
    /// 最終バウンディングボックス（位置フィルタ用）。
    pub const LAST_BBOX: &str = "last_bbox";
    /// 生成済み立ち絵（透過 PNG バイト列）。
    pub const TACHIE_PNG: &str = "tachie_png";
}

/// Redis キー体系のビルダー。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RedisKeys {
    prefix: String,
}

impl RedisKeys {
    /// キープレフィックス（例: `"asciikai"`）を指定して初期化する。
    pub fn new(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
        }
    }

    /// 個体 Hash キー (`{prefix}:person:{id}`) を返す。
    pub fn person_key(&self, id: &PersonId) -> String {
        format!("{}:person:{}", self.prefix, id.as_str())
    }

    /// 直近アクティブ個体インデックス用 Sorted Set キー (`{prefix}:persons:active`) を返す。
    pub fn active_index_key(&self) -> String {
        format!("{}:persons:active", self.prefix)
    }
}

/// Redis 実機なしでオフライン開発・単体テストを行うためのインメモリ `PersonStore` 実装。
#[derive(Debug, Default)]
pub struct InMemoryPersonStore {
    records: HashMap<PersonId, PersonRecord>,
}

impl InMemoryPersonStore {
    /// 空のインメモリストアを作成する。
    pub fn new() -> Self {
        Self::default()
    }

    /// 登録済み個体数を返す。
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// ストアが空かどうかを返す。
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }
}

impl PersonStore for InMemoryPersonStore {
    fn upsert_person(&mut self, record: PersonRecord) -> Result<()> {
        self.records.insert(record.person_id.clone(), record);
        Ok(())
    }

    fn get_person(&self, id: &PersonId) -> Result<Option<PersonRecord>> {
        Ok(self.records.get(id).cloned())
    }

    fn find_nearby_candidates(
        &self,
        bbox: BoundingBox,
        now_ts_ms: i64,
        max_velocity_per_sec: f32,
        max_gap_secs: i64,
        limit: usize,
    ) -> Result<Vec<PersonRecord>> {
        let (cx, cy) = bbox.center();
        let mut candidates: Vec<(f32, PersonRecord)> = self
            .records
            .values()
            .filter_map(|record| {
                let elapsed_ms = now_ts_ms - record.last_seen_ts;
                if elapsed_ms < 0 {
                    return None;
                }
                let elapsed_secs = elapsed_ms as f32 / 1000.0;
                if elapsed_secs > max_gap_secs as f32 {
                    return None;
                }
                let (px, py) = record.last_bbox.center();
                let dist = ((cx - px).powi(2) + (cy - py).powi(2)).sqrt();
                let allowed = (elapsed_secs * max_velocity_per_sec).max(0.15);
                if dist <= allowed {
                    Some((dist, record.clone()))
                } else {
                    None
                }
            })
            .collect();

        candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        candidates.truncate(limit);
        Ok(candidates.into_iter().map(|(_, rec)| rec).collect())
    }

    fn save_tachie(&mut self, id: &PersonId, png_bytes: Vec<u8>) -> Result<()> {
        let record = self
            .records
            .get_mut(id)
            .ok_or_else(|| CoreError::Store(format!("person not found: {}", id.as_str())))?;
        record.tachie_png = Some(png_bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use asciikai_core::Embedding;

    use super::*;

    fn sample_record(id: &str, x: f32, last_seen_ts: i64) -> PersonRecord {
        PersonRecord {
            person_id: PersonId::new(id),
            face_embedding_avg: Embedding(vec![1.0, 0.0]),
            body_embedding: None,
            relative_height: 0.5,
            bbox_aspect_ratio: 0.4,
            last_seen_ts,
            last_bbox: BoundingBox::new(x, 0.2, 0.2, 0.5),
            tachie_png: None,
        }
    }

    #[test]
    fn redis_keys_follow_convention() {
        let keys = RedisKeys::new("asciikai");
        assert_eq!(
            keys.person_key(&PersonId::new("p-001")),
            "asciikai:person:p-001"
        );
        assert_eq!(keys.active_index_key(), "asciikai:persons:active");
    }

    #[test]
    fn in_memory_store_filters_candidates_and_caches_tachie() {
        let mut store = InMemoryPersonStore::new();
        store
            .upsert_person(sample_record("near", 0.20, 10_000))
            .unwrap();
        store
            .upsert_person(sample_record("far", 0.80, 10_000))
            .unwrap();

        let query_bbox = BoundingBox::new(0.22, 0.2, 0.2, 0.5);
        let found = store
            .find_nearby_candidates(query_bbox, 10_100, 1.5, 600, 10)
            .unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].person_id.as_str(), "near");

        store
            .save_tachie(&PersonId::new("near"), vec![0x89, b'P', b'N', b'G'])
            .unwrap();
        let loaded = store.get_person(&PersonId::new("near")).unwrap().unwrap();
        assert_eq!(loaded.tachie_png, Some(vec![0x89, b'P', b'N', b'G']));
    }
}
