//! 接続プール付き実 Redis ストアと障害時フォールバックラッパー。

use std::collections::HashMap;

use asciikai_core::traits::PersonStore;
use asciikai_core::{BoundingBox, CoreError, PersonId, PersonRecord, RedisConfig, Result};
use deadpool_redis::redis::AsyncCommands;
use deadpool_redis::{Config as PoolConfig, Pool, Runtime};
use tracing::{info, warn};

use crate::codec::{decode_person_hash, encode_person_hash};
use crate::{InMemoryPersonStore, RedisKeys, fields};

/// `deadpool-redis` 接続プールを用いた実 Redis `PersonStore`。
#[derive(Clone)]
pub struct RedisPersonStore {
    pool: Pool,
    keys: RedisKeys,
    ttl_secs: i64,
    max_candidates: usize,
}

impl RedisPersonStore {
    /// `RedisConfig` から接続プールを初期化する（実際の接続確認は `ping()` で行う）。
    pub fn from_config(config: &RedisConfig) -> Result<Self> {
        let mut cfg = PoolConfig::from_url(config.url.clone());
        cfg.pool = Some(deadpool_redis::PoolConfig::new(config.pool_size.max(1)));
        let pool = cfg
            .create_pool(Some(Runtime::Tokio1))
            .map_err(|e| CoreError::Store(format!("failed to create Redis pool: {e}")))?;

        Ok(Self {
            pool,
            keys: RedisKeys::new(config.key_prefix.clone()),
            ttl_secs: config.person_ttl_secs as i64,
            max_candidates: config.max_candidates.max(1),
        })
    }

    /// Redis サーバーへの疎通確認 (`PING`) を実行する。
    pub async fn ping(&self) -> Result<()> {
        let mut conn = self
            .pool
            .get()
            .await
            .map_err(|e| CoreError::Store(format!("failed to borrow Redis conn: {e}")))?;
        let pong: String = deadpool_redis::redis::cmd("PING")
            .query_async(&mut conn)
            .await
            .map_err(|e| CoreError::Store(format!("Redis PING failed: {e}")))?;
        if pong == "PONG" {
            Ok(())
        } else {
            Err(CoreError::Store(format!(
                "unexpected PING response: {pong}"
            )))
        }
    }

    /// 個体レコードを Redis Hash + Active Sorted Set へ保存し TTL を設定する。
    pub async fn upsert_person_async(&self, record: &PersonRecord) -> Result<()> {
        let mut conn = self
            .pool
            .get()
            .await
            .map_err(|e| CoreError::Store(format!("failed to borrow Redis conn: {e}")))?;
        let key = self.keys.person_key(&record.person_id);
        let pairs = encode_person_hash(record)?;

        let mut pipe = deadpool_redis::redis::pipe();
        pipe.atomic();
        pipe.hset_multiple(&key, &pairs);
        if self.ttl_secs > 0 {
            pipe.expire(&key, self.ttl_secs);
        }
        pipe.zadd(
            self.keys.active_index_key(),
            record.person_id.as_str(),
            record.last_seen_ts as f64,
        );

        let _: () = pipe
            .query_async(&mut conn)
            .await
            .map_err(|e| CoreError::Store(format!("Redis upsert failed: {e}")))?;
        Ok(())
    }

    /// 個体 ID から Redis Hash を取得して復元する。
    pub async fn get_person_async(&self, id: &PersonId) -> Result<Option<PersonRecord>> {
        let mut conn = self
            .pool
            .get()
            .await
            .map_err(|e| CoreError::Store(format!("failed to borrow Redis conn: {e}")))?;
        let key = self.keys.person_key(id);
        let map: HashMap<String, Vec<u8>> = conn
            .hgetall(&key)
            .await
            .map_err(|e| CoreError::Store(format!("Redis HGETALL failed: {e}")))?;
        decode_person_hash(id.clone(), &map)
    }

    /// Active Sorted Set で直近候補を絞り込み、位置・速度フィルタを通過した個体のみ返す（全履歴総当たり禁止）。
    pub async fn find_nearby_candidates_async(
        &self,
        bbox: BoundingBox,
        now_ts_ms: i64,
        max_velocity_per_sec: f32,
        max_gap_secs: i64,
        limit: usize,
    ) -> Result<Vec<PersonRecord>> {
        let mut conn = self
            .pool
            .get()
            .await
            .map_err(|e| CoreError::Store(format!("failed to borrow Redis conn: {e}")))?;

        let min_ts = (now_ts_ms - max_gap_secs.saturating_mul(1000)) as f64;
        let fetch_cap = limit.min(self.max_candidates).max(1) as isize;
        let ids: Vec<String> = conn
            .zrevrangebyscore_limit(
                self.keys.active_index_key(),
                f64::INFINITY,
                min_ts,
                0,
                fetch_cap,
            )
            .await
            .map_err(|e| CoreError::Store(format!("Redis ZREVRANGEBYSCORE failed: {e}")))?;

        let (cx, cy) = bbox.center();
        let mut scored: Vec<(f32, PersonRecord)> = Vec::new();

        for raw_id in ids {
            let pid = PersonId::new(raw_id);
            let key = self.keys.person_key(&pid);
            let map: HashMap<String, Vec<u8>> = conn
                .hgetall(&key)
                .await
                .map_err(|e| CoreError::Store(format!("Redis HGETALL candidate failed: {e}")))?;
            if let Some(rec) = decode_person_hash(pid, &map)? {
                let elapsed_ms = now_ts_ms - rec.last_seen_ts;
                if elapsed_ms < 0 {
                    continue;
                }
                let elapsed_secs = elapsed_ms as f32 / 1000.0;
                if elapsed_secs > max_gap_secs as f32 {
                    continue;
                }
                let (px, py) = rec.last_bbox.center();
                let dist = ((cx - px).powi(2) + (cy - py).powi(2)).sqrt();
                let allowed = (elapsed_secs * max_velocity_per_sec).max(0.15);
                if dist <= allowed {
                    scored.push((dist, rec));
                }
            }
        }

        scored.sort_by(|a, b| a.0.total_cmp(&b.0));
        scored.truncate(limit);
        Ok(scored.into_iter().map(|(_, rec)| rec).collect())
    }

    /// 生成済み透過 PNG 立ち絵を `tachie_png` フィールドへ保存する。
    pub async fn save_tachie_async(&self, id: &PersonId, png_bytes: &[u8]) -> Result<()> {
        let mut conn = self
            .pool
            .get()
            .await
            .map_err(|e| CoreError::Store(format!("failed to borrow Redis conn: {e}")))?;
        let key = self.keys.person_key(id);
        let _: () = conn
            .hset(&key, fields::TACHIE_PNG, png_bytes)
            .await
            .map_err(|e| CoreError::Store(format!("Redis HSET tachie_png failed: {e}")))?;
        Ok(())
    }
}

/// Redis 障害時にもクラッシュせず `InMemoryPersonStore` へフォールバックする耐障害ストア。
pub struct ResilientPersonStore {
    redis: Option<RedisPersonStore>,
    fallback: InMemoryPersonStore,
    degraded: bool,
}

impl ResilientPersonStore {
    /// Redis 接続を試行し、疎通できない場合は自動でインメモリフォールバックモードで初期化する。
    pub async fn connect_or_fallback(config: &RedisConfig) -> Self {
        match RedisPersonStore::from_config(config) {
            Ok(store) => match store.ping().await {
                Ok(()) => {
                    info!(url = %config.url, "connected to Redis store");
                    Self {
                        redis: Some(store),
                        fallback: InMemoryPersonStore::new(),
                        degraded: false,
                    }
                }
                Err(err) => {
                    warn!(url = %config.url, error = %err, "Redis unreachable; running with InMemory fallback");
                    Self {
                        redis: None,
                        fallback: InMemoryPersonStore::new(),
                        degraded: true,
                    }
                }
            },
            Err(err) => {
                warn!(url = %config.url, error = %err, "invalid Redis config; running with InMemory fallback");
                Self {
                    redis: None,
                    fallback: InMemoryPersonStore::new(),
                    degraded: true,
                }
            }
        }
    }

    /// 純粋インメモリモード（テスト・オフライン用）で作成する。
    pub fn in_memory() -> Self {
        Self {
            redis: None,
            fallback: InMemoryPersonStore::new(),
            degraded: true,
        }
    }

    /// 現在インメモリフォールバック（縮退運転）中かどうかを返す。
    pub const fn is_degraded(&self) -> bool {
        self.degraded
    }

    /// 非同期 upsert（Redis 失敗時はローカルフォールバックへ退避しクラッシュさせない）。
    pub async fn upsert_person_async(&mut self, record: PersonRecord) -> Result<()> {
        // 常にローカルミラーを保持することで突然の Redis 断でも直近状態を継続可能
        self.fallback.upsert_person(record.clone())?;
        if let Some(redis) = &self.redis
            && let Err(err) = redis.upsert_person_async(&record).await
        {
            warn!(error = %err, "Redis upsert failed; degrading to InMemory fallback");
            self.degraded = true;
        }
        Ok(())
    }

    /// 非同期取得（Redis 失敗時はローカルフォールバックから返す）。
    pub async fn get_person_async(&mut self, id: &PersonId) -> Result<Option<PersonRecord>> {
        if let Some(redis) = &self.redis
            && !self.degraded
        {
            match redis.get_person_async(id).await {
                Ok(found) => return Ok(found),
                Err(err) => {
                    warn!(error = %err, "Redis get failed; falling back to InMemory");
                    self.degraded = true;
                }
            }
        }
        self.fallback.get_person(id)
    }

    /// 非同期近傍候補検索（Redis 失敗時はローカルフォールバックから返す）。
    pub async fn find_nearby_candidates_async(
        &mut self,
        bbox: BoundingBox,
        now_ts_ms: i64,
        max_velocity_per_sec: f32,
        max_gap_secs: i64,
        limit: usize,
    ) -> Result<Vec<PersonRecord>> {
        if let Some(redis) = &self.redis
            && !self.degraded
        {
            match redis
                .find_nearby_candidates_async(
                    bbox,
                    now_ts_ms,
                    max_velocity_per_sec,
                    max_gap_secs,
                    limit,
                )
                .await
            {
                Ok(cands) => return Ok(cands),
                Err(err) => {
                    warn!(error = %err, "Redis candidate query failed; falling back to InMemory");
                    self.degraded = true;
                }
            }
        }
        self.fallback.find_nearby_candidates(
            bbox,
            now_ts_ms,
            max_velocity_per_sec,
            max_gap_secs,
            limit,
        )
    }

    /// 非同期立ち絵保存（Redis 失敗時はローカルフォールバックへ保存）。
    pub async fn save_tachie_async(&mut self, id: &PersonId, png_bytes: Vec<u8>) -> Result<()> {
        let _ = self.fallback.save_tachie(id, png_bytes.clone());
        if let Some(redis) = &self.redis
            && !self.degraded
            && let Err(err) = redis.save_tachie_async(id, &png_bytes).await
        {
            warn!(error = %err, "Redis save_tachie failed; degrading to InMemory fallback");
            self.degraded = true;
        }
        Ok(())
    }
}

/// 同期 `PersonStore` 境界経由でも `ResilientPersonStore` のローカルミラー／非同期バックエンドを利用可能にする。
impl PersonStore for ResilientPersonStore {
    fn upsert_person(&mut self, record: PersonRecord) -> Result<()> {
        if let Some(redis) = self.redis.clone()
            && !self.degraded
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let rec_clone = record.clone();
            handle.spawn(async move {
                if let Err(err) = redis.upsert_person_async(&rec_clone).await {
                    warn!(error = %err, "background Redis upsert failed");
                }
            });
        }
        self.fallback.upsert_person(record)
    }

    fn get_person(&self, id: &PersonId) -> Result<Option<PersonRecord>> {
        self.fallback.get_person(id)
    }

    fn find_nearby_candidates(
        &self,
        bbox: BoundingBox,
        now_ts_ms: i64,
        max_velocity_per_sec: f32,
        max_gap_secs: i64,
        limit: usize,
    ) -> Result<Vec<PersonRecord>> {
        self.fallback.find_nearby_candidates(
            bbox,
            now_ts_ms,
            max_velocity_per_sec,
            max_gap_secs,
            limit,
        )
    }

    fn save_tachie(&mut self, id: &PersonId, png_bytes: Vec<u8>) -> Result<()> {
        if let Some(redis) = self.redis.clone()
            && !self.degraded
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let pid = id.clone();
            let bytes = png_bytes.clone();
            handle.spawn(async move {
                if let Err(err) = redis.save_tachie_async(&pid, &bytes).await {
                    warn!(error = %err, "background Redis save_tachie failed");
                }
            });
        }
        self.fallback.save_tachie(id, png_bytes)
    }
}

#[cfg(test)]
mod tests {
    use asciikai_core::Embedding;

    use super::*;

    #[tokio::test]
    async fn resilient_store_falls_back_gracefully_when_redis_unreachable() {
        let cfg = RedisConfig {
            url: "redis://127.0.0.1:1".to_string(),
            ..RedisConfig::default()
        };
        let mut store = ResilientPersonStore::connect_or_fallback(&cfg).await;
        assert!(store.is_degraded());

        let record = PersonRecord {
            person_id: PersonId::new("p-fallback"),
            face_embedding_avg: Embedding(vec![1.0, 0.0]),
            body_embedding: None,
            relative_height: 0.5,
            bbox_aspect_ratio: 0.4,
            last_seen_ts: 1_000,
            last_bbox: BoundingBox::new(0.2, 0.2, 0.2, 0.5),
            tachie_png: None,
        };
        store.upsert_person_async(record.clone()).await.unwrap();
        let loaded = store
            .get_person_async(&record.person_id)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(loaded.person_id, record.person_id);

        store
            .save_tachie_async(&record.person_id, vec![0x89, b'P', b'N', b'G'])
            .await
            .unwrap();
        let loaded2 = store
            .get_person_async(&record.person_id)
            .await
            .unwrap()
            .unwrap();
        assert!(loaded2.tachie_png.is_some());
    }
}
