//! 非同期立ち絵生成マネージャー（重複抑止・同時実行セマフォ・キャッシュ再利用・状態遷移）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use asciikai_core::traits::GenerationInput;
use asciikai_core::{PersonId, Result, RgbaImage};
use tokio::sync::{Semaphore, mpsc};
use tracing::{info, warn};

use crate::client::{AsyncTachieClient, decode_and_validate_png};

/// 個体ごとの立ち絵生成ライフサイクル状態。
#[derive(Debug, Clone)]
pub enum TachieState {
    /// 非同期生成中（レンダラはプレースホルダーを描画する）。
    Generating,
    /// 生成済みまたは Redis キャッシュから復元済み（本立ち絵を描画可能）。
    Ready {
        /// 元の透過 PNG バイト列。
        png_bytes: Vec<u8>,
        /// デコード済み RGBA スプライト。
        sprite: Arc<RgbaImage>,
    },
    /// 生成失敗（次フレームでクラッシュさせずプレースホルダー継続）。
    Failed(String),
}

/// `submit_if_needed` の受付結果。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitStatus {
    /// 新規非同期ジョブを投入した。
    Submitted,
    /// 既に生成済みキャッシュが存在するため API 呼び出しをスキップ。
    AlreadyReady,
    /// 同一 `person_id` の生成ジョブが既に実行中のため重複抑止。
    AlreadyGenerating,
    /// セッション生成回数上限（コスト安全弁）に到達したため抑止。
    BudgetExceeded,
}

struct WorkerCompletion {
    person_id: PersonId,
    outcome: Result<(Vec<u8>, RgbaImage)>,
}

/// リアルタイムループをブロックせずに立ち絵生成とメモリキャッシュを管理するコーディネータ。
pub struct GenerationManager {
    client: Arc<dyn AsyncTachieClient>,
    semaphore: Arc<Semaphore>,
    max_generations_per_session: usize,
    states: HashMap<PersonId, TachieState>,
    in_flight: HashSet<PersonId>,
    tx: mpsc::UnboundedSender<WorkerCompletion>,
    rx: mpsc::UnboundedReceiver<WorkerCompletion>,
    total_submitted: usize,
    total_succeeded: usize,
    total_failed: usize,
    total_cache_hits: usize,
    last_error: Option<String>,
}

impl GenerationManager {
    /// クライアント・同時実行数上限・セッション上限（0 で無制限）を指定して初期化する。
    pub fn new(
        client: Arc<dyn AsyncTachieClient>,
        max_concurrent_generations: usize,
        max_generations_per_session: usize,
    ) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        Self {
            client,
            semaphore: Arc::new(Semaphore::new(max_concurrent_generations.max(1))),
            max_generations_per_session,
            states: HashMap::new(),
            in_flight: HashSet::new(),
            tx,
            rx,
            total_submitted: 0,
            total_succeeded: 0,
            total_failed: 0,
            total_cache_hits: 0,
            last_error: None,
        }
    }

    /// テーマ切替時などに生成クライアントを差し替え、インメモリ立ち絵キャッシュをクリアする。
    pub fn replace_client(&mut self, client: Arc<dyn AsyncTachieClient>) {
        self.client = client;
        self.states.clear();
        self.in_flight.clear();
        self.last_error = None;
    }

    /// Redis / Store から取得した既存 `tachie_png` をデコードしてキャッシュへ登録する（API 呼び出しゼロ）。
    pub fn hydrate_from_cache(&mut self, person_id: &PersonId, png_bytes: Vec<u8>) -> Result<()> {
        if matches!(self.states.get(person_id), Some(TachieState::Ready { .. })) {
            self.total_cache_hits += 1;
            return Ok(());
        }
        let sprite = Arc::new(decode_and_validate_png(&png_bytes)?);
        self.in_flight.remove(person_id);
        self.states
            .insert(person_id.clone(), TachieState::Ready { png_bytes, sprite });
        self.total_cache_hits += 1;
        Ok(())
    }

    /// 新規個体の生成ジョブを非同期投入する（即時リターン・メインループ非ブロッキング）。
    pub fn submit_if_needed(&mut self, input: GenerationInput) -> SubmitStatus {
        let pid = input.person_id.clone();

        if matches!(self.states.get(&pid), Some(TachieState::Ready { .. })) {
            self.total_cache_hits += 1;
            return SubmitStatus::AlreadyReady;
        }
        if self.in_flight.contains(&pid) {
            return SubmitStatus::AlreadyGenerating;
        }
        if self.max_generations_per_session > 0
            && self.total_submitted >= self.max_generations_per_session
        {
            warn!(
                person_id = pid.as_str(),
                limit = self.max_generations_per_session,
                "generation skipped: session budget exceeded"
            );
            return SubmitStatus::BudgetExceeded;
        }

        self.in_flight.insert(pid.clone());
        self.states.insert(pid.clone(), TachieState::Generating);
        self.total_submitted += 1;

        let client = Arc::clone(&self.client);
        let semaphore = Arc::clone(&self.semaphore);
        let tx = self.tx.clone();

        tokio::spawn(async move {
            let outcome = match semaphore.acquire_owned().await {
                Ok(_permit) => match client.generate_async(&input).await {
                    Ok(generated) => decode_and_validate_png(&generated.png_bytes)
                        .map(|sprite| (generated.png_bytes, sprite)),
                    Err(err) => Err(err),
                },
                Err(err) => Err(asciikai_core::CoreError::Generation(format!(
                    "generation semaphore closed: {err}"
                ))),
            };
            let _ = tx.send(WorkerCompletion {
                person_id: pid,
                outcome,
            });
        });

        SubmitStatus::Submitted
    }

    /// 完了したバックグラウンド生成結果をノンブロッキングで回収し、Redis 保存用の `(PersonId, png_bytes)` 一覧を返す。
    pub fn poll_completed(&mut self) -> Vec<(PersonId, Vec<u8>)> {
        let mut newly_ready = Vec::new();
        while let Ok(done) = self.rx.try_recv() {
            self.in_flight.remove(&done.person_id);
            match done.outcome {
                Ok((png_bytes, sprite)) => {
                    self.total_succeeded += 1;
                    self.last_error = None;
                    info!(
                        person_id = done.person_id.as_str(),
                        bytes = png_bytes.len(),
                        "tachie generation ready"
                    );
                    self.states.insert(
                        done.person_id.clone(),
                        TachieState::Ready {
                            png_bytes: png_bytes.clone(),
                            sprite: Arc::new(sprite),
                        },
                    );
                    newly_ready.push((done.person_id, png_bytes));
                }
                Err(err) => {
                    self.total_failed += 1;
                    let msg = err.to_string();
                    self.last_error = Some(msg.clone());
                    warn!(
                        person_id = done.person_id.as_str(),
                        error = %msg,
                        "tachie generation failed; keeping live preview"
                    );
                    self.states.insert(done.person_id, TachieState::Failed(msg));
                }
            }
        }
        newly_ready
    }

    /// レンダラへ渡すデコード済み立ち絵スプライトを返す（生成中・未登録・失敗時は `None` → プレースホルダー表示）。
    pub fn sprite_for(&self, person_id: &PersonId) -> Option<&RgbaImage> {
        match self.states.get(person_id) {
            Some(TachieState::Ready { sprite, .. }) => Some(sprite.as_ref()),
            _ => None,
        }
    }

    /// 指定個体の現在状態を参照する。
    pub fn state_for(&self, person_id: &PersonId) -> Option<&TachieState> {
        self.states.get(person_id)
    }

    /// 現在実行中のジョブ数を返す。
    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    /// 指定個体が現在 Nano Banana 3 で生成中かどうかを返す。
    pub fn is_generating(&self, person_id: &PersonId) -> bool {
        self.in_flight.contains(person_id)
    }

    /// 累計 API 投入数を返す。
    pub const fn total_submitted(&self) -> usize {
        self.total_submitted
    }

    /// 累計成功数を返す。
    pub const fn total_succeeded(&self) -> usize {
        self.total_succeeded
    }

    /// 累計失敗数を返す。
    pub const fn total_failed(&self) -> usize {
        self.total_failed
    }

    /// キャッシュヒット（API スキップ）数を返す。
    pub const fn total_cache_hits(&self) -> usize {
        self.total_cache_hits
    }

    /// 直近の生成失敗メッセージを参照する。
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use asciikai_core::GenerationConfig;

    use super::*;
    use crate::client::SyntheticTachieClient;

    fn sample_input(id: &str) -> GenerationInput {
        GenerationInput {
            person_id: PersonId::new(id),
            face_crop_jpeg: vec![0xFF, 0xD8, 0xFF],
            body_crop_jpeg: None,
        }
    }

    #[tokio::test]
    async fn manager_deduplicates_non_blocking_and_transitions_placeholder_to_ready() {
        let client = Arc::new(SyntheticTachieClient::new(
            GenerationConfig::default(),
            Duration::from_millis(30),
        ));
        let mut manager = GenerationManager::new(client, 2, 10);

        let t0 = Instant::now();
        let s1 = manager.submit_if_needed(sample_input("p-1"));
        let submit_elapsed = t0.elapsed();
        assert_eq!(s1, SubmitStatus::Submitted);
        // 呼び出し自体は非ブロッキングで即時返る
        assert!(submit_elapsed < Duration::from_millis(15));

        // 生成中はプレースホルダー（sprite_for == None）かつ多重リクエスト抑止
        assert!(manager.sprite_for(&PersonId::new("p-1")).is_none());
        assert_eq!(
            manager.submit_if_needed(sample_input("p-1")),
            SubmitStatus::AlreadyGenerating
        );

        // 完了待ち後に Ready へ遷移し透過 PNG を返す
        tokio::time::sleep(Duration::from_millis(60)).await;
        let completed = manager.poll_completed();
        assert_eq!(completed.len(), 1);
        assert_eq!(completed[0].0.as_str(), "p-1");
        assert!(manager.sprite_for(&PersonId::new("p-1")).is_some());

        // 完了後に再度要求してもキャッシュ再利用（API スキップ）
        assert_eq!(
            manager.submit_if_needed(sample_input("p-1")),
            SubmitStatus::AlreadyReady
        );
        assert_eq!(manager.total_submitted(), 1);
        assert_eq!(manager.total_cache_hits(), 1);
    }

    #[tokio::test]
    async fn manager_reuses_hydrated_redis_cache_and_enforces_session_budget() {
        let client = Arc::new(SyntheticTachieClient::new(
            GenerationConfig::default(),
            Duration::ZERO,
        ));
        let mut manager = GenerationManager::new(client, 2, 1);

        let cached_png =
            SyntheticTachieClient::render_synthetic_png("p-cached", "isekai-fantasy").unwrap();
        manager
            .hydrate_from_cache(&PersonId::new("p-cached"), cached_png)
            .unwrap();
        assert_eq!(
            manager.submit_if_needed(sample_input("p-cached")),
            SubmitStatus::AlreadyReady
        );
        assert_eq!(manager.total_submitted(), 0);

        // 予算 1 件の枠で 1 件目は受付、2 件目はコスト安全弁で抑止
        assert_eq!(
            manager.submit_if_needed(sample_input("p-new-1")),
            SubmitStatus::Submitted
        );
        assert_eq!(
            manager.submit_if_needed(sample_input("p-new-2")),
            SubmitStatus::BudgetExceeded
        );
    }
}
