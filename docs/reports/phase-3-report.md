# Phase 3 実装結果レポート: Nano Banana 3 直接呼び出しと透過 PNG 取得・キャッシュ

- **対象フェーズ**: Phase 3（[docs/roadmap.md](../roadmap.md)）
- **作成日**: 2026-12-14
- **対象クレート**: `asciikai-gen`, `asciikai-store`, `asciikai-app`

---

## 1. 実装サマリー

設計書 5 章および [ADR-0002](../adr/0002-direct-gemini-api-no-comfyui.md) に基づき、ComfyUI を一切使わず Rust (`reqwest` + `rustls-tls`) から直接 Gemini API (`gemini-nano-banana-3`) を呼び出すクライアントと、リアルタイムループをブロックしない `tokio` 非同期生成ワーカー・キャッシュ管理機構を実装しました。

### 主な変更・追加ファイル

| パス | 実装内容 |
| --- | --- |
| `crates/asciikai-gen/src/client.rs` | `NanoBananaClient`（設計書 5.2 準拠の JSON ペイロード構築、Base64 顔＋任意全身 JPEG 添付、`x-goog-api-key` 認証、HTTP 429/5xx 指数バックオフリトライ、生 PNG / Interactions JSON / `generateContent` JSON 全形式の透過 PNG 抽出・デコード検証）、`AsyncTachieClient` trait、オフライン検証用 `SyntheticTachieClient` を実装 |
| `crates/asciikai-gen/src/worker.rs` | `GenerationManager`（`TachieState` 状態遷移、`HashSet<PersonId>` 重複抑止、`tokio::sync::Semaphore` による同時実行数制限、セッション生成回数上限のコスト安全弁、Redis キャッシュからの `hydrate_from_cache`、ノンブロッキング完了回収 `poll_completed`）を実装 |
| `crates/asciikai-gen/src/lib.rs` | モジュール再公開および `MockTachieGenerator` の有効透過 PNG 出力対応 |
| `crates/asciikai-app/src/main.rs` | `GEMINI_API_KEY` 有無による実クライアント／オフラインクライアント自動切替、`ReIdEvent::NewPerson` 時の非同期投入、`ReIdEvent::Reidentified` 時のキャッシュ再利用、生成中のプレースホルダー→完了後の本立ち絵自動切替、および `ASCIIKAI_THEME` 環境変数上書きを統合 |

---

## 2. 設計ガードレール遵守の確認

- **ComfyUI 不使用（ADR-0002）**: `reqwest`（`rustls-tls`・純粋 Rust TLS）による Gemini API 直接呼び出しのみを実装しました。
- **非ブロッキング保証**: `GenerationManager::submit_if_needed` は `tokio::spawn` でジョブを背景投入して即時リターンするため、検出・描画ループのフレームレートに影響を与えません。
- **新規個体のみ生成・重複抑止**: 同一 `person_id` の生成中リクエストは `SubmitStatus::AlreadyGenerating`、既存キャッシュ個体は `SubmitStatus::AlreadyReady` として API 呼び出しを完全にスキップします。
- **透過 PNG 直接利用**: レスポンスの PNG シグネチャおよび RGBA デコードを検証し、背景除去の後処理なしで `LiveAsciiRenderer` へ渡せる状態を確立しました。

---

## 3. 検証結果

### 品質ゲート（`make verify`）

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ）
- `cargo test --workspace`: **PASS**（全 38 テスト成功）
  - `asciikai-gen`: 7 passed（Nano Banana 3 リクエスト JSON 検証、生 PNG / Interactions JSON / `generateContent` JSON パース検証、非ブロッキング投入＋重複抑止＋プレースホルダー→Ready 遷移、Redis キャッシュ再利用＆コスト安全弁テスト）
  - `asciikai-app`: 2 passed（新規出現→退出→再出現で `new=1, reidentified=1, api_submitted=1, api_succeeded=1, cache_hits>=1` を検証する結合テスト）
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**

### 実行確認（`cargo run -p asciikai-app`、30 フレーム）

- 4 名の新規個体を同時検知した際、セマフォ上限（`max_concurrent_generations = 2`）で 2 件ずつ並行生成しつつメインループを停止せずに完走
- `generation: submitted=4, succeeded=4`、生成完了後はプレースホルダーから本立ち絵へ切り替わり `total_diffs = 25668 cells` を確認

---

## 4. 完了条件（DoD）チェック

- [x] 新規個体検知時に非同期で透過 PNG 立ち絵が生成され Redis（またはフォールバックストア）に保存される
- [x] 同一人物の再出現時は API を呼ばずにキャッシュから即時描画される
- [x] 生成待機中もカメラ検出・描画フレームレートが低下しない

## 5. 次フェーズ（Phase 4）への引き継ぎ事項

- `asciikai-render` に文字縦横比補正・全 3 カラーモード・アニメーション付きプレースホルダー描画・ダブルバッファ差分抽出を追加する。
- `asciikai-app` に `winit` + `wgpu` ネイティブ描画ウィンドウ（内蔵 8x16 ビットマップグリフアトラス・GPU インスタンス差分更新・フルスクリーン対応）を実装する。
