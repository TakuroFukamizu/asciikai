# Phase 5 実装結果レポート: 全体統合・展示運用機能・パフォーマンス計測

- **対象フェーズ**: Phase 5（[docs/roadmap.md](../roadmap.md)）
- **作成日**: 2026-12-14
- **対象クレート**: 全クレート（中心: `asciikai-app`）

---

## 1. 実装サマリー

Phase 1〜4 で構築した全サブシステム（カメラ／画像取得、YOLO ONNX 検出、ByteTrack、顔アライメント＋複合特徴 ReID、接続プール付き耐障害 Redis ストア、Nano Banana 3 直接非同期生成＋キャッシュ、Live-ASCII レンダラ＋タイトル回避＋`winit`/`wgpu` 差分表示）を展示運用レベルへ統合し、ステージ別レイテンシ計測・展示向け運用機能・連続稼働耐性テストを完了しました。

### 主な変更・追加ファイル

| パス | 実装内容 |
| --- | --- |
| `crates/asciikai-app/src/metrics.rs` | 固定長リングバッファ（O(1) メモリ保証）によるステージ別レイテンシ計測 `MetricsCollector`（`capture`, `detect`, `track`, `reid`, `render`, `total` の avg / p50 / p95 / p99 / max、実効 FPS、自動復帰エラー数）を実装 |
| `crates/asciikai-app/src/overlay.rs` | 展示現場向けデバッグ HUD オーバーレイ `apply_debug_overlay`（FPS・人数・テーマ・生成進捗・Redis 状態・差分転送率を表示しつつ `TitleMask` 領域には一切描画しない）を実装 |
| `crates/asciikai-app/src/display.rs` | `winit`/`wgpu` ウィンドウに展示用キーボード操作（`F`/`F11` フルスクリーン、`D` デバッグ HUD、`T` ライブテーマ切替、`R` 設定ホットリロード、`Esc`/`Q` 安全終了）を追加 |
| `crates/asciikai-app/src/main.rs` | `.env` 自動読み込み（`dotenvy`）、`REDIS_URL` / `ASCIIKAI_THEME` 環境変数反映、`Ctrl+C` シグナル安全終了、連続フレームエラー自動復帰（最大 16 回許容）、`--debug-overlay` / `--benchmark` CLI、120 フレーム自動復帰＋テーマ切替＋タイトルマスク不変ソークテストを実装 |
| `README.md` / `docs/roadmap.md` | 展示運用手順・CLI オプション・キーボード操作・ベンチマーク結果・トラブルシューティング・全 Phase レポート索引を最終化 |

---

## 2. リリースビルド実測ベンチマーク（300 フレーム連続稼働）

実行コマンド: `cargo run --release -p asciikai-app -- --benchmark --frames 300 --debug-overlay`  
環境: Apple Silicon (`aarch64-apple-darwin`, `rustc 1.96.0`), 入力 1280x720・最大 4 人（5 アクター交差シーン）・ASCII 160x60・タイトルマスク＋デバッグオーバーレイ有効

| ステージ | avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | 設計バジェット |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `capture` | 0.128 | 0.119 | 0.176 | 0.288 | 0.429 | < 5 ms |
| `detect`（合成検出器） | 0.055 | 0.052 | 0.070 | 0.115 | 0.162 | < 12 ms（YOLO ONNX 込） |
| `track`（ByteTrack） | 0.001 | 0.001 | 0.002 | 0.004 | 0.027 | < 1 ms |
| `reid`（112x112 顔整列＋平均＋照合） | 0.353 | 0.345 | 0.508 | 0.630 | 1.023 | < 8 ms |
| `render`（合成＋マスク＋HUD＋差分） | 0.028 | 0.026 | 0.040 | 0.057 | 0.079 | < 5 ms |
| **`total`** | **0.566** | **0.546** | **0.759** | **0.976** | **1.309** | **< 33.3 ms (30fps)** |

- **実効スループット（CPU オーバーヘッド）**: **1,766.5 fps**（実 ONNX 推論へ 30fps 時に **32 ms 以上** の十分な余力を確保）
- **個体再識別＆キャッシュ再利用**: 交差遮蔽による一時退出・再出現 9 回すべてでスコア `0.959〜0.999` により再識別成功（`new=4, reidentified=9, api_submitted=4, api_succeeded=4, cache_hits=9`、重複 API 呼び出し 0 回）
- **GPU 差分転送帯域**: 300 フレーム平均でフルバッファ比 **7.5%**（約 92.5% 削減）

---

## 3. 検証結果

### 品質ゲート（`make verify`）

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ）
- `cargo test --workspace`: **PASS**（全 45 テスト成功）
  - `asciikai-core`: 4 passed
  - `asciikai-vision`: 17 passed
  - `asciikai-store`: 4 passed
  - `asciikai-gen`: 7 passed
  - `asciikai-render`: 7 passed
  - `asciikai-app`: 6 passed（O(1) メモリ統計テスト、デバッグ HUD のタイトルマスク保護テスト、120 フレーム自動復帰［4 回の一時カメラ抜けから無停止復帰］＋ライブテーマ切替＋設定ホットリロード＋タイトルマスク不変ソークテスト等）
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**

---

## 4. 完了条件（DoD）チェック

- [x] 連続稼働テストでメモリリーク（O(1) 固定リングバッファ）・フレーム落ち・Redis/API/一時カメラエラーによる停止が発生しない
- [x] README・設定例・トラブルシューティングが展示運用できる水準で整備されている

---

## 5. 全 Phase（0〜5）総括

| Phase | 内容 | レポート |
| --- | --- | --- |
| Phase 0 | 設計書・ADR・AI 駆動開発基盤・Cargo Workspace 土台 | [docs/roadmap.md](../roadmap.md) |
| Phase 1 | カメラ取得・YOLO ONNX 検出・ByteTrack 短期追跡 | [phase-1-report.md](phase-1-report.md) |
| Phase 2 | 顔アライメント・選択的 embedding 平均化・Redis 接続プール・ハイブリッド ReID | [phase-2-report.md](phase-2-report.md) |
| Phase 3 | Nano Banana 3 直接 API クライアント・透過 PNG 検証・非同期生成・キャッシュ | [phase-3-report.md](phase-3-report.md) |
| Phase 4 | Live-ASCII レンダラ強化・8x8 グリフアトラス・`winit`/`wgpu` 差分表示 | [phase-4-report.md](phase-4-report.md) |
| Phase 5 | 全体統合・p50/p95/p99 計測・展示向け運用機能・最終ベンチマーク | 本レポート |
