# 実装結果レポート一覧（`asciikai`）

このディレクトリには、`asciikai` の初期開発（Phase 1〜5）から実機カメラ・Nano Banana 3 実 API 検証、頭・手足のリアルタイム動作同期（ADR-0004）、近距離トラッキング改善までの実装結果レポートをまとめています。

> **アーキテクチャ・意思決定の正本**:
> - 設計仕様書: [docs/design-spec.md](../design-spec.md)
> - 実装ロードマップ: [docs/roadmap.md](../roadmap.md)
> - ADR（意思決定ログ）: [docs/adr/README.md](../adr/README.md)

---

## 現在の全体構成（最新 `main`）

```mermaid
flowchart LR
    CAM["Camera / Image / Synthetic<br/>(nokhwa)"] --> YOLO["YOLO11n-pose ONNX<br/>(ort, 単一パス検出+17関節)"]
    YOLO --> TRK["ByteTrack + Stage 2 救済<br/>+ One Euro Filter スムージング"]
    TRK --> REID["顔アライメント + InsightFace<br/>ハイブリッド ReID"]
    REID <--> REDIS["Redis キャッシュ<br/>(特徴 + 透過立ち絵 PNG)"]
    REID -- "新規個体のみ (非同期)" --> NB3["Nano Banana 3<br/>(gemini-nano-banana-3)<br/>A-pose 透過 PNG 生成"]
    NB3 --> REDIS
    TRK --> RIG["純粋 Rust 10 ボーン 2D 逆 LBS<br/>(剛体頭部保護・実スケール追従)"]
    REDIS --> RIG
    RIG --> ASCII["Live-ASCII 合成<br/>(テーマ連動背景 + タイトル回避)"]
    ASCII --> WGPU["winit / wgpu 差分表示<br/>(HUD / 生成中・エラーバナー)"]
```

---

## レポート一覧（時系列）

| フェーズ / テーマ | 主な実装内容 | 関連 PR | レポート |
| --- | --- | --- | --- |
| **Phase 1** | カメラ取得（`nokhwa`）・YOLO ONNX 検出（`ort`）・ByteTrack 短期追跡プロトタイプ | [#1](https://github.com/TakuroFukamizu/asciikai/pull/1) | [phase-1-report.md](phase-1-report.md) |
| **Phase 2** | 顔 5 点アライメント・選択的 embedding 平均化・Redis 接続プール＆フォールバック・ハイブリッド ReID | [#2](https://github.com/TakuroFukamizu/asciikai/pull/2) | [phase-2-report.md](phase-2-report.md) |
| **Phase 3** | Nano Banana 3 直接 API クライアント・透過 PNG 検証・非同期生成ワーカー・キャッシュ再利用 | [#3](https://github.com/TakuroFukamizu/asciikai/pull/3) | [phase-3-report.md](phase-3-report.md) |
| **Phase 4** | Live-ASCII レンダラ強化・内蔵 8x8 グリフアトラス・タイトルマスク回避・`winit`/`wgpu` 差分描画 | [#4](https://github.com/TakuroFukamizu/asciikai/pull/4) | [phase-4-report.md](phase-4-report.md) |
| **Phase 5** | 全体統合・p50/p95/p99 レイテンシ計測・展示運用機能（フルスクリーン・HUD・ライブテーマ切替・自動復帰）・ベンチマーク | [#5](https://github.com/TakuroFukamizu/asciikai/pull/5) | [phase-5-report.md](phase-5-report.md) |
| **Post-Phase 5（実機検証＆動作同期）** | 実カメラ＆Nano Banana 3 実 API 適合・テーマ連動背景・実スケール追従・生成中/課金エラー表示・**YOLO11n-pose＋2D 逆 LBS 動作同期（ADR-0004）**・顔剛体保護・近距離トラッキング安定化 | [#6](https://github.com/TakuroFukamizu/asciikai/pull/6)〜[#11](https://github.com/TakuroFukamizu/asciikai/pull/11) | [post-phase-5-live-and-pose-sync-report.md](post-phase-5-live-and-pose-sync-report.md) |

---

## 最新品質ステータス

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ）
- `cargo test --workspace`: **PASS**（全 61 件）
  - `asciikai-core`: 4 / `asciikai-vision`: 21 / `asciikai-store`: 4 / `asciikai-gen`: 8 / `asciikai-render`: 15 / `asciikai-app`: 9
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**
- `cargo check -p asciikai-app --features camera-native`: **PASS**
