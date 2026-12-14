# Phase 1 実装結果レポート: カメラ取得 ＋ YOLO 検出 ＋ ByteTrack プロトタイプ

- **対象フェーズ**: Phase 1（[docs/roadmap.md](../roadmap.md)）
- **作成日**: 2026-12-14
- **対象クレート**: `asciikai-core`, `asciikai-vision`, `asciikai-app`

---

## 1. 実装サマリー

Phase 1 の完了条件（カメラ／画像ソースからのフレーム取得、YOLO ONNX 推論パイプライン、手前優先 1〜4 人フィルタリング、ByteTrack 短期追跡、30fps 動作・ログ出力）をすべて実装・検証しました。

### 主な変更・追加ファイル

| パス | 実装内容 |
| --- | --- |
| `crates/asciikai-core/src/config.rs` | `config/default.toml`・`config/themes.toml` と 1 対 1 で対応する `serde` 設定構造体（`CameraConfig`, `DetectionConfig`, `TrackingConfig`, `ReIdConfig`, `RedisConfig`, `GenerationConfig`, `RenderConfig`, `ThemeCatalog`）を追加 |
| `crates/asciikai-core/src/types.rs` | `Frame`, `TrackState`, `BoundingBox::clamped()`, `RgbaImage::crop_normalized()` および `serde` derive を追加（Wasm 互換維持） |
| `crates/asciikai-vision/src/camera.rs` | `SyntheticFrameSource`（複数人交差デモ用）、`ImageSequenceFrameSource`（PNG/JPEG 連番入力）、`NokhwaCameraSource`（`camera-native` feature で実カメラ対応）を実装 |
| `crates/asciikai-vision/src/detector.rs` | YOLO 640x640 Letterbox 前処理、YOLOv8/YOLO11 出力デコード（`[1, 4+C, N]` / 転置対応）、Greedy NMS、手前優先 Top-K、`YoloOnnxDetector`（`ort`）、オフライン用 `SyntheticColorDetector` / `ScriptedDetector` を実装 |
| `crates/asciikai-vision/src/tracker.rs` | 等速 8 状態カルマンフィルタ、Kuhn-Munkres（ハンガリアン法）最適割り当て、二段階 IoU アソシエーション（高信頼度＋低信頼度救済）、`Tracked`/`Lost`/`Removed` 管理を備えた `ByteTracker` を実装 |
| `crates/asciikai-app/src/main.rs` | `clap` CLI、`config/default.toml`・`config/themes.toml` 読込、`tracing` 構造化ログ、Phase 1 検出＋追跡プロトタイプ実行ループを実装 |

---

## 2. 設計上の工夫・ポイント

1. **実機・CI 両立の feature 設計**:
   - `nokhwa` は macOS (`input-avfoundation`) / Linux (`input-v4l`) の OS 固有カメラ依存を持つため、`camera-native` feature に分離し、CI やカメラなし開発環境でもデフォルトビルドが安定して通るようにしました。macOS 上で `cargo check -p asciikai-vision --features camera-native` も検証済みです。
   - `ort` は `load-dynamic` を採用し、ビルド時の巨大バイナリダウンロードを回避しつつ実行時に ONNX Runtime をロードできる構成にしました。
2. **純粋ロジックの分離による高テスト性**:
   - YOLO の Letterbox 前処理・逆変換・テンソルデコード・NMS・ByteTrack（カルマン＋ハンガリアン法）を外部 I/O から完全に分離し、すべての境界ケース（一時欠損、低信頼度救済、人物交差、5人以上時の面積上位 4 人制限、ロスト期限切れ削除）を単体テストで自動化しました。

---

## 3. 検証結果

### 品質ゲート（`make verify`）

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ）
- `cargo test --workspace`: **PASS**（全 28 テスト成功）
  - `asciikai-core`: 4 passed
  - `asciikai-vision`: 13 passed（Letterbox 逆変換、YOLO デコード＋NMS＋Top-4、ByteTrack 一時遮蔽・交差・ロスト破棄・人数上限 等）
  - `asciikai-store`: 2 passed
  - `asciikai-gen`: 3 passed
  - `asciikai-render`: 4 passed
  - `asciikai-app`: 2 passed（`config/default.toml`＋`themes.toml` 実ファイル読込、30 フレーム遅延バジェット検証）
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**
- `cargo check -p asciikai-vision --features camera-native`: **PASS**（macOS AVFoundation ビルド確認）

### プロトタイプ実行ログ（`cargo run -p asciikai-app`、Debug ビルド・1280x720・30 フレーム）

- 追跡人数: 5 アクター生成中、手前優先で最大 **4 人** を安定追跡
- 平均検出時間 (`avg_detect_ms`): **1.270 ms**
- 平均追跡時間 (`avg_track_ms`): **0.013 ms**
- 検出＋追跡合計: **1.283 ms**（目標バジェット `< 15 ms` を十分にクリア）

---

## 4. 完了条件（DoD）チェック

- [x] カメラまたはサンプル映像から最大 4 人の手前優先検出と安定トラック ID 維持ができる
- [x] 1 フレームあたりの検出＋追跡時間が目標バジェット内（< 15ms 目安）である
- [x] トラッカーの単体テスト（一時欠損・交差・4 人超過）がすべてパスする

## 5. 次フェーズ（Phase 2）への引き継ぎ事項

- `ByteTracker::assign_person_id` および `Track::stable_frames` を Phase 2 の ReID エンジンへ接続し、安定フレームのみ顔アライメント＋embedding 平均化を実行する。
- `asciikai-store` に実 Redis 接続プール実装（`redis` + `deadpool-redis`）と障害時フォールバックを追加する。
