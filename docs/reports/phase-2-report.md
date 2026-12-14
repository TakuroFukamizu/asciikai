# Phase 2 実装結果レポート: 顔アライメント ＋ embedding 平均化 ＋ Redis 連携 ＋ 再識別ロジック

- **対象フェーズ**: Phase 2（[docs/roadmap.md](../roadmap.md)）
- **作成日**: 2026-12-14
- **対象クレート**: `asciikai-vision`, `asciikai-store`, `asciikai-app`

---

## 1. 実装サマリー

設計書 4 章（ハイブリッド ReID の 7 手法および Redis スキーマ 4.5）に基づき、顔 5 点ランドマークアライメント、選択的 embedding 平均化、接続プール付き Redis ストア（＋障害時自動フォールバック）、位置・速度フィルタ絞り込み＋複合特徴再識別エンジンを実装しました。

### 主な変更・追加ファイル

| パス | 実装内容 |
| --- | --- |
| `crates/asciikai-vision/src/face.rs` | ArcFace 標準 112x112 テンプレートへの 5 点ランドマーク 2D 相似変換（Umeyama 最小二乗推定＋バイリニアワープ）、`OnnxFeatureExtractor`（InsightFace 112x112 ＋ 任意軽量 OSNet 128x256）、`DeterministicFeatureExtractor`（オフライン検証用空間記述子）、JPEG クロップエンコーダを実装 |
| `crates/asciikai-vision/src/reid.rs` | `StabilityGate`（検出信頼度・連続安定フレーム数・最小顔ピクセル・他個体との重なり IoU 上限による選択的更新判定）と `ReIdCoordinator`（トラック別マルチフレーム平均化・近傍候補絞り込み・複合スコア照合・新規個体発番・定期更新）を実装 |
| `crates/asciikai-store/src/codec.rs` | 設計書 4.5 の全 7 フィールド（`face_embedding_avg`, `body_embedding`, `relative_height`, `bbox_aspect_ratio`, `last_seen_ts`, `last_bbox`, `tachie_png`）の Little-Endian `f32` / JSON / バイナリ変換を実装 |
| `crates/asciikai-store/src/redis_store.rs` | `deadpool-redis` 接続プールによる `RedisPersonStore`（`ZREVRANGEBYSCORE` による近傍候補取得・TTL 設定・位置速度フィルタ）と、Redis 未接続・障害時に自動で `InMemoryPersonStore` へ縮退する `ResilientPersonStore` を実装 |
| `crates/asciikai-app/src/main.rs` | `tokio` 非同期ランタイム統合、`ResilientPersonStore::connect_or_fallback`、ReID コーディネータ連携および再出現検証テストを追加 |

---

## 2. 設計ガードレール遵守の確認

- **ADR-0003 準拠**: 服装色ヒストグラム単独や顔 embedding 単体ではなく、短期 ByteTrack ＋ 長期（マルチフレーム平均顔 embedding ＋ 任意軽量 body embedding ＋ 相対高さ・アスペクト比 ＋ 位置・速度フィルタ）の複合特徴で判定しています。
- **全履歴総当たりの禁止**: `RedisPersonStore::find_nearby_candidates_async` は `asciikai:persons:active` Sorted Set に対して `ZREVRANGEBYSCORE ... LIMIT 0 max_candidates` で直近アクティブ個体のみを取得し、位置・速度ゲート通過候補のみを返します。
- **軽量 body embedding の条件付き切替**: `config/default.toml` の `detection.body_model_path` が空の場合は自動的に無効化され、パス指定時のみ軽量 OSNet ONNX セッションを読み込む設計としました。
- **Redis 障害耐性**: 接続失敗・通信エラー発生時も例外で落とさず `InMemoryPersonStore` へ自動縮退し、検出・描画ループを継続します。

---

## 3. 検証結果

### 品質ゲート（`make verify`）

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ、MSRV 1.85 準拠確認）
- `cargo test --workspace`: **PASS**（全 34 テスト成功）
  - `asciikai-vision`: 17 passed（回転＋拡大ランドマークの相似変換復元、112x112 アライメント＋JPEG エンコード、重なり遮蔽フレームの安定ゲート除外、画角外退出→再出現時の同一 `person_id` 再識別＆別個体の分離 等）
  - `asciikai-store`: 4 passed（7 フィールド Redis Hash ラウンドトリップ、Redis 到達不能時の自動インメモリフォールバック検証 等）
  - `asciikai-app`: 2 passed（ByteTrack 破棄後の再出現で `new=1, reidentified=1` を確認する結合テスト）
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**

### 実行確認（`cargo run -p asciikai-app`、Debug ビルド・30 フレーム）

- Redis 未起動環境でも警告ログを出しつつ `degraded_fallback=true` で正常稼働
- `avg_detect_ms`: **1.283 ms** / `avg_track_ms`: **0.020 ms** / `avg_reid_ms`: **7.306 ms**（4 人同時処理、Debug ビルド）

---

## 4. 完了条件（DoD）チェック

- [x] 同一人物が画角外へ出て数秒〜数分後に再出現した際、同一 `person_id` として再識別される
- [x] 似た服装の別人や複数同時出現時に誤統合しにくいことがテストシナリオで確認できる
- [x] Redis 障害時にも検出・描画ループがクラッシュせずフォールバックできる

## 5. 次フェーズ（Phase 3）への引き継ぎ事項

- `ReIdEvent::NewPerson { person_id, face_crop_jpeg, body_crop_jpeg }` を Phase 3 の Nano Banana 3 非同期ワーカーへ接続する。
- `ReIdEvent::Reidentified { has_tachie: true }` の場合は API を一切呼ばず `PersonStore::get_person` の `tachie_png` キャッシュを再利用する。
