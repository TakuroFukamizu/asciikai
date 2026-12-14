# Post-Phase 5 実装結果レポート: 実機検証改善・頭と手足のリアルタイム動作同期・近距離トラッキング安定化

- **対象範囲**: Phase 5 完了後の実機カメラ＋実 Nano Banana 3 API 検証・機能拡張（PR [#6](https://github.com/TakuroFukamizu/asciikai/pull/6)〜[#11](https://github.com/TakuroFukamizu/asciikai/pull/11)）
- **関連 ADR**: [ADR-0004: YOLO11n-pose ＋ 純粋 Rust 2D 逆 LBS によるリアルタイム動作同期](../adr/0004-2d-pose-lbs-motion-sync.md)
- **作成日**: 2026-12-14
- **対象クレート**: 全クレート（`asciikai-core`, `asciikai-vision`, `asciikai-gen`, `asciikai-render`, `asciikai-app`）

---

## 1. 背景と概要

Phase 5 までに全パイプラインの統合とベンチマークを完了したのち、実際の Mac カメラ・ONNX モデル・Docker Redis・有料枠の Gemini API（`gemini-nano-banana-3`）を通した実機検証を行いました。その過程で見つかった API 仕様・描画品質・UX 上の課題をすべて解消し、さらに **人物の頭・体幹・手足の動きを立ち絵へリアルタイム同期する仕組み** と **近距離撮影時のトラッキング安定化** を実装しました。

---

## 2. 実装した主な変更（PR #6〜#11）

### 2.1 実機セットアップ整備と実 API・描画品質の改善（PR #6〜#9）

| PR | 実装内容 | 主な対象ファイル |
| --- | --- | --- |
| [#6](https://github.com/TakuroFukamizu/asciikai/pull/6), [#7](https://github.com/TakuroFukamizu/asciikai/pull/7) | 実カメラ・ONNX モデル（`yolo11n` / InsightFace `buffalo_sc` `w600k_mbf.onnx`）・Redis・`GEMINI_API_KEY`（取得手順および有料枠必須の注記）を通す最短 Get Started を整備。`.env.example` とモデル手順を現状に同期。 | `README.md`, `models/README.md`, `.env.example` |
| [#8](https://github.com/TakuroFukamizu/asciikai/pull/8) | **実機検証で判明した 6 つの課題を包括修正**:<br>1. **Nano Banana 3 実 API 適合**: `v1beta/models/gemini-nano-banana-3:generateContent` の最新スキーマ（`responseModalities: ["IMAGE"]`, `thinkingConfig.thinkingLevel`, `imageConfig { aspectRatio, imageSize, background: "TRANSPARENT" }`）へ適合し、429 Free Tier `limit: 0` はリトライせず即時フェイルファスト。<br>2. **テーマ連動 Live-ASCII 背景**: 真っ黒だった背景を 4 テーマ（`isekai-fantasy` / `cyberpunk-tokyo` / `retro-sf` / `wa-modern`）別のプロシージャルアニメーション背景へ刷新（`T` キー切替連動・タイトルマスク厳守）。<br>3. **透過余白トリミング＋実スケール追従**: 透過 PNG の余白を高速トリミングし、肩から上のみ写っているデスクカメラ構図では全身を縮小押し込めせず、実人物の頭頂部・横幅に合わせたスケールで上半身を描画。<br>4. **暗部欠け・色空間修正**: `wgpu` シェーダへ sRGB→リニア変換を追加し、`ascii_ramp` をスペース始まりの `" .:-=+*#%@"` から `".:-=+*#%@"` へ変更＋不透明暗部の最小輝度下限を確保。<br>5. **待機中プレビュー＆生成中表示**: 立ち絵生成中は幾何学シルエットではなく本人のライブカメラ映像を Live-ASCII プレビュー表示しつつ、画面上部にアニメーション付きスピナーバナーと人物頭上 `[ * GENERATING... ]` タグを表示。<br>6. **課金設定エラーバナー**: HTTP 429 (`limit: 0`) 発生時に有料枠確認を促すバナーを画面上部に自動表示。 | `crates/asciikai-gen/src/client.rs`, `crates/asciikai-gen/src/worker.rs`, `crates/asciikai-render/src/background.rs`, `crates/asciikai-render/src/lib.rs`, `crates/asciikai-app/src/display.rs`, `crates/asciikai-app/src/overlay.rs`, `crates/asciikai-app/src/main.rs`, `config/default.toml` |
| [#9](https://github.com/TakuroFukamizu/asciikai/pull/9) | ウィンドウタイトル・`README.md`・CLI 説明から不要な修飾表記を整理し、`asciikai` として簡潔に統一。 | `README.md`, `crates/asciikai-app/src/display.rs`, `crates/asciikai-app/src/main.rs` |

### 2.2 頭・体幹・手足のリアルタイム動作同期（PR #10 / ADR-0004）

既存アーキテクチャのガードレール（Rust 中心・ComfyUI 不採用・`asciikai-core` / `asciikai-render` の純粋 Rust / Wasm 互換・30fps リアルタイム維持）を守りつつ、1 枚の生成済みアニメ立ち絵を人物の動きに合わせてリアルタイム変形するパイプラインを構築しました。

- **単一パス骨格検出（`YOLO11n-pose`）**:
  - `crates/asciikai-core/src/types.rs` に COCO 17 点骨格型（`Keypoint2D`, `PersonPose`, `kp`）を追加。
  - `crates/asciikai-vision/src/detector.rs` の `decode_yolo_person_detections` を拡張し、`YOLO11n-pose`（`[1, 56, 8400]`）の bbox＋17 関節の単一パス同時デコードと、従来検出モデル（`[1, 84, 8400]`）との後方互換を両立。
  - 生成済み立ち絵に対して初回のみ 1 回 `YOLO11n-pose` を実行して基準骨格（Rest Pose）を自動抽出・キャッシュする `extract_sprite_rest_pose` を実装。
- **低遅延ジッター抑制（`OneEuroFilter`）**:
  - `crates/asciikai-vision/src/pose_filter.rs` にトラックごとの `PoseSmoother` を実装し、静止時のプルプル振動を抑えながら素早い腕振り・首傾げへ低遅延で追従。
- **A-pose 生成プロンプト**:
  - `config/themes.toml` の `base_style` に `symmetrical A-pose, arms slightly away from body, legs slightly apart` を追加し、腕・脚が胴体と分離して綺麗に変形できる立ち絵を生成。
- **純粋 Rust 10 ボーン 2D 逆 LBS（`PoseRig2D`）**:
  - `crates/asciikai-render/src/rig.rs` に体幹・頭・左右上腕/前腕・左右大腿/下腿の 10 ボーン階層 FK＋等方座標系での逆 Linear Blend Skinning を実装（OS/GPU 依存なし、Wasm 互換維持）。
  - 腕を高く挙げた際に元の `bbox` 端でクリップされないようポーズ済み UV 範囲へ描画領域を自動拡張しつつ、`TitleMask` 領域には一切描画しない仕様を維持。
  - デバッグ HUD に `POSE:ON / POSE:OFF` を追加し、ライブカメラプレビュー中は二重変形を抑止。

### 2.3 顔の歪み解消と近距離トラッキングの安定化（PR #11）

実機カメラでの動作同期テストから見つかった 2 つの課題を修正しました。

1. **顔の歪み解消（[rig.rs](../../crates/asciikai-render/src/rig.rs), [detector.rs](../../crates/asciikai-vision/src/detector.rs)）**
   - **剛体頭部保護（Rigid Head）**: 顔・髪が体幹・肩・腕ボーンの逆 LBS に引っ張られて引きつっていた問題を解消するため、首ピボットより上・頭幅内のピクセルは `head_bone` のみで 100% 剛体逆変換し、首元の狭い帯域だけ体幹・四肢の 9 ボーン逆 LBS へ滑らかに接続。
   - **等身差並進ズレの廃止**: 実写（7〜8 頭身）とアニメ立ち絵（デフォルメ等身）の比率差で正面静止時にも顔が潰れていた `raw_shift` / `head_nudge` を廃止し、正面水平基準の純粋なロール・体幹傾き追従へ整理。
   - **基準骨格の水平対称保証**: `extract_sprite_rest_pose` で目・耳・肩・腰の左右ペア検証と `y` 座標水平平均化を行い、アニメ顔への片側誤検出で基準姿勢が傾くのを防止。
2. **カメラ近距離での顔アップ時のトラッキング外れ・描画消失防止（[detector.rs](../../crates/asciikai-vision/src/detector.rs), [tracker.rs](../../crates/asciikai-vision/src/tracker.rs), [main.rs](../../crates/asciikai-app/src/main.rs), [default.toml](../../config/default.toml)）**
   - **ByteTrack Stage 2 低信頼度救済の実稼働化**: 従来 `YoloOnnxDetector` が `min_confidence = 0.50` で足切りしていたため Stage 2 が機能していなかった問題を修正し、`with_emit_min_confidence` で `low_score_threshold = 0.15` まで検出候補をトラッカーへ渡すよう変更。
   - **直近 `Lost` トラックの Stage 2 復帰**: `lost_frames <= 15` のトラックも低信頼度検出（最小 IoU 緩和）で復帰可能にし、`config/default.toml` の追跡パラメータを近距離対応に最適化（`high_score_threshold = 0.45`, `low_score_threshold = 0.15`, `match_iou_threshold = 0.25`, `max_lost_frames = 45`）。
   - **短時間描画保持バッファ**: 近距離（bbox 面積 ≥ 0.30）で検出が一時欠損しても最大 30 フレーム（約 1 秒）、通常距離でも最大 8 フレームは直前の位置・ポーズで描画を保持し、点滅や消失を防止。

---

## 3. 検証結果

### 品質ゲート（`make verify` ＋ 実カメラ機能ビルド）

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ）
- `cargo test --workspace`: **PASS**（全 61 テスト成功 — Phase 5 時点の 45 件から **+16 件** の回帰・機能テストを追加）
  - `asciikai-core`: 4 passed
  - `asciikai-vision`: 21 passed（`YOLO11n-pose` 56ch デコード、立ち絵 Rest Pose 抽出＆水平対称検証、`OneEuroFilter` 平滑化、近距離 `Lost` トラックの Stage 2 低信頼度救済）
  - `asciikai-store`: 4 passed
  - `asciikai-gen`: 8 passed（実 `v1beta:generateContent` スキーマ検証、HTTP 429 `limit: 0` フェイルファスト）
  - `asciikai-render`: 15 passed（4 テーマ背景＆タイトルマスク、透過余白トリミング＋上半身実スケール追従、剛体頭部無歪み検証、等身差静止時無歪み検証、腕上げ時の顔保護＆タイトルマスク厳守）
  - `asciikai-app`: 9 passed（生成中バナー＆頭上タグ、429 課金案内バナー、近距離検出欠損時の描画保持テスト、120 フレーム自動復帰ソークテスト）
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**
- `cargo check -p asciikai-app --features camera-native`: **PASS**

### 実機検証で確認済みの動作

- macOS Apple Silicon + 実カメラ（`--features camera-native`）+ Docker Redis + `models/yolo_person.onnx`（`yolo11n-pose`）+ `models/face_embedding.onnx`（`w600k_mbf.onnx`）+ 有料枠 `GEMINI_API_KEY` のフル構成でエンドツーエンド動作を確認済み。
