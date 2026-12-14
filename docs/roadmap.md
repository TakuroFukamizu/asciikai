# 実装ロードマップ

設計書「8. 実装の進め方（推奨）」に基づき、Phase 0〜5 の段階的な実装計画と各フェーズの完了条件（Definition of Done）を定義する。

---

## Phase 0: ドキュメント・開発土台・AI駆動開発基盤（完了）

- [x] 設計書（HTML 原本アーカイブ＋Markdown 正本）と詳細仕様書の整備
- [x] ADR（Rust 採用、ComfyUI 不採用、ハイブリッド ReID）の記録
- [x] AI 駆動開発基盤（`AGENTS.md`, `CLAUDE.md`, `.claude/`, PR/Issue テンプレート）の整備
- [x] Cargo Workspace（6 クレート構成）と `asciikai-core` の型・trait 境界定義
- [x] 純粋 Rust ロジックの初期実装と単体テスト（優先度付け、IoU、位置フィルタ、embedding 平均化、InMemory ストア、ASCII 変換・手前優先合成・タイトル回避・差分抽出）
- [x] `config/default.toml`, `config/themes.toml`, `docker-compose.yml`, `Makefile`, GitHub Actions CI の構築

---

## Phase 1: カメラ取得 ＋ YOLO 検出 ＋ ByteTrack プロトタイプ（完了）

**対象クレート**: `asciikai-core`, `asciikai-vision`, `asciikai-app`  
**実装結果レポート**: [docs/reports/phase-1-report.md](reports/phase-1-report.md)

- [x] `nokhwa` によるカメラフレーム取得（およびデバッグ用の動画/静止画ファイル入力対応）
- [x] `ort` を用いた YOLO ONNX 推論パイプラインの実装
- [x] バウンディングボックス面積順での上位 1〜4 人フィルタリング統合
- [x] ByteTrack 相当（カルマンフィルタ＋二段階 Hungarian / IoU マッチング）の実装
- [x] 30fps での安定動作・検出ログ出力確認

**完了条件（DoD）**:
- カメラまたはサンプル映像から最大 4 人の手前優先検出と安定トラック ID 維持ができる。
- 1 フレームあたりの検出＋追跡時間が目標バジェット内（< 15ms 目安）である。
- トラッカーの単体テスト（一時欠損・交差・4 人超過）がすべてパスする。

---

## Phase 2: 顔アライメント ＋ embedding 平均化 ＋ Redis 連携 ＋ 再識別ロジック（完了）

**対象クレート**: `asciikai-vision`, `asciikai-store`, `asciikai-app`  
**実装結果レポート**: [docs/reports/phase-2-report.md](reports/phase-2-report.md)

- [x] 顔検出・5 点ランドマークによる簡易アライメントの実装
- [x] InsightFace 系 ONNX モデルによる顔 embedding 抽出とマルチフレーム平均化
- [x] 選択的 embedding 更新（安定フレーム判定）の実装
- [x] `redis` + 接続プールによる `PersonStore` 実装（スキーマ準拠）
- [x] 位置・速度フィルタによる Redis 候補絞り込み＋複合特徴スコアリング
- [x] （実測評価後）必要に応じて軽量 body embedding（OSNet 等）を追加（`body_model_path` で任意切替可能に実装）

**完了条件（DoD）**:
- 同一人物が画角外へ出て数秒〜数分後に再出現した際、同一 `person_id` として再識別される。
- 似た服装の別人や複数同時出現時に誤統合しにくいことがテストシナリオで確認できる。
- Redis 障害時にも検出・描画ループがクラッシュせずフォールバックできる。

---

## Phase 3: Nano Banana 3 直接呼び出しと透過 PNG 取得・キャッシュ（完了）

**対象クレート**: `asciikai-gen`, `asciikai-store`, `asciikai-app`  
**実装結果レポート**: [docs/reports/phase-3-report.md](reports/phase-3-report.md)

- [x] `reqwest` + `tokio` による Gemini API (`gemini-nano-banana-3`) 直接呼び出し実装
- [x] 顔クロップ（必須）＋全身クロップ（任意）の JPEG エンコードと Base64 添付
- [x] `config/themes.toml` のテーマ設定および CLI `--theme` によるプロンプト切替
- [x] 透過 PNG 検証と Redis (`tachie_png`) へのキャッシュ保存・再利用
- [x] 同一 `person_id` の重複生成抑止・セマフォ同時実行数制限・エラーリトライ
- [x] 生成中プレースホルダー（シルエット等）の状態遷移実装

**完了条件（DoD）**:
- 新規個体検知時に非同期で透過 PNG 立ち絵が生成され Redis に保存される。
- 同一人物の再出現時は API を呼ばずに Redis キャッシュから即時描画される。
- 生成待機中もカメラ検出・描画フレームレートが低下しない。

---

## Phase 4: ASCII レンダラ ＋ タイトル回避 ＋ 複数人合成 ＋ 表示バックエンド（完了）

**対象クレート**: `asciikai-render`, `asciikai-app`  
**実装結果レポート**: [docs/reports/phase-4-report.md](reports/phase-4-report.md)

- [x] PNG デコード・アスペクト比補正・輝度/色ベース ASCII マッピングの最適化
- [x] 手前優先レイヤー合成と生成中プレースホルダー描画の統合
- [x] イベントタイトル矩形マスク（複数領域対応）回避の統合
- [x] `winit` + `wgpu` によるネイティブ描画ウィンドウ（フルスクリーン・プロジェクター投影対応）
- [x] 差分更新による GPU インスタンスバッファ転送の最適化
- [x] （任意）`asciikai-render` の Wasm 互換性（純粋 Rust・OS/GPU/ネットワーク依存ゼロ）検証

**完了条件（DoD）**:
- 1〜4 人の透過立ち絵が手前優先で重なり合いながら Live-ASCII 描画される。
- タイトル領域に ASCII 文字が一切侵入しないことが視覚・自動テストの両方で確認できる。
- 30fps 以上で滑らかに描画更新される。

---

## Phase 5: 全体統合とパフォーマンス調整（完了）

**対象クレート**: 全クレート  
**実装結果レポート**: [docs/reports/phase-5-report.md](reports/phase-5-report.md)

- [x] 全パイプライン統合（カメラ → 検出/追跡 → ReID/Redis → 非同期生成 → ASCII 投影）
- [x] `tracing` によるステージ別レイテンシ計測とボトルネック最適化
- [x] 展示向け運用機能（ホットリロード/テーマ切替、デバッグオーバーレイ、安全終了、自動復帰）
- [x] 実機ベンチマーク結果の記録とドキュメント最終化

**完了条件（DoD）**:
- 連続稼働テスト（例: 1 時間以上）でメモリリーク・フレーム落ち・Redis/API エラーによる停止が発生しない。
- README・設定例・トラブルシューティングが展示運用できる水準で整備されている。

---

## Post-Phase 5: 実機検証改善・リアルタイム動作同期・近距離トラッキング安定化（完了）

**対象クレート**: 全クレート  
**関連 ADR**: [ADR-0004: YOLO11n-pose ＋ 純粋 Rust 2D 逆 LBS によるリアルタイム動作同期](adr/0004-2d-pose-lbs-motion-sync.md)  
**実装結果レポート**: [docs/reports/post-phase-5-live-and-pose-sync-report.md](reports/post-phase-5-live-and-pose-sync-report.md)

- [x] 実機カメラ・Nano Banana 3 実 API (`v1beta/models/gemini-nano-banana-3:generateContent`) 適合、生成中バナー／課金エラーバナー、テーマ連動 Live-ASCII 背景、透過余白トリミング＋上半身実スケール追従（PR #6〜#9）
- [x] `YOLO11n-pose` 単一パス 17 関節検出＋`OneEuroFilter` スムージング＋純粋 Rust 10 ボーン 2D 逆 LBS による頭・体幹・手足のリアルタイム動作同期（PR #10）
- [x] 顔の剛体保護（ポーズ歪み解消）・基準骨格水平対称保証・近距離顔アップ時の ByteTrack Stage 2 低信頼度救済＆短時間描画保持（PR #11）
