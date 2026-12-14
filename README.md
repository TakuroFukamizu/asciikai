# asciikai — Live-ASCII メディアアート作品

カメラ映像をリアルタイムで解析し、検知した人物を個体として追跡・識別。新規個体に対してはアニメ風にデフォルメした顔とテーマに沿った服装の立ち絵を **Nano Banana 3（Gemini API）** で生成し、**Live-ASCII スタイル** で画面に描画するインタラクティブ・メディアアート作品です。

コア処理は **Rust** 中心で構築し、リアルタイム性・省レイテンシ・将来的な Wasm 展開を見据えたアーキテクチャを採用しています。

## 主な特徴

- **リアルタイム人物検知・追跡（1〜4人・手前優先）**: YOLO ONNX（`ort`）＋ バウンディングボックス面積順 Top-4 選択 ＋ カルマンフィルタ＆二段階ハンガリアン法 ByteTrack。
- **軽量・高精度なハイブリッド個体識別（ReID）**: 5 点ランドマーク 112x112 顔アライメント ＋ 選択的マルチフレーム embedding 平均化 ＋ 位置・速度フィルタ ＋ 体型情報 ＋ 任意軽量 body embedding を組み合わせ、接続プール付き Redis で永続化・再識別（Redis 障害時は自動インメモリ縮退）。
- **Nano Banana 3 直接呼び出しによる透過立ち絵生成**: ComfyUI を挟まず Rust（`reqwest` + `rustls`）から Gemini API (`gemini-nano-banana-3`) を直接非同期呼び出し。重複抑止・セマフォ同時実行制御・コスト安全弁・生成中アニメーションシルエット表示・Redis キャッシュ再利用を完備。
- **Live-ASCII 描画 & タイトル回避**: 透過立ち絵をアスペクト比補正・3 カラーモードで ASCII 変換し、手前優先合成。イベントタイトル矩形マスク領域を自動回避し、連続差分区間のみを `winit`/`wgpu` の GPU インスタンスバッファへ部分転送。
- **展示向け運用機能**: フルスクリーン投影、デバッグ HUD、ライブテーマ切替、設定ホットリロード、一時エラー自動復帰、`Ctrl+C` 安全終了、ステージ別 p50/p95/p99 ベンチマーク。

## システム構成

```mermaid
flowchart TD
    Cam["カメラ / 画像 / 合成ソース"] --> Frame["asciikai-vision<br/>フレーム取得・前処理"]
    Frame --> Detect["asciikai-vision<br/>YOLO検出・手前優先(1〜4人)"]
    Detect --> Track["asciikai-vision<br/>ByteTrack短期追跡"]
    Track --> ReID["asciikai-vision / asciikai-store<br/>顔アライメント・複合特徴ReID"]
    ReID <--> Redis[("Redis<br/>接続プール・障害時InMemory縮退")]
    ReID -->|既存個体| Compose
    ReID -->|新規個体・非同期| Gen["asciikai-gen<br/>Gemini API (Nano Banana 3)"]
    Gen -->|透過PNG| Redis
    Gen -->|生成中はプレースホルダー| Compose["asciikai-render<br/>ASCII変換・手前優先合成・タイトル回避"]
    Compose --> Display["asciikai-app<br/>winit/wgpu・ANSI・Headless"]
```

## リポジトリ構成

```text
asciikai/
├── AGENTS.md                  # AIエージェント共通の開発ガイド（正本）
├── CLAUDE.md                  # Claude Code向けエントリポイント
├── Cargo.toml                 # Rust Cargo Workspace 定義
├── config/
│   ├── default.toml           # パイプライン・ReID・ASCII・タイトルマスク設定
│   └── themes.toml            # 立ち絵テーマ服装プリセット
├── crates/
│   ├── asciikai-core/         # 共通ドメイン型・設定・エラー・trait境界（Wasm互換）
│   ├── asciikai-vision/       # カメラ・YOLO検出・ByteTrack・顔アライメント・ReID
│   ├── asciikai-store/        # Redis接続プール・候補絞り込み・耐障害フォールバック
│   ├── asciikai-gen/          # Nano Banana 3 直接呼び出し・非同期ワーカー・キャッシュ制御
│   ├── asciikai-render/       # ASCII変換・8x8グリフアトラス・手前優先合成・タイトル回避（Wasm互換）
│   └── asciikai-app/          # CLI・winit/wgpu表示・デバッグHUD・レイテンシ計測・全体統合
├── docs/                      # 設計書・アーキテクチャ・ADR・ロードマップ・Phase 1〜5レポート
├── models/                    # ONNXモデル配置ディレクトリ（重みファイルはGit管理外）
├── docker-compose.yml         # ローカル開発用 Redis
└── Makefile                   # よく使う開発コマンド集
```

## クイックスタート & 展示運用

### 前提条件

- Rust ツールチェイン（Edition 2024 対応: `rustc >= 1.85`）
- Docker / Docker Compose（ローカル Redis 起動用）
- Gemini API キー（`.env` の `GEMINI_API_KEY` に設定、未設定時はオフライン合成立ち絵で動作）
- ONNX モデル（`models/README.md` 参照、未配置時はオフライン合成検出器で動作）

### 基本コマンド

```bash
# 1. 環境変数テンプレートをコピー
cp .env.example .env

# 2. ローカル Redis を起動（任意：未起動でも InMemory フォールバックで動作）
make redis-up

# 3. ワークスペース全体の品質検証（fmt / clippy / test / doc）
make verify

# 4. ヘッドレス 300 フレームベンチマーク実行（リリースビルド）
cargo run --release -p asciikai-app -- --benchmark --frames 300 --debug-overlay

# 5. ターミナル ANSI Live-ASCII プレビュー
cargo run --release -p asciikai-app -- --display terminal --theme cyberpunk-tokyo --frames 120

# 6. ネイティブ winit/wgpu ウィンドウ（展示・プロジェクター投影）
cargo run --release -p asciikai-app -- --display wgpu --fullscreen --frames 0 --debug-overlay

# 7. 実カメラ入力を有効にして起動（macOS AVFoundation / Linux V4L2）
cargo run --release -p asciikai-app --features camera-native -- --source camera --display wgpu --fullscreen --frames 0
```

### 展示中のキーボードショートカット（`--display wgpu`）

| キー | 動作 |
| --- | --- |
| `F` / `F11` | フルスクリーン（ボーダーレス投影）切替 |
| `D` | デバッグ HUD オーバーレイ（FPS / 人数 / テーマ / Redis 状態 / 差分転送率）表示切替 |
| `T` | `config/themes.toml` 内の服装テーマをライブ切替 |
| `R` | `config/default.toml`・`config/themes.toml` をホットリロード |
| `Esc` / `Q` / `Ctrl+C` | 安全終了 |

## パフォーマンス実測値（リリースビルド）

`cargo run --release -p asciikai-app -- --benchmark --frames 300 --debug-overlay`（1280x720 入力、160x60 ASCII、4 人同時追跡＋再出現シナリオ、Apple Silicon）:

| 指標 | 実測値 | 設計目標 |
| --- | --- | --- |
| ByteTrack 追跡 (`track` avg / p95) | `0.001 ms` / `0.002 ms` | `< 1 ms` |
| 顔アライメント＋ReID (`reid` avg / p95) | `0.353 ms` / `0.508 ms` | `< 8 ms` |
| ASCII 合成＋マスク＋HUD＋差分 (`render` avg / p95) | `0.028 ms` / `0.040 ms` | `< 5 ms` |
| パイプライン全体 CPU オーバーヘッド (`total` p95) | `0.759 ms`（実効 `1,766.5 fps`） | `< 33.3 ms (30fps)` |
| GPU インスタンス差分転送量 | フルバッファ比 **7.5%**（約 92.5% 削減） | 差分更新で最小化 |

## トラブルシューティング

- **Redis に接続できない**: `make redis-up` で Docker Redis を起動してください。Redis が停止していても自動で `InMemory` フォールバックへ縮退し、描画ループは停止しません。
- **`GEMINI_API_KEY` 未設定で動かしたい**: 未設定のまま起動すると自動で `SyntheticTachieClient`（透過 PNG 合成モード）へ切り替わるため、オフライン環境やデモ準備でも全パイプラインを確認できます。
- **ONNX モデル読み込みエラー**: `models/README.md` に従い `models/yolo_person.onnx` / `models/face_embedding.onnx` を配置してください。未配置時は自動で合成検出器・決定論的特徴抽出器にフォールバックします。また `ort` は `load-dynamic` 構成のため、実行環境に応じて `ORT_DYLIB_PATH` で `libonnxruntime` のパスを指定できます。
- **カメラが開けない**: `--features camera-native` を付けてビルドし、OS のカメラ権限（macOS の場合はターミナル／アプリのカメラ許可）を付与してください。

## ドキュメント & 実装レポート索引

| ドキュメント | 内容 |
| --- | --- |
| [設計書（統合Markdown版）](docs/design-spec.md) | 原本設計書の全要件・方針を整理した正本 |
| [原本設計書（HTML）](docs/reference/Live-ASCII_メディアアート_設計書.html) | プロジェクト起案時のオリジナル設計書 |
| [システムアーキテクチャ](docs/architecture.md) | クレート責務・非同期構成・Wasm展開方針 |
| [個体識別（ReID）設計](docs/reid-design.md) | 短期追跡＋長期複合特徴・7手法・Redisスキーマ |
| [立ち絵生成 API 仕様](docs/generation-api.md) | Nano Banana 3 直接呼び出し・テーマ設計・キャッシュ |
| [ASCII 描画仕様](docs/ascii-renderer.md) | 文字マッピング・手前優先合成・タイトル回避・差分更新 |
| [実装ロードマップ](docs/roadmap.md) | Phase 0〜5 のマイルストーンと完了条件（全 Phase 完了） |
| [AI駆動開発ガイド](docs/ai-development.md) | AIエージェントと協働するためのルール・ワークフロー |
| [ADR 一覧](docs/adr/README.md) | 主要な技術選定とその理由の記録 |
| [Phase 1 レポート](docs/reports/phase-1-report.md) | カメラ取得・YOLO ONNX 検出・ByteTrack プロトタイプ |
| [Phase 2 レポート](docs/reports/phase-2-report.md) | 顔アライメント・選択的 ReID・Redis 接続プール・耐障害性 |
| [Phase 3 レポート](docs/reports/phase-3-report.md) | Nano Banana 3 直接 API・非同期生成・透過 PNG キャッシュ |
| [Phase 4 レポート](docs/reports/phase-4-report.md) | Live-ASCII レンダラ強化・8x8 グリフアトラス・`winit`/`wgpu` 表示 |
| [Phase 5 レポート](docs/reports/phase-5-report.md) | 全体統合・展示運用機能・p50/p95/p99 ベンチマーク結果 |
