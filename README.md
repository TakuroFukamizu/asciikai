# asciikai

カメラ映像をリアルタイムで解析し、検知した人物を個体として追跡・識別。新規個体に対してはアニメ風にデフォルメした顔とテーマに沿った服装の立ち絵を **Nano Banana 3（Gemini API）** で生成し、**Live-ASCII スタイル** で画面に描画するアプリです。

コア処理は **Rust** 中心で構築し、リアルタイム性・省レイテンシ・将来的な Wasm 展開を見据えたアーキテクチャを採用しています。

---

## Get Started

カメラ映像から YOLO 検出 → ByteTrack → 顔 ReID / Redis → Nano Banana 3 透過立ち絵生成 → Live-ASCII 表示までを通しで動かすための最短手順です。

### 前提条件

- **Rust**: `rustc >= 1.85`（Edition 2024 対応）
- **Docker / Docker Compose**: ローカル Redis 起動用
- **ONNX Runtime**: `libonnxruntime` 共有ライブラリ（macOS の場合は `brew install onnxruntime`）
- **Gemini API キー（有料枠 / Billing 有効化必須）**: Nano Banana 3 (`gemini-nano-banana-3`) 呼び出し用。**Free Tier はクォータ上限が `0`（`HTTP 429`）のため、有料枠（Pay-as-you-go）が必須です。**
- **Web カメラ**: PC 内蔵または USB カメラ（macOS ではターミナルへのカメラ権限許可が必要）

### 起動までの 5 ステップ

#### 1. リポジトリを取得し、ONNX Runtime を導入する

```bash
git clone https://github.com/TakuroFukamizu/asciikai.git
cd asciikai

# macOS の場合（Linux では libonnxruntime.so を導入）
brew install onnxruntime
```

#### 2. ONNX モデルを `models/` に配置する

以下の 2 ファイルを `models/` 配下に配置します（高精度版や詳細は [models/README.md](models/README.md) を参照）。

```bash
# 人物検出＋17関節ポーズ用 YOLO (YOLO11n-pose 推奨 → models/yolo_person.onnx)
# ※ 頭・手足の動き同期が自動で有効になります（通常の yolo11n.pt も後方互換で利用可能）
uvx --from ultralytics yolo export model=yolo11n-pose.pt format=onnx imgsz=640
mv yolo11n-pose.onnx models/yolo_person.onnx

# 顔 embedding 用 InsightFace 公式 Releases (buffalo_sc 軽量版・約 15MB → models/face_embedding.onnx)
curl -L -o /tmp/buffalo_sc.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip
unzip -p /tmp/buffalo_sc.zip w600k_mbf.onnx > models/face_embedding.onnx
rm -f /tmp/buffalo_sc.zip
```

#### 3. `GEMINI_API_KEY`（有料枠）を取得し、`.env` を設定する

> [!IMPORTANT]
> **`gemini-nano-banana-3` は Gemini API の無料枠（Free Tier）では利用できません（クォータ `limit: 0` で `HTTP 429` エラーになります）。**  
> 必ず Google AI Studio 上で対象プロジェクトの **課金（Pay-as-you-go / 有料枠）を有効化** した API キーを使用してください。

1. [Google AI Studio (API Keys)](https://aistudio.google.com/apikey) を開き、Google アカウントでログインして **「API キーを作成」** をクリックします。
2. 作成したキーに紐づく Google Cloud プロジェクトの **「課金を設定（Set up billing）」** から有料枠を有効化し、API キーをコピーします。
3. テンプレートをコピーして `.env` を作成します。

```bash
cp .env.example .env
```

`.env` を開き、取得した API キーと環境に合わせて以下を設定します。

```dotenv
GEMINI_API_KEY=<あなたの Gemini API キー>
REDIS_URL=redis://127.0.0.1:6379
ORT_DYLIB_PATH=/opt/homebrew/lib/libonnxruntime.dylib   # 環境の libonnxruntime パスに合わせる
ASCIIKAI_THEME=isekai-fantasy
```

#### 4. Redis を起動する

```bash
make redis-up
```

#### 5. 実カメラ ＋ Live-ASCII ウィンドウで起動する

```bash
cargo run --release -p asciikai-app --features camera-native -- \
  --source camera \
  --display wgpu \
  --frames 0 \
  --debug-overlay
```

プロジェクター展示などでフルスクリーン起動する場合は `--fullscreen` を追加します。

```bash
cargo run --release -p asciikai-app --features camera-native -- \
  --source camera \
  --display wgpu \
  --fullscreen \
  --frames 0
```

### 正常起動の確認ポイント

起動ログに以下の 5 つがすべて出力され、カメラの前に立った人物の透過立ち絵が生成・ASCII 描画されればミニマム構成は正常に動作しています。

- `YOLO ONNX detector initialized`（未出力なら `models/yolo_person.onnx` / `ORT_DYLIB_PATH` を確認）
- `ONNX face/body feature extractor initialized`（未出力なら `models/face_embedding.onnx` を確認）
- `connected to Redis store`（未出力なら `make redis-up` / `REDIS_URL` を確認）
- `Nano Banana 3 direct Gemini API client ready`（未出力なら `.env` の `GEMINI_API_KEY` を確認）
- `winit/wgpu display initialized`

> 各コンポーネント（ONNX / Redis / Gemini API）は障害・未準備時でもアプリ全体が落ちないようフォールバック機構を備えています。ログに `falling back` / `offline mode` が出ている場合は上記の該当箇所を見直してください。

---

## 主な特徴

- **リアルタイム人物検知・追跡（1〜4人・手前優先）**: YOLO ONNX（`ort`）＋ バウンディングボックス面積順 Top-4 選択 ＋ カルマンフィルタ＆二段階ハンガリアン法 ByteTrack。
- **軽量・高精度なハイブリッド個体識別（ReID）**: 5 点ランドマーク 112x112 顔アライメント ＋ 選択的マルチフレーム embedding 平均化 ＋ 位置・速度フィルタ ＋ 体型情報 ＋ 任意軽量 body embedding を組み合わせ、接続プール付き Redis で永続化・再識別（Redis 障害時は自動 InMemory 縮退）。
- **Nano Banana 3 直接呼び出しによる透過立ち絵生成**: ComfyUI を挟まず Rust（`reqwest` + `rustls`）から Gemini API (`gemini-nano-banana-3`) を直接非同期呼び出し。重複抑止・セマフォ同時実行制御・コスト安全弁・生成中アニメーションシルエット表示・キャッシュ再利用を完備。
- **Live-ASCII 描画 & タイトル回避**: 透過立ち絵をアスペクト比補正・3 カラーモードで ASCII 変換し、手前優先合成。イベントタイトル矩形マスク領域を自動回避し、連続差分区間のみを `winit`/`wgpu` の GPU インスタンスバッファへ部分転送。
- **展示向け運用機能**: フルスクリーン投影、デバッグ HUD、設定ホットリロード、一時フレームエラー自動復帰、`Ctrl+C` 安全終了、ステージ別 p50/p95/p99 ベンチマーク。

## システム構成

```mermaid
flowchart TD
    Cam["カメラ (nokhwa) / 画像入力"] --> Frame["asciikai-vision<br/>フレーム取得・前処理"]
    Frame --> Detect["asciikai-vision<br/>YOLO ONNX 検出・手前優先(1〜4人)"]
    Detect --> Track["asciikai-vision<br/>ByteTrack 短期追跡"]
    Track --> ReID["asciikai-vision / asciikai-store<br/>顔アライメント・複合特徴 ReID"]
    ReID <--> Redis[("Redis<br/>接続プール・状態/立ち絵キャッシュ")]
    ReID -->|既存個体| Compose
    ReID -->|新規個体・非同期| Gen["asciikai-gen<br/>Gemini API (Nano Banana 3)"]
    Gen -->|透過PNG| Redis
    Gen -->|生成中はプレースホルダー| Compose["asciikai-render<br/>ASCII変換・手前優先合成・タイトル回避"]
    Compose --> Display["asciikai-app<br/>winit/wgpu ネイティブ表示 / 投影"]
```

## CLI オプション・環境変数・操作キー

### 主な CLI オプション

| オプション | デフォルト | 説明 |
| --- | --- | --- |
| `--config <PATH>` | `config/default.toml` | アプリ設定ファイル |
| `--themes <PATH>` | `config/themes.toml` | 服装テーマプリセット定義 |
| `--theme <KEY>` | 設定値 / `ASCIIKAI_THEME` | 服装テーマ切替（`isekai-fantasy`, `cyberpunk-tokyo`, `japanese-festival`, `sci-fi-explorer`） |
| `--source <KIND>` | `synthetic` | 映像入力ソース（`camera`※ / `image` / テスト用 `synthetic`） |
| `--input <PATH>` | — | `--source image` 時の PNG/JPEG ファイルまたはディレクトリ |
| `--display <MODE>` | `headless` | 表示バックエンド（`wgpu` / `terminal` / テスト用 `headless`） |
| `--fullscreen` | `false` | `wgpu` 表示時のボーダーレスフルスクリーン起動 |
| `--debug-overlay` | `false` | デバッグ HUD オーバーレイの初期表示 |
| `--benchmark` | `false` | ステージ別 p50/p95/p99 レイテンシ表を出力 |
| `--frames <N>` | `30` | 処理フレーム数（`0` で無制限・展示常時稼働向け） |
| `--max-persons <N>` | 設定値 (`4`) | 手前優先で追跡する最大人数（1〜4） |

※ `--source camera` には `--features camera-native` 付きビルドが必要です（macOS: AVFoundation / Linux: V4L2）。

### 環境変数（`.env` 対応）

起動時に `.env` を自動で読み込みます（テンプレート: [.env.example](.env.example)）。

| 変数名 | 必須/任意 | 説明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | **必須**（実生成時） | Gemini API キー（Nano Banana 3 直接呼び出し用） |
| `REDIS_URL` | **必須**（永続化時） | Redis 接続先（既定: `redis://127.0.0.1:6379`） |
| `ORT_DYLIB_PATH` | 環境に応じ必須 | `ort` 動的ロード用 `libonnxruntime` パス（macOS Homebrew 例: `/opt/homebrew/lib/libonnxruntime.dylib`） |
| `GEMINI_API_BASE_URL` | 任意 | Gemini API エンドポイントの上書き（プロキシ・検証用途） |
| `ASCIIKAI_THEME` | 任意 | 起動時テーマの上書き（`--theme` 指定時は CLI が優先） |
| `RUST_LOG` | 任意 | ログレベル（例: `info,asciikai_app=debug`） |

### 展示中のキーボードショートカット（`--display wgpu`）

| キー | 動作 |
| --- | --- |
| `F` / `F11` | フルスクリーン（ボーダーレス投影）切替 |
| `D` | デバッグ HUD オーバーレイ（FPS / 人数 / テーマ / Redis 状態 / 差分転送率）表示切替 |
| `T` | `config/themes.toml` の次テーマへ設定を切替 |
| `R` | `config/default.toml`・`config/themes.toml` をホットリロード（描画設定・マスク即時反映） |
| `Esc` / `Q` / `Ctrl+C` | 安全終了 |

## 開発・テスト・ベンチマーク（CI / オフライン検証用）

実機（カメラ・ONNX・API キー）を使わずにコード品質や CPU パイプライン負荷を検証したい場合は以下を実行します。

```bash
# フォーマット・Clippy・全 45 単体テスト・rustdoc を一括検証
make verify

# 合成入力による 300 フレーム CPU パイプラインベンチマーク（p50/p95/p99 計測）
cargo run --release -p asciikai-app -- --benchmark --frames 300 --debug-overlay

# ローカル Redis の起動 / 停止
make redis-up
make redis-down
```

<details>
<summary>参考: リリースビルド CPU パイプライン実測値（300 フレーム・Apple Silicon）</summary>

`--benchmark --frames 300 --debug-overlay`（1280x720 合成入力、160x60 ASCII、4 人同時追跡＋再出現シナリオ）:

| 指標 | 実測値 | 設計目標 |
| --- | --- | --- |
| ByteTrack 追跡 (`track` avg / p95) | `0.001 ms` / `0.002 ms` | `< 1 ms` |
| 顔アライメント＋ReID (`reid` avg / p95) | `0.353 ms` / `0.508 ms` | `< 8 ms` |
| ASCII 合成＋マスク＋HUD＋差分 (`render` avg / p95) | `0.028 ms` / `0.040 ms` | `< 5 ms` |
| CPU オーバーヘッド合計 (`total` p95) | `0.759 ms`（実効 `1,766.5 fps`） | `< 33.3 ms (30fps)` |
| GPU インスタンス差分転送量 | フルバッファ比 **7.5%**（約 92.5% 削減） | 差分更新で最小化 |

※ 実 ONNX モデル推論のレイテンシは配置モデルと実行プロバイダ（CoreML / CUDA / CPU）に依存します。

</details>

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

## トラブルシューティング

- **`YOLO ONNX model not found` / `failed to load ONNX model` が出る**: `models/yolo_person.onnx`・`models/face_embedding.onnx` の配置と、`.env` の `ORT_DYLIB_PATH`（`libonnxruntime` の実パス）を確認してください。
- **カメラが開けない**: `--features camera-native` を付けてビルドし、OS のカメラ権限（macOS の場合は「システム設定 → プライバシーとセキュリティ → カメラ」でターミナルアプリを許可）を付与してください。
- **`Redis unreachable` が出る**: `make redis-up` で Docker Redis が起動しているか、`.env` の `REDIS_URL` が一致しているか確認してください。
- **`GEMINI_API_KEY not set` または HTTP 401/403 が出る**: `.env` に有効な `GEMINI_API_KEY` が設定されているか、余分な空白やダミー文字列が入っていないか確認してください。
- **`HTTP 429` / `limit: 0`（HUD に `GEN:0/1 ERR:1`）が出る**: `gemini-nano-banana-3` は Free Tier 枠が `0` のため、[Google AI Studio](https://aistudio.google.com/apikey) で API キーに紐づく Google Cloud プロジェクトの課金を有効化してください。課金有効化後に再起動すれば、未生成のまま Redis に残っていた個体も自動で再生成されます。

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
