# asciikai — Live-ASCII メディアアート作品

カメラ映像をリアルタイムで解析し、検知した人物を個体として追跡・識別。新規個体に対してはアニメ風にデフォルメした顔とテーマに沿った服装の立ち絵を **Nano Banana 3（Gemini API）** で生成し、**Live-ASCII スタイル** で画面に描画するインタラクティブ・メディアアート作品です。

コア処理は **Rust** 中心で構築し、リアルタイム性・省レイテンシ・将来的な Wasm 展開を見据えたアーキテクチャを採用しています。

## 主な特徴

- **リアルタイム人物検知・追跡（1〜4人・手前優先）**: バウンディングボックス面積の大きい順に最大4人を検出し、短期は ByteTrack 相当で連続追跡。
- **軽量・高精度なハイブリッド個体識別（ReID）**: 顔 embedding のマルチフレーム平均＋アライメント＋位置・速度フィルタ＋体型情報＋軽量外観特徴を組み合わせ、Redis で永続化・再識別。
- **Nano Banana 3 直接呼び出しによる透過立ち絵生成**: ComfyUI を挟まず Rust から Gemini API (`gemini-nano-banana-3`) を直接呼び出し、新規個体のみ非同期で透過 PNG を生成して Redis にキャッシュ。
- **Live-ASCII 描画 & タイトル回避**: 透過立ち絵を輝度・色に基づき ASCII 文字へ変換し、手前優先でレイヤー合成。イベントタイトル矩形マスク領域を自動回避し、差分更新でリアルタイム性を維持。
- **テーマ服装の切り替え**: 設定ファイル（`config/themes.toml`）や起動引数で「異世界ファンタジー風」などの服装テーマを切り替え可能。

## システム構成

```mermaid
flowchart TD
    Cam["カメラ映像"] --> Frame["asciikai-vision<br/>フレーム取得・前処理"]
    Frame --> Detect["asciikai-vision<br/>YOLO人物検出・手前優先(1〜4人)"]
    Detect --> Track["asciikai-vision<br/>ByteTrack短期追跡"]
    Track --> ReID["asciikai-vision / asciikai-store<br/>顔+外観特徴抽出・ReID"]
    ReID <--> Redis[("Redis<br/>個体特徴・立ち絵キャッシュ")]
    ReID -->|既存個体| Compose
    ReID -->|新規個体・非同期| Gen["asciikai-gen<br/>Gemini API (Nano Banana 3)"]
    Gen -->|透過PNG| Redis
    Gen -->|生成中はプレースホルダー| Compose["asciikai-render<br/>ASCII変換・手前優先合成・タイトル回避"]
    Compose --> Display["asciikai-app<br/>表示 (winit/wgpu / 投影 / Wasm)"]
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
│   ├── asciikai-core/         # 共通ドメイン型・設定・trait境界（依存ゼロ・Wasm互換）
│   ├── asciikai-vision/       # カメラ・YOLO検出・ByteTrack・顔アライメント・特徴抽出
│   ├── asciikai-store/        # Redis状態管理・位置フィルタ絞り込み・立ち絵キャッシュ
│   ├── asciikai-gen/          # Nano Banana 3 直接呼び出し・プロンプト構築・非同期生成
│   ├── asciikai-render/       # ASCII変換・手前優先合成・タイトル回避マスク・差分更新
│   └── asciikai-app/          # CLI / 実行バイナリ・パイプライン統合・ネイティブ表示
├── docs/                      # 設計書・アーキテクチャ・ADR・ロードマップ・AI開発運用
├── models/                    # ONNXモデル配置ディレクトリ（重みファイルはGit管理外）
├── docker-compose.yml         # ローカル開発用 Redis
└── Makefile                   # よく使う開発コマンド集
```

## クイックスタート

### 前提条件

- Rust ツールチェイン（Edition 2024 対応: `rustc >= 1.85`）
- Docker / Docker Compose（ローカル Redis 起動用、Phase 2 以降）
- Gemini API キー（立ち絵生成用、Phase 3 以降）

### セットアップと検証

```bash
# 環境変数テンプレートをコピー
cp .env.example .env

# ワークスペース全体のビルド・テスト・Lint を実行
make verify

# ローカル Redis の起動（Phase 2 以降）
make redis-up

# アプリの起動確認（Phase 0 スキャフォールド）
cargo run -p asciikai-app
```

## ドキュメント索引

| ドキュメント | 内容 |
| --- | --- |
| [設計書（統合Markdown版）](docs/design-spec.md) | 原本設計書の全要件・方針を整理した正本 |
| [原本設計書（HTML）](docs/reference/Live-ASCII_メディアアート_設計書.html) | プロジェクト起案時のオリジナル設計書 |
| [システムアーキテクチャ](docs/architecture.md) | クレート責務・非同期構成・Wasm展開方針 |
| [個体識別（ReID）設計](docs/reid-design.md) | 短期追跡＋長期複合特徴・7手法・Redisスキーマ |
| [立ち絵生成 API 仕様](docs/generation-api.md) | Nano Banana 3 直接呼び出し・テーマ設計・キャッシュ |
| [ASCII 描画仕様](docs/ascii-renderer.md) | 文字マッピング・手前優先合成・タイトル回避・差分更新 |
| [実装ロードマップ](docs/roadmap.md) | Phase 0〜5 のマイルストーンと完了条件（DoD） |
| [AI駆動開発ガイド](docs/ai-development.md) | AIエージェントと協働するためのルール・ワークフロー |
| [ADR 一覧](docs/adr/README.md) | 主要な技術選定とその理由の記録 |

## 実装ロードマップ（概要）

- **Phase 0（完了）**: ドキュメント整備、Cargo Workspace・trait境界・テスト土台、AI駆動開発基盤、CI 構築
- **Phase 1**: カメラ取得 ＋ YOLO 検出 ＋ ByteTrack プロトタイプ
- **Phase 2**: 顔アライメント ＋ embedding 平均化 ＋ Redis 連携 ＋ 再識別ロジック
- **Phase 3**: Nano Banana 3 直接呼び出しと透過 PNG 取得・キャッシュ・プレースホルダー表示
- **Phase 4**: ASCII レンダラ ＋ タイトル回避 ＋ 複数人合成 ＋ ネイティブ表示（`winit`/`wgpu`）
- **Phase 5**: 全体統合・テーマ切替・パフォーマンス最適化・展示向けチューニング

詳細は [docs/roadmap.md](docs/roadmap.md) を参照してください。
