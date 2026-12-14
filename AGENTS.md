# AGENTS.md — asciikai AI エージェント開発ガイド（正本）

このファイルは、本リポジトリで作業するすべての AI コーディングエージェント（Claude Code, Antigravity, Codex, Cursor, GitHub Copilot 等）が最初に読むべき共通ガイドです。

## 1. プロジェクト概要

`asciikai` は、カメラ映像からリアルタイムで人物（1〜4人・手前優先）を検出・追跡・個体識別し、新規個体に対してのみ **Nano Banana 3（Gemini API: `gemini-nano-banana-3`）** でアニメ風デフォルメ顔＋テーマ服装の透過立ち絵を生成し、**Live-ASCII スタイル** で画面に描画するメディアアート作品です。

- **実装言語**: Rust（Cargo Workspace 構成）
- **生成 API**: Gemini API (`gemini-nano-banana-3`) を Rust (`reqwest`) から直接呼び出し
- **状態・キャッシュ**: Redis（個体特徴＋透過立ち絵 PNG）
- **仕様の正本**: [docs/design-spec.md](docs/design-spec.md)
- **実装計画**: [docs/roadmap.md](docs/roadmap.md)
- **意思決定ログ**: [docs/adr/README.md](docs/adr/README.md)

## 2. ワークスペース構成

| クレート | 責務 | Wasm互換 |
| --- | --- | --- |
| `crates/asciikai-core` | 共通ドメイン型・設定・エラー・trait 境界 | 必須維持 |
| `crates/asciikai-vision` | カメラ取得・YOLO 検出・ByteTrack・顔アライメント・特徴抽出 | 部分 |
| `crates/asciikai-store` | Redis 状態管理・位置フィルタ絞り込み・立ち絵キャッシュ・InMemory モック | テスト層のみ |
| `crates/asciikai-gen` | Nano Banana 3 直接呼び出し・テーマプロンプト・非同期生成制御 | 境界分離 |
| `crates/asciikai-render` | 透過 PNG→ASCII 変換・手前優先合成・タイトル回避マスク・差分抽出 | 必須維持 |
| `crates/asciikai-app` | CLI / バイナリ統合・`tokio` 配線・`winit`/`wgpu` ネイティブ表示 | 別フロント |

## 3. よく使うコマンド

```bash
# フォーマット・Lint・テスト一括検証（完了前に必須実行）
make verify

# 個別実行
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps

# ローカル Redis の起動・停止（Phase 2 以降）
make redis-up
make redis-down
```

## 4. 絶対に守るべき設計ガードレール

1. **ComfyUI を導入しない（ADR-0002）**: Nano Banana 3 はクラウド API であり、`asciikai-gen` から HTTP 直接呼び出しする。
2. **Rust 中心を維持する（ADR-0001）**: ランタイム処理系に Python 常駐プロセスを持ち込まない。
3. **ReID の却下案を復活させない（ADR-0003）**:
   - 服装の色ヒストグラム単独での識別は禁止。
   - 顔 embedding 単独での識別は禁止。
   - 毎フレーム重い ReID モデル複数同時実行・全履歴総当たり・毎フレーム 3D 骨格推定は禁止。
4. **リアルタイムループをブロックしない**: Nano Banana 3 の API 呼び出しや重い I/O は必ず `tokio` 非同期タスクへ逃がし、生成中はプレースホルダーを表示する。
5. **新規個体のみ生成**: 既存個体は必ず Redis キャッシュ（`tachie_png`）を再利用し、同一 `person_id` への多重リクエストを抑止する。
6. **手前優先（1〜4人）とタイトル回避を壊さない**: 人物は bbox 面積の大きい順（最大 4 人）を優先し、タイトル矩形マスク領域には ASCII 文字を描画しない。
7. **純粋クレートの汚染禁止**: `asciikai-core` と `asciikai-render` に OS 固有・ネットワーク・カメラ依存を入れない（オフラインテスト容易性と Wasm 互換性を維持）。
8. **機密情報・大容量バイナリの保護**: `GEMINI_API_KEY`, `.env`, `.onnx` モデル重み, 生のカメラ画像・顔写真をコミットしない。

## 5. コーディング・テスト規約

- 日本語でドキュメント・コメント・コミット説明・PR 説明を記述する（コード識別子は明瞭な英語）。
- 新しいロジック・バグ修正には必ず単体テストを追加する（外部環境なしでも `cargo test --workspace` が通るように trait / モックを活用する）。
- `unwrap()` / `expect()` はテストコード以外では原則使わず、`Result` で呼び出し元へ伝播する。
- 設定可能であるべき値（しきい値・解像度・テーマ・タイトルマスク・TTL 等）はハードコードせず `config/default.toml` / `config/themes.toml` および `asciikai-core::config` に集約する。

## 6. 変更完了時のチェックリスト

作業を完了として報告する前に、以下をすべて確認すること:

- [ ] `cargo fmt --all -- --check` がパスする
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` が警告ゼロでパスする
- [ ] `cargo test --workspace` がすべてパスする
- [ ] 設計・設定・フェーズ進捗に変更がある場合、`docs/` と `config/` を同期更新した
- [ ] 重要な技術方針の追加・変更がある場合、`docs/adr/` に ADR を追加した
