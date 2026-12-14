# 指定フェーズの実装開始コマンド

引数で指定されたフェーズ（例: `Phase 1`, `Phase 2`）の実装に着手するための準備と計画を行います。

## 手順

1. `AGENTS.md`, `docs/roadmap.md`, `docs/architecture.md` を読み、指定フェーズのスコープと完了条件（DoD）を確認する。
2. 関連する詳細仕様書と ADR を読み込む。
   - Phase 1: `docs/architecture.md`, `docs/reid-design.md`, `docs/adr/0001-rust-core-architecture.md`
   - Phase 2: `docs/reid-design.md`, `docs/adr/0003-hybrid-reid-strategy.md`
   - Phase 3: `docs/generation-api.md`, `docs/adr/0002-direct-gemini-api-no-comfyui.md`
   - Phase 4: `docs/ascii-renderer.md`
   - Phase 5: 全仕様書
3. 既存コード（`crates/asciikai-core` および対象クレート）と `config/default.toml` を確認する。
4. 実装を「テスト先行・小さな単位」に分解した実行計画をユーザーへ日本語で提示し、確認後に着手する。
