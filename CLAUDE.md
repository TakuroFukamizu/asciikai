# CLAUDE.md

本リポジトリにおける開発規約・アーキテクチャ・禁止事項の正本は [AGENTS.md](AGENTS.md) に集約しています。作業開始前に必ず `AGENTS.md` を参照してください。

## 参照すべき追加コンテキスト

- 設計書（要件・技術スタック）: [docs/design-spec.md](docs/design-spec.md)
- 実装ロードマップ・完了条件: [docs/roadmap.md](docs/roadmap.md)
- AI 駆動開発運用ガイド: [docs/ai-development.md](docs/ai-development.md)
- 領域別ルール: `.claude/rules/` 配下の全ファイル
  - [rust-architecture.md](.claude/rules/rust-architecture.md)
  - [realtime-performance.md](.claude/rules/realtime-performance.md)
  - [docs-and-adr.md](.claude/rules/docs-and-adr.md)
- カスタムコマンド: `.claude/commands/`
  - `/start-phase`: 指定フェーズの実装開始準備と計画立案
  - `/verify`: フォーマット・Clippy・テスト・設計ガードレール検証
  - `/adr`: 新規 ADR の起票

## 応答・ドキュメント言語

ユーザーとの対話、ドキュメント、設計メモ、コミットメッセージ本文は特別な指定がない限り **日本語** で記述してください。
