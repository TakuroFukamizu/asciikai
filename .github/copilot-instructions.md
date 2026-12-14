# GitHub Copilot Instructions

本プロジェクト `asciikai` の共通規約は `AGENTS.md` を正本とします。コード提案・レビュー時は以下を遵守してください。

- **言語・構成**: Rust Cargo Workspace（`asciikai-core`, `asciikai-vision`, `asciikai-store`, `asciikai-gen`, `asciikai-render`, `asciikai-app`）。
- **禁止事項**: ComfyUI の導入、ランタイムへの Python 常駐プロセス追加、メインループ内での同期 HTTP 通信、色ヒストグラム単独／顔 embedding 単独 ReID、Redis 全件総当たり比較。
- **純粋性**: `asciikai-core` と `asciikai-render` は Wasm 互換・外部 I/O ゼロを維持する。
- **エラー処理**: プロダクションコードで `unwrap()` / `expect()` を使わず `Result` を返す。
- **検証**: 変更後は `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` をすべて通す。
- **言語**: コメント（補足説明が必要な箇所）・ドキュメント・PR 説明は日本語で記述する。
