# 品質・設計ガードレール検証コマンド

変更完了前にリポジトリ全体の品質と設計整合性を検証します。

## 手順

1. 以下のコマンドを順に実行し、すべてパスすることを確認する。
   - `cargo fmt --all -- --check`
   - `cargo clippy --workspace --all-targets -- -D warnings`
   - `cargo test --workspace`
   - `cargo doc --workspace --no-deps`
2. 変更差分（`git diff`）を以下の観点でセルフレビューする。
   - `AGENTS.md` の禁止事項に違反していないか（ComfyUI、ブロッキング I/O、全件総当たり等）
   - `asciikai-core` / `asciikai-render` に不要な OS/ネットワーク依存が入っていないか
   - プロダクションコードに `unwrap()` / `expect()` が紛れ込んでいないか
   - シークレット（`.env`, API キー）や `.onnx` がステージされていないか
   - `docs/roadmap.md` や関連仕様書の更新漏れがないか
3. 結果を簡潔に日本語で報告する。
