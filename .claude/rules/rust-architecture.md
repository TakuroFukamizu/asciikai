---
paths:
  - "crates/**/*.rs"
  - "Cargo.toml"
---

# Rust アーキテクチャ規約

1. **クレート依存の方向を守る**:
   - `asciikai-core` は他のワークスペースクレートに依存しない。
   - `asciikai-vision`, `asciikai-store`, `asciikai-gen`, `asciikai-render` は `asciikai-core` のみに依存し、相互に直接依存しない。
   - すべての結合・配線は `asciikai-app` で行う。
2. **Wasm 互換性の維持**:
   - `asciikai-core` と `asciikai-render` には OS 固有 API・ファイル I/O・ソケット・カメラ依存を持ち込まない。
3. **エラー処理**:
   - ライブラリクレートは構造化されたエラー型（`CoreError` 等）を返し、プロダクションコードでは `unwrap()` / `expect()` / `panic!()` を使わない。
4. **設定の外部化**:
   - しきい値・人数上限・解像度・テーマ・タイトルマスクは `asciikai-core::config` に定義し、マジックナンバーを散在させない。
5. **テスト容易性**:
   - I/O を伴う処理（カメラ・ONNX・Redis・Gemini API）は `asciikai-core::traits` の trait 越しに抽象化し、モックでオフライン単体テストを書ける状態を維持する。
