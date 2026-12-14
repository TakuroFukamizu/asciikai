---
paths:
  - "docs/**/*.md"
  - "config/**/*.toml"
---

# ドキュメント・ADR 同期ルール

1. **設計変更時は必ず正本を更新する**:
   - アーキテクチャ・クレート責務変更 → `docs/architecture.md` と `AGENTS.md`
   - ReID ロジックや Redis スキーマ変更 → `docs/reid-design.md`
   - Gemini API 仕様やテーマ形式変更 → `docs/generation-api.md` と `config/themes.toml`
   - ASCII 変換・マスク仕様変更 → `docs/ascii-renderer.md`
   - フェーズのタスク完了 → `docs/roadmap.md` のチェックボックスを更新
2. **ADR を書く基準**:
   - 採用クレートの大きな変更、外部サービス・モデルの変更、設計書の却下案を見直す場合は必ず `docs/adr/NNNN-*.md` を追加し、`docs/adr/README.md` の一覧を更新する。
3. **原本アーカイブは編集しない**:
   - `docs/reference/Live-ASCII_メディアアート_設計書.html` は起案時の原本アーカイブとして変更せず保持する。
