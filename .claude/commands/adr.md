# 新規 ADR 作成コマンド

重要な技術選定・設計方針変更を `docs/adr/` に記録します。

## 手順

1. `docs/adr/README.md` を確認し、次の連番（`NNNN`）を採番する。
2. `docs/adr/NNNN-<kebab-case-slug>.md` をテンプレートに沿って日本語で作成する。
   - コンテキスト
   - 決定
   - 却下した代替案と理由
   - 影響・トレードオフ
3. `docs/adr/README.md` の ADR 一覧テーブルへ新しい行を追加する。
4. 必要に応じて `docs/design-spec.md` や `AGENTS.md` の参照リンクも更新する。
