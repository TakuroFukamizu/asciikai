# Architecture Decision Records (ADR)

本プロジェクトにおける主要な設計判断と「なぜ他の選択肢を却下したか」を記録します。
新しい技術選定や設計変更を行う場合は、連番で ADR を追加してください（`.claude/commands/adr.md` も利用可能）。

## ADR 一覧

| ID | タイトル | ステータス | 作成日 |
| --- | --- | --- | --- |
| [0001](0001-rust-core-architecture.md) | コア処理を Rust 中心のワークスペースで実装する | Accepted | 2026-12-14 |
| [0002](0002-direct-gemini-api-no-comfyui.md) | ComfyUI を使用せず Gemini API (Nano Banana 3) を直接呼び出す | Accepted | 2026-12-14 |
| [0003](0003-hybrid-reid-strategy.md) | 短期 ByteTrack ＋ 長期 Redis 複合特徴によるハイブリッド個体識別 | Accepted | 2026-12-14 |
| [0004](0004-2d-pose-lbs-motion-sync.md) | YOLO11n-pose 単一パス推論 ＋ 純粋 Rust 2D ソフトスキニングによる頭・手足モーション同期 | Accepted | 2026-12-14 |

## テンプレート

```markdown
# ADR-NNNN: タイトル

- ステータス: Proposed / Accepted / Superseded
- 日付: YYYY-MM-DD

## コンテキスト
解決したい課題・制約。

## 決定
採用した方針。

## 却下した代替案と理由
比較した選択肢と却下理由。

## 影響・トレードオフ
この決定によって生じるメリット・制約・今後の注意点。
```
