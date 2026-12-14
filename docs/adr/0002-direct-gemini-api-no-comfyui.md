# ADR-0002: ComfyUI を使用せず Gemini API (Nano Banana 3) を直接呼び出す

- ステータス: Accepted
- 日付: 2026-12-14

## コンテキスト

新規検知した人物の顔クロップ等から、アニメ風にデフォルメされた顔＋テーマ服装の透過 PNG 立ち絵を生成する必要がある。生成モデルには話題性と品質・透過出力検証のため Google の **Nano Banana 3** (`gemini-nano-banana-3`) を採用する。

## 決定

ComfyUI を介さず、Rust (`asciikai-gen`) から `reqwest` を用いて Gemini API (`gemini-nano-banana-3`) を直接 HTTP 呼び出しする。生成された透過 PNG はそのまま Redis にキャッシュする。

## 却下した代替案と理由

- **ComfyUI + Partner Node 経由での呼び出し**: Nano Banana 3 はローカル実行モデルではなくクラウド API モデルであるため、ComfyUI Partner Node は単なるラッパーに過ぎない。ComfyUI を挟むと以下が発生する。
  - Comfy クレジットの二重課金・コスト不透明化
  - ComfyUI プロセス常駐およびワークフロー JSON 管理のオーバーヘッド
  - 検出 → クロップ → API → Redis キャッシュという単純なパイプラインの不必要な複雑化

## 影響・トレードオフ

- 透過背景（`background: transparent`）、参照画像、`thinking_level`、解像度などを Rust コードと設定ファイルで明示的に制御でき、コストも Gemini API の従量課金として可視化される。
- 透過 PNG が直接返るため背景除去の後処理も不要。
- 生成はクラウド API 呼び出しとなるため、新規個体のみに限定し、`tokio` 上で非同期実行＋生成中プレースホルダー表示を必須とする。
