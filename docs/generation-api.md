# 立ち絵生成 API 仕様（Nano Banana 3）

## 1. 方針

- 立ち絵生成は **新規個体と判定された初回のみ** 実行し、生成結果は Redis (`tachie_png`) にキャッシュして以降は再利用する。
- ComfyUI は使用せず（[ADR-0002](adr/0002-direct-gemini-api-no-comfyui.md)）、Rust (`asciikai-gen`) から `reqwest` で Gemini API を直接呼び出す。
- 生成処理は `tokio` 上で非同期実行し、カメラ検出・ASCII 描画ループを一切ブロックしない。

## 2. 呼び出し仕様

| 項目 | 仕様 |
| --- | --- |
| モデル | `gemini-nano-banana-3`（設定ファイルで上書き可能） |
| 通信方式 | Rust から `reqwest` で HTTP 直接リクエスト（Interactions API または `generateContent`） |
| 認証 | 環境変数 `GEMINI_API_KEY` |
| 入力画像 | 顔クロップ（必須, JPEG）＋ 全身クロップ（任意, JPEG）を参照画像として添付 |
| 出力形式 | 透過背景 PNG (`background: "transparent"`, `mime_type: "image/png"`) |
| 解像度 | `image_size: "2K"`（設定で調整可能） |
| 推論レベル | `thinking_level`: `minimal` / `medium` / `high`（設定で調整可能、展示速度優先なら `minimal` 推奨） |

### リクエスト仕様（Gemini API `v1beta` `generateContent` 実疎通確認済み）

エンドポイント: `POST https://generativelanguage.googleapis.com/v1beta/models/gemini-nano-banana-3:generateContent`  
ヘッダー: `x-goog-api-key: $GEMINI_API_KEY`

```json
{
  "contents": [
    {
      "role": "user",
      "parts": [
        {
          "text": "anime style, deformed cute face, isekai fantasy outfit, standing full body, transparent background"
        },
        {
          "inlineData": {
            "mimeType": "image/jpeg",
            "data": "<face_crop_base64>"
          }
        }
      ]
    }
  ],
  "generationConfig": {
    "responseModalities": ["IMAGE"],
    "thinkingConfig": {
      "thinkingLevel": "MINIMAL"
    },
    "imageConfig": {
      "aspectRatio": "3:4",
      "imageSize": "2K",
      "background": "TRANSPARENT"
    }
  }
}
```

> **課金要件**: `gemini-nano-banana-3` は Free Tier クォータが `limit: 0` のため、Google AI Studio で対象プロジェクトの課金を有効化した API キーが必要です。未有効時は HTTP 429 (`limit: 0`) で即時エラーログを出力します。

## 3. テーマ服装とプロンプト設計

`config/themes.toml` により服装テーマを宣言的に定義し、起動引数や設定で切り替えられるようにする。

- ベーススタイル（共通）: `anime style, deformed cute face, standing full body, clean silhouette, front-facing`
- テーマ固有部（例: `isekai-fantasy`）: `isekai fantasy outfit, adventurer cloak and ornate tunic`
- 背景制約: `transparent background`（API の `background: "transparent"` 指定と併用し、後処理の背景除去を不要にする）

## 4. 非同期生成・プレースホルダー・エラー処理

1. **重複リクエスト抑止**: 同一 `person_id` に対して生成中ジョブが既に存在する場合は新規リクエストを発行しない（インフライト管理）。
2. **プレースホルダー表示**: 生成完了までの間は、検出済みバウンディングボックスまたは人物シルエットを基にした ASCII プレースホルダー（例: ロード中パターン・波紋等）を描画し、体験の途切れを防ぐ。
3. **レート制限・リトライ**: 同時実行数上限（`max_concurrent_generations`、デフォルト 2）をセマフォで制御し、一時エラー（429/5xx）は指数バックオフで限定リトライする。
4. **キャッシュ保存**: 透過 PNG を受信したら PNG ヘッダ・アルファチャンネルを検証したうえで Redis の `tachie_png` に保存し、レンダラへ通知する。
5. **コスト安全弁**: 1セッションあたりの最大生成回数上限（オプション）を設け、誤検知ループによる意図しない大量課金を防止する。
