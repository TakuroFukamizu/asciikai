# システムアーキテクチャ

## 1. 設計原則

1. **コア処理は Rust 一貫構成**: カメラ取得・推論・追跡・特徴統合・ASCII レンダリングを単一の Rust ワークスペースで完結させる。
2. **リアルタイムループと外部 I/O の完全分離**: 検出・描画ループをブロックさせないため、Nano Banana 3 API 呼び出しと Redis 永続化は `tokio` の非同期タスクとして分離する。
3. **純粋ロジックと I/O 境界の分離（Wasm・テスト容易性）**: ドメイン型・ReID スコアリング・ASCII 合成は OS 依存のない純粋 Rust クレートに閉じ込め、オフライン単体テストと将来の Wasm 展開を可能にする。
4. **過剰な抽象化を避け、trait 境界のみを明確にする**: モック差し替え（オフライン AI 開発・CI 検証）と実装切替（ネイティブ vs Wasm、実 Redis vs InMemory）のために必要な trait のみを `asciikai-core` に定義する。

## 2. クレート構成と責務

```mermaid
flowchart BT
    core["asciikai-core<br/>型・設定・エラー・Trait境界<br/>(純粋Rust / Wasm互換)"]
    vision["asciikai-vision<br/>カメラ・YOLO・ByteTrack・ReID特徴"]
    store["asciikai-store<br/>Redis状態管理・候補絞り込み・キャッシュ"]
    gen["asciikai-gen<br/>Nano Banana 3 直接呼び出し・テーマ管理"]
    render["asciikai-render<br/>ASCII変換・手前優先合成・タイトル回避<br/>(純粋Rust / Wasm互換)"]
    app["asciikai-app<br/>バイナリ・tokio統合・winit/wgpu表示"]

    vision --> core
    store --> core
    gen --> core
    render --> core
    app --> core
    app --> vision
    app --> store
    app --> gen
    app --> render
```

| クレート | 主責務 | 主な想定依存（各Phaseで導入） | Wasm互換 |
| --- | --- | --- | --- |
| `asciikai-core` | 共通ドメイン型・設定・エラー・trait 定義 | 最小限（`std` / 将来 `serde`） | Yes |
| `asciikai-vision` | カメラ入力、YOLO/Face ONNX 推論、ByteTrack、顔アライメント、特徴平均化 | `nokhwa`, `ort`, `image`, `opencv`(任意) | 部分（追跡・特徴計算は可） |
| `asciikai-store` | Redis 接続プール、位置フィルタ候補取得、立ち絵 PNG キャッシュ | `redis`, `deadpool-redis` | No（テスト用 InMemory は可） |
| `asciikai-gen` | Gemini API (`gemini-nano-banana-3`) 直接呼び出し、テーマプロンプト生成、重複抑止 | `reqwest`, `tokio`, `base64`, `serde_json` | 境界分離可 |
| `asciikai-render` | 透過 PNG → ASCII マッピング、手前優先レイヤー合成、タイトル領域回避、差分算出 | 最小限（純粋計算） | Yes |
| `asciikai-app` | 設定読込、CLI 引数処理、`tokio` タスク配線、`winit`/`wgpu` 描画ループ | `tokio`, `clap`, `toml`, `winit`, `wgpu`, `tracing` | 別フロントエンドで展開 |

## 3. 並行処理・非同期データフロー

```mermaid
sequenceDiagram
    participant Cam as カメラ / Visionループ (30fps)
    participant Track as ByteTrack + 特徴平均化
    participant Redis as Redis Store
    participant Gen as Nano Banana 3 Worker (非同期)
    participant Render as ASCII Renderer + 表示

    loop 毎フレーム
        Cam->>Track: フレーム取得 → YOLO検出(上位1〜4人)
        Track->>Track: ByteTrack更新 & 安定フレーム判定
        alt 既知トラック（短期継続）
            Track->>Render: Track + 既存PersonId
        else 新規トラック（再出現 or 初回）
            Track->>Redis: 近傍候補の検索（位置・速度フィルタ）
            alt 複合特徴スコア >= しきい値
                Redis-->>Track: 既存 PersonId + キャッシュ済み tachie_png
                Track->>Render: 既存立ち絵を描画
            else 新規個体
                Track->>Redis: 新規 PersonId 登録
                Track-->>Gen: 非同期ジョブ投入 (face_crop + optional body_crop)
                Track->>Render: 生成中プレースホルダー（シルエット等）を描画
            end
        end
    end

    Gen->>Redis: 透過PNG保存 (tachie_png)
    Gen-->>Render: 立ち絵準備完了通知 → 次フレームから本立ち絵へ切替
```

## 4. レイテンシ・性能バジェット（目標値）

展示現場でリアルタイム体験を維持するため、以下のバジェットを目安とする。

| 処理 | 実行頻度 | 目標時間 | 備考 |
| --- | --- | --- | --- |
| カメラ取得 ＋ 前処理 | 毎フレーム (30fps) | < 5ms | ゼロコピー/再利用バッファ優先 |
| YOLO 人物検出 (ONNX) | 毎フレームまたは間引き | < 12ms | `ort` + CoreML / CUDA / CPU 最適化 |
| ByteTrack 更新 | 毎フレーム | < 1ms | 検出最大4人のため極小コスト |
| 顔アライメント ＋ embedding | 安定フレームのみ（間引き） | < 8ms | 毎フレーム実行しない |
| Redis 候補検索・更新 | 再出現時 / 定期更新時 | < 3ms | 近傍候補のみ取得、総当たり禁止 |
| ASCII 変換 ＋ 合成 ＋ 差分描画 | 毎フレーム | < 5ms | 差分更新で描画負荷を抑制 |
| Nano Banana 3 立ち絵生成 | 新規個体初回のみ（非同期） | 数秒（非ブロッキング） | 描画ループを絶対に止めない |

## 5. 設定とテーマ管理

- **基本設定**: `config/default.toml`（環境変数または CLI 引数で上書き可能）
- **服装テーマ**: `config/themes.toml` に複数テーマを定義し、起動引数 `--theme <name>` または設定ファイルで切り替え可能とする。
- **シークレット管理**: `GEMINI_API_KEY` 等の機密値は `.env` / 環境変数でのみ受け取り、設定ファイルや Git には含めない。
