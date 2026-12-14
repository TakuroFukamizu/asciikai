# ONNX モデル配置ディレクトリ

このディレクトリに人物検出（YOLO）および顔 embedding 抽出（InsightFace）の ONNX モデルを配置します。
モデル重みファイル（`*.onnx`, `*.ort` 等）は大容量のため `.gitignore` で除外しています。

## 必須・任意モデル一覧（`config/default.toml` の `[detection]` に対応）

| ファイル名 | 必須/任意 | 入力仕様 | 想定モデル例 |
| --- | --- | --- | --- |
| `yolo_person.onnx` | **必須** | NCHW `[1, 3, 640, 640]` RGB `0..1`、出力 `[1, 56, 8400]`（Pose: 推奨）または `[1, 84, 8400]`（検出のみ） | **Ultralytics YOLO11n-pose（頭・手足同期対応・推奨）** または YOLO11n |
| `face_embedding.onnx` | **必須** | NCHW `[1, 3, 112, 112]` RGB `(x - 127.5) / 128.0`、出力 512 次元 embedding | InsightFace `w600k_mbf.onnx`（軽量）または `w600k_r50.onnx`（高精度） |
| `osnet_light.onnx` | 任意 | NCHW `[1, 3, 256, 128]` RGB ImageNet 正規化 | OSNet 軽量版（`config/default.toml` の `body_model_path` 指定時のみ有効） |

## モデル準備手順の例

### 1. ONNX Runtime 共有ライブラリの導入

本プロジェクトは `ort` の `load-dynamic` 構成を使用しています。

```bash
# macOS (Homebrew)
brew install onnxruntime
# .env に設定: ORT_DYLIB_PATH=/opt/homebrew/lib/libonnxruntime.dylib
```

### 2. `models/yolo_person.onnx` の用意（YOLO11n-pose 推奨）

一時的な Python 環境（例: `uv` / `pip`）で Ultralytics 公式重みを ONNX エクスポートして配置します（ランタイム実行時に Python は不要です）。  
**`yolo11n-pose.pt`** を使うと、1 回の推論で人物検出と同時に 17 関節（頭・肩・腕・脚）を取得でき、立ち絵のリアルタイム動き同期が自動で有効になります（通常の `yolo11n.pt` も引き続き利用可能）。

```bash
uvx --from ultralytics yolo export model=yolo11n-pose.pt format=onnx imgsz=640
mv yolo11n-pose.onnx models/yolo_person.onnx
```

### 3. `models/face_embedding.onnx` の用意（InsightFace 公式 Releases）

InsightFace 公式 GitHub Releases (`v0.7`) からモデルパックをダウンロードし、顔 embedding モデル（ONNX）だけを取り出して `models/face_embedding.onnx` として配置します。

**軽量版（まずは推奨・約 15MB: `buffalo_sc` / `w600k_mbf.onnx`）**:

```bash
curl -L -o /tmp/buffalo_sc.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip
unzip -p /tmp/buffalo_sc.zip w600k_mbf.onnx > models/face_embedding.onnx
rm -f /tmp/buffalo_sc.zip
```

**高精度版（約 289MB: `buffalo_l` / `w600k_r50.onnx`）**:

```bash
curl -L -o /tmp/buffalo_l.zip https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip
unzip -p /tmp/buffalo_l.zip w600k_r50.onnx > models/face_embedding.onnx
rm -f /tmp/buffalo_l.zip
```

> ※ InsightFace の事前学習済みモデルは公式リポジトリ（`deepinsight/insightface`）のライセンス条件（非商用研究用途等）を確認のうえご利用ください。

> 注意: 毎フレーム重い ReID モデルを複数同時実行したり、高精度な 3D 骨格推定を毎フレーム実行する構成は設計方針上非推奨です（[docs/reid-design.md](../docs/reid-design.md) 参照）。
