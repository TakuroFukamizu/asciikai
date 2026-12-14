# ONNX モデル配置ディレクトリ

このディレクトリは Phase 1〜2 で使用する ONNX 推論モデルをローカル配置するための場所です。
モデル重みファイル（`*.onnx`, `*.ort` 等）は大容量のため `.gitignore` で除外しています。

## 想定モデル（`config/default.toml` の `[detection]` に対応）

| ファイル名（例） | 用途 | 導入フェーズ | 備考 |
| --- | --- | --- | --- |
| `yolo_person.onnx` | 人物検出（最大 1〜4 人・手前優先） | Phase 1 | YOLO 系軽量モデル（例: YOLOv8n / YOLO11n） |
| `face_embedding.onnx` | 顔ランドマーク / embedding 抽出 | Phase 2 | InsightFace 系軽量モデル（アライメント前提） |
| `osnet_light.onnx`（任意） | 軽量 body embedding（補助特徴） | Phase 2（条件付き） | 性能バジェット内でのみ有効化 |

> 注意: 毎フレーム重い ReID モデルを複数同時実行したり、高精度な 3D 骨格推定を毎フレーム実行する構成は設計方針上非推奨です（[docs/reid-design.md](../docs/reid-design.md) 参照）。
