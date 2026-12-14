# Phase 4 実装結果レポート: ASCII レンダラ ＋ タイトル回避 ＋ 複数人合成 ＋ 表示バックエンド

- **対象フェーズ**: Phase 4（[docs/roadmap.md](../roadmap.md)）
- **作成日**: 2026-12-14
- **対象クレート**: `asciikai-render`, `asciikai-app`

---

## 1. 実装サマリー

設計書 6 章および [docs/ascii-renderer.md](../ascii-renderer.md) に基づき、純粋 Rust 製の Live-ASCII レンダラを強化し、`winit` + `wgpu` によるネイティブ描画ウィンドウ（フルスクリーン投影・差分 GPU インスタンス転送対応）および TrueColor ANSI ターミナル表示・ヘッドレス表示を実装しました。

### 主な変更・追加ファイル

| パス | 実装内容 |
| --- | --- |
| `crates/asciikai-render/src/glyphs.rs` | 外部フォント不要・Wasm 互換の内蔵 8x8 ビットマップ ASCII フォント（`0x20..=0x7E` 全 95 文字）および 128x48 R8 グリフアトラス生成（`build_glyph_atlas_r8`, `glyph_index`）を実装 |
| `crates/asciikai-render/src/lib.rs` | 等幅セル縦横比補正（`cell_aspect_ratio`）、3 カラーモード（`Rgb` / `Monochrome` / `ThemeTint`）、生成中スキャンライン付きシルエットプレースホルダー、複数イベントタイトル矩形マスク回避、ダブルバッファ差分抽出（`AsciiDiffTracker`）、連続変更区間結合（`coalesce_dirty_ranges`）、24-bit ANSI フォーマッタ（`format_ansi_frame`）を実装 |
| `crates/asciikai-app/src/display.rs` | `winit` 0.30 + `wgpu` 24 ネイティブウィンドウ（WGSL インスタンス描画シェーダ、内蔵 8x8 グリフアトラス `R8Unorm` テクスチャ、`CellInstanceBuffer` による変更区間のみの `queue.write_buffer` 差分転送、`F`/`F11` フルスクリーン切替、`Esc`/`Q` 終了）、`present_terminal_frame` を実装 |
| `crates/asciikai-app/src/main.rs` | `LivePipeline` 構造体へ整理し、`--display wgpu|terminal|headless`・`--fullscreen` CLI オプションを追加 |

---

## 2. 設計ガードレール・Wasm 互換性の確認

- **純粋クレートの維持**: `cargo tree -p asciikai-render` で確認した結果、`asciikai-render` の依存は `asciikai-core` → `serde` のみであり、OS・GPU・ネットワーク依存は一切混入していません。
- **タイトル回避の不変性**: 複数タイトル矩形マスクに対して、本立ち絵・生成中プレースホルダーのいずれでもマスク領域内の全セルが `AsciiCell::BLANK` のまま維持されることを自動テストで毎フレーム検証しました。
- **手前優先合成＋透過保護**: バウンディングボックス面積の小さい奥の人物から手前へ描画し、アルファしきい値未満の透過ピクセルは下層を上書きしない仕様を維持しています。
- **差分転送最適化**: 変更されたセルを連続する `DirtyRange` に結合して `queue.write_buffer` へ部分転送する方式により、30 フレーム平均で **GPU バッファ全体の 9.2%**（約 90.8% 帯域削減）の転送量に抑えました。

---

## 3. 検証結果

### 品質ゲート（`make verify`）

- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --workspace --all-targets -- -D warnings`: **PASS**（警告ゼロ）
- `cargo test --workspace`: **PASS**（全 43 テスト成功）
  - `asciikai-render`: 7 passed（グリフアトラス生成、複数タイトルマスク回避［立ち絵＆プレースホルダー］、手前優先合成、透過保護、3 カラーモード＋アスペクト比補正、連続差分結合、160x60・4 人描画レイテンシ検証）
  - `asciikai-app`: 4 passed（GPU 差分バイトオフセット計算、WGSL シェーダエントリ検証、35 フレーム連続タイトルマスク不変＋差分帯域削減テスト 等）
- `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`: **PASS**

### 実行確認（`cargo run -p asciikai-app`、160x60 グリッド・4 人・30 フレーム）

- `avg_render_ms`: **0.412 ms**（目標バジェット `< 5 ms` を大幅にクリア）
- `diff_upload`: 26,504 cells（フルバッファ比 **9.2%**）

---

## 4. 完了条件（DoD）チェック

- [x] 1〜4 人の透過立ち絵が手前優先で重なり合いながら Live-ASCII 描画される
- [x] タイトル領域に ASCII 文字が一切侵入しないことが自動テストで確認できる
- [x] 30fps 以上（レンダリング単体 0.412ms）で滑らかに描画更新される

## 5. 次フェーズ（Phase 5）への引き継ぎ事項

- `.env` 自動読み込み（`dotenvy`）、ステージ別レイテンシ統計（p50/p95/p99）、展示向けデバッグオーバーレイ、実行時テーマ切替・設定ホットリロード、Ctrl+C 安全終了、エラー自動復帰を統合する。
- リリースビルドでの連続稼働ベンチマーク（300 フレーム以上）を実施し、実測値と展示運用ガイドを最終化する。
