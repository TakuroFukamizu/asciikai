//! 共通エラー定義。

use std::fmt;

/// ワークスペース共通の `Result` エイリアス。
pub type Result<T> = std::result::Result<T, CoreError>;

/// `asciikai` の各サブシステム間で伝播される共通エラー型。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreError {
    /// 設定値または入力パラメータが不正。
    InvalidInput(String),
    /// 画像・フレームのバッファサイズや形式が不正。
    InvalidImage(String),
    /// 推論・ビジョン処理での失敗。
    Vision(String),
    /// Redis 等の状態ストア操作での失敗。
    Store(String),
    /// Nano Banana 3 (Gemini API) 呼び出しでの失敗。
    Generation(String),
    /// ASCII レンダリング・表示処理での失敗。
    Render(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::InvalidImage(msg) => write!(f, "invalid image: {msg}"),
            Self::Vision(msg) => write!(f, "vision error: {msg}"),
            Self::Store(msg) => write!(f, "store error: {msg}"),
            Self::Generation(msg) => write!(f, "generation error: {msg}"),
            Self::Render(msg) => write!(f, "render error: {msg}"),
        }
    }
}

impl std::error::Error for CoreError {}
