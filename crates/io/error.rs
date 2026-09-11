use std::path::PathBuf;

use crate::PixelFormat;

/// Errors returned by MotionForge media input and cache operations.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("media decoder failed: {0}")]
    Decode(String),
    #[error("filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("the installed media backend does not provide an encoder for {codec}")]
    EncoderUnavailable { codec: String },
    #[error("frame writer supports RGBA8 input; received {actual:?}")]
    UnsupportedWriterPixelFormat { actual: PixelFormat },
    #[error(
        "frame dimensions changed from {expected_width}x{expected_height} to {actual_width}x{actual_height}"
    )]
    OutputFrameDimensionsChanged {
        expected_width: u32,
        expected_height: u32,
        actual_width: u32,
        actual_height: u32,
    },
    #[error("FFmpeg writer failed: {0}")]
    WriterFailed(String),
    #[error(
        "raw-frame cache dimensions changed from {expected_width}x{expected_height} to {actual_width}x{actual_height}"
    )]
    FrameDimensionsChanged {
        expected_width: u32,
        expected_height: u32,
        actual_width: u32,
        actual_height: u32,
    },
    #[error("raw-frame cache pixel format changed from {expected:?} to {actual:?}")]
    FramePixelFormatChanged {
        expected: PixelFormat,
        actual: PixelFormat,
    },
    #[error("raw-frame cache uses {actual:?}, but {expected:?} was requested")]
    CachePixelFormatMismatch {
        expected: PixelFormat,
        actual: PixelFormat,
    },
    #[error("raw-frame cache at {path} has an invalid header")]
    InvalidCacheHeader { path: PathBuf },
    #[error("raw-frame cache at {path} has an unsupported format")]
    UnsupportedCacheFormat { path: PathBuf },
}

/// A crate-local result whose error never exposes a decoder implementation type.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) fn decode_error(error: impl std::fmt::Display) -> Error {
    Error::Decode(error.to_string())
}
