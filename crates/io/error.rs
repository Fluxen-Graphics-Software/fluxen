use std::path::PathBuf;

use crate::PixelFormat;
use motionforge_core::BufferError;

/// Errors returned by MotionForge media input and cache operations.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("media decoder failed: {0}")]
    Decode(String),
    #[error("filesystem error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    #[error("frame processing was cancelled")]
    Cancelled,
    #[error("the installed media backend does not provide an encoder for {codec}")]
    EncoderUnavailable { codec: String },
    #[error("frame writer supports RGBA8 input; received {actual:?}")]
    UnsupportedWriterPixelFormat { actual: PixelFormat },
    #[error("media decoding does not produce scalar graph format {actual:?}")]
    UnsupportedDecoderPixelFormat { actual: PixelFormat },
    #[error("frame dimensions must be non-zero, received {width}x{height}")]
    InvalidFrameDimensions { width: u32, height: u32 },
    #[error("frame timestamp must be finite")]
    InvalidFrameTimestamp,
    #[error("decoded frame has no presentation timestamp")]
    MissingFrameTimestamp,
    #[error("frame contains {actual} bytes, expected {expected}")]
    FramePixelDataLength { expected: usize, actual: usize },
    #[error("sequence format {format:?} is not implemented by the FFmpeg writer")]
    UnsupportedSequenceFormat { format: crate::SequenceFormat },
    #[error("single-image output accepts exactly one frame")]
    MultipleFramesForImageOutput,
    #[error("single-image output received no frames")]
    NoFramesForImageOutput,
    #[error(
        "frame dimensions changed from {expected_width}x{expected_height} to {actual_width}x{actual_height}"
    )]
    OutputFrameDimensionsChanged {
        expected_width: u32,
        expected_height: u32,
        actual_width: u32,
        actual_height: u32,
    },
    #[error("frame timestamps are not compatible with the configured constant frame rate")]
    VariableFrameRate,
    #[error("FFmpeg writer failed: {0}")]
    WriterFailed(String),
    #[error("FFmpeg packet encoder failed: {0}")]
    EncoderFailed(String),
    #[error("EXR operation failed: {0}")]
    Exr(String),
    #[error("unsupported EXR feature: {0}")]
    UnsupportedExrFeature(String),
    #[error("this operation requires a packed frame, received a document payload")]
    PackedFrameRequired,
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

impl From<BufferError> for Error {
    fn from(error: BufferError) -> Self {
        match error {
            BufferError::InvalidDimensions { width, height } => {
                Self::InvalidFrameDimensions { width, height }
            }
            BufferError::InvalidLength { expected, actual } => {
                Self::FramePixelDataLength { expected, actual }
            }
            BufferError::SizeOverflow => Self::FramePixelDataLength {
                expected: usize::MAX,
                actual: 0,
            },
        }
    }
}

pub(crate) fn decode_error(error: impl std::fmt::Display) -> Error {
    Error::Decode(error.to_string())
}
