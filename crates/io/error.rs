use std::path::PathBuf;

use crate::PixelFormat;
use fluxen_core::BufferError;

/// Errors returned by Fluxen media input and cache operations.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Media decoding failed; the message describes the backend failure.
    #[error("media decoder failed: {0}")]
    Decode(String),
    /// A filesystem operation failed.
    #[error("filesystem error: {0}")]
    Io(#[from] std::io::Error),
    /// An input option or descriptor violates the media contract.
    #[error("invalid argument: {0}")]
    InvalidArgument(String),
    /// The operation was cancelled before completion.
    #[error("frame processing was cancelled")]
    Cancelled,
    /// The installed media backend does not provide the selected encoder.
    #[error("the installed media backend does not provide an encoder for {codec}")]
    EncoderUnavailable {
        /// Name of the unavailable encoder.
        codec: String,
    },
    /// The writer cannot accept the submitted pixel format.
    #[error("frame writer supports RGBA8 input; received {actual:?}")]
    UnsupportedWriterPixelFormat {
        /// Pixel format supplied to the writer.
        actual: PixelFormat,
    },
    /// The decoder cannot produce the requested scalar graph format.
    #[error("media decoding does not produce scalar graph format {actual:?}")]
    UnsupportedDecoderPixelFormat {
        /// Pixel format requested from the decoder.
        actual: PixelFormat,
    },
    /// A frame has zero width or height.
    #[error("frame dimensions must be non-zero, received {width}x{height}")]
    InvalidFrameDimensions {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// A timestamp is non-finite or otherwise invalid for the operation.
    #[error("frame timestamp must be finite")]
    InvalidFrameTimestamp,
    /// A decoded frame has no presentation timestamp.
    #[error("decoded frame has no presentation timestamp")]
    MissingFrameTimestamp,
    /// The packed frame byte count does not match its dimensions and format.
    #[error("frame contains {actual} bytes, expected {expected}")]
    FramePixelDataLength {
        /// Required payload length in bytes, or `usize::MAX` on size overflow.
        expected: usize,
        /// Observed payload length in bytes.
        actual: usize,
    },
    /// The FFmpeg writer does not implement the selected sequence format.
    #[error("sequence format {format:?} is not implemented by the FFmpeg writer")]
    UnsupportedSequenceFormat {
        /// Sequence format rejected by the FFmpeg writer.
        format: crate::SequenceFormat,
    },
    /// A single-image destination received more than one frame.
    #[error("single-image output accepts exactly one frame")]
    MultipleFramesForImageOutput,
    /// A single-image destination received no frame.
    #[error("single-image output received no frames")]
    NoFramesForImageOutput,
    /// Frame dimensions changed during output.
    #[error(
        "frame dimensions changed from {expected_width}x{expected_height} to {actual_width}x{actual_height}"
    )]
    OutputFrameDimensionsChanged {
        /// Width required by the destination or existing cache, in pixels.
        expected_width: u32,
        /// Height required by the destination or existing cache, in pixels.
        expected_height: u32,
        /// Width observed in the supplied frame, in pixels.
        actual_width: u32,
        /// Height observed in the supplied frame, in pixels.
        actual_height: u32,
    },
    /// Frame timestamps do not match the configured constant frame rate.
    #[error("frame timestamps are not compatible with the configured constant frame rate")]
    VariableFrameRate,
    /// The FFmpeg writer reported a failure.
    #[error("FFmpeg writer failed: {0}")]
    WriterFailed(String),
    /// The FFmpeg packet encoder reported a failure.
    #[error("FFmpeg packet encoder failed: {0}")]
    EncoderFailed(String),
    /// An OpenEXR operation failed.
    #[error("EXR operation failed: {0}")]
    Exr(String),
    /// The requested OpenEXR feature is unsupported.
    #[error("unsupported EXR feature: {0}")]
    UnsupportedExrFeature(String),
    /// The operation requires a packed frame rather than a document payload.
    #[error("this operation requires a packed frame, received a document payload")]
    PackedFrameRequired,
    /// Dimensions changed within a raw-frame cache.
    #[error(
        "raw-frame cache dimensions changed from {expected_width}x{expected_height} to {actual_width}x{actual_height}"
    )]
    FrameDimensionsChanged {
        /// Width required by the destination or existing cache, in pixels.
        expected_width: u32,
        /// Height required by the destination or existing cache, in pixels.
        expected_height: u32,
        /// Width observed in the supplied frame, in pixels.
        actual_width: u32,
        /// Height observed in the supplied frame, in pixels.
        actual_height: u32,
    },
    /// Pixel format changed within a raw-frame cache.
    #[error("raw-frame cache pixel format changed from {expected:?} to {actual:?}")]
    FramePixelFormatChanged {
        /// Pixel format established by the cache.
        expected: PixelFormat,
        /// Pixel format of the submitted frame.
        actual: PixelFormat,
    },
    /// The existing cache format differs from the requested format.
    #[error("raw-frame cache uses {actual:?}, but {expected:?} was requested")]
    CachePixelFormatMismatch {
        /// Pixel format requested by the caller.
        expected: PixelFormat,
        /// Pixel format stored in the cache.
        actual: PixelFormat,
    },
    /// The raw-frame cache header is malformed.
    #[error("raw-frame cache at {path} has an invalid header")]
    InvalidCacheHeader {
        /// Path of the cache with the invalid header.
        path: PathBuf,
    },
    /// The raw-frame cache uses an unsupported format.
    #[error("raw-frame cache at {path} has an unsupported format")]
    UnsupportedCacheFormat {
        /// Path of the cache with the unsupported format.
        path: PathBuf,
    },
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
