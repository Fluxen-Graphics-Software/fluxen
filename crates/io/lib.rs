//! Streaming media input and raw-frame caches for MotionForge.
//!
//! This crate exposes MotionForge types only. FFmpeg is an implementation detail.

mod cache;
mod decoder;
mod error;
mod frame;
mod input;
mod output;
mod stream;
mod writer;

pub use cache::{CachePaths, CacheReader, CachingFrameStream, FrameSequence};
pub use decoder::FrameDecoder;
pub use error::{Error, Result};
pub use frame::{CorePixelFormat as PixelFormat, Frame};
pub use input::{FrameRate, Input};
pub use output::{Output, SequenceFormat, VideoCodec};
pub use stream::FrameStream;
pub use writer::{FrameSink, FrameWriter};
