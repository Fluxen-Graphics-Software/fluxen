//! Streaming media input and raw-frame caches for MotionForge.
//!
//! This crate exposes MotionForge types only. FFmpeg is an implementation detail.

mod cache;
mod decoder;
mod error;
mod exr;
mod frame;
mod input;
mod output;
mod packet_writer;
mod stream;
mod writer;

pub use cache::{CachePaths, CacheReader, CachingFrameStream, FrameSequence};
pub use decoder::FrameDecoder;
pub use error::{Error, Result};
pub use exr::{
    DeepImageChannel, DeepImageLayer, ExrBlock, ExrCapabilities, ExrFeaturePolicy, ExrLayout,
    ExrPartSpec, ExrSampleType, ImageChannel, ImageDocument, ImageLayer, ImageMetadata, ImagePart,
    ImagePlane, MultipartImageDocument, PlaneSelection,
};
pub use frame::{CorePixelFormat as PixelFormat, FrameEnvelope, FramePayload, PackedImage};
pub use input::{FrameRate, FrameRateSpec, Input};
pub use output::{Output, SequenceFormat, TimeBase, VideoCodec};
pub use packet_writer::VideoPacketWriter;
pub use stream::{FrameStream, TimelineStream};
pub use writer::{FrameSink, FrameWriter};
