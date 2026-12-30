//! Media, image-document and scientific dataset transport for Fluxen.
//!
//! Frame streams and sinks connect media inputs and outputs to Fluxen-owned data.
//! FFmpeg is an implementation detail; building this crate requires native FFmpeg
//! and OpenEXR development libraries. The `ome-tiff` and `ome-zarr` features enable
//! the corresponding scientific dataset formats.
//!
//! Applications should use the `fluxen::io` facade instead of depending on this
//! implementation crate directly.

mod audio_copy;
mod audio_mix;
mod cache;
mod decoder;
mod error;
mod exr;
mod frame;
mod input;
mod local_ffv1;
mod output;
mod packet_writer;
#[cfg(any(feature = "ome-tiff", feature = "ome-zarr"))]
mod scientific;
mod stream;
mod writer;

pub use audio_copy::{
    AudioCopyWindow, copy_video_audio, copy_video_audio_with_cancellation, has_audio_stream,
};
pub use audio_mix::{mix_video_audio, validate_audio_mix_inputs};
pub use cache::{CachePaths, CacheReader, CachingFrameStream, FrameSequence};
pub use decoder::{FrameDecoder, read_still_rgba8};
pub use error::{Error, Result};
pub use exr::{
    DeepImageChannel, DeepImageLayer, ExrAdmissionError, ExrBlock, ExrCapabilities,
    ExrFeaturePolicy, ExrLayout, ExrPartSpec, ExrReadHeader, ExrReadLimits, ExrSampleType,
    ExrScalarPlane, ImageChannel, ImageDocument, ImageLayer, ImageMetadata, ImagePart, ImagePlane,
    MultipartImageDocument, PlaneSelection, pack_rgba32f, unpack_rgba32f,
};
pub use frame::{CorePixelFormat as PixelFormat, FrameEnvelope, FramePayload, PackedImage};
pub use input::{FrameRate, FrameRateSpec, Input};
pub use local_ffv1::{LocalFfv1Info, LocalFfv1Limits, LocalFfv1Reader};
pub use output::{Output, SequenceFormat, StillImageFormat, TimeBase, VideoCodec};
pub use packet_writer::VideoPacketWriter;
#[cfg(feature = "ome-zarr")]
pub use scientific::{
    OmeZarrDataset, ZarrExecutionConfig, ZarrExecutionReport, read_ome_zarr, write_ome_zarr,
};
#[cfg(any(feature = "ome-tiff", feature = "ome-zarr"))]
pub use scientific::{ScientificDatasetFile, ScientificFormatError, ScientificFormatSupport};
#[cfg(feature = "ome-tiff")]
pub use scientific::{read_ome_tiff, write_ome_tiff};
pub use stream::{FrameStream, TimelineStream};
pub use writer::{FrameSink, FrameWriter};

fn init_ffmpeg() -> std::result::Result<(), ffmpeg_next::Error> {
    // ffmpeg-next fills a global error-string table during initialization.
    static INITIALIZED: std::sync::OnceLock<std::result::Result<(), ffmpeg_next::Error>> =
        std::sync::OnceLock::new();
    *INITIALIZED.get_or_init(ffmpeg_next::init)
}
