//! Video demuxing, decoding and encoding, backed by FFmpeg.

use std::path::Path;

use ffmpeg_next::format::context::Input;
use ffmpeg_next::{Error, media};

/// Initialises the FFmpeg libraries. Call once before opening anything.
pub fn init() -> Result<(), Error> {
    ffmpeg_next::init()
}

/// A video file opened for sequential frame decoding.
pub struct VideoReader {
    input: Input,
    stream_index: usize,
}

impl VideoReader {
    /// Opens `path` and selects the best video stream it contains.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let input = ffmpeg_next::format::input(path.as_ref())?;
        let stream_index = input
            .streams()
            .best(media::Type::Video)
            .ok_or(Error::StreamNotFound)?
            .index();

        Ok(Self {
            input,
            stream_index,
        })
    }

    /// Index of the stream frames are decoded from.
    pub fn stream_index(&self) -> usize {
        self.stream_index
    }

    /// Number of streams in the container, video and otherwise.
    pub fn stream_count(&self) -> usize {
        self.input.streams().count()
    }
}
