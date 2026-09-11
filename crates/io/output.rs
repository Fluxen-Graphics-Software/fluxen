use std::path::PathBuf;

use ffmpeg_next::{codec, encoder};

use crate::{Error, FrameRate, Result};

/// A video codec selected independently of the media backend's API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// Select a codec from the output container at writer-open time.
    Auto,
    H264,
    H265,
    Av1,
    Vp8,
    Vp9,
    ProRes,
    DnxHd,
    Ffv1,
    Mpeg4,
    Theora,
}

impl VideoCodec {
    /// Returns whether the installed FFmpeg build can encode this codec.
    pub fn is_available(self) -> bool {
        self.id().is_none_or(|id| encoder::find(id).is_some())
    }

    /// Fails early when an explicitly selected codec is unavailable.
    pub fn require_available(self) -> Result<()> {
        if self.is_available() {
            Ok(())
        } else {
            Err(Error::EncoderUnavailable {
                codec: self.to_string(),
            })
        }
    }

    pub(crate) fn id(self) -> Option<codec::Id> {
        Some(match self {
            Self::Auto => return None,
            Self::H264 => codec::Id::H264,
            Self::H265 => codec::Id::HEVC,
            Self::Av1 => codec::Id::AV1,
            Self::Vp8 => codec::Id::VP8,
            Self::Vp9 => codec::Id::VP9,
            Self::ProRes => codec::Id::PRORES,
            Self::DnxHd => codec::Id::DNXHD,
            Self::Ffv1 => codec::Id::FFV1,
            Self::Mpeg4 => codec::Id::MPEG4,
            Self::Theora => codec::Id::THEORA,
        })
    }

    pub(crate) fn ffmpeg_name(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::H264 => Some("libx264"),
            Self::H265 => Some("libx265"),
            Self::Av1 => Some("libaom-av1"),
            Self::Vp8 => Some("libvpx"),
            Self::Vp9 => Some("libvpx-vp9"),
            Self::ProRes => Some("prores_ks"),
            Self::DnxHd => Some("dnxhd"),
            Self::Ffv1 => Some("ffv1"),
            Self::Mpeg4 => Some("mpeg4"),
            Self::Theora => Some("libtheora"),
        }
    }
}

impl std::fmt::Display for VideoCodec {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

/// Raster sequence formats commonly used by VFX and CGI pipelines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceFormat {
    Exr,
    Dpx,
    Cineon,
    Tiff,
    Png,
    Jpeg,
    Tga,
    Webp,
    Hdr,
}

/// A destination for processed frames.
#[derive(Debug, Clone)]
pub enum Output {
    Video {
        path: PathBuf,
        frame_rate: FrameRate,
        codec: VideoCodec,
    },
    Sequence {
        pattern: PathBuf,
        format: SequenceFormat,
        frame_rate: FrameRate,
        start_number: u32,
    },
}
