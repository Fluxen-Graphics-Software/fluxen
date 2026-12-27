use std::path::PathBuf;

use ffmpeg_next::{codec, encoder};

use crate::{Error, FrameRate, Result};

/// Rational time base used by packet-level media writers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeBase {
    numerator: u32,
    denominator: u32,
}

impl TimeBase {
    /// Creates a positive rational timestamp unit in seconds.
    pub fn new(numerator: u32, denominator: u32) -> Result<Self> {
        if numerator == 0 || denominator == 0 {
            return Err(Error::InvalidArgument(
                "timestamp time-base values must be non-zero".into(),
            ));
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    /// Returns the time-base numerator.
    pub const fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the time-base denominator.
    pub const fn denominator(self) -> u32 {
        self.denominator
    }

    /// Converts seconds to the nearest representable timestamp tick.
    pub fn ticks(self, seconds: f64) -> Result<i64> {
        if !seconds.is_finite() || seconds < 0.0 {
            return Err(Error::InvalidFrameTimestamp);
        }
        let ticks = seconds * f64::from(self.denominator) / f64::from(self.numerator);
        if ticks > i64::MAX as f64 {
            return Err(Error::InvalidArgument("timestamp tick overflow".into()));
        }
        Ok(ticks.round() as i64)
    }
}

/// A video codec selected independently of the media backend's API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// Select a codec from the output container at writer-open time.
    Auto,
    /// H.264 / AVC video.
    H264,
    /// H.265 / HEVC video.
    H265,
    /// AV1 video.
    Av1,
    /// VP8 video.
    Vp8,
    /// VP9 video.
    Vp9,
    /// Apple ProRes video.
    ProRes,
    /// Avid DNxHD video.
    DnxHd,
    /// FFV1 lossless video.
    Ffv1,
    /// MPEG-4 Part 2 video.
    Mpeg4,
    /// Theora video.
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
    /// OpenEXR image sequence.
    Exr,
    /// DPX image sequence.
    Dpx,
    /// Cineon image sequence.
    Cineon,
    /// TIFF image sequence.
    Tiff,
    /// PNG image sequence.
    Png,
    /// JPEG image sequence.
    Jpeg,
    /// TGA image sequence.
    Tga,
    /// WebP image sequence.
    Webp,
    /// Radiance HDR image sequence.
    Hdr,
}

/// A supported destination format for one still image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StillImageFormat {
    /// Lossless PNG output matching the packed RGBA8 writer input.
    Png,
}

impl StillImageFormat {
    /// Returns the required lower-case file extension.
    pub const fn extension(self) -> &'static str {
        match self {
            Self::Png => "png",
        }
    }
}

/// A destination for processed frames.
#[derive(Debug, Clone)]
pub enum Output {
    /// A constant-frame-rate video destination.
    Video {
        /// Destination video file path.
        path: PathBuf,
        /// Constant output frame rate.
        frame_rate: FrameRate,
        /// Video encoder selection.
        codec: VideoCodec,
    },
    /// Irregular video output with nonnegative starts rounded to the nearest millisecond.
    ///
    /// Starts must remain strictly increasing after rounding. The selected codec and
    /// container must support this clock. For an explicit final presentation bound use
    /// [`crate::VideoPacketWriter::open_timed_ffv1`].
    VideoVfr {
        /// Destination video file path.
        path: PathBuf,
        /// Video encoder selection.
        codec: VideoCodec,
    },
    /// A single still image. The writer accepts exactly one frame.
    Image {
        /// Destination still-image file path.
        path: PathBuf,
        /// Still-image format to write.
        format: StillImageFormat,
    },
    /// A numbered image-sequence destination.
    Sequence {
        /// Numbered image path pattern, such as `frame_%05d.png`.
        pattern: PathBuf,
        /// Image format requested for each frame.
        format: SequenceFormat,
        /// Constant frame rate associated with the output sequence.
        frame_rate: FrameRate,
        /// First sequence frame number.
        start_number: u32,
    },
}
