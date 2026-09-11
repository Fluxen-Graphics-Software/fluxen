use std::path::PathBuf;

use crate::{Error, Result};

/// A positive rational frame rate used for image sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRate {
    numerator: u32,
    denominator: u32,
}

impl FrameRate {
    /// Creates a frame rate represented as `numerator / denominator` frames per second.
    pub fn new(numerator: u32, denominator: u32) -> Result<Self> {
        if numerator == 0
            || denominator == 0
            || numerator > i32::MAX as u32
            || denominator > i32::MAX as u32
        {
            return Err(Error::InvalidArgument(
                "frame-rate numerator and denominator must be non-zero i32 values".into(),
            ));
        }
        Ok(Self {
            numerator,
            denominator,
        })
    }

    /// Returns the frame-rate numerator.
    pub fn numerator(self) -> u32 {
        self.numerator
    }

    /// Returns the frame-rate denominator.
    pub fn denominator(self) -> u32 {
        self.denominator
    }
}

/// A source from which a sequence of video frames can be decoded.
#[derive(Debug, Clone)]
pub enum Input {
    /// A media file containing a video stream.
    Video { path: PathBuf },
    /// A numbered image sequence, such as `frame_%05d.png`.
    Sequence {
        pattern: PathBuf,
        frame_rate: FrameRate,
        start_number: u32,
    },
}

impl Input {
    /// Creates a video-file input.
    pub fn video(path: impl Into<PathBuf>) -> Self {
        Self::Video { path: path.into() }
    }

    /// Creates a numbered image-sequence input.
    pub fn sequence(pattern: impl Into<PathBuf>, frame_rate: FrameRate, start_number: u32) -> Self {
        Self::Sequence {
            pattern: pattern.into(),
            frame_rate,
            start_number,
        }
    }
}
