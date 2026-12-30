use std::path::PathBuf;

use crate::{Error, Result};

/// A positive rational frame rate used for image sequences.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameRate {
    numerator: u32,
    denominator: u32,
}

impl FrameRate {
    /// Creates a rate of `numerator / denominator` frames per second.
    ///
    /// Both components must be in `1..=i32::MAX` before any reduction.
    /// For example, pass `24000` and `1001` to preserve that exact rate.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if either component is outside this range.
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

    /// Returns the equivalent frame rate in lowest terms.
    ///
    /// The original numerator and denominator remain available on the supplied rate.
    #[must_use]
    pub fn reduced(self) -> Self {
        let (mut a, mut b) = (self.numerator, self.denominator);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        Self {
            numerator: self.numerator / a,
            denominator: self.denominator / a,
        }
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

/// Describes how an image-sequence frame rate should be selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameRateSpec {
    /// Use the exact constant rate supplied by the caller.
    Constant(FrameRate),
    /// Let the media demuxer choose its default and report the resolved rate after opening.
    Auto,
}

impl From<FrameRate> for FrameRateSpec {
    fn from(frame_rate: FrameRate) -> Self {
        Self::Constant(frame_rate)
    }
}

/// A source from which a sequence of video frames can be decoded.
#[derive(Debug, Clone)]
pub enum Input {
    /// A media file containing a video stream.
    Video {
        /// Path to the media file.
        path: PathBuf,
    },
    /// A numbered image sequence, such as `frame_%05d.png`.
    Sequence {
        /// Numbered image path pattern, such as `frame_%05d.png`.
        pattern: PathBuf,
        /// Explicit rate or demuxer-selected rate for the sequence.
        frame_rate: FrameRateSpec,
        /// First sequence frame number.
        start_number: u32,
    },
}

impl Input {
    /// Creates a video-file input.
    pub fn video(path: impl Into<PathBuf>) -> Self {
        Self::Video { path: path.into() }
    }

    /// Creates a numbered image-sequence input.
    pub fn sequence(
        pattern: impl Into<PathBuf>,
        frame_rate: impl Into<FrameRateSpec>,
        start_number: u32,
    ) -> Self {
        Self::Sequence {
            pattern: pattern.into(),
            frame_rate: frame_rate.into(),
            start_number,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequence_accepts_explicit_and_auto_frame_rates() {
        let explicit = Input::sequence("frame-%03d.png", FrameRate::new(24, 1).unwrap(), 1);
        let automatic = Input::sequence("frame-%03d.png", FrameRateSpec::Auto, 1);

        assert!(matches!(
            explicit,
            Input::Sequence {
                frame_rate: FrameRateSpec::Constant(_),
                ..
            }
        ));
        assert!(matches!(
            automatic,
            Input::Sequence {
                frame_rate: FrameRateSpec::Auto,
                ..
            }
        ));
    }
}
