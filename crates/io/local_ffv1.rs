use std::path::Path;

use crate::{Error, FrameDecoder, FrameEnvelope, FrameRate, FrameStream, Result};

/// Inclusive admission bounds for a trusted local FFV1 Matroska input.
#[derive(Clone, Copy, Debug)]
pub struct LocalFfv1Limits {
    /// Maximum file length in bytes.
    pub max_file_bytes: u64,
    /// Maximum visible width in pixels.
    pub max_width: u32,
    /// Maximum visible height in pixels.
    pub max_height: u32,
    /// Maximum number of decoded frames accepted.
    pub max_frames: u32,
}

/// Dimensions and decoded count from a complete local FFV1 scan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalFfv1Info {
    /// Fixed visible width in pixels.
    pub width: u32,
    /// Fixed visible height in pixels.
    pub height: u32,
    /// Number of decoded frames, independent of nominal rate and duration.
    pub frame_count: u32,
}

/// Sequential, bounded reader for one trusted and stable local FFV1 file.
pub struct LocalFfv1Reader {
    decoder: FrameDecoder,
    max_frames: u32,
    next: u32,
    failed: bool,
}

impl LocalFfv1Reader {
    /// Opens a single-track local Matroska file for packed RGBA8 decoding.
    ///
    /// Checks file length and the leading EBML signature on the same handle
    /// used by the demuxer. The caller must keep the file stable. These bounds
    /// do not limit native decoder overhead or processing time.
    ///
    /// # Errors
    ///
    /// Rejects zero limits, unsupported dimensions, oversized files, invalid
    /// headers and unsupported streams. I/O and decoder errors propagate.
    pub fn open(path: impl AsRef<Path>, limits: LocalFfv1Limits) -> Result<Self> {
        if limits.max_file_bytes == 0 || limits.max_frames == 0 {
            return Err(Error::InvalidArgument(
                "expected positive FFV1 file and frame limits".into(),
            ));
        }
        let decoder = FrameDecoder::open_local_ffv1_with_limit(
            path.as_ref(),
            limits.max_width,
            limits.max_height,
            Some(limits.max_file_bytes),
        )?;
        Ok(Self {
            decoder,
            max_frames: limits.max_frames,
            next: 0,
            failed: false,
        })
    }

    /// Returns the declared nominal rate if available, without reduction.
    pub fn frame_rate(&self) -> Option<FrameRate> {
        self.decoder.frame_rate()
    }

    /// Returns the next expected zero-based ordinal.
    pub fn next_index(&self) -> u64 {
        u64::from(self.next)
    }

    /// Reads the next frame in decoder order, preserving its timestamp.
    ///
    /// A read at the frame limit checks for EOF. An additional frame is
    /// rejected without returning it. Repeated reads at EOF return None.
    ///
    /// # Errors
    ///
    /// A decode error, unexpected ordinal or excess frame invalidates this
    /// reader. Reopen the source to retry.
    pub fn next_frame(&mut self) -> Result<Option<FrameEnvelope>> {
        if self.failed {
            return Err(Error::Decode("reopen the failed FFV1 reader".into()));
        }
        self.failed = true;
        let frame = self.decoder.next_envelope()?;
        if let Some(frame) = &frame {
            if frame.index != self.next_index() {
                return Err(Error::Decode(format!(
                    "unexpected video ordinal {}, expected {}",
                    frame.index, self.next
                )));
            }
            if self.next == self.max_frames {
                return Err(Error::InvalidArgument(format!(
                    "video exceeds {} frames",
                    self.max_frames
                )));
            }
            self.next += 1;
        }
        self.failed = false;
        Ok(frame)
    }

    /// Consumes a fresh reader and counts every decoded frame through EOF.
    ///
    /// Checks cancellation before each read and once after EOF. The nominal
    /// rate is optional and can be inspected before consuming the reader.
    ///
    /// # Errors
    ///
    /// Returns an error for an already advanced reader, empty input, decode
    /// failure, excess frame or cancellation. No partial metadata is returned.
    pub fn probe(mut self, cancelled: impl Fn() -> bool) -> Result<LocalFfv1Info> {
        if self.next != 0 {
            return Err(Error::InvalidArgument(
                "expected a fresh FFV1 reader".into(),
            ));
        }
        let mut size = None;
        loop {
            if cancelled() {
                return Err(Error::Cancelled);
            }
            let Some(frame) = self.next_frame()? else {
                break;
            };
            if size.is_none() {
                let image = frame.packed()?;
                size = Some((image.width, image.height));
            }
        }
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let (width, height) =
            size.ok_or_else(|| Error::Decode("video contains no decodable frames".into()))?;
        Ok(LocalFfv1Info {
            width,
            height,
            frame_count: self.next,
        })
    }
}
