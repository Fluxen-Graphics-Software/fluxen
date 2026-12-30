use fluxen_core::{
    CancellationToken, FrameContinuity, FrameTimeline, Progress, ProgressReporter, TimelineError,
};

use crate::{FrameEnvelope, FrameRate, Result};

/// Produces decoded frames sequentially without retaining the whole source in memory.
pub trait FrameStream {
    /// Returns the next temporal envelope, or `None` after the stream has been exhausted.
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>>;

    /// Reads one envelope and reports its position in the source.
    ///
    /// The default implementation checks cancellation once before calling
    /// [`Self::next_envelope`]. Cancellation during that call cannot interrupt it.
    /// Each returned frame reports its zero-based index plus one, capped at
    /// `u64::MAX`, with no known total. EOF and errors produce no progress report.
    ///
    /// # Errors
    ///
    /// Returns [`crate::Error::Cancelled`] if already cancelled and propagates read errors.
    fn next_envelope_controlled(
        &mut self,
        cancellation: &CancellationToken,
        reporter: &mut dyn ProgressReporter,
    ) -> Result<Option<FrameEnvelope>> {
        if cancellation.is_cancelled() {
            return Err(crate::Error::Cancelled);
        }
        let envelope = self.next_envelope()?;
        if let Some(envelope) = &envelope {
            reporter.report(Progress::indeterminate(envelope.index.saturating_add(1)));
        }
        Ok(envelope)
    }

    /// Returns the source frame rate when the input declares one.
    fn frame_rate(&self) -> Option<FrameRate> {
        None
    }

    /// Returns the absolute presentation timestamp where the source ends, when known.
    ///
    /// The value uses the same seconds coordinate system as `FrameEnvelope::pts_seconds`.
    /// Streams without reliable end metadata return `None`; callers must not infer it from EOF.
    fn source_end_pts_seconds(&self) -> Option<f64> {
        None
    }
}

/// Tracks index and timestamp continuity while reading packed frames.
///
/// Reading a document consumes that envelope and returns
/// [`crate::Error::PackedFrameRequired`] without updating the timeline.
pub struct TimelineStream<S> {
    source: S,
    timeline: FrameTimeline,
    last_continuity: Option<FrameContinuity>,
}

impl<S> TimelineStream<S> {
    /// Tracks continuity using a frame duration and timestamp tolerance in seconds.
    ///
    /// Use `Some(seconds_per_frame)` for a fixed rate. A positive finite timestamp
    /// delta may differ from the duration by at most `timestamp_tolerance`.
    /// With `None` for variable rate, any positive finite delta passes the timing
    /// check. Both modes also check frame indices.
    ///
    /// # Errors
    ///
    /// Returns [`TimelineError::InvalidConfiguration`] if a supplied duration is
    /// nonpositive or nonfinite, or if the tolerance is negative or nonfinite.
    /// The tolerance must be valid even for variable-rate input.
    pub fn new(
        source: S,
        frame_duration: Option<f64>,
        timestamp_tolerance: f64,
    ) -> std::result::Result<Self, TimelineError> {
        Ok(Self {
            source,
            timeline: FrameTimeline::new(frame_duration, timestamp_tolerance)?,
            last_continuity: None,
        })
    }

    /// Returns the last packed frame's classification, or `None` before the first
    /// frame, after a reset or at EOF. A read error leaves this value unchanged.
    pub const fn last_continuity(&self) -> Option<FrameContinuity> {
        self.last_continuity
    }

    /// Returns the timeline generation.
    pub const fn generation(&self) -> u64 {
        self.timeline.generation()
    }

    /// Resets continuity tracking without discarding the wrapped stream.
    pub fn reset_timeline(&mut self) {
        self.timeline.reset();
        self.last_continuity = None;
    }

    /// Returns the wrapped stream.
    pub fn into_inner(self) -> S {
        self.source
    }
}

impl<S: FrameStream> FrameStream for TimelineStream<S> {
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
        let envelope = self.source.next_envelope()?;
        self.last_continuity = envelope
            .as_ref()
            .map(|envelope| {
                envelope
                    .descriptor()
                    .map(|descriptor| self.timeline.observe(descriptor))
            })
            .transpose()?;
        Ok(envelope)
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        self.source.frame_rate()
    }

    fn source_end_pts_seconds(&self) -> Option<f64> {
        self.source.source_end_pts_seconds()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace};

    struct OneFrame;

    struct Frames {
        frames: Vec<FrameEnvelope>,
    }

    impl FrameStream for Frames {
        fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
            Ok(self.frames.pop())
        }
    }

    impl FrameStream for OneFrame {
        fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
            Ok(Some(FrameEnvelope::new(
                4,
                0.0,
                crate::FramePayload::Packed(crate::PackedImage::rgba8(
                    1,
                    1,
                    vec![0; 4],
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Opaque,
                    },
                )?),
            )?))
        }
    }

    #[test]
    fn controlled_reads_report_progress_and_stop_before_decode() {
        let token = CancellationToken::new();
        let mut reports = Vec::new();
        let mut stream = OneFrame;
        let frame = stream
            .next_envelope_controlled(&token, &mut |progress| reports.push(progress))
            .unwrap()
            .unwrap();
        assert_eq!(frame.index, 4);
        assert_eq!(reports, vec![Progress::indeterminate(5)]);

        token.cancel();
        assert!(matches!(
            stream.next_envelope_controlled(&token, &mut |_| {}),
            Err(crate::Error::Cancelled)
        ));
    }

    #[test]
    fn envelope_stream_preserves_packed_frame_metadata() {
        let mut stream = OneFrame;
        let envelope = stream.next_envelope().unwrap().unwrap();
        assert_eq!(envelope.index, 4);
        assert_eq!(envelope.pts_seconds, 0.0);
        assert_eq!(envelope.packed().unwrap().pixels, vec![0; 4]);
    }

    fn packed_frame(index: u64, pts_seconds: f64, pixels: [u8; 4]) -> FrameEnvelope {
        FrameEnvelope::new(
            index,
            pts_seconds,
            crate::FramePayload::Packed(
                crate::PackedImage::rgba8(
                    1,
                    1,
                    pixels.to_vec(),
                    ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Opaque,
                    },
                )
                .unwrap(),
            ),
        )
        .unwrap()
    }

    #[test]
    fn timeline_stream_reports_discontinuities_without_retaining_pixels() {
        let source = Frames {
            frames: vec![
                packed_frame(4, 0.2, [0; 4]),
                packed_frame(1, 1.0 / 24.0, [0; 4]),
                packed_frame(0, 0.0, [0; 4]),
            ],
        };
        let mut stream = TimelineStream::new(source, Some(1.0 / 24.0), 0.0001).unwrap();
        assert_eq!(stream.next_envelope().unwrap().unwrap().index, 0);
        assert_eq!(stream.last_continuity(), Some(FrameContinuity::Start));
        stream.next_envelope().unwrap();
        assert_eq!(stream.last_continuity(), Some(FrameContinuity::Continuous));
        stream.next_envelope().unwrap();
        assert!(matches!(
            stream.last_continuity(),
            Some(FrameContinuity::Discontinuity { .. })
        ));
    }

    #[test]
    fn timeline_stream_reports_repeated_maximum_index_with_saturated_progress() {
        let gap = FrameContinuity::Discontinuity {
            previous_index: u64::MAX,
            current_index: u64::MAX,
            previous_timestamp: 1.0,
            current_timestamp: 2.0,
        };
        let expected = [
            (
                packed_frame(u64::MAX - 1, 0.0, [24, 0, 0, 255]),
                FrameContinuity::Start,
            ),
            (
                packed_frame(u64::MAX, 1.0, [56, 0, 0, 255]),
                FrameContinuity::Continuous,
            ),
            (packed_frame(u64::MAX, 2.0, [80, 0, 0, 255]), gap),
        ];
        let source = Frames {
            frames: expected
                .iter()
                .rev()
                .map(|(frame, _)| frame.clone())
                .collect(),
        };
        let mut stream = TimelineStream::new(source, Some(1.0), 0.0).unwrap();
        let token = CancellationToken::new();
        let mut reports = Vec::new();
        let mut report = |progress| reports.push(progress);
        for (frame, continuity) in expected {
            let actual = stream
                .next_envelope_controlled(&token, &mut report)
                .unwrap();
            assert_eq!(actual, Some(frame));
            assert_eq!(stream.last_continuity(), Some(continuity));
            assert_eq!(stream.generation(), 0);
        }
        assert_eq!(
            stream
                .next_envelope_controlled(&token, &mut report)
                .unwrap(),
            None
        );
        assert_eq!(stream.last_continuity(), None);
        assert_eq!(stream.generation(), 0);
        assert_eq!(reports, [Progress::indeterminate(u64::MAX); 3]);
    }

    #[test]
    fn timeline_stream_preserves_source_end_metadata() {
        struct TimedStream;

        impl FrameStream for TimedStream {
            fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>> {
                Ok(None)
            }

            fn source_end_pts_seconds(&self) -> Option<f64> {
                Some(3.25)
            }
        }

        let stream = TimelineStream::new(TimedStream, None, 0.0).unwrap();
        assert_eq!(stream.source_end_pts_seconds(), Some(3.25));
    }
}
