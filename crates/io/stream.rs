use motionforge_core::{
    CancellationToken, FrameContinuity, FrameTimeline, Progress, ProgressReporter, TimelineError,
};

use crate::{FrameEnvelope, FrameRate, Result};

/// Produces decoded frames sequentially without retaining the whole source in memory.
pub trait FrameStream {
    /// Returns the next temporal envelope, or `None` after the stream has been exhausted.
    fn next_envelope(&mut self) -> Result<Option<FrameEnvelope>>;

    /// Returns the next envelope while honoring cancellation and reporting completed frame count.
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

/// Decorates a frame stream with deterministic index/timestamp continuity tracking.
pub struct TimelineStream<S> {
    source: S,
    timeline: FrameTimeline,
    last_continuity: Option<FrameContinuity>,
}

impl<S> TimelineStream<S> {
    /// Creates a timeline-aware stream.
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

    /// Returns the continuity classification of the most recently decoded frame.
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
    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace};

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

    #[test]
    fn timeline_stream_reports_discontinuities_without_retaining_pixels() {
        let frame = |index, pts_seconds| {
            FrameEnvelope::new(
                index,
                pts_seconds,
                crate::FramePayload::Packed(
                    crate::PackedImage::rgba8(
                        1,
                        1,
                        vec![0; 4],
                        ColorMetadata {
                            color_space: ColorSpace::Srgb,
                            alpha_mode: AlphaMode::Opaque,
                        },
                    )
                    .unwrap(),
                ),
            )
            .unwrap()
        };
        let source = Frames {
            frames: vec![frame(4, 0.2), frame(1, 1.0 / 24.0), frame(0, 0.0)],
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
