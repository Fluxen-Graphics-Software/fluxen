use std::{collections::HashMap, path::PathBuf};

use ffmpeg_next::{Rational, codec, encoder, format, frame, media, picture, util::error::EAGAIN};

use crate::{
    Error, FrameEnvelope, FrameRate, FrameSink, PackedImage, PixelFormat, Result, TimeBase,
    VideoCodec,
};

/// Exact timestamp-aware video writer backed by libavcodec and libavformat.
///
/// Unlike [`crate::FrameWriter`], this writer does not stage image files and does not synthesize
/// a constant frame cadence. Each envelope timestamp is converted to the configured rational
/// time base and attached to the encoded frame before packet muxing.
pub struct VideoPacketWriter {
    path: PathBuf,
    codec: VideoCodec,
    time_base: TimeBase,
    output: Option<format::context::Output>,
    encoder: Option<encoder::Video>,
    stream_index: usize,
    width: Option<u32>,
    height: Option<u32>,
    last_pts: Option<i64>,
    timed: Option<TimedMatroska>,
    failed: bool,
}

struct TimedMatroska {
    nominal_frame_rate: Rational,
    require_contiguous: bool,
    last_end: Option<i64>,
    pending_durations: HashMap<i64, i64>,
}

const MAX_PENDING_TIMED_PACKETS: usize = 64;
const MAX_TIMED_TICK: i64 = 1 << 42;

impl FrameRate {
    fn validate_timed_ffv1(self) -> Result<()> {
        if u64::from(self.numerator()) > u64::from(self.denominator()) * 1000 {
            return Err(Error::InvalidArgument(
                "timed FFV1 nominal frame rate exceeds 1000 fps".into(),
            ));
        }
        Ok(())
    }

    /// Returns the start and exclusive end in seconds for a constant-rate FFV1 frame.
    ///
    /// Index zero starts at zero seconds. Each boundary is rounded independently
    /// to the nearest millisecond, with ties rounded up. Adjacent intervals share
    /// the same boundary. Use the start in the envelope and supply the end to
    /// [`VideoPacketWriter::write_envelope_with_end`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] for rates above 1000 fps or intervals
    /// whose rounded end exceeds 2^42 milliseconds.
    pub fn timed_ffv1_interval(self, index: u64) -> Result<(f64, f64)> {
        self.validate_timed_ffv1()?;
        let numerator = u128::from(self.numerator());
        let period_ms = u128::from(self.denominator()) * 1000;
        // Widen before taking the successor or multiplying by the period.
        let boundary = |ordinal: u128| (ordinal * period_ms + numerator / 2) / numerator;
        let index = u128::from(index);
        let end = boundary(index + 1);
        if end > MAX_TIMED_TICK as u128 {
            return Err(Error::InvalidArgument(
                "timed FFV1 interval end exceeds the supported millisecond range".into(),
            ));
        }
        Ok((boundary(index) as f64 / 1000.0, end as f64 / 1000.0))
    }
}

impl VideoPacketWriter {
    /// Creates a lazy packet writer. The codec and output stream are opened on the first frame.
    pub fn open(path: impl Into<PathBuf>, codec: VideoCodec, time_base: TimeBase) -> Result<Self> {
        crate::init_ffmpeg().map_err(|error| Error::EncoderFailed(error.to_string()))?;
        codec.require_available()?;
        Ok(Self {
            path: path.into(),
            codec,
            time_base,
            output: None,
            encoder: None,
            stream_index: 0,
            width: None,
            height: None,
            last_pts: None,
            timed: None,
            failed: false,
        })
    }

    /// Creates a lazy FFV1 Matroska writer with exact millisecond presentation intervals.
    ///
    /// The nominal rate supplies container metadata and may be fractional, up to 1000 fps.
    /// Supply each frame boundary on the absolute millisecond clock. Use
    /// [`Self::write_envelope_with_end`] to submit every packed RGBA8 frame.
    /// For a nonintegral millisecond period, round each absolute boundary once and
    /// reuse it as the next start. Matroska readers may report a rounded default
    /// packet duration. Recover intervals from successive starts and the final bound.
    ///
    /// # Errors
    ///
    /// Returns an error for a destination without a `.mkv` extension, a nominal rate
    /// above 1000 frames per second, or an unavailable FFmpeg or FFV1 encoder.
    pub fn open_timed_ffv1(
        path: impl Into<PathBuf>,
        nominal_frame_rate: FrameRate,
    ) -> Result<Self> {
        let path = path.into();
        if !path
            .extension()
            .and_then(std::ffi::OsStr::to_str)
            .is_some_and(|extension| extension.eq_ignore_ascii_case("mkv"))
        {
            return Err(Error::InvalidArgument(
                "timed FFV1 output requires a Matroska (.mkv) destination".into(),
            ));
        }
        nominal_frame_rate.validate_timed_ffv1()?;
        let numerator = nominal_frame_rate.numerator();
        let denominator = nominal_frame_rate.denominator();
        let mut writer = Self::open(path, VideoCodec::Ffv1, TimeBase::new(1, 1000)?)?;
        writer.timed = Some(TimedMatroska {
            nominal_frame_rate: Rational::new(numerator as i32, denominator as i32),
            require_contiguous: !(1000 * u64::from(denominator))
                .is_multiple_of(u64::from(numerator)),
            last_end: None,
            pending_durations: HashMap::new(),
        });
        Ok(writer)
    }

    /// Encodes a frame with its envelope timestamp as the packet presentation timestamp.
    pub fn write_envelope(&mut self, envelope: &FrameEnvelope) -> Result<()> {
        if self.timed.is_some() {
            return Err(Error::InvalidArgument(
                "timed FFV1 frames require an explicit end timestamp".into(),
            ));
        }
        let pts = self.time_base.ticks(envelope.pts_seconds)?;
        self.write_frame(envelope, pts, None)
    }

    /// Writes the half-open presentation interval `[envelope.pts_seconds, end_seconds)`.
    ///
    /// Both timestamps are absolute seconds on the nonnegative millisecond grid
    /// (for example, `0.042` for 42 ms). The final interval end defines the
    /// last frame's presentation bound. Complete the stream with [`Self::finish`].
    ///
    /// # Errors
    ///
    /// Rejects timestamp-only writers, invalid frames, nonfinite or off-grid timestamps,
    /// timestamps outside 0 through 2^42 ms, nonpositive spans and overlaps. Gaps are
    /// also invalid when the nominal period has a fractional millisecond part.
    /// Correct an invalid frame or interval and retry. Startup, encoder or mux failures
    /// and overflow of the 64 pending packet slots permanently invalidate the writer.
    pub fn write_envelope_with_end(
        &mut self,
        envelope: &FrameEnvelope,
        end_seconds: f64,
    ) -> Result<()> {
        let timed = self.timed.as_ref().ok_or_else(|| {
            Error::InvalidArgument("explicit frame ends require the timed FFV1 writer".into())
        })?;
        let pts = exact_millisecond_tick(envelope.pts_seconds)?;
        let end = exact_millisecond_tick(end_seconds)?;
        if end <= pts || timed.last_end.is_some_and(|last_end| pts < last_end) {
            return Err(Error::InvalidArgument(
                "timed FFV1 frame intervals must be positive and must not overlap".into(),
            ));
        }
        if timed.require_contiguous && timed.last_end.is_some_and(|last_end| pts != last_end) {
            return Err(Error::InvalidArgument(
                "timed FFV1 frame intervals must be contiguous for fractional millisecond periods"
                    .into(),
            ));
        }
        if timed.pending_durations.len() >= MAX_PENDING_TIMED_PACKETS {
            self.failed = true;
            return Err(Error::EncoderFailed(
                "timed FFV1 encoder exceeded the pending packet limit".into(),
            ));
        }
        self.write_frame(envelope, pts, Some(end))
    }

    fn write_frame(&mut self, envelope: &FrameEnvelope, pts: i64, end: Option<i64>) -> Result<()> {
        if self.failed {
            return Err(Error::EncoderFailed("packet writer has failed".into()));
        }
        let frame = envelope.packed()?;
        frame.validate()?;
        if frame.pixel_format != PixelFormat::Rgba8 {
            return Err(Error::UnsupportedWriterPixelFormat {
                actual: frame.pixel_format,
            });
        }
        if self.last_pts.is_some_and(|previous| pts <= previous) {
            return Err(Error::VariableFrameRate);
        }
        if self.output.is_none()
            && let Err(error) = self.start(frame)
        {
            self.failed = true;
            return Err(error);
        }
        let (width, height) = (
            self.width.expect("packet writer width initialized"),
            self.height.expect("packet writer height initialized"),
        );
        if (width, height) != (frame.width, frame.height) {
            return Err(Error::OutputFrameDimensionsChanged {
                expected_width: width,
                expected_height: height,
                actual_width: frame.width,
                actual_height: frame.height,
            });
        }
        let mut encoded_frame = frame::Video::new(format::Pixel::BGRA, width, height);
        let stride = encoded_frame.stride(0);
        let target = encoded_frame.data_mut(0);
        for row in 0..height as usize {
            let source =
                &frame.pixels[row * frame.width as usize * 4..(row + 1) * frame.width as usize * 4];
            let destination = &mut target[row * stride..row * stride + source.len()];
            let (source_pixels, _) = source.as_chunks::<4>();
            let (destination_pixels, _) = destination.as_chunks_mut::<4>();
            for (source, destination) in source_pixels.iter().zip(destination_pixels) {
                destination.copy_from_slice(&[source[2], source[1], source[0], source[3]]);
            }
        }
        encoded_frame.set_pts(Some(pts));
        encoded_frame.set_kind(picture::Type::None);
        let encoder = self.encoder.as_mut().expect("packet encoder initialized");
        if let Err(error) = encoder.send_frame(&encoded_frame) {
            self.failed = true;
            return Err(Error::EncoderFailed(error.to_string()));
        }
        if let (Some(timed), Some(end)) = (&mut self.timed, end) {
            timed.pending_durations.insert(pts, end - pts);
            timed.last_end = Some(end);
        }
        if let Err(error) = self.drain_packets(false) {
            self.failed = true;
            return Err(error);
        }
        self.last_pts = Some(pts);
        Ok(())
    }

    /// Flushes the encoder and writes the container trailer.
    pub fn finish(mut self) -> Result<()> {
        if self.failed {
            return Err(Error::EncoderFailed("packet writer has failed".into()));
        }
        let Some(encoder) = self.encoder.as_mut() else {
            return Err(Error::EncoderFailed(
                "packet writer received no frames".into(),
            ));
        };
        encoder
            .send_eof()
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        self.drain_packets(true)?;
        if self
            .timed
            .as_ref()
            .is_some_and(|timed| !timed.pending_durations.is_empty())
        {
            return Err(Error::EncoderFailed(
                "timed FFV1 encoder did not return a packet for every frame".into(),
            ));
        }
        self.output
            .as_mut()
            .expect("output initialized")
            .write_trailer()
            .map_err(|error| Error::EncoderFailed(error.to_string()))
    }

    fn start(&mut self, frame: &PackedImage) -> Result<()> {
        let mut output =
            format::output(&self.path).map_err(|error| Error::EncoderFailed(error.to_string()))?;
        let codec_id = self
            .codec
            .id()
            .unwrap_or_else(|| output.format().codec(&self.path, media::Type::Video));
        let codec = encoder::find(codec_id).ok_or_else(|| Error::EncoderUnavailable {
            codec: self.codec.to_string(),
        })?;
        let global_header = output
            .format()
            .flags()
            .contains(format::Flags::GLOBAL_HEADER);
        let stream_index;
        let mut context = codec::context::Context::new_with_codec(codec)
            .encoder()
            .video()
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        let rational = Rational::new(
            self.time_base.numerator() as i32,
            self.time_base.denominator() as i32,
        );
        context.set_width(frame.width);
        context.set_height(frame.height);
        context.set_format(format::Pixel::BGRA);
        context.set_time_base(rational);
        let nominal_frame_rate = self.timed.as_ref().map_or_else(
            || {
                Rational::new(
                    self.time_base.denominator() as i32,
                    self.time_base.numerator() as i32,
                )
            },
            |timed| timed.nominal_frame_rate,
        );
        context.set_frame_rate(Some(nominal_frame_rate));
        if global_header {
            context.set_flags(codec::Flags::GLOBAL_HEADER);
        }
        let opened = context
            .open_as(codec)
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        {
            let mut stream = output
                .add_stream(codec)
                .map_err(|error| Error::EncoderFailed(error.to_string()))?;
            stream.set_parameters(&opened);
            stream.set_time_base(rational);
            if self.timed.is_some() {
                stream.set_avg_frame_rate(nominal_frame_rate);
            }
            stream_index = stream.index();
        }
        self.stream_index = stream_index;
        output
            .write_header()
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        if self.timed.is_some()
            && (opened.time_base() != rational
                || output
                    .stream(stream_index)
                    .expect("stream initialized")
                    .time_base()
                    != rational)
        {
            return Err(Error::EncoderFailed(
                "timed FFV1 output did not retain the millisecond time base".into(),
            ));
        }
        self.width = Some(frame.width);
        self.height = Some(frame.height);
        self.encoder = Some(opened);
        self.output = Some(output);
        Ok(())
    }

    fn drain_packets(&mut self, flushing: bool) -> Result<()> {
        let encoder = self.encoder.as_mut().expect("packet encoder initialized");
        let output = self.output.as_mut().expect("output initialized");
        let mut packet = ffmpeg_next::Packet::empty();
        loop {
            match encoder.receive_packet(&mut packet) {
                Ok(()) => {}
                Err(ffmpeg_next::Error::Other { errno: EAGAIN }) if !flushing => return Ok(()),
                Err(ffmpeg_next::Error::Eof) if flushing => return Ok(()),
                Err(error) => return Err(Error::EncoderFailed(error.to_string())),
            }
            if let Some(timed) = &mut self.timed {
                let duration = packet
                    .pts()
                    .and_then(|pts| timed.pending_durations.remove(&pts))
                    .ok_or_else(|| {
                        Error::EncoderFailed(
                            "timed FFV1 packet has no matching presentation interval".into(),
                        )
                    })?;
                packet.set_duration(duration);
            }
            packet.set_stream(self.stream_index);
            packet.rescale_ts(
                encoder.time_base(),
                output
                    .stream(self.stream_index)
                    .expect("stream initialized")
                    .time_base(),
            );
            packet
                .write_interleaved(output)
                .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        }
    }
}

fn exact_millisecond_tick(seconds: f64) -> Result<i64> {
    let tick = (seconds * 1000.0).round();
    if !seconds.is_finite() || seconds < 0.0 || tick > MAX_TIMED_TICK as f64 {
        return Err(Error::InvalidArgument(
            "timed FFV1 timestamp is outside the supported millisecond range".into(),
        ));
    }
    let expected = tick / 1000.0;
    let representation_tolerance = 2.0 * (expected.next_up() - expected);
    if (seconds - expected).abs() > representation_tolerance {
        return Err(Error::InvalidArgument(
            "timed FFV1 timestamps must be on the millisecond grid".into(),
        ));
    }
    Ok(tick as i64)
}

impl FrameSink for VideoPacketWriter {
    fn write_envelope(&mut self, envelope: &FrameEnvelope) -> Result<()> {
        Self::write_envelope(self, envelope)
    }
}

impl Drop for VideoPacketWriter {
    fn drop(&mut self) {
        if self.output.is_some() {
            let _ = self.output.take();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::process::Command;

    use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace};

    use super::*;
    use crate::{FramePayload, PackedImage};

    #[test]
    fn packet_writer_preserves_rational_pts_without_staging_files() -> Result<()> {
        if Command::new("ffprobe").arg("-version").status().is_err() {
            return Ok(());
        }
        let path =
            std::env::temp_dir().join(format!("motionforge-packet-vfr-{}.nut", std::process::id()));
        let mut writer =
            VideoPacketWriter::open(&path, VideoCodec::Ffv1, TimeBase::new(1, 1_000_000)?)?;
        for (index, pts) in [(0, 0.0), (1, 1.0 / 7.0), (2, 5.0 / 7.0)] {
            writer.write_envelope(&FrameEnvelope::new(
                index,
                pts,
                FramePayload::Packed(PackedImage {
                    width: 2,
                    height: 2,
                    pixel_format: PixelFormat::Rgba8,
                    color: ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                    pixels: [index as u8 * 20, 30, 200, 255].repeat(4),
                }),
            )?)?;
        }
        writer.finish()?;
        let probe = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "packet=pts_time",
                "-of",
                "csv=p=0",
            ])
            .arg(&path)
            .output()?;
        let pts = String::from_utf8_lossy(&probe.stdout)
            .lines()
            .filter_map(|line| line.parse::<f64>().ok())
            .collect::<Vec<_>>();
        assert!(pts.len() >= 3, "packet PTS missing: {pts:?}");
        assert!((pts[0] - 0.0).abs() < 0.002, "{pts:?}");
        assert!((pts[1] - 1.0 / 7.0).abs() < 0.000002, "{pts:?}");
        assert!((pts[2] - 5.0 / 7.0).abs() < 0.000002, "{pts:?}");
        let _ = std::fs::remove_file(path);
        Ok(())
    }
}
