use std::path::PathBuf;

use ffmpeg_next::{Rational, codec, encoder, format, frame, media, picture};

use crate::{
    Error, FrameEnvelope, FrameSink, PackedImage, PixelFormat, Result, TimeBase, VideoCodec,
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
}

impl VideoPacketWriter {
    /// Creates a lazy packet writer. The codec and output stream are opened on the first frame.
    pub fn open(path: impl Into<PathBuf>, codec: VideoCodec, time_base: TimeBase) -> Result<Self> {
        ffmpeg_next::init().map_err(|error| Error::EncoderFailed(error.to_string()))?;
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
        })
    }

    /// Encodes a frame with its envelope timestamp as the packet presentation timestamp.
    pub fn write_envelope(&mut self, envelope: &FrameEnvelope) -> Result<()> {
        let frame = envelope.packed()?;
        frame.validate()?;
        if frame.pixel_format != PixelFormat::Rgba8 {
            return Err(Error::UnsupportedWriterPixelFormat {
                actual: frame.pixel_format,
            });
        }
        let pts = self.time_base.ticks(envelope.pts_seconds)?;
        if self.last_pts.is_some_and(|previous| pts <= previous) {
            return Err(Error::VariableFrameRate);
        }
        if self.output.is_none() {
            self.start(frame)?;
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
        encoder
            .send_frame(&encoded_frame)
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        self.drain_packets()?;
        self.last_pts = Some(pts);
        Ok(())
    }

    /// Flushes the encoder and writes the container trailer.
    pub fn finish(mut self) -> Result<()> {
        let Some(mut encoder) = self.encoder.take() else {
            return Err(Error::EncoderFailed(
                "packet writer received no frames".into(),
            ));
        };
        encoder
            .send_eof()
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        let mut packet = ffmpeg_next::Packet::empty();
        while encoder.receive_packet(&mut packet).is_ok() {
            packet.set_stream(self.stream_index);
            packet.rescale_ts(
                Rational::new(
                    self.time_base.numerator() as i32,
                    self.time_base.denominator() as i32,
                ),
                Rational::new(
                    self.time_base.numerator() as i32,
                    self.time_base.denominator() as i32,
                ),
            );
            packet
                .write_interleaved(self.output.as_mut().expect("output initialized"))
                .map_err(|error| Error::EncoderFailed(error.to_string()))?;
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
        context.set_frame_rate(Some(Rational::new(
            self.time_base.denominator() as i32,
            self.time_base.numerator() as i32,
        )));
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
            stream_index = stream.index();
        }
        self.stream_index = stream_index;
        output
            .write_header()
            .map_err(|error| Error::EncoderFailed(error.to_string()))?;
        self.width = Some(frame.width);
        self.height = Some(frame.height);
        self.encoder = Some(opened);
        self.output = Some(output);
        Ok(())
    }

    fn drain_packets(&mut self) -> Result<()> {
        let encoder = self.encoder.as_mut().expect("packet encoder initialized");
        let output = self.output.as_mut().expect("output initialized");
        let mut packet = ffmpeg_next::Packet::empty();
        while encoder.receive_packet(&mut packet).is_ok() {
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
        Ok(())
    }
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

    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace};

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
