use std::{
    fs,
    io::Write,
    path::PathBuf,
    process::{Child, ChildStdin, Command, Stdio},
};

use motionforge_core::ColorSpace;

use crate::{
    Error, FrameEnvelope, FrameRate, Output, PackedImage, PixelFormat, Result, VideoCodec,
};

/// Accepts processed frames and writes a media output.
pub trait FrameSink {
    /// Writes one packed or document envelope according to the sink's capabilities.
    fn write_envelope(&mut self, envelope: &FrameEnvelope) -> Result<()>;
}

/// Streaming video or image-sequence writer backed by the installed FFmpeg binary.
pub struct FrameWriter {
    output: Output,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    width: Option<u32>,
    height: Option<u32>,
    last_pts_seconds: Option<f64>,
    vfr_dir: Option<PathBuf>,
    vfr_frames: Vec<VfrFrame>,
}

struct VfrFrame {
    path: PathBuf,
    pts_seconds: f64,
}

impl FrameWriter {
    /// Creates a writer. The encoder is initialized from the first frame's dimensions.
    pub fn open(output: Output) -> Result<Self> {
        if let Output::Sequence { format, .. } = &output
            && *format != crate::SequenceFormat::Png
        {
            return Err(Error::UnsupportedSequenceFormat { format: *format });
        }
        if let Output::Video { codec, .. } | Output::VideoVfr { codec, .. } = &output {
            codec.require_available()?;
        }
        Ok(Self {
            output,
            child: None,
            stdin: None,
            width: None,
            height: None,
            last_pts_seconds: None,
            vfr_dir: None,
            vfr_frames: Vec::new(),
        })
    }

    /// Flushes the encoder, writes the trailer and verifies FFmpeg exited successfully.
    pub fn finish(mut self) -> Result<()> {
        if matches!(&self.output, Output::VideoVfr { .. }) {
            return self.finish_vfr();
        }
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let status = child.wait()?;
            if !status.success() {
                return Err(Error::WriterFailed(format!("exit status {status}")));
            }
        }
        Ok(())
    }

    fn start(&mut self, frame: &PackedImage) -> Result<()> {
        let (frame_rate, destination, codec) = match &self.output {
            Output::Video {
                path,
                frame_rate,
                codec,
            } => (*frame_rate, path, Some(*codec)),
            Output::Sequence {
                pattern,
                frame_rate,
                start_number,
                ..
            } => {
                let mut command = base_command(frame, *frame_rate);
                command
                    .arg("-start_number")
                    .arg(start_number.to_string())
                    .arg(pattern);
                return self.spawn(command, frame);
            }
            Output::VideoVfr { .. } => {
                return Err(Error::WriterFailed(
                    "VFR output must use its timestamp-aware frame path".into(),
                ));
            }
        };
        let mut command = base_command(frame, frame_rate);
        if let Some(codec) = codec.and_then(VideoCodec::ffmpeg_name) {
            command.args(["-c:v", codec]);
        }
        command.arg(destination);
        self.spawn(command, frame)
    }

    fn write_vfr(&mut self, envelope: &FrameEnvelope) -> Result<()> {
        let frame = envelope.packed()?;
        frame.validate()?;
        if frame.pixel_format != PixelFormat::Rgba8 {
            return Err(Error::UnsupportedWriterPixelFormat {
                actual: frame.pixel_format,
            });
        }
        if let Some(previous) = self.last_pts_seconds
            && envelope.pts_seconds <= previous
        {
            return Err(Error::VariableFrameRate);
        }
        match (self.width, self.height) {
            (None, None) => {
                self.width = Some(frame.width);
                self.height = Some(frame.height);
            }
            (Some(width), Some(height)) if (width, height) == (frame.width, frame.height) => {}
            (Some(width), Some(height)) => {
                return Err(Error::OutputFrameDimensionsChanged {
                    expected_width: width,
                    expected_height: height,
                    actual_width: frame.width,
                    actual_height: frame.height,
                });
            }
            _ => unreachable!("frame dimensions are initialized together"),
        }
        let directory = if let Some(directory) = &self.vfr_dir {
            directory.clone()
        } else {
            let directory = std::env::temp_dir().join(format!(
                "motionforge-vfr-{}-{}",
                std::process::id(),
                self.vfr_frames.len()
            ));
            fs::create_dir(&directory)?;
            self.vfr_dir = Some(directory.clone());
            directory
        };
        let image_path = directory.join(format!("frame-{:08}.png", self.vfr_frames.len()));
        let mut command = Command::new("ffmpeg");
        command
            .args([
                "-y",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgba",
                "-video_size",
            ])
            .arg(format!("{}x{}", frame.width, frame.height))
            .args(color_arguments(frame))
            .args(["-i", "pipe:0", "-frames:v", "1"])
            .arg(&image_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = command.spawn()?;
        child
            .stdin
            .take()
            .ok_or_else(|| Error::WriterFailed("FFmpeg VFR frame has no stdin".into()))?
            .write_all(&frame.pixels)?;
        let status = child.wait()?;
        if !status.success() {
            return Err(Error::WriterFailed(format!(
                "FFmpeg VFR frame failed: {status}"
            )));
        }
        self.vfr_frames.push(VfrFrame {
            path: image_path,
            pts_seconds: envelope.pts_seconds,
        });
        self.last_pts_seconds = Some(envelope.pts_seconds);
        Ok(())
    }

    fn finish_vfr(mut self) -> Result<()> {
        let directory = self
            .vfr_dir
            .take()
            .ok_or_else(|| Error::WriterFailed("VFR output received no frames".into()))?;
        let result = (|| {
            let path = match &self.output {
                Output::VideoVfr { path, .. } => path,
                _ => unreachable!("finish_vfr is only called for VFR output"),
            };
            let first_pts = self.vfr_frames[0].pts_seconds;
            let fallback_duration = self
                .vfr_frames
                .windows(2)
                .next()
                .map(|frames| frames[1].pts_seconds - frames[0].pts_seconds)
                .unwrap_or(1.0 / 24.0);
            let mut manifest = String::from("ffconcat version 1.0\n");
            for (index, frame) in self.vfr_frames.iter().enumerate() {
                manifest.push_str("file '");
                manifest.push_str(&escape_concat_path(&frame.path));
                manifest.push_str("'\n");
                let duration = self
                    .vfr_frames
                    .get(index + 1)
                    .map_or(fallback_duration, |next| {
                        next.pts_seconds - frame.pts_seconds
                    });
                if duration <= 0.0 || !duration.is_finite() {
                    return Err(Error::VariableFrameRate);
                }
                manifest.push_str(&format!("duration {duration:.12}\n"));
            }
            let last = self.vfr_frames.last().expect("non-empty VFR frames");
            manifest.push_str("file '");
            manifest.push_str(&escape_concat_path(&last.path));
            manifest.push_str("'\n");
            let manifest_path = directory.join("frames.ffconcat");
            fs::write(&manifest_path, manifest)?;
            let codec = match self.output {
                Output::VideoVfr { codec, .. } => codec,
                _ => unreachable!("finish_vfr is only called for VFR output"),
            };
            let mut command = Command::new("ffmpeg");
            command
                .args(["-y", "-itsoffset"])
                .arg(format!("{first_pts:.12}"))
                .args(["-f", "concat", "-safe", "0", "-i"])
                .arg(manifest_path)
                .args(["-fps_mode", "vfr"]);
            if let Some(codec) = codec.ffmpeg_name() {
                command.args(["-c:v", codec]);
            }
            let status = command.arg(path).status()?;
            if !status.success() {
                return Err(Error::WriterFailed(format!("VFR FFmpeg failed: {status}")));
            }
            Ok(())
        })();
        let _ = fs::remove_dir_all(&directory);
        result
    }

    fn spawn(&mut self, mut command: Command, frame: &PackedImage) -> Result<()> {
        let mut child = command.stdin(Stdio::piped()).spawn()?;
        self.stdin = child.stdin.take();
        self.child = Some(child);
        self.width = Some(frame.width);
        self.height = Some(frame.height);
        Ok(())
    }
}

impl FrameSink for FrameWriter {
    fn write_envelope(&mut self, envelope: &FrameEnvelope) -> Result<()> {
        if matches!(&self.output, Output::VideoVfr { .. }) {
            return self.write_vfr(envelope);
        }
        let frame = envelope.packed()?;
        frame.validate()?;
        if frame.pixel_format != PixelFormat::Rgba8 {
            return Err(Error::UnsupportedWriterPixelFormat {
                actual: frame.pixel_format,
            });
        }
        if self.child.is_none() {
            self.start(frame)?;
        }
        let (expected_width, expected_height) = match (self.width, self.height) {
            (Some(width), Some(height)) => (width, height),
            _ => {
                return Err(Error::WriterFailed(
                    "writer process started without frame dimensions".into(),
                ));
            }
        };
        if (expected_width, expected_height) != (frame.width, frame.height) {
            return Err(Error::OutputFrameDimensionsChanged {
                expected_width,
                expected_height,
                actual_width: frame.width,
                actual_height: frame.height,
            });
        }
        if let Some(previous) = self.last_pts_seconds {
            let frame_rate = self.output_frame_rate();
            let expected_delta =
                f64::from(frame_rate.denominator()) / f64::from(frame_rate.numerator());
            let timestamp_resolution =
                2.0 * f64::EPSILON * envelope.pts_seconds.abs().max(previous.abs());
            let tolerance = (expected_delta * 0.0025)
                .min(1e-4)
                .max(timestamp_resolution);
            let actual_delta = envelope.pts_seconds - previous;
            if tolerance >= expected_delta * 0.5
                || (actual_delta - expected_delta).abs() > tolerance
            {
                return Err(Error::VariableFrameRate);
            }
        }
        let stdin = self
            .stdin
            .as_mut()
            .ok_or_else(|| Error::WriterFailed("writer process has no stdin after start".into()))?;
        stdin.write_all(&frame.pixels)?;
        self.last_pts_seconds = Some(envelope.pts_seconds);
        Ok(())
    }
}

impl FrameWriter {
    fn output_frame_rate(&self) -> FrameRate {
        match &self.output {
            Output::Video { frame_rate, .. } | Output::Sequence { frame_rate, .. } => *frame_rate,
            Output::VideoVfr { .. } => unreachable!("VFR output has no constant frame rate"),
        }
    }
}

fn escape_concat_path(path: &std::path::Path) -> String {
    path.to_string_lossy().replace('\'', "'\\''")
}

fn base_command(frame: &PackedImage, frame_rate: FrameRate) -> Command {
    let mut command = Command::new("ffmpeg");
    command
        .args([
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
        ])
        .arg(format!("{}x{}", frame.width, frame.height))
        .arg("-framerate")
        .arg(format!(
            "{}/{}",
            frame_rate.numerator(),
            frame_rate.denominator()
        ))
        .args(color_arguments(frame))
        .args(["-i", "pipe:0"]);
    command
}

fn color_arguments(frame: &PackedImage) -> [&'static str; 6] {
    match frame.color.color_space {
        ColorSpace::Rec2020 => [
            "-colorspace",
            "bt2020nc",
            "-color_primaries",
            "bt2020",
            "-color_trc",
            "bt2020-10",
        ],
        ColorSpace::Srgb | ColorSpace::Linear | ColorSpace::Rec709 => [
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
        ],
    }
}

#[cfg(test)]
mod tests {
    use std::{fs, process::Command};

    use super::*;
    use crate::{FramePayload, PixelFormat, SequenceFormat};
    use motionforge_core::{AlphaMode, ColorMetadata, ColorSpace};

    fn frame(index: u64) -> FrameEnvelope {
        FrameEnvelope::new(
            index,
            index as f64 / 24.0,
            FramePayload::Packed(PackedImage {
                width: 2,
                height: 2,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: [255, 0, 0, 255].repeat(4),
            }),
        )
        .unwrap()
    }

    #[test]
    fn writes_video_and_png_sequence() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").status().is_err() {
            return Ok(());
        }

        let stem = std::env::temp_dir().join(format!("motionforge-writer-{}", std::process::id()));
        let video = stem.with_extension("mkv");
        let pattern = stem.with_file_name(format!(
            "{}-%03d.png",
            stem.file_name().unwrap().to_string_lossy()
        ));
        let fps = FrameRate::new(24, 1)?;

        let mut video_writer = FrameWriter::open(Output::Video {
            path: video.clone(),
            frame_rate: fps,
            codec: VideoCodec::Ffv1,
        })?;
        video_writer.write_envelope(&frame(0))?;
        video_writer.write_envelope(&frame(1))?;
        video_writer.finish()?;
        assert!(video.metadata()?.len() > 0);

        let mut sequence_writer = FrameWriter::open(Output::Sequence {
            pattern: pattern.clone(),
            format: SequenceFormat::Png,
            frame_rate: fps,
            start_number: 1,
        })?;
        sequence_writer.write_envelope(&frame(0))?;
        sequence_writer.write_envelope(&frame(1))?;
        sequence_writer.finish()?;
        assert!(
            stem.with_file_name(format!(
                "{}-001.png",
                stem.file_name().unwrap().to_string_lossy()
            ))
            .is_file()
        );
        assert!(
            stem.with_file_name(format!(
                "{}-002.png",
                stem.file_name().unwrap().to_string_lossy()
            ))
            .is_file()
        );

        fs::remove_file(video)?;
        fs::remove_file(stem.with_file_name(format!(
            "{}-001.png",
            stem.file_name().unwrap().to_string_lossy()
        )))?;
        fs::remove_file(stem.with_file_name(format!(
            "{}-002.png",
            stem.file_name().unwrap().to_string_lossy()
        )))?;
        Ok(())
    }

    #[test]
    fn rejects_variable_timestamps_for_constant_rate_outputs() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").status().is_err() {
            return Ok(());
        }
        let fps = FrameRate::new(24, 1)?;
        let path = std::env::temp_dir().join(format!(
            "motionforge-vfr-{}-{}.mkv",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let mut writer = FrameWriter::open(Output::Video {
            path: path.clone(),
            frame_rate: fps,
            codec: VideoCodec::Ffv1,
        })?;
        writer.write_envelope(&frame(0))?;
        let variable = FrameEnvelope::new(
            1,
            0.2,
            FramePayload::Packed(PackedImage {
                width: 2,
                height: 2,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: [255, 0, 0, 255].repeat(4),
            }),
        )?;
        assert!(matches!(
            writer.write_envelope(&variable),
            Err(Error::VariableFrameRate)
        ));
        writer.finish()?;
        let _ = fs::remove_file(path);
        Ok(())
    }

    #[test]
    fn rejects_duplicate_timestamps_at_high_constant_frame_rates() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").status().is_err() {
            return Ok(());
        }
        let stem = std::env::temp_dir().join(format!(
            "motionforge-high-fps-{}-{}",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let pattern = stem.with_file_name(format!(
            "{}-%03d.png",
            stem.file_name().unwrap().to_string_lossy()
        ));
        let rate = FrameRate::new(20_000, 1)?;
        let mut writer = FrameWriter::open(Output::Sequence {
            pattern: pattern.clone(),
            format: SequenceFormat::Png,
            frame_rate: rate,
            start_number: 1,
        })?;
        writer.write_envelope(&frame(0))?;
        let duplicate = FrameEnvelope::new(
            1,
            0.0,
            FramePayload::Packed(PackedImage {
                width: 2,
                height: 2,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: [255, 0, 0, 255].repeat(4),
            }),
        )?;
        let result = writer.write_envelope(&duplicate);
        let valid_high_rate_frame = FrameEnvelope::new(
            1,
            1.0 / 20_000.0,
            FramePayload::Packed(PackedImage {
                width: 2,
                height: 2,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Srgb,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: [255, 0, 0, 255].repeat(4),
            }),
        )?;
        writer.write_envelope(&valid_high_rate_frame)?;
        writer.finish()?;
        for index in 1..=2 {
            let path = stem.with_file_name(format!(
                "{}-{index:03}.png",
                stem.file_name().unwrap().to_string_lossy()
            ));
            let _ = fs::remove_file(path);
        }
        assert!(matches!(result, Err(Error::VariableFrameRate)));
        Ok(())
    }

    #[test]
    fn preserves_irregular_timestamps_in_vfr_output() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").status().is_err()
            || Command::new("ffprobe").arg("-version").status().is_err()
        {
            return Ok(());
        }
        let path = std::env::temp_dir().join(format!(
            "motionforge-vfr-roundtrip-{}-{}.mkv",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let mut writer = FrameWriter::open(Output::VideoVfr {
            path: path.clone(),
            codec: VideoCodec::Ffv1,
        })?;
        for (index, pts) in [(0, 0.0), (1, 0.12), (2, 0.52)] {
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
                    pixels: [index as u8 * 40, 0, 255, 255].repeat(4),
                }),
            )?)?;
        }
        writer.finish()?;
        let output = Command::new("ffprobe")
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
        let timestamps = String::from_utf8_lossy(&output.stdout)
            .lines()
            .filter_map(|line| line.trim().parse::<f64>().ok())
            .collect::<Vec<_>>();
        assert!(timestamps.len() >= 3, "ffprobe returned {timestamps:?}");
        assert!(
            (timestamps[1] - timestamps[0] - 0.12).abs() < 0.01,
            "{timestamps:?}"
        );
        assert!(
            (timestamps[2] - timestamps[1] - 0.4).abs() < 0.01,
            "{timestamps:?}"
        );
        let _ = fs::remove_file(path);
        Ok(())
    }

    #[test]
    fn rejects_sequence_formats_without_an_encoder_mapping() {
        let result = FrameWriter::open(Output::Sequence {
            pattern: std::env::temp_dir().join("motionforge-%03d.exr"),
            format: SequenceFormat::Exr,
            frame_rate: FrameRate::new(24, 1).unwrap(),
            start_number: 1,
        });
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("unsupported sequence format was accepted"),
        };
        assert!(matches!(
            error,
            Error::UnsupportedSequenceFormat {
                format: SequenceFormat::Exr
            }
        ));
    }

    #[test]
    fn rejects_document_envelopes_before_starting_ffmpeg() -> Result<()> {
        let path = std::env::temp_dir().join("motionforge-invalid-frame.mkv");
        let mut writer = FrameWriter::open(Output::Video {
            path,
            frame_rate: FrameRate::new(24, 1)?,
            codec: VideoCodec::Ffv1,
        })?;
        let document = crate::ImageDocument::new(
            1,
            1,
            vec![crate::ImageLayer::new(
                "beauty",
                1,
                1,
                vec![crate::ImageChannel::new(
                    "R",
                    crate::ExrSampleType::Float,
                    vec![1.0],
                )],
            )],
        )?;
        let document_envelope = FrameEnvelope::new(0, 0.0, FramePayload::Document(document))?;
        assert!(matches!(
            writer.write_envelope(&document_envelope),
            Err(Error::PackedFrameRequired)
        ));
        Ok(())
    }
}
