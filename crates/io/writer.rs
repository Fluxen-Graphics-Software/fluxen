use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
};

use ffmpeg_next::{Dictionary, Packet, Rational, codec, encoder, ffi, format, frame, util::color};
use fluxen_core::ColorSpace;

use crate::{
    Error, FrameEnvelope, FrameRate, Output, PackedImage, PixelFormat, Result, TimeBase, VideoCodec,
};

const PNG_COMPRESSION_LEVEL: usize = 1;
const PNG_PREDICTOR: &str = "up";

/// Accepts processed frames and writes a media output.
pub trait FrameSink {
    /// Writes one packed or document envelope according to the sink's capabilities.
    fn write_envelope(&mut self, envelope: &FrameEnvelope) -> Result<()>;
}

/// Writes still PNGs using the linked FFmpeg codec when available. Falls back to the
/// installed FFmpeg executable, which also handles streaming videos and image sequences.
pub struct FrameWriter {
    output: Output,
    audio_copy_stage: bool,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    width: Option<u32>,
    height: Option<u32>,
    last_pts_seconds: Option<f64>,
    vfr_dir: Option<PathBuf>,
    vfr_frames: Vec<VfrFrame>,
    image_frames_written: u8,
}

struct VfrFrame {
    path: PathBuf,
    pts_millis: i64,
}

fn reserve_vfr_directory() -> Result<PathBuf> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    loop {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("motionforge-vfr-{}-{id}", std::process::id()));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        if let Some(directory) = &self.vfr_dir {
            let _ = fs::remove_dir_all(directory);
        }
    }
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
        if let Output::Image { path, format } = &output {
            let extension = path.extension().and_then(|extension| extension.to_str());
            let expected_extension = format.extension();
            if !extension
                .is_some_and(|extension| extension.eq_ignore_ascii_case(expected_extension))
            {
                return Err(Error::InvalidArgument(format!(
                    "still-image format {format:?} requires a .{expected_extension} extension"
                )));
            }
        }
        Ok(Self {
            output,
            audio_copy_stage: false,
            child: None,
            stdin: None,
            width: None,
            height: None,
            last_pts_seconds: None,
            vfr_dir: None,
            vfr_frames: Vec::new(),
            image_frames_written: 0,
        })
    }

    /// Creates a constant-rate video stage for a subsequent encoded audio copy.
    ///
    /// Requests encoding without B-frames so containers such as Matroska can expose
    /// the stage's decode timestamps directly. Audio is copied in a separate operation.
    pub fn open_for_audio_copy(output: Output) -> Result<Self> {
        if !matches!(output, Output::Video { .. }) {
            return Err(Error::InvalidArgument(
                "an audio-copy video stage requires a constant-rate video output".into(),
            ));
        }
        let mut writer = Self::open(output)?;
        writer.audio_copy_stage = true;
        Ok(writer)
    }

    /// Verifies still-image cardinality or flushes streaming output and checks its encoder.
    pub fn finish(mut self) -> Result<()> {
        if matches!(&self.output, Output::Image { .. }) && self.image_frames_written == 0 {
            return Err(Error::NoFramesForImageOutput);
        }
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
                configure_png_output(&mut command)
                    .arg("-start_number")
                    .arg(start_number.to_string())
                    .arg(pattern);
                return self.spawn(command, frame);
            }
            Output::Image { path, format } => {
                let mut command = base_command(frame, FrameRate::new(1, 1)?);
                match format {
                    crate::StillImageFormat::Png => {
                        configure_png_output(&mut command).args(["-frames:v", "1", "-update", "1"])
                    }
                };
                command.arg(path);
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
        if self.audio_copy_stage {
            command.args(["-bf", "0"]);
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
        let pts_millis = TimeBase::new(1, 1000)?.ticks(envelope.pts_seconds)?;
        if let Some(previous) = self.vfr_frames.last()
            && pts_millis <= previous.pts_millis
        {
            return Err(Error::VariableFrameRate);
        }
        if let (Some(width), Some(height)) = (self.width, self.height)
            && (width, height) != (frame.width, frame.height)
        {
            return Err(Error::OutputFrameDimensionsChanged {
                expected_width: width,
                expected_height: height,
                actual_width: frame.width,
                actual_height: frame.height,
            });
        }
        let directory = if let Some(directory) = &self.vfr_dir {
            directory
        } else {
            self.vfr_dir.insert(reserve_vfr_directory()?)
        };
        let image_path = directory.join(format!("frame-{:08}.png", self.vfr_frames.len()));
        let mut command = encoder_command();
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
        let written = child
            .stdin
            .take()
            .ok_or_else(|| Error::WriterFailed("FFmpeg VFR frame has no stdin".into()))
            .and_then(|mut stdin| stdin.write_all(&frame.pixels).map_err(Error::from));
        let status = child.wait()?;
        written?;
        if !status.success() {
            return Err(Error::WriterFailed(format!(
                "FFmpeg VFR frame failed: {status}"
            )));
        }
        self.width = Some(frame.width);
        self.height = Some(frame.height);
        self.vfr_frames.push(VfrFrame {
            path: image_path,
            pts_millis,
        });
        Ok(())
    }

    fn finish_vfr(&self) -> Result<()> {
        let Output::VideoVfr { path, codec } = &self.output else {
            unreachable!("finish_vfr is only called for VFR output");
        };
        let (Some(directory), Some(first)) = (&self.vfr_dir, self.vfr_frames.first()) else {
            return Err(Error::WriterFailed("VFR output received no frames".into()));
        };
        let seconds = |ms: i64| format!("{}.{:03}", ms / 1000, ms % 1000);
        let mut manifest = String::from("ffconcat version 1.0\n");
        for (index, frame) in self.vfr_frames.iter().enumerate() {
            manifest.push_str("file '");
            manifest.push_str(&escape_concat_path(&frame.path));
            // The PNG demuxer otherwise quantizes each start to a 25 fps clock.
            manifest.push_str("'\noption framerate 1000\n");
            if let Some(next) = self.vfr_frames.get(index + 1) {
                manifest.push_str("duration ");
                manifest.push_str(&seconds(next.pts_millis - frame.pts_millis));
                manifest.push('\n');
            }
        }
        let manifest_path = directory.join("frames.ffconcat");
        fs::write(&manifest_path, manifest)?;
        let mut command = encoder_command();
        command
            .args(["-y", "-itsoffset"])
            .arg(seconds(first.pts_millis))
            .args(["-f", "concat", "-safe", "0", "-i"])
            .arg(manifest_path)
            .args(["-fps_mode", "vfr", "-enc_time_base:v", "1/1000"]);
        if let Some(codec) = codec.ffmpeg_name() {
            command.args(["-c:v", codec]);
        }
        let status = command.arg(path).status()?;
        if !status.success() {
            return Err(Error::WriterFailed(format!("VFR FFmpeg failed: {status}")));
        }
        Ok(())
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
        if matches!(&self.output, Output::Image { .. }) && self.image_frames_written != 0 {
            return Err(Error::MultipleFramesForImageOutput);
        }
        let frame = envelope.packed()?;
        frame.validate()?;
        if frame.pixel_format != PixelFormat::Rgba8 {
            return Err(Error::UnsupportedWriterPixelFormat {
                actual: frame.pixel_format,
            });
        }
        if self.child.is_none() {
            if let Output::Image {
                path,
                format: crate::StillImageFormat::Png,
            } = &self.output
                && try_write_still_png(path, frame)?
            {
                self.image_frames_written = 1;
                return Ok(());
            }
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
        if matches!(&self.output, Output::Image { .. }) {
            self.image_frames_written = 1;
        }
        Ok(())
    }
}

impl FrameWriter {
    fn output_frame_rate(&self) -> FrameRate {
        match &self.output {
            Output::Video { frame_rate, .. } | Output::Sequence { frame_rate, .. } => *frame_rate,
            Output::Image { .. } => FrameRate::new(1, 1).expect("one is a valid frame rate"),
            Output::VideoVfr { .. } => unreachable!("VFR output has no constant frame rate"),
        }
    }
}

fn try_write_still_png(path: &Path, image: &PackedImage) -> Result<bool> {
    fn encoding_error(error: ffmpeg_next::Error) -> Error {
        Error::EncoderFailed(format!("PNG: {error}"))
    }

    crate::init_ffmpeg().map_err(encoding_error)?;
    let Some(png) = encoder::find(codec::Id::PNG) else {
        return Ok(false);
    };
    let mut encoder = codec::context::Context::new_with_codec(png)
        .encoder()
        .video()
        .map_err(encoding_error)?;
    encoder.set_width(image.width);
    encoder.set_height(image.height);
    encoder.set_format(format::Pixel::RGBA);
    encoder.set_time_base(Rational::new(1, 1));
    encoder.set_frame_rate(Some(Rational::new(1, 1)));
    encoder.set_threading(codec::threading::Config::count(1));
    encoder.set_compression(Some(PNG_COMPRESSION_LEVEL));
    let mut options = Dictionary::new();
    options.set("pred", PNG_PREDICTOR);
    let mut encoder = encoder.open_as_with(png, options).map_err(encoding_error)?;

    let mut native = frame::Video::empty();
    // SAFETY: The pointer comes from the live FFmpeg frame allocated above.
    if unsafe { native.as_mut_ptr().is_null() } {
        return Err(Error::EncoderFailed("PNG: frame allocation failed".into()));
    }
    native.set_format(format::Pixel::RGBA);
    native.set_width(image.width);
    native.set_height(image.height);
    // SAFETY: The frame is uniquely owned, has no backing buffers yet, and its
    // pixel format and dimensions are initialized for FFmpeg to allocate.
    let allocation = unsafe { ffi::av_frame_get_buffer(native.as_mut_ptr(), 32) };
    if allocation < 0 {
        return Err(encoding_error(ffmpeg_next::Error::from(allocation)));
    }
    let row_bytes = image.width as usize * 4;
    let stride = native.stride(0);
    for (output, input) in native
        .data_mut(0)
        .chunks_exact_mut(stride)
        .zip(image.pixels.chunks_exact(row_bytes))
    {
        output[..row_bytes].copy_from_slice(input);
    }
    let (primaries, transfer) = match image.color.color_space {
        ColorSpace::Rec2020 => (
            color::Primaries::BT2020,
            color::TransferCharacteristic::BT2020_10,
        ),
        ColorSpace::Srgb | ColorSpace::Linear | ColorSpace::Rec709 => (
            color::Primaries::BT709,
            color::TransferCharacteristic::BT709,
        ),
    };
    native.set_color_space(color::Space::RGB);
    native.set_color_range(color::Range::JPEG);
    native.set_color_primaries(primaries);
    native.set_color_transfer_characteristic(transfer);
    native.set_pts(Some(0));

    encoder.send_frame(&native).map_err(encoding_error)?;
    encoder.send_eof().map_err(encoding_error)?;
    let mut packet = Packet::empty();
    encoder
        .receive_packet(&mut packet)
        .map_err(encoding_error)?;
    match encoder.receive_packet(&mut Packet::empty()) {
        Err(ffmpeg_next::Error::Eof) => {}
        Err(error) => return Err(encoding_error(error)),
        Ok(()) => {
            return Err(Error::EncoderFailed(
                "PNG: expected one output packet".into(),
            ));
        }
    }
    let bytes = packet
        .data()
        .filter(|bytes| !bytes.is_empty())
        .ok_or_else(|| Error::EncoderFailed("PNG: encoder returned an empty packet".into()))?;
    fs::write(path, bytes)?;
    Ok(true)
}

fn escape_concat_path(path: &std::path::Path) -> String {
    path.to_string_lossy().replace('\'', "'\\''")
}

fn base_command(frame: &PackedImage, frame_rate: FrameRate) -> Command {
    let mut command = encoder_command();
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

fn encoder_command() -> Command {
    let mut command = Command::new("ffmpeg");
    command.args(["-hide_banner", "-nostats", "-loglevel", "warning"]);
    command
}

fn configure_png_output(command: &mut Command) -> &mut Command {
    command
        .args(["-c:v", "png", "-pix_fmt", "rgba", "-pred", PNG_PREDICTOR])
        .arg("-compression_level")
        .arg(PNG_COMPRESSION_LEVEL.to_string())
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
    use crate::{FrameDecoder, FramePayload, FrameStream, Input, PixelFormat, SequenceFormat};
    use fluxen_core::{AlphaMode, ColorMetadata, ColorSpace};

    fn assert_fast_png_deflate(path: &Path) -> Result<()> {
        let png = fs::read(path)?;
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        let mut offset = 8;
        let settings = loop {
            let chunk = &png[offset..offset + 8];
            let length = u32::from_be_bytes(chunk[..4].try_into().unwrap()) as usize;
            if &chunk[4..] == b"IDAT" {
                break png[offset + 9];
            }
            offset += length + 12;
        };
        assert_eq!(
            settings >> 6,
            0,
            "{path:?} must use the fast zlib compression profile"
        );
        Ok(())
    }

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
    fn still_image_writer_round_trips_one_frame_and_rejects_invalid_cardinality() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "motionforge-still-output-{}.png",
            std::process::id()
        ));
        let pixels = (0..17 * 13)
            .flat_map(|index| [index as u8, (index * 3) as u8, (index * 7) as u8, 255])
            .collect::<Vec<_>>();
        let image = FrameEnvelope::new(
            0,
            0.0,
            FramePayload::Packed(PackedImage {
                width: 17,
                height: 13,
                pixel_format: PixelFormat::Rgba8,
                color: ColorMetadata {
                    color_space: ColorSpace::Rec2020,
                    alpha_mode: AlphaMode::Straight,
                },
                pixels: pixels.clone(),
            }),
        )?;

        let mut writer = FrameWriter::open(Output::Image {
            path: path.clone(),
            format: crate::StillImageFormat::Png,
        })?;
        writer.write_envelope(&image)?;
        writer.finish()?;
        assert_fast_png_deflate(&path)?;

        {
            let input =
                format::input(&path).expect("native PNG should open for metadata inspection");
            let stream = input
                .streams()
                .best(ffmpeg_next::media::Type::Video)
                .expect("native PNG should contain a video stream");
            let video = codec::context::Context::from_parameters(stream.parameters())
                .expect("PNG metadata should initialize a codec context")
                .decoder()
                .video()
                .expect("native PNG metadata should describe a decodable image");
            assert_eq!(video.color_space(), color::Space::RGB);
            assert_eq!(video.color_range(), color::Range::JPEG);
            assert_eq!(video.color_primaries(), color::Primaries::BT2020);
            assert_eq!(
                video.color_transfer_characteristic(),
                color::TransferCharacteristic::BT2020_10
            );
        }

        let mut decoded = FrameDecoder::open(Input::video(&path))?;
        let actual = decoded
            .next_envelope()?
            .expect("encoded still should decode to one frame");
        assert_eq!(actual.descriptor()?, image.descriptor()?);
        assert_eq!(crate::read_still_rgba8(&path, None)?, image);
        let actual = actual.packed()?;
        assert_eq!((actual.width, actual.height), (17, 13));
        assert_eq!(actual.pixels, pixels);
        assert!(decoded.next_envelope()?.is_none());
        std::fs::remove_file(&path)?;

        let empty_path = path.with_file_name(format!(
            "motionforge-empty-still-output-{}.png",
            std::process::id()
        ));
        let writer = FrameWriter::open(Output::Image {
            path: empty_path.clone(),
            format: crate::StillImageFormat::Png,
        })?;
        assert!(matches!(
            writer.finish(),
            Err(crate::Error::NoFramesForImageOutput)
        ));
        assert!(!empty_path.exists());

        let second_path = path.with_file_name(format!(
            "motionforge-second-still-output-{}.png",
            std::process::id()
        ));
        let mut writer = FrameWriter::open(Output::Image {
            path: second_path.clone(),
            format: crate::StillImageFormat::Png,
        })?;
        writer.write_envelope(&image)?;
        assert!(matches!(
            writer.write_envelope(&image),
            Err(crate::Error::MultipleFramesForImageOutput)
        ));
        writer.finish()?;
        std::fs::remove_file(second_path)?;
        Ok(())
    }

    #[test]
    fn still_png_subprocess_keeps_cardinality_and_writes_one_frame() -> Result<()> {
        if Command::new("ffmpeg").arg("-version").output().is_err() {
            eprintln!("SKIP still-image subprocess test: ffmpeg executable is unavailable");
            return Ok(());
        }

        let path = std::env::temp_dir().join(format!(
            "motionforge-still-subprocess-{}.png",
            std::process::id()
        ));
        let source = frame(0);
        let mut writer = FrameWriter::open(Output::Image {
            path: path.clone(),
            format: crate::StillImageFormat::Png,
        })?;
        writer.start(source.packed()?)?;
        writer.write_envelope(&source)?;
        assert!(matches!(
            writer.write_envelope(&source),
            Err(Error::MultipleFramesForImageOutput)
        ));
        writer.finish()?;
        assert_fast_png_deflate(&path)?;

        let mut decoder = FrameDecoder::open(Input::video(&path))?;
        let result = decoder.next_envelope()?.expect("subprocess wrote one PNG");
        assert_eq!(result.packed()?.pixels, source.packed()?.pixels);
        assert!(decoder.next_envelope()?.is_none());
        drop(decoder);
        fs::remove_file(path)?;
        Ok(())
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
        for index in 0..30 {
            video_writer.write_envelope(&frame(index))?;
        }
        video_writer.finish()?;
        assert!(video.metadata()?.len() > 0);

        let mut decoded = crate::FrameDecoder::open(Input::video(&video))?;
        let source_end = decoded
            .source_end_pts_seconds()
            .expect("FFV1 Matroska fixture should expose stream duration");
        println!("FFV1 stream end PTS seconds: {source_end:.9}");
        assert_eq!(source_end, 1.25, "container reports the exact end PTS");
        assert!(
            (source_end - 1.25).abs() < 0.002,
            "end PTS {source_end} should include the last frame interval"
        );
        let mut decoded_count = 0;
        while decoded.next_envelope()?.is_some() {
            decoded_count += 1;
        }
        assert_eq!(decoded_count, 30);

        let mut sequence_writer = FrameWriter::open(Output::Sequence {
            pattern: pattern.clone(),
            format: SequenceFormat::Png,
            frame_rate: fps,
            start_number: 1,
        })?;
        sequence_writer.write_envelope(&frame(0))?;
        sequence_writer.write_envelope(&frame(1))?;
        sequence_writer.finish()?;
        assert_fast_png_deflate(&stem.with_file_name(format!(
            "{}-001.png",
            stem.file_name().unwrap().to_string_lossy()
        )))?;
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
    fn dropping_a_vfr_writer_removes_its_unpublished_frames() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "motionforge-vfr-abandoned-{}.mkv",
            std::process::id()
        ));
        let output = Output::VideoVfr {
            path: path.clone(),
            codec: VideoCodec::Ffv1,
        };
        assert!(matches!(
            FrameWriter::open(output.clone())?.finish(),
            Err(Error::WriterFailed(_))
        ));
        let mut writer = FrameWriter::open(output)?;
        writer.write_envelope(&frame(0))?;
        let directory = writer.vfr_dir.clone().expect("staged VFR frame");
        drop(writer);
        assert!(!directory.exists());
        assert!(!path.exists());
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
        assert!(output.status.success(), "ffprobe failed: {output:?}");
        let timestamps = String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(|line| line.trim().parse::<f64>().expect("packet PTS"))
            .collect::<Vec<_>>();
        assert_eq!(timestamps, [0.0, 0.12, 0.52]);
        let _ = fs::remove_file(path);
        Ok(())
    }

    #[test]
    fn reports_absolute_end_pts_for_nonzero_start_vfr_input() -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "motionforge-source-end-{}-{}.mkv",
            std::process::id(),
            std::thread::current().name().unwrap_or("test")
        ));
        let generated = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:s=2x2:r=4:d=1",
                "-vf",
                "setpts=PTS+1",
                "-fps_mode",
                "vfr",
                "-c:v",
                "ffv1",
            ])
            .arg(&path)
            .output()?;
        assert!(
            generated.status.success(),
            "FFV1 VFR fixture generation failed: {}",
            String::from_utf8_lossy(&generated.stderr)
        );
        let format_inspected = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "format=start_time,duration",
                "-of",
                "csv=p=0",
            ])
            .arg(&path)
            .output()?;
        assert!(format_inspected.status.success());
        assert_eq!(
            String::from_utf8_lossy(&format_inspected.stdout).trim(),
            "0.250000,1.250000"
        );
        let stream_inspected = Command::new("ffprobe")
            .args([
                "-v",
                "error",
                "-show_entries",
                "stream=start_time,duration",
                "-of",
                "csv=p=0",
            ])
            .arg(&path)
            .output()?;
        assert!(stream_inspected.status.success());
        assert_eq!(
            String::from_utf8_lossy(&stream_inspected.stdout).trim(),
            "0.250000,N/A"
        );

        let mut decoded = crate::FrameDecoder::open(Input::video(&path))?;
        assert_eq!(decoded.source_end_pts_seconds(), Some(1.25));
        let mut first_frame_pts = None;
        let mut frame_count = 0;
        while let Some(frame) = decoded.next_envelope()? {
            first_frame_pts.get_or_insert(frame.pts_seconds);
            frame_count += 1;
        }
        assert_eq!(first_frame_pts, Some(0.25));
        assert_eq!(frame_count, 4);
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
