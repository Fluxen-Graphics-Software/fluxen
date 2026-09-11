use std::{
    io::Write,
    process::{Child, ChildStdin, Command, Stdio},
};

use crate::{Error, Frame, FrameRate, Output, PixelFormat, Result, VideoCodec};

/// Accepts processed frames and writes a media output.
pub trait FrameSink {
    /// Writes one frame to the output stream.
    fn write_frame(&mut self, frame: &Frame) -> Result<()>;
}

/// Streaming video or image-sequence writer backed by the installed FFmpeg binary.
pub struct FrameWriter {
    output: Output,
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    width: Option<u32>,
    height: Option<u32>,
}

impl FrameWriter {
    /// Creates a writer. The encoder is initialized from the first frame's dimensions.
    pub fn open(output: Output) -> Result<Self> {
        if let Output::Video { codec, .. } = &output {
            codec.require_available()?;
        }
        Ok(Self {
            output,
            child: None,
            stdin: None,
            width: None,
            height: None,
        })
    }

    /// Flushes the encoder, writes the trailer and verifies FFmpeg exited successfully.
    pub fn finish(mut self) -> Result<()> {
        drop(self.stdin.take());
        if let Some(mut child) = self.child.take() {
            let status = child.wait()?;
            if !status.success() {
                return Err(Error::WriterFailed(format!("exit status {status}")));
            }
        }
        Ok(())
    }

    fn start(&mut self, frame: &Frame) -> Result<()> {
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
        };
        let mut command = base_command(frame, frame_rate);
        if let Some(codec) = codec.and_then(VideoCodec::ffmpeg_name) {
            command.args(["-c:v", codec]);
        }
        command.arg(destination);
        self.spawn(command, frame)
    }

    fn spawn(&mut self, mut command: Command, frame: &Frame) -> Result<()> {
        let mut child = command.stdin(Stdio::piped()).spawn()?;
        self.stdin = child.stdin.take();
        self.child = Some(child);
        self.width = Some(frame.width);
        self.height = Some(frame.height);
        Ok(())
    }
}

impl FrameSink for FrameWriter {
    fn write_frame(&mut self, frame: &Frame) -> Result<()> {
        if frame.pixel_format != PixelFormat::Rgba8 {
            return Err(Error::UnsupportedWriterPixelFormat {
                actual: frame.pixel_format,
            });
        }
        if self.child.is_none() {
            self.start(frame)?;
        }
        if (self.width, self.height) != (Some(frame.width), Some(frame.height)) {
            return Err(Error::OutputFrameDimensionsChanged {
                expected_width: self.width.unwrap(),
                expected_height: self.height.unwrap(),
                actual_width: frame.width,
                actual_height: frame.height,
            });
        }
        self.stdin
            .as_mut()
            .expect("writer stdin exists after start")
            .write_all(&frame.pixels)?;
        Ok(())
    }
}

fn base_command(frame: &Frame, frame_rate: FrameRate) -> Command {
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
        .args(["-i", "pipe:0"]);
    command
}

#[cfg(test)]
mod tests {
    use std::{fs, process::Command};

    use super::*;
    use crate::{Frame, PixelFormat, SequenceFormat};

    fn frame(index: u64) -> Frame {
        Frame {
            index,
            pts_seconds: index as f64 / 24.0,
            width: 2,
            height: 2,
            pixel_format: PixelFormat::Rgba8,
            pixels: [255, 0, 0, 255].repeat(4),
        }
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
        video_writer.write_frame(&frame(0))?;
        video_writer.write_frame(&frame(1))?;
        video_writer.finish()?;
        assert!(video.metadata()?.len() > 0);

        let mut sequence_writer = FrameWriter::open(Output::Sequence {
            pattern: pattern.clone(),
            format: SequenceFormat::Png,
            frame_rate: fps,
            start_number: 1,
        })?;
        sequence_writer.write_frame(&frame(0))?;
        sequence_writer.write_frame(&frame(1))?;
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
}
