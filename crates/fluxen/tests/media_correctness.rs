#![cfg(feature = "ffmpeg")]

use std::{path::Path, process::Command};

use fluxen::{
    io::{
        Error, FrameDecoder, FrameEnvelope, FramePayload, FrameSink, FrameStream, FrameWriter,
        Input, Output, PackedImage, Result, VideoCodec,
    },
    prelude::{AlphaMode, ColorMetadata, ColorSpace},
};

fn frame(index: u64, millis: u32, pixel: [u8; 4], (w, h): (u32, u32)) -> Result<FrameEnvelope> {
    let image = PackedImage::rgba8(
        w,
        h,
        pixel.repeat((w * h) as usize),
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )?;
    FrameEnvelope::new(
        index,
        f64::from(millis) / 1000.0,
        FramePayload::Packed(image),
    )
}

fn writer(path: &Path, codec: VideoCodec) -> Result<FrameWriter> {
    FrameWriter::open(Output::VideoVfr {
        path: path.to_owned(),
        codec,
    })
}

fn check_video(path: &Path, source: &[FrameEnvelope], codec: VideoCodec) -> Result<()> {
    let mut decoder = FrameDecoder::open(Input::video(path))?;
    for expected in source {
        let actual = decoder.next_envelope()?.expect("missing VFR frame");
        assert_eq!(actual.index, expected.index);
        // The decoder multiplies a nonnegative tick by its rational time base.
        // Allow two binary64 rounding steps when comparing to direct division.
        let expected_bits = expected.pts_seconds.to_bits();
        assert!(
            actual.pts_seconds.to_bits().abs_diff(expected_bits) <= 2,
            "{path:?} frame {} PTS was {} s, expected {} s",
            expected.index,
            actual.pts_seconds,
            expected.pts_seconds
        );
        let image = actual.packed()?;
        let original = expected.packed()?;
        assert_eq!(
            (image.width, image.height),
            (original.width, original.height)
        );
        if codec == VideoCodec::Ffv1 {
            assert_eq!(image.pixels, original.pixels);
        } else {
            // Lossy H.264 must preserve the order of the black and white plates.
            assert_eq!(image.pixels[0] > 127, original.pixels[0] > 127);
        }
    }
    assert!(
        decoder.next_envelope()?.is_none(),
        "extra frame in {path:?}"
    );
    drop(decoder);
    std::fs::remove_file(path)?;
    Ok(())
}

#[test]
fn simultaneous_ffv1_writers_preserve_independent_millisecond_timelines() -> Result<()> {
    let stem = std::env::temp_dir().join(format!("fluxen-vfr-{}", std::process::id()));
    let path_a = stem.with_extension("a.mkv");
    let path_b = stem.with_extension("b.mkv");
    let mut a = writer(&path_a, VideoCodec::Ffv1)?;
    let mut b = writer(&path_b, VideoCodec::Ffv1)?;
    let source_a = [
        frame(0, 0, [8, 33, 75, 255], (17, 13))?,
        frame(1, 33, [60, 33, 75, 255], (17, 13))?,
        frame(2, 100, [112, 33, 75, 255], (17, 13))?,
        frame(3, 151, [164, 33, 75, 255], (17, 13))?,
    ];
    let source_b = [frame(0, 127, [90, 11, 33, 255], (2, 2))?];
    a.write_envelope(&source_a[0])?;
    let mut same_tick = source_a[1].clone();
    same_tick.pts_seconds = 0.0004;
    assert!(matches!(
        a.write_envelope(&same_tick),
        Err(Error::VariableFrameRate)
    ));
    b.write_envelope(&source_b[0])?;
    b.finish()?;
    for image in &source_a[1..] {
        a.write_envelope(image)?;
    }
    a.finish()?;
    check_video(&path_a, &source_a, VideoCodec::Ffv1)?;
    check_video(&path_b, &source_b, VideoCodec::Ffv1)
}

#[test]
fn h264_vfr_still_converts_rgba_and_preserves_frame_count() -> Result<()> {
    let encoders = Command::new("ffmpeg")
        .args(["-hide_banner", "-encoders"])
        .output()?;
    assert!(encoders.status.success(), "ffmpeg -encoders failed");
    if !VideoCodec::H264.is_available()
        || !String::from_utf8_lossy(&encoders.stdout)
            .lines()
            .any(|line| line.split_whitespace().nth(1) == Some("libx264"))
    {
        eprintln!("SKIP H.264 VFR requires FFmpeg with libx264");
        return Ok(());
    }
    let path = std::env::temp_dir().join(format!("fluxen-vfr-h264-{}.mp4", std::process::id()));
    let mut output = writer(&path, VideoCodec::H264)?;
    let source = [
        frame(0, 0, [0, 0, 0, 255], (16, 16))?,
        frame(1, 33, [255; 4], (16, 16))?,
        frame(2, 100, [0, 0, 0, 255], (16, 16))?,
    ];
    for image in &source {
        output.write_envelope(image)?;
    }
    output.finish()?;
    check_video(&path, &source, VideoCodec::H264)
}
