#![cfg(feature = "ffmpeg")]

use std::{path::Path, process::Command};

use fluxen::{
    io::{
        Error, FrameDecoder, FrameEnvelope, FramePayload, FrameRate, FrameSink, FrameStream,
        FrameWriter, Input, LocalFfv1Limits, LocalFfv1Reader, Output, PackedImage, Result,
        VideoCodec, VideoPacketWriter,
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

struct LocalClip(std::path::PathBuf);

impl LocalClip {
    fn new(label: &str) -> Self {
        Self(std::env::temp_dir().join(format!("fluxen-local-{label}-{}.mkv", std::process::id())))
    }
}

impl Drop for LocalClip {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn bounded_clip() -> Result<(LocalClip, LocalFfv1Limits)> {
    let clip = LocalClip::new("bounded");
    let rate = FrameRate::new(25, 1)?;
    let mut writer = VideoPacketWriter::open_timed_ffv1(&clip.0, rate)?;
    for (index, (start, end)) in [(0, 40), (40, 200), (200, 240)].into_iter().enumerate() {
        let item = frame(index as u64, start, [index as u8, 33, 75, 0], (17, 13))?;
        writer.write_envelope_with_end(&item, f64::from(end) / 1000.0)?;
    }
    writer.finish()?;
    let limits = LocalFfv1Limits {
        max_file_bytes: clip.0.metadata()?.len(),
        max_width: 17,
        max_height: 13,
        max_frames: 3,
    };
    Ok((clip, limits))
}

#[test]
fn bounded_local_ffv1_counts_decoded_ordinals_and_preserves_irregular_timing() -> Result<()> {
    let (clip, limits) = bounded_clip()?;
    let reader = LocalFfv1Reader::open(&clip.0, limits)?;
    assert_eq!(
        reader.frame_rate().unwrap().reduced(),
        FrameRate::new(25, 1)?
    );
    let info = reader.probe(|| false)?;
    assert_eq!((info.width, info.height, info.frame_count), (17, 13, 3));

    let mut reader = LocalFfv1Reader::open(&clip.0, limits)?;
    for (index, start) in [0, 40, 200].into_iter().enumerate() {
        assert_eq!(reader.next_index(), index as u64);
        let item = reader.next_frame()?.unwrap();
        assert_eq!(item.index, index as u64);
        assert_eq!((item.pts_seconds * 1000.0).round(), f64::from(start));
        assert_eq!(
            item.packed()?.pixels,
            [index as u8, 33, 75, 0].repeat(17 * 13)
        );
    }
    assert!(reader.next_frame()?.is_none());
    assert!(reader.next_frame()?.is_none());
    assert_eq!(reader.next_index(), 3);
    Ok(())
}

#[test]
fn bounded_local_ffv1_checks_limits_and_fails_closed() -> Result<()> {
    let (clip, limits) = bounded_clip()?;
    for rejected in [
        LocalFfv1Limits {
            max_file_bytes: limits.max_file_bytes - 1,
            ..limits
        },
        LocalFfv1Limits {
            max_frames: 0,
            ..limits
        },
        LocalFfv1Limits {
            max_width: 16,
            ..limits
        },
        LocalFfv1Limits {
            max_height: 12,
            ..limits
        },
    ] {
        assert!(LocalFfv1Reader::open(&clip.0, rejected).is_err());
    }
    let short = LocalFfv1Limits {
        max_frames: 2,
        ..limits
    };
    let mut reader = LocalFfv1Reader::open(&clip.0, short)?;
    assert!(reader.next_frame()?.is_some());
    assert!(reader.next_frame()?.is_some());
    assert!(reader.next_frame().is_err());
    assert!(reader.next_frame().is_err());
    assert_eq!(reader.next_index(), 2);
    assert!(
        LocalFfv1Reader::open(&clip.0, short)?
            .probe(|| false)
            .is_err()
    );

    let mut reader = LocalFfv1Reader::open(&clip.0, limits)?;
    assert!(reader.next_frame()?.is_some());
    assert!(reader.probe(|| false).is_err());
    let calls = std::cell::Cell::new(0);
    let cancelled = LocalFfv1Reader::open(&clip.0, limits)?.probe(|| {
        calls.set(calls.get() + 1);
        calls.get() == 5
    });
    assert!(matches!(cancelled, Err(Error::Cancelled)));
    Ok(())
}

#[test]
fn bounded_local_ffv1_rejects_bad_header_before_demuxing() -> Result<()> {
    let (clip, limits) = bounded_clip()?;
    std::fs::write(&clip.0, b"not Matroska")?;
    assert!(matches!(
        LocalFfv1Reader::open(&clip.0, limits),
        Err(Error::InvalidArgument(message)) if message.contains("EBML")
    ));
    std::fs::write(&clip.0, [0x1a, 0x45])?;
    assert!(matches!(
        LocalFfv1Reader::open(&clip.0, limits),
        Err(Error::Io(_))
    ));
    Ok(())
}

#[test]
fn local_ffv1_preserves_frames_and_rejects_each_oversized_axis() -> Result<()> {
    let clip = LocalClip::new("roundtrip");
    let source = [
        frame(0, 0, [8, 33, 75, 255], (17, 13))?,
        frame(1, 41, [60, 33, 75, 255], (17, 13))?,
        frame(2, 110, [112, 33, 75, 255], (17, 13))?,
    ];
    let mut output = writer(&clip.0, VideoCodec::Ffv1)?;
    for item in &source {
        output.write_envelope(item)?;
    }
    output.finish()?;
    assert!(clip.0.metadata()?.len() > 0);
    for (width, height) in [(0, 13), (17, 0), (16, 20), (20, 12)] {
        assert!(
            matches!(
                FrameDecoder::open_local_ffv1(&clip.0, width, height),
                Err(Error::InvalidArgument(_))
            ),
            "accepted invalid bounds {width}×{height}"
        );
    }
    let mut decoder = FrameDecoder::open_local_ffv1(&clip.0, 17, 13)?;
    let mut ordinary = FrameDecoder::open(Input::video(&clip.0))?;
    for expected in source {
        let actual = decoder.next_envelope()?.expect("missing local frame");
        let generic = ordinary.next_envelope()?.expect("missing ordinary frame");
        assert_eq!(actual.index, expected.index);
        assert!(
            actual
                .pts_seconds
                .to_bits()
                .abs_diff(expected.pts_seconds.to_bits())
                <= 2
        );
        assert_eq!(actual.pts_seconds, generic.pts_seconds);
        let packed = actual.packed()?;
        assert_eq!((packed.width, packed.height), (17, 13));
        assert_eq!(packed.pixels, expected.packed()?.pixels);
        assert_eq!(packed, generic.packed()?);
    }
    assert!(decoder.next_envelope()?.is_none());
    assert!(decoder.next_envelope()?.is_none());
    Ok(())
}

#[test]
fn local_ffv1_rejects_non_files_and_foreign_streams() -> Result<()> {
    let clip = LocalClip::new("invalid");
    let open = |path: &Path| FrameDecoder::open_local_ffv1(path, 64, 64);
    assert!(matches!(open(&clip.0), Err(Error::Io(_))));
    assert!(matches!(
        open(&clip.0.with_extension("avi")),
        Err(Error::InvalidArgument(_))
    ));
    std::fs::create_dir(&clip.0)?;
    let directory = open(&clip.0);
    std::fs::remove_dir(&clip.0)?;
    assert!(matches!(directory, Err(Error::InvalidArgument(_))));
    std::fs::write(&clip.0, b"not a Matroska header")?;
    assert!(matches!(open(&clip.0), Err(Error::Decode(_))));
    for (container, codec, streams) in [
        ("avi", "ffv1", 1),
        ("matroska", "mpeg4", 1),
        ("matroska", "ffv1", 2),
    ] {
        let mut command = Command::new("ffmpeg");
        command.args([
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=size=16x16:rate=25",
        ]);
        for _ in 0..streams {
            command.args(["-map", "0:v"]);
        }
        let status = command
            .args(["-frames:v", "1", "-c:v", codec, "-f", container])
            .arg(&clip.0)
            .status()?;
        assert!(
            status.success(),
            "failed to generate {container} {codec} control"
        );
        let result = open(&clip.0);
        if container == "avi" {
            assert!(matches!(result, Err(Error::Decode(_))));
        } else {
            assert!(
                matches!(result, Err(Error::InvalidArgument(_))),
                "accepted {codec} with {streams} streams"
            );
        }
    }
    Ok(())
}
