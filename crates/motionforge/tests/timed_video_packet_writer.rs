#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::{
    io::{
        FrameEnvelope, FramePayload, FrameRate, FrameSequence, FrameStream, Input, PackedImage,
        PixelFormat, VideoPacketWriter,
    },
    prelude::{AlphaMode, ColorMetadata, ColorSpace},
};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let sequence = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "motionforge-timed-packets-{}-{nonce}-{sequence}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("reserve an isolated video fixture directory");
        Self(directory)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn frame(index: u64, pts_seconds: f64) -> FrameEnvelope {
    let red = 17 + 31 * index as u8;
    FrameEnvelope::new(
        index,
        pts_seconds,
        FramePayload::Packed(PackedImage {
            width: 2,
            height: 2,
            pixel_format: PixelFormat::Rgba8,
            color: ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
            pixels: vec![
                red, 43, 197, 255, red, 19, 203, 127, red, 53, 211, 63, red, 83, 223, 0,
            ],
        }),
    )
    .expect("fixture should contain a valid frame")
}

fn probe(path: &Path, entries: &str, format: &str) -> String {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
            "-of",
            format,
        ])
        .arg(path)
        .output()
        .expect("ffprobe is required to inspect native packet timing");
    assert!(
        output.status.success(),
        "ffprobe could not inspect {path:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).expect("ffprobe timing output should be UTF-8")
}

#[test]
fn timed_ffv1_matroska_preserves_absolute_intervals_and_rgba() {
    let directory = TestDirectory::new();
    let path = directory.file("nonzero.mkv");
    let frames = [frame(0, 0.080), frame(1, 0.200), frame(2, 0.500)];
    let mut writer =
        VideoPacketWriter::open_timed_ffv1(&path, FrameRate::new(25, 1).unwrap()).unwrap();
    for (frame, end) in frames.iter().zip([0.200, 0.500, 0.710]) {
        writer
            .write_envelope_with_end(frame, end)
            .unwrap_or_else(|error| panic!("write frame {} ending at {end}: {error}", frame.index));
    }
    writer.finish().expect("finish the native video trailer");

    assert_eq!(
        probe(&path, "stream=time_base", "default=nw=1:nk=1").trim(),
        "1/1000"
    );
    let packet_times = probe(&path, "packet=pts,duration", "compact=p=0");
    assert_eq!(
        packet_times.lines().collect::<Vec<_>>(),
        [
            "pts=80|duration=120",
            "pts=200|duration=300",
            "pts=500|duration=210"
        ],
        "expected three packets with exact millisecond intervals"
    );
    assert_eq!(
        probe(&path, "format=duration", "default=nw=1:nk=1").trim(),
        "0.710000",
        "Matroska final bound should be 710 ms on the absolute clock"
    );

    let mut decoder =
        FrameSequence::open_with_format(Input::video(&path), PixelFormat::Rgba8, None).unwrap();
    for expected in frames {
        let actual = decoder
            .next_envelope()
            .unwrap()
            .unwrap_or_else(|| panic!("missing decoded frame {}", expected.index));
        assert_eq!(actual.index, expected.index);
        assert_eq!(actual.pts_seconds, expected.pts_seconds);
        let actual_image = actual.packed().unwrap();
        assert_eq!((actual_image.width, actual_image.height), (2, 2));
        assert_eq!(
            actual_image.pixels,
            expected.packed().unwrap().pixels,
            "FFV1 RGBA and alpha fidelity at frame {}",
            expected.index
        );
    }
    assert!(
        decoder.next_envelope().unwrap().is_none(),
        "duplicate terminal frame"
    );
}

#[test]
fn timed_ffv1_rejects_unsupported_container_and_invalid_intervals() {
    let directory = TestDirectory::new();
    let rate = FrameRate::new(25, 1).unwrap();
    let unsupported = directory.file("unsupported.mp4");
    assert!(VideoPacketWriter::open_timed_ffv1(&unsupported, rate).is_err());
    assert!(!unsupported.exists());

    for (index, (pts, end)) in [
        (0.0805, 0.200),
        (0.080, 0.2005),
        (-0.001, 0.200),
        (0.080, 0.080),
        (0.080, 0.079),
        (0.080, f64::INFINITY),
        (0.080, f64::NAN),
    ]
    .into_iter()
    .enumerate()
    {
        let path = directory.file(&format!("invalid-{index}.mkv"));
        let mut writer = VideoPacketWriter::open_timed_ffv1(&path, rate).unwrap();
        assert!(
            writer.write_envelope_with_end(&frame(0, pts), end).is_err(),
            "accepted an invalid frame interval [{pts}, {end})"
        );
        assert!(
            !path.exists(),
            "invalid timing started creating native video at {path:?}"
        );
    }

    let path = directory.file("out-of-order.mkv");
    let mut writer = VideoPacketWriter::open_timed_ffv1(&path, rate).unwrap();
    writer
        .write_envelope_with_end(&frame(0, 0.080), 0.200)
        .unwrap();
    assert!(
        writer
            .write_envelope_with_end(&frame(1, 0.080), 0.300)
            .is_err(),
        "a duplicate presentation timestamp must be rejected"
    );
}
