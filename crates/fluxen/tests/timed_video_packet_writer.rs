#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use fluxen::{
    io::{
        FrameEnvelope, FramePayload, FrameRate, FrameSequence, FrameStream, Input, PackedImage,
        PixelFormat, VideoPacketWriter,
    },
    prelude::{AlphaMode, ColorMetadata, ColorSpace},
};

#[test]
fn reduced_frame_rate_preserves_declared_components() {
    for ((num, den), (expected_num, expected_den)) in [
        ((2_400_000, 100_100), (24_000, 1_001)),
        ((24_000, 1_001), (24_000, 1_001)),
        ((1, 1_000_001), (1, 1_000_001)),
        ((i32::MAX as u32, i32::MAX as u32), (1, 1)),
    ] {
        let original = FrameRate::new(num, den).unwrap();
        let reduced = original.reduced();
        assert_eq!((original.numerator(), original.denominator()), (num, den));
        assert_eq!(reduced, FrameRate::new(expected_num, expected_den).unwrap());
        assert_eq!(reduced.reduced(), reduced);
    }
    assert_ne!(
        FrameRate::new(50, 2).unwrap(),
        FrameRate::new(25, 1).unwrap()
    );
}

#[test]
fn timed_ffv1_cfr_intervals_round_each_boundary_once() {
    for (num, den, boundaries_ms) in [
        (25, 1, [0, 40, 80, 120, 160]),
        (24_000, 1_001, [0, 42, 83, 125, 167]),
        (2_400_000, 100_100, [0, 42, 83, 125, 167]),
        (16, 1, [0, 63, 125, 188, 250]),
        (240, 1, [0, 4, 8, 13, 17]),
    ] {
        let rate = FrameRate::new(num, den).unwrap();
        let mut previous_end = 0.0;
        for (index, pair) in boundaries_ms.windows(2).enumerate() {
            let (start, end) = rate.timed_ffv1_interval(index as u64).unwrap();
            assert_eq!(start, previous_end, "{num}/{den} frame {index}");
            assert_eq!(
                (start, end),
                (f64::from(pair[0]) / 1000.0, f64::from(pair[1]) / 1000.0),
                "{num}/{den} frame {index}"
            );
            previous_end = end;
        }
    }
    let rate = FrameRate::new(1, 1).unwrap();
    assert_eq!(
        rate.timed_ffv1_interval(999_999).unwrap(),
        (999_999.0, 1_000_000.0)
    );
}

#[test]
fn timed_ffv1_cfr_intervals_enforce_writer_limits_before_conversion() {
    let rate = FrameRate::new(1_000, 1).unwrap();
    let limit = 1_u64 << 42;
    assert_eq!(
        rate.timed_ffv1_interval(limit - 1).unwrap(),
        ((limit - 1) as f64 / 1000.0, limit as f64 / 1000.0)
    );
    for index in [limit, u64::MAX] {
        assert!(rate.timed_ffv1_interval(index).is_err());
    }
    assert!(
        FrameRate::new(1, i32::MAX as u32)
            .unwrap()
            .timed_ffv1_interval(u64::MAX)
            .is_err()
    );
    assert!(
        FrameRate::new(1_001, 1)
            .unwrap()
            .timed_ffv1_interval(0)
            .is_err()
    );
}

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

#[test]
fn timed_ffv1_nominal_rates_preserve_rounded_frame_boundaries() {
    use fluxen::io::{FrameDecoder, FrameStream};

    let directory = TestDirectory::new();
    let path = directory.file("nominal.mkv");
    assert!(VideoPacketWriter::open_timed_ffv1(&path, FrameRate::new(1000, 1).unwrap()).is_ok());
    assert!(VideoPacketWriter::open_timed_ffv1(&path, FrameRate::new(1001, 1).unwrap()).is_err());
    assert!(!path.exists());
    for (numerator, denominator, ticks, durations, end) in [
        (25, 1, [0, 40, 80, 120], [40, 40, 40], "0.120000"),
        (24000, 1001, [0, 42, 83, 125], [42, 41, 42], "0.125000"),
    ] {
        let rate = FrameRate::new(numerator, denominator).unwrap();
        let path = directory.file(&format!("rate-{numerator}.mkv"));
        let mut writer = VideoPacketWriter::open_timed_ffv1(&path, rate).unwrap();
        let mut expected = Vec::new();
        for (index, interval) in ticks.windows(2).enumerate() {
            let (start, end_seconds) = rate.timed_ffv1_interval(index as u64).unwrap();
            assert_eq!(start, f64::from(interval[0]) / 1000.0);
            assert_eq!(end_seconds, f64::from(interval[1]) / 1000.0);
            let item = FrameEnvelope::new(
                index as u64,
                start,
                FramePayload::Packed(PackedImage {
                    width: 3,
                    height: 2,
                    pixel_format: PixelFormat::Rgba8,
                    color: ColorMetadata {
                        color_space: ColorSpace::Srgb,
                        alpha_mode: AlphaMode::Straight,
                    },
                    pixels: [19 + index as u8, 41, 83, [0, 127, 255][index]].repeat(6),
                }),
            )
            .unwrap();
            writer.write_envelope_with_end(&item, end_seconds).unwrap();
            expected.push(item);
        }
        writer.finish().unwrap();
        let avg = probe(&path, "stream=avg_frame_rate", "default=nw=1:nk=1");
        let packets = probe(&path, "packet=pts,duration", "compact=p=0");
        let duration = probe(&path, "format=duration", "default=nw=1:nk=1");
        let mut readers = [
            FrameDecoder::open(Input::video(&path)).unwrap(),
            FrameDecoder::open_local_ffv1(&path, 3, 2).unwrap(),
        ];
        assert_eq!(avg.trim(), format!("{numerator}/{denominator}"));
        assert_eq!(
            probe(&path, "stream=time_base", "default=nw=1:nk=1").trim(),
            "1/1000"
        );
        assert_eq!(duration.trim(), end);
        let starts = probe(&path, "packet=pts", "default=nw=1:nk=1");
        let mut boundaries: Vec<i32> = starts.lines().map(|pts| pts.parse().unwrap()).collect();
        boundaries.push(ticks[3]);
        assert_eq!(boundaries, ticks);
        assert_eq!(
            boundaries
                .windows(2)
                .map(|w| w[1] - w[0])
                .collect::<Vec<_>>(),
            durations
        );
        if numerator == 25 {
            assert_eq!(
                packets.lines().collect::<Vec<_>>(),
                [
                    "pts=0|duration=40",
                    "pts=40|duration=40",
                    "pts=80|duration=40"
                ]
            );
        }
        for reader in &mut readers {
            assert_eq!(reader.frame_rate(), Some(rate));
            assert_eq!(
                reader.source_end_pts_seconds(),
                Some(f64::from(ticks[3]) / 1000.0)
            );
            for item in &expected {
                let actual = reader.next_envelope().unwrap().unwrap();
                assert_eq!(actual.index, item.index);
                assert!(
                    actual
                        .pts_seconds
                        .to_bits()
                        .abs_diff(item.pts_seconds.to_bits())
                        <= 2
                );
                let packed = actual.packed().unwrap();
                assert_eq!((packed.width, packed.height), (3, 2));
                assert_eq!(packed.pixels, item.packed().unwrap().pixels);
            }
            assert!(reader.next_envelope().unwrap().is_none());
        }
    }
}

#[test]
fn timed_ffv1_requires_contiguous_intervals_only_for_submillisecond_remainders() {
    let directory = TestDirectory::new();
    for (fps, contiguous) in [(25, false), (30, true)] {
        let path = directory.file(&format!("gap-{fps}.mkv"));
        let mut writer =
            VideoPacketWriter::open_timed_ffv1(&path, FrameRate::new(fps, 1).unwrap()).unwrap();
        writer
            .write_envelope_with_end(&frame(0, 0.010), 0.043)
            .unwrap();
        let gap = writer.write_envelope_with_end(&frame(1, 0.044), 0.077);
        if contiguous {
            assert!(matches!(gap, Err(fluxen::io::Error::InvalidArgument(_))));
            writer
                .write_envelope_with_end(&frame(1, 0.043), 0.077)
                .unwrap();
        } else {
            gap.unwrap();
        }
        writer.finish().unwrap();
        assert_eq!(
            probe(&path, "format=duration", "default=nw=1:nk=1").trim(),
            "0.077000"
        );
    }
}
