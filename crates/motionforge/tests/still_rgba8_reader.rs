#![cfg(feature = "ffmpeg")]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::{
    CancellationToken,
    io::{
        Error, FrameEnvelope, FramePayload, FrameSequence, FrameSink, FrameStream, FrameWriter,
        Input, Output, PackedImage, PixelFormat, StillImageFormat, read_still_rgba8,
    },
    prelude::{AlphaMode, ColorMetadata, ColorSpace},
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "motionforge-still-rgba8-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("reserve the still reader fixture directory");
        Self(path)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_fixture(path: &Path, seed: u8) -> Vec<u8> {
    let pixels = (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            let base = (index as u8).wrapping_add(seed);
            let alpha = [0, 1, 127, 254, 255][index as usize % 5];
            [base, base.wrapping_add(41), base.wrapping_add(113), alpha]
        })
        .collect::<Vec<_>>();
    let envelope = FrameEnvelope::new(
        0,
        0.0,
        FramePayload::Packed(PackedImage {
            width: WIDTH,
            height: HEIGHT,
            pixel_format: PixelFormat::Rgba8,
            color: ColorMetadata {
                color_space: ColorSpace::Rec2020,
                alpha_mode: AlphaMode::Straight,
            },
            pixels: pixels.clone(),
        }),
    )
    .expect("valid odd-sized RGBA PNG frame");
    let mut writer = FrameWriter::open(Output::Image {
        path: path.to_owned(),
        format: StillImageFormat::Png,
    })
    .expect("open PNG writer for the fixture");
    writer
        .write_envelope(&envelope)
        .expect("encode PNG fixture");
    writer.finish().expect("finish PNG fixture");
    pixels
}

fn probed_sequence(path: &Path) -> FrameSequence {
    FrameSequence::open_with_format(Input::video(path), PixelFormat::Rgba8, None)
        .expect("open the regular probed decoder")
}

#[test]
fn still_reader_matches_the_probed_envelope_and_exact_png_pixels() {
    let directory = Directory::new();
    let path = directory.file("odd-straight-alpha.png");
    let original_rgba = write_fixture(&path, 23);
    let mut probed = probed_sequence(&path);
    let old = probed
        .next_envelope()
        .expect("read the first probed frame")
        .expect("fixture must contain one frame");
    assert!(probed.next_envelope().expect("read probed EOF").is_none());

    let current = read_still_rgba8(&path, None).expect("decode the same explicit single PNG");
    assert_eq!(current.descriptor().unwrap(), old.descriptor().unwrap());
    assert_eq!(current, old, "preserve the complete probed envelope");
    assert_eq!(current.packed().unwrap().pixels, original_rgba);
}

#[test]
fn still_reader_expands_rgb_png_rows_to_opaque_rgba() {
    let directory = Directory::new();
    let path = directory.file("rgb.png");
    let rgb_png = [
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x02, 0x08, 0x02, 0x00, 0x00, 0x00, 0x12,
        0x16, 0xf1, 0x4d, 0x00, 0x00, 0x00, 0x1d, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xe0,
        0x31, 0xf3, 0x4b, 0xa9, 0x9a, 0xb0, 0xf1, 0xe4, 0x73, 0x86, 0x7f, 0x8c, 0xb2, 0x02, 0x35,
        0x5f, 0x9e, 0xac, 0x91, 0x03, 0x00, 0x50, 0x0d, 0x08, 0xaa, 0xd4, 0x20, 0x7f, 0x69, 0x00,
        0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    ];
    fs::write(&path, rgb_png).expect("write the independent RGB fixture");

    let decoded = read_still_rgba8(&path, None).expect("decode native RGB PNG");
    let regular = probed_sequence(&path).next_envelope().unwrap().unwrap();
    assert_eq!(decoded, regular);
    let packed = decoded.packed().unwrap();
    assert_eq!((packed.width, packed.height), (3, 2));
    assert_eq!(
        packed.pixels,
        [
            12, 54, 78, 255, 100, 122, 144, 255, 177, 201, 231, 255, 254, 1, 29, 255, 16, 124, 244,
            255, 228, 172, 30, 255,
        ]
    );
}

#[test]
fn still_reader_rejects_a_concatenated_png_with_two_decodable_frames() {
    let directory = Directory::new();
    let first = directory.file("first.png");
    let second = directory.file("second.png");
    let first_pixels = write_fixture(&first, 11);
    let second_pixels = write_fixture(&second, 153);
    let path = directory.file("two-frames.png");
    let mut stream = fs::read(first).expect("read the first PNG bitstream");
    stream.extend(fs::read(second).expect("read the second PNG bitstream"));
    fs::write(&path, stream).expect("write both PNG frames into a single local source");

    let mut probed = probed_sequence(&path);
    for pixels in [first_pixels, second_pixels] {
        let frame = probed
            .next_envelope()
            .unwrap()
            .expect("two decodable PNG frames");
        assert_eq!(frame.packed().unwrap().pixels, pixels);
    }
    assert!(probed.next_envelope().unwrap().is_none());
    assert!(
        read_still_rgba8(&path, None).is_err(),
        "an explicit still must reject a second decoded frame"
    );
}

#[test]
fn still_reader_reports_malformed_input_and_honors_pre_cancel() {
    let directory = Directory::new();
    let path = directory.file("bad-header.png");
    fs::write(&path, b"\x89PNG\r\n\x1a\ntruncated").expect("write a malformed PNG");
    let error = read_still_rgba8(&path, None).expect_err("malformed PNG cannot be a still");
    assert!(
        matches!(error, Error::Decode(_) | Error::InvalidArgument(_)),
        "{error}"
    );

    let cancellation = CancellationToken::new();
    cancellation.cancel();
    assert!(matches!(
        read_still_rgba8(directory.file("must-not-open.png"), Some(&cancellation)),
        Err(Error::Cancelled)
    ));
}
