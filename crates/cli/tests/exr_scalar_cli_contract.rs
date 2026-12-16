#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::{
    io::{ExrSampleType, ImageChannel, ImageDocument, ImageLayer, ImageMetadata, PlaneSelection},
    prelude::PixelFormat,
};

const WIDTH: u32 = 3;
const HEIGHT: u32 = 2;
const CONFIDENCE: [f32; 6] = [
    f32::from_bits(0x3f80_0001),
    -2.25,
    1025.125,
    -0.75,
    0.0625,
    65_540.0,
];
const DEPTH: [f32; 6] = [1.25, -2.0, 3.5, 0.5, 0.1, -0.7];
const STORED_DEPTH: [u16; 6] = [0x3d00, 0xc000, 0x4300, 0x3800, 0x2e66, 0xb99a];
const UNTOUCHED: [f32; 6] = [0.25, -4.0, 2.5, 7.0, 1.0, 26.0];
const OTHER_LAYER: [f32; 6] = [0.375, 7.125, -0.25, 0.75, -1.0, 3.0];

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory =
            std::env::temp_dir().join(format!("mforge-exr-scalar-{}-{id}", std::process::id()));
        fs::create_dir(&directory).expect("reserve EXR CLI fixture directory");
        Self(directory)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn assert_files(&self, expected: &[&str]) {
        let mut names = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        names.sort_unstable();
        assert_eq!(
            names, expected,
            "unexpected EXR publication or staging file"
        );
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn write_source(path: &Path) -> ImageMetadata {
    let metadata = ImageMetadata {
        owner: Some("MotionForge EXR CLI fixture".into()),
        comments: Some("Mixed scalar channels and separate auxiliary layer".into()),
        pixel_aspect: 1.25,
    };
    ImageDocument::new(
        WIDTH,
        HEIGHT,
        vec![
            ImageLayer::new(
                "beauty",
                WIDTH,
                HEIGHT,
                vec![
                    ImageChannel::new("Z", ExrSampleType::Half, DEPTH.into()),
                    ImageChannel::new("confidence", ExrSampleType::Float, CONFIDENCE.into()),
                    ImageChannel::new("untouched", ExrSampleType::Half, UNTOUCHED.into()),
                ],
            ),
            ImageLayer::new(
                "aux",
                WIDTH,
                HEIGHT,
                vec![ImageChannel::new(
                    "matte",
                    ExrSampleType::Float,
                    OTHER_LAYER.into(),
                )],
            ),
        ],
    )
    .expect("construct flat mixed Half and Float document")
    .with_metadata(metadata.clone())
    .write(path)
    .expect("write source EXR");
    metadata
}

fn scalar_copy(
    input: &Path,
    output: &Path,
    layer: &str,
    channels: &str,
    extra: &[&str],
    invalid_backend: bool,
) -> Output {
    let mut cli = Command::new(env!("CARGO_BIN_EXE_mforge"));
    if invalid_backend {
        cli.env("WGPU_BACKEND", "motionforge-invalid-backend");
    } else if cfg!(target_os = "macos") {
        cli.env("WGPU_BACKEND", "metal");
    }
    cli.arg("exr")
        .arg(input)
        .args([
            "--layer",
            layer,
            "--channels",
            channels,
            "--scalar-copy",
            "-o",
        ])
        .arg(output)
        .args(extra)
        .output()
        .expect("start native EXR CLI")
}

fn diagnostics(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn exr_scalar_copy_preserves_exact_mixed_planes_document_order_and_metadata() {
    let directory = FixtureDirectory::new();
    let input = directory.file("input.exr");
    let output = directory.file("output.exr");
    let metadata = write_source(&input);

    let result = scalar_copy(&input, &output, "beauty", "confidence,Z", &[], false);
    let message = diagnostics(&result);
    if !result.status.success() && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        let normalized = message.to_ascii_lowercase();
        if normalized.contains("failed to acquire a gpu adapter:")
            || normalized.contains("no suitable gpu adapters")
        {
            eprintln!("SKIP native scalar EXR graph: {message}");
            return;
        }
    }
    assert!(result.status.success(), "scalar copy failed: {message}");

    let original = ImageDocument::read(&input).expect("decode independent input document");
    let published = ImageDocument::read(&output).expect("decode the published output document");
    assert_eq!(
        published, original,
        "document, all layers, and unselected channels"
    );
    assert_eq!((published.width, published.height), (WIDTH, HEIGHT));
    assert_eq!(published.metadata, metadata);
    assert_eq!(
        published
            .layers
            .iter()
            .map(|layer| layer.name.as_str())
            .collect::<Vec<_>>(),
        ["beauty", "aux"]
    );
    assert_eq!(
        published.layers[0]
            .channels
            .iter()
            .map(|channel| channel.name.as_str())
            .collect::<Vec<_>>(),
        ["Z", "confidence", "untouched"]
    );
    assert_eq!(published.layers[0].channels[2].samples, UNTOUCHED);
    assert_eq!(published.layers[1].channels[0].samples, OTHER_LAYER);

    let planes = published
        .select_scalar_planes(PlaneSelection::new("beauty", ["confidence", "Z"]))
        .unwrap();
    assert_eq!(planes[0].format, PixelFormat::R32Float);
    assert_eq!(planes[1].format, PixelFormat::R16Float);
    assert_eq!(
        planes[0].pixels,
        CONFIDENCE
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>(),
        "exact Float bytes including a non-Half-representable value"
    );
    assert_eq!(
        planes[1].pixels,
        STORED_DEPTH
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect::<Vec<_>>(),
        "exact original Half encodings"
    );
    directory.assert_files(&["input.exr", "output.exr"]);
}

#[test]
fn exr_scalar_copy_rejects_invalid_planes_and_legacy_effects_without_staging() {
    let directory = FixtureDirectory::new();
    let input = directory.file("input.exr");
    let output = directory.file("output.exr");
    write_source(&input);
    for (layer, planes, extra, diagnostic_hints) in [
        ("missing", "Z", &[][..], &["layer", "missing"][..]),
        ("beauty", "missing", &[][..], &["channel", "missing"][..]),
        ("beauty", "Z,Z", &[][..], &["channel", "z"][..]),
        ("beauty", "Z", &["--blur", "2,1"][..], &["scalar"][..]),
        ("beauty", "Z", &["--sobel"][..], &["scalar"][..]),
    ] {
        let result = scalar_copy(&input, &output, layer, planes, extra, true);
        let message = diagnostics(&result).to_ascii_lowercase();
        assert!(
            !result.status.success(),
            "accepted {layer}/{planes} {extra:?}"
        );
        assert!(
            diagnostic_hints.iter().all(|hint| message.contains(hint)),
            "wrong diagnostic for {layer}/{planes} {extra:?}: {message}"
        );
        assert!(
            !message.contains("unexpected argument '--scalar-copy'"),
            "the mode must be parsed before rejection: {message}"
        );
        directory.assert_files(&["input.exr"]);
    }
}

#[test]
fn exr_scalar_copy_never_replaces_an_occupied_destination() {
    let directory = FixtureDirectory::new();
    let input = directory.file("input.exr");
    let output = directory.file("output.exr");
    write_source(&input);
    let sentinel = b"existing unrelated output\n";
    fs::write(&output, sentinel).expect("reserve existing destination");

    let result = scalar_copy(&input, &output, "beauty", "Z,confidence", &[], true);
    let message = diagnostics(&result).to_ascii_lowercase();
    assert!(
        !result.status.success(),
        "existing destination was accepted"
    );
    assert!(
        message.contains("exist") && message.contains("output.exr"),
        "expected an occupied-destination diagnostic before GPU work: {message}"
    );
    assert_eq!(fs::read(&output).unwrap(), sentinel);
    directory.assert_files(&["input.exr", "output.exr"]);
}
