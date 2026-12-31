//! Named depth extraction from a bounded flat EXR and direct scalar upload.
#![cfg(feature = "ffmpeg")]

use fluxen::PixelFormat;
use fluxen::io::{
    ExrReadLimits, ExrSampleType, ExrScalarPlane, ImageChannel, ImageDocument, ImageLayer,
};

const W: u32 = 17;
const H: u32 = 9;
const N: usize = (W * H) as usize;

fn round_trip() -> ImageDocument {
    let samples = [0., -0., 0.25, 1.5, 4., 64.];
    let z = (0..N).map(|i| samples[i % samples.len()]).collect();
    let source = ImageDocument::new(
        W,
        H,
        vec![
            ImageLayer::new(
                "beauty",
                W,
                H,
                vec![ImageChannel::new("Z", ExrSampleType::Float, vec![32.; N])],
            ),
            ImageLayer::new(
                "camera",
                W,
                H,
                vec![
                    ImageChannel::new("front.Z", ExrSampleType::Half, z),
                    ImageChannel::new("A", ExrSampleType::Float, vec![0.75; N]),
                ],
            ),
        ],
    )
    .unwrap();
    let path = std::env::temp_dir().join(format!(
        "fluxen-depth-meters-{}-{:?}.exr",
        std::process::id(),
        std::thread::current().id()
    ));
    source.write(&path).unwrap();
    let limits = ExrReadLimits::new(N as u64, 3)
        .with_max_dimensions(W, H)
        .with_max_samples(3 * N as u64);
    assert!(ImageDocument::read_with_limits(&path, limits.with_max_dimensions(W - 1, H)).is_err());
    assert!(
        ImageDocument::read_with_limits(&path, limits.with_max_samples(3 * N as u64 - 1)).is_err()
    );
    let decoded = ImageDocument::read_with_limits(&path, limits).unwrap();
    std::fs::remove_file(path).unwrap();
    decoded
}

fn expected() -> Vec<u8> {
    let meters = [0.0_f32, 0., 0.125, 0.75, 2., 32.];
    (0..N)
        .flat_map(|i| meters[i % meters.len()].to_le_bytes())
        .collect()
}

fn selected() -> ExrScalarPlane {
    let document = round_trip();
    let original = document.clone();
    let plane = document
        .select_depth_meters("camera", "front.Z", 0.5)
        .unwrap();
    assert_eq!(document, original);
    assert_eq!(plane.channel_name, "front.Z");
    assert_eq!((plane.width, plane.height), (W, H));
    assert_eq!(plane.format, PixelFormat::R32Float);
    assert_eq!(plane.pixels, expected());
    let other = document.select_depth_meters("beauty", "Z", 2.).unwrap();
    assert_eq!(other.pixels, 64.0_f32.to_le_bytes().repeat(N));
    for (layer, channel) in [
        ("", "Z"),
        ("camera", "Z"),
        ("camera", "front.z"),
        ("camera", "A"),
        ("missing", "front.Z"),
        ("camera", ".Z"),
    ] {
        assert!(document.select_depth_meters(layer, channel, 1.).is_err());
    }
    plane
}

#[test]
fn flat_layered_half_and_float_round_trip_to_exact_meter_samples() {
    selected();
}

#[test]
fn half_depth_uses_identical_words_before_and_after_storage() {
    let tiny = 2.0_f32.powi(-26);
    let document = ImageDocument::new(
        3,
        1,
        vec![ImageLayer::new(
            "",
            3,
            1,
            vec![ImageChannel::new(
                "Z",
                ExrSampleType::Half,
                vec![tiny, -tiny, 1.0001],
            )],
        )],
    )
    .unwrap();
    let path = std::env::temp_dir().join(format!("fluxen-half-depth-{}.exr", std::process::id()));
    document.write(&path).unwrap();
    let reopened = ImageDocument::read_with_limits(&path, ExrReadLimits::new(3, 1));
    std::fs::remove_file(path).unwrap();
    let actual = document.select_depth_meters("", "Z", 0.5).unwrap();
    let stored = reopened.unwrap().select_depth_meters("", "Z", 0.5).unwrap();
    let expected: Vec<_> = [0.0_f32, 0., 0.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    assert_eq!(actual.pixels, expected);
    assert_eq!(stored.pixels, expected);
}

#[test]
fn invalid_depth_scale_and_dimensions_do_not_return_partial_data() {
    let mut document = ImageDocument::from_depth_r32f(1, 1, &1.0_f32.to_le_bytes()).unwrap();
    for scale in [0., -1., f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(document.select_depth_meters("depth", "Z", scale).is_err());
    }
    for value in [-0.25, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX] {
        document.layers[0].channels[0].samples[0] = value;
        assert!(document.select_depth_meters("depth", "Z", 2.).is_err());
    }
    document.layers[0].channels[0].samples[0] = f32::MIN_POSITIVE;
    assert!(
        document
            .select_depth_meters("depth", "Z", f32::MIN_POSITIVE)
            .is_err()
    );
    document.layers[0].channels[0].samples.clear();
    assert!(document.select_depth_meters("depth", "Z", 1.).is_err());
    document.layers[0].channels[0].samples.push(1.);
    document.width = 2;
    assert!(document.select_depth_meters("depth", "Z", 1.).is_err());
}

#[cfg(feature = "wgpu")]
#[test]
fn uploaded_depth_is_read_back_as_the_original_r32float_meter_plane() {
    use fluxen::graph::{Executor, RenderGraph, SubmissionStatus};
    use fluxen::wgpu::WgpuBackend;
    use fluxen::{
        AlphaMode, ChannelRole, ColorMetadata, ColorSpace, FrameDesc, ImageDesc, ImageKind,
        TextureDesc, TextureUsage, Timestamp,
    };

    let plane = selected();
    let backend = match WgpuBackend::new() {
        Ok(backend) => backend,
        Err(e) if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") => {
            eprintln!("SKIP no wgpu adapter: {e}");
            return;
        }
        Err(e) => panic!("Required GPU unavailable: {e}"),
    };
    let desc = TextureDesc {
        format: plane.format,
        ..TextureDesc::rgba8_2d(
            plane.width,
            plane.height,
            TextureUsage::SAMPLED | TextureUsage::COPY_DST | TextureUsage::COPY_SRC,
        )
    };
    let color = ColorMetadata {
        color_space: ColorSpace::Linear,
        alpha_mode: AlphaMode::Opaque,
    };
    let image = ImageDesc::new(desc, ImageKind::Depth, color, vec![ChannelRole::Depth]).unwrap();
    let mut graph = RenderGraph::new();
    let source = graph.import_image(image).unwrap();
    graph.add_upload(source, plane.pixels).unwrap();
    let plan = graph.finish().unwrap();
    let frame = FrameDesc {
        image: desc,
        color,
        timestamp: Timestamp(0.),
        index: 1,
    };
    let mut executor = Executor::new(backend);
    let mut submission = executor.execute(&frame, &plan).unwrap();
    let mut ticket = executor
        .backend_mut()
        .begin_readback_for_submission(&submission, source, W, H)
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    let result = loop {
        if let Some(bytes) = executor.backend_mut().poll_readback(&mut ticket).unwrap() {
            break bytes;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "R32Float readback timed out"
        );
        std::thread::yield_now();
    };
    assert_eq!(
        executor.poll_submission(&mut submission).unwrap(),
        SubmissionStatus::Ready
    );
    assert_eq!(result, expected());
}
