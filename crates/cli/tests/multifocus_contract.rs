#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::{
    AlphaMode, ColorMetadata, ColorSpace, FrameRate, FrameSequence, FrameStream, ImageBuffer,
    Input, Sharpen, TextureDesc, TextureUsage,
    algorithms::{focus_stack_rgba8, sobel_rgba8, warp_rgba8_affine_to_extent},
    graph::{MultifocusNode, RenderGraph},
};

struct TestDirectory(PathBuf);

static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mforge-multifocus-{}-{nonce}-{}",
            std::process::id(),
            TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("test directory should be created");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run_cli_required_metal(arguments: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(arguments)
        .env("WGPU_BACKEND", "metal")
        .env("MOTIONFORGE_REQUIRE_GPU", "1")
        .output()
        .expect("mforge process should start")
}

fn multifocus_expression() -> &'static str {
    "[near][far]multifocus=iterations=200:auto-crop=true:crop-inset=0.015:levels=6:sharpness=1:enhance-contrast=false[focus];[focus]sobel[edges]"
}

#[test]
fn still_multifocus_composes_with_sobel_and_matches_cpu_oracle() {
    const WIDTH: u32 = 128;
    const HEIGHT: u32 = 96;
    let directory = TestDirectory::new();
    let pixels = textured_fixture(WIDTH, HEIGHT, 0x1234_5678);
    let first_path = directory.path().join("near.png");
    let second_path = directory.path().join("far.png");
    write_png(&first_path, WIDTH, HEIGHT, &pixels);
    write_png(&second_path, WIDTH, HEIGHT, &pixels);

    let images = vec![
        image_buffer(WIDTH, HEIGHT, pixels.clone()),
        image_buffer(WIDTH, HEIGHT, pixels.clone()),
    ];
    let descriptor = TextureDesc::rgba8_2d(
        WIDTH,
        HEIGHT,
        TextureUsage::SAMPLED | TextureUsage::COPY_DST,
    );
    let mut graph = RenderGraph::new();
    let input_textures = (0..images.len())
        .map(|_| graph.import_texture(descriptor).unwrap())
        .collect::<Vec<_>>();
    let reference = graph
        .attach(
            MultifocusNode::new(images)
                .with_input_textures(input_textures)
                .with_focus_levels(6)
                .with_sharpness(1.0)
                .with_automatic_crop(true)
                .with_crop_inset_fraction(0.015),
        )
        .expect("identical focus captures should register");
    let mut aligned = Vec::with_capacity(reference.registrations.len());
    for (index, registration) in reference.registrations.iter().enumerate() {
        assert!(
            (registration.output_to_input.x[0] - 1.0).abs() < 0.01
                && (registration.output_to_input.y[1] - 1.0).abs() < 0.01,
            "identical fixture registration {index} should preserve scale: {:?}",
            registration.output_to_input
        );
        aligned.push(
            warp_rgba8_affine_to_extent(
                &image_buffer(WIDTH, HEIGHT, pixels.clone()).pixels,
                WIDTH,
                HEIGHT,
                reference.extent.width,
                reference.extent.height,
                registration.output_to_input,
            )
            .expect("the reported automatic crop should remain within each source"),
        );
    }
    let fused = focus_stack_rgba8(&aligned, reference.extent.width, reference.extent.height, 6)
        .expect("CPU focus-stack reference should accept registered inputs");
    let sharpened = Sharpen::new(1.0)
        .unwrap()
        .apply_rgba8(&fused, reference.extent.width, reference.extent.height)
        .unwrap();
    let expected = sobel_rgba8(&sharpened, reference.extent.width, reference.extent.height)
        .expect("CPU Sobel reference should succeed");

    let output_pattern = directory.path().join("render/frame-%03d.png");
    let output = run_cli_required_metal(&[
        "-i".into(),
        format!("near=still:{}", first_path.display()),
        "-i".into(),
        format!("far=still:{}", second_path.display()),
        "-filter-complex".into(),
        multifocus_expression().into(),
        "-map".into(),
        "[edges]".into(),
        "-o".into(),
        output_pattern.to_string_lossy().into_owned(),
    ]);
    let diagnostics = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success(),
        "still Multifocus should execute in the existing graph session:\n{diagnostics}"
    );
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&output_pattern, FrameRate::new(1, 1).unwrap(), 1),
        None,
    )
    .expect("the CLI output should decode as a PNG sequence");
    let frame = stream
        .next_envelope()
        .unwrap()
        .expect("one Multifocus output frame should be published");
    let actual = frame.packed().unwrap();
    assert_eq!(
        (actual.width, actual.height),
        (reference.extent.width, reference.extent.height)
    );
    let max_error = expected
        .iter()
        .zip(&actual.pixels)
        .map(|(expected, actual)| expected.abs_diff(*actual))
        .max()
        .unwrap_or(0);
    assert!(stream.next_envelope().unwrap().is_none());

    assert!(
        max_error <= 12,
        "Multifocus→Sobel max channel error {max_error} exceeds the documented two-stage bound"
    );
}

#[test]
fn mismatched_still_extents_fail_before_publishing_multifocus_output() {
    let directory = TestDirectory::new();
    let first_path = directory.path().join("near.png");
    let second_path = directory.path().join("far.png");
    write_png(
        &first_path,
        128,
        96,
        &textured_fixture(128, 96, 0x1234_5678),
    );
    write_png(&second_path, 96, 96, &textured_fixture(96, 96, 0x1234_5678));
    let output_pattern = directory.path().join("failed/frame-%03d.png");
    let output = run_cli_required_metal(&[
        "-i".into(),
        format!("near=still:{}", first_path.display()),
        "-i".into(),
        format!("far=still:{}", second_path.display()),
        "-filter-complex".into(),
        multifocus_expression().into(),
        "-map".into(),
        "[edges]".into(),
        "-o".into(),
        output_pattern.to_string_lossy().into_owned(),
    ]);
    assert!(
        !output.status.success(),
        "mismatched source extents must fail"
    );
    assert!(
        !directory.path().join("failed").exists(),
        "failed Multifocus preflight must not publish a sequence directory"
    );
}

fn write_png(path: &Path, width: u32, height: u32, pixels: &[u8]) {
    let image = image::RgbaImage::from_raw(width, height, pixels.to_vec())
        .expect("RGBA fixture bytes should match the declared extent");
    image
        .save(path)
        .expect("test PNG fixture should be written");
}

fn image_buffer(width: u32, height: u32, pixels: Vec<u8>) -> ImageBuffer {
    ImageBuffer::rgba8(
        width,
        height,
        pixels,
        ColorMetadata {
            color_space: ColorSpace::Srgb,
            alpha_mode: AlphaMode::Straight,
        },
    )
    .unwrap()
}

fn textured_fixture(width: u32, height: u32, _seed: u32) -> Vec<u8> {
    let mut pixels = vec![0_u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let offset = ((y * width + x) * 4) as usize;
            let x = x as f32;
            let y = y as f32;
            pixels[offset] =
                (128.0 + 70.0 * (x * 0.13).sin() + 24.0 * ((x + y) * 0.035).sin()).round() as u8;
            pixels[offset + 1] =
                (128.0 + 68.0 * (y * 0.12).cos() + 20.0 * ((x - y) * 0.041).sin()).round() as u8;
            pixels[offset + 2] =
                (128.0 + 62.0 * ((x + y) * 0.075).cos() + 24.0 * (x * 0.043).sin()).round() as u8;
            pixels[offset + 3] = 255;
        }
    }
    pixels
}
