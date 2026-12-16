#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::algorithms::{
    FlareColor, FlareElement, FlareSource, LensFlare, lens_flare_rgba8, sobel_rgba8,
};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const PIXEL_TOLERANCE: u8 = 2;
static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mforge-lens-flare-contract-{}-{nonce}-{}",
            std::process::id(),
            TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("test directory should be created");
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

fn input_pixels() -> Vec<u8> {
    let mut pixels = Vec::with_capacity((WIDTH * HEIGHT * 4) as usize);
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            pixels.extend_from_slice(&[
                (x * 11 + y * 3) as u8,
                (x * 5 + y * 17) as u8,
                (x * 13 + y * 7) as u8,
                96 + ((x + 2 * y) % 160) as u8,
            ]);
        }
    }
    pixels
}

fn expected_animated_pixels(input: &[u8], x: f32, y: f32) -> Vec<u8> {
    let flare = LensFlare::new(
        FlareSource::new(x, y).expect("animated source is valid"),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .expect("test flare is valid");
    let flare_pixels = lens_flare_rgba8(input, WIDTH, HEIGHT, &flare)
        .expect("CPU Lens Flare reference should accept the fixture");
    sobel_rgba8(&flare_pixels, WIDTH, HEIGHT)
        .expect("CPU Sobel reference should accept the flare output")
}

fn scene_json() -> &'static str {
    r#"{"schema_version":1,"sources":[{"x":0.625,"y":0.375}],"elements":[{"id":42,"kind":"glow","radius":0.24,"intensity":0.8,"color":{"r":1.0,"g":0.72,"b":0.42}}]}"#
}

fn expected_pixels(input: &[u8]) -> Vec<u8> {
    let flare = LensFlare::new(
        FlareSource::new(0.625, 0.375).expect("test source is valid"),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .expect("test flare is valid");
    let flare_pixels = lens_flare_rgba8(input, WIDTH, HEIGHT, &flare)
        .expect("CPU Lens Flare reference should accept the fixture");
    sobel_rgba8(&flare_pixels, WIDTH, HEIGHT)
        .expect("CPU Sobel reference should accept the flare output")
}

fn difference_report(actual: &[u8], expected: &[u8]) -> (u8, usize, Option<(usize, u8, u8)>) {
    let mut max_error = 0;
    let mut over_tolerance = 0;
    let mut worst = None;
    for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
        let error = actual.abs_diff(expected);
        if error > max_error {
            max_error = error;
            worst = Some((index, actual, expected));
        }
        if error > PIXEL_TOLERANCE {
            over_tolerance += 1;
        }
    }
    (max_error, over_tolerance, worst)
}

fn run_cli_required_metal(arguments: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(arguments)
        .env("WGPU_BACKEND", "metal")
        .env("MOTIONFORGE_REQUIRE_GPU", "1")
        .output()
        .expect("mforge process should start")
}

fn output_text(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn lens_scene_overwrite_arguments(input: &Path, scene: &Path, destination: &Path) -> Vec<String> {
    vec![
        "--overwrite".into(),
        "-i".into(),
        format!("base=still:{}", input.display()),
        "-filter-complex".into(),
        format!("[base]lens-flare=scene={}[flare]", scene.display()),
        "-map".into(),
        "[flare]".into(),
        "-o".into(),
        destination.display().to_string(),
    ]
}

#[test]
fn overwrite_lens_scene_replaces_a_separate_occupied_png() {
    let directory = TestDirectory::new();
    let input = directory.path().join("input.png");
    let scene = directory.path().join("scene.json");
    let destination = directory.path().join("result.png");
    let source = input_pixels();
    image::save_buffer(&input, &source, WIDTH, HEIGHT, image::ColorType::Rgba8).unwrap();
    fs::write(&scene, scene_json()).unwrap();
    image::save_buffer(
        &destination,
        &[32, 52, 60, 77],
        1,
        1,
        image::ColorType::Rgba8,
    )
    .unwrap();
    let previous = fs::read(&destination).unwrap();
    let source_bytes = fs::read(&input).unwrap();

    let result = run_cli_required_metal(&lens_scene_overwrite_arguments(
        &input,
        &scene,
        &destination,
    ));
    assert!(result.status.success(), "{}", output_text(&result));
    assert_ne!(fs::read(&destination).unwrap(), previous);
    assert_eq!(fs::read(&input).unwrap(), source_bytes);
    assert_eq!(fs::read(&scene).unwrap(), scene_json().as_bytes());
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 3);

    let actual = image::open(&destination).unwrap().into_rgba8();
    assert_eq!(actual.dimensions(), (WIDTH, HEIGHT));
    let flare = LensFlare::new(
        FlareSource::new(0.625, 0.375).unwrap(),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .unwrap();
    let expected = lens_flare_rgba8(&source, WIDTH, HEIGHT, &flare).unwrap();
    let (maximum, over_tolerance, worst) = difference_report(actual.as_raw(), &expected);
    assert_eq!(
        over_tolerance, 0,
        "maximum error {maximum}; worst byte: {worst:?}"
    );
    assert!(
        actual
            .as_raw()
            .iter()
            .skip(3)
            .step_by(4)
            .eq(source.iter().skip(3).step_by(4)),
        "Lens Flare replacement must preserve the input alpha exactly"
    );
}

#[cfg(unix)]
#[test]
fn overwrite_lens_scene_refuses_an_occupied_png_hardlinked_to_scene() {
    use std::os::unix::fs::MetadataExt;

    let directory = TestDirectory::new();
    let input = directory.path().join("input.png");
    let scene = directory.path().join("scene.json");
    let destination = directory.path().join("scene-link.png");
    image::save_buffer(
        &input,
        &input_pixels(),
        WIDTH,
        HEIGHT,
        image::ColorType::Rgba8,
    )
    .unwrap();
    fs::write(&scene, scene_json()).unwrap();
    fs::hard_link(&scene, &destination).unwrap();
    let original = fs::metadata(&scene).unwrap();

    let result = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(lens_scene_overwrite_arguments(&input, &scene, &destination))
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("run Lens Flare scene alias preflight");
    assert!(!result.status.success());
    for path in [&scene, &destination] {
        assert_eq!(fs::read(path).unwrap(), scene_json().as_bytes());
        let actual = fs::metadata(path).unwrap();
        assert_eq!(
            (actual.dev(), actual.ino()),
            (original.dev(), original.ino())
        );
    }
    assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 3);
    let diagnostic = output_text(&result);
    assert!(
        diagnostic.contains("alias") && diagnostic.contains("scene.json"),
        "the diagnostic must identify the aliased scene dependency before GPU setup:\n{diagnostic}"
    );
}

#[test]
fn lens_flare_composes_with_sobel_on_required_metal_and_matches_cpu_reference() {
    let directory = TestDirectory::new();
    let input_path = directory.path().join("input.png");
    let scene_path = directory.path().join("scene.json");
    let output_pattern = directory.path().join("output/frame-%03d.png");
    let source = input_pixels();
    image::save_buffer(&input_path, &source, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("deterministic RGBA8 fixture should be written");
    fs::write(&scene_path, scene_json()).expect("static scene DTO should be written");

    let flare_only_path = directory.path().join("flare-only/frame-%03d.png");
    let flare_only_arguments = vec![
        "-i".into(),
        format!("base=still:{}", input_path.display()),
        "-filter-complex".into(),
        format!("[base]lens-flare=scene={}[flare]", scene_path.display()),
        "-map".into(),
        "[flare]".into(),
        "-o".into(),
        flare_only_path.display().to_string(),
    ];
    let flare_only_output = run_cli_required_metal(&flare_only_arguments);
    assert!(
        flare_only_output.status.success(),
        "Lens Flare-only render should pass on required Metal: {}",
        output_text(&flare_only_output)
    );
    let flare_only_image = image::open(directory.path().join("flare-only/frame-001.png"))
        .expect("flare-only output should decode")
        .to_rgba8();
    let flare = LensFlare::new(
        FlareSource::new(0.625, 0.375).expect("test source is valid"),
        vec![FlareElement::Glow {
            radius: 0.24,
            intensity: 0.8,
            color: FlareColor::WARM_WHITE,
        }],
    )
    .expect("test flare is valid");
    let flare_reference = lens_flare_rgba8(&source, WIDTH, HEIGHT, &flare)
        .expect("CPU flare reference should accept fixture");
    let flare_report = difference_report(flare_only_image.as_raw(), &flare_reference);
    eprintln!(
        "Lens Flare-only Metal parity: max_error={}, over_tolerance={}, worst={:?}",
        flare_report.0, flare_report.1, flare_report.2
    );

    let arguments = vec![
        "-i".into(),
        format!("base=still:{}", input_path.display()),
        "-filter-complex".into(),
        format!(
            "[base]lens-flare=scene={}[flare];[flare]sobel[edges]",
            scene_path.display()
        ),
        "-map".into(),
        "[edges]".into(),
        "-o".into(),
        output_pattern.display().to_string(),
    ];
    let output = run_cli_required_metal(&arguments);
    let message = output_text(&output);
    assert!(
        output.status.success(),
        "Lens Flare → Sobel should execute through RenderGraph on the required Metal adapter:\n{message}"
    );

    let image_path = directory.path().join("output/frame-001.png");
    assert!(
        image_path.is_file(),
        "expected rendered image at {}",
        image_path.display()
    );
    let actual = image::open(&image_path)
        .expect("rendered image should decode")
        .to_rgba8();
    assert_eq!(actual.dimensions(), (WIDTH, HEIGHT), "output extent");
    let expected = expected_pixels(&source);
    assert_eq!(
        actual.as_raw().len(),
        expected.len(),
        "RGBA8 payload length"
    );
    let report = difference_report(actual.as_raw(), &expected);
    eprintln!(
        "Lens Flare → Sobel Metal parity: max_error={}, over_tolerance={}, worst={:?}",
        report.0, report.1, report.2
    );
    assert_eq!(
        report.1, 0,
        "Metal Lens Flare → Sobel parity: max_error={}, over_tolerance={}, worst={:?}",
        report.0, report.1, report.2
    );
}

#[test]
fn animated_lens_flare_sequence_matches_cpu_reference_for_each_frame_snapshot() {
    let directory = TestDirectory::new();
    let input_pattern = directory.path().join("input/frame-%03d.png");
    let output_pattern = directory.path().join("output/frame-%03d.png");
    let scene_path = directory.path().join("scene.json");
    let animation_path = directory.path().join("motion.mfg.anim.json");
    let input_frames = (0..3)
        .map(|frame| {
            input_pixels()
                .into_iter()
                .enumerate()
                .map(|(index, value)| value.wrapping_add(((index % 11 + frame * 3) % 256) as u8))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    for (index, pixels) in input_frames.iter().enumerate() {
        let path = directory
            .path()
            .join(format!("input/frame-{:03}.png", index + 1));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        image::save_buffer(&path, pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
            .expect("deterministic sequence input should be written");
    }
    fs::write(&scene_path, scene_json()).expect("static flare scene should be written");
    fs::write(
        &animation_path,
        r#"{
  "schema_version": 1,
  "tracks": [
    {"node_id":"node-000001","param_id":"motionforge.lens_flare.source.x","time_domain":"presentation_time_ns","interpolation":"linear","keys":[{"time":0,"value":0.1},{"time":80000000,"value":0.9}]},
    {"node_id":"node-000001","param_id":"motionforge.lens_flare.source.y","time_domain":"frame_index","interpolation":"smooth","keys":[{"time":0,"value":0.15},{"time":2,"value":0.85}]}
  ]
}"#,
    )
    .expect("stable-ID Lens Flare animation sidecar should be written");

    let arguments = vec![
        "-i".into(),
        format!("base={}", input_pattern.display()),
        "-filter-complex".into(),
        format!(
            "[base]lens-flare=scene={}[flare];[flare]sobel[edges]",
            scene_path.display()
        ),
        "-map".into(),
        "[edges]".into(),
        "--animation".into(),
        animation_path.display().to_string(),
        "--keyframe".into(),
        "node-000001:motionforge.lens_flare.source.x@0s=0.2:linear".into(),
        "--keyframe".into(),
        "node-000001:motionforge.lens_flare.source.x@80ms=0.8:linear".into(),
        "-o".into(),
        output_pattern.display().to_string(),
    ];
    let output = run_cli_required_metal(&arguments);
    let message = output_text(&output);
    assert!(
        output.status.success(),
        "animated Lens Flare sequence should run through one graph/session on required Metal:\n{message}"
    );
    let repeat_pattern = directory.path().join("repeat/frame-%03d.png");
    let mut repeat_arguments = arguments.clone();
    *repeat_arguments.last_mut().unwrap() = repeat_pattern.display().to_string();
    let repeat = run_cli_required_metal(&repeat_arguments);
    assert!(
        repeat.status.success(),
        "repeated animated render should succeed:\n{}",
        output_text(&repeat)
    );

    for (index, (input, (x, y))) in input_frames
        .iter()
        .zip([(0.2, 0.15), (0.5, 0.5), (0.8, 0.85)])
        .enumerate()
    {
        let path = directory
            .path()
            .join(format!("output/frame-{:03}.png", index + 1));
        let actual = image::open(&path)
            .unwrap_or_else(|error| {
                panic!("animated output {} should decode: {error}", path.display())
            })
            .to_rgba8();
        assert_eq!(actual.dimensions(), (WIDTH, HEIGHT));
        let expected = expected_animated_pixels(input, x, y);
        let report = difference_report(actual.as_raw(), &expected);
        assert_eq!(
            report.1, 0,
            "frame {index} animation snapshot CPU parity: max_error={}, over_tolerance={}, worst={:?}",
            report.0, report.1, report.2
        );
        let repeated_path = directory
            .path()
            .join(format!("repeat/frame-{:03}.png", index + 1));
        let repeated = image::open(&repeated_path)
            .unwrap_or_else(|error| {
                panic!(
                    "repeated output {} should decode: {error}",
                    repeated_path.display()
                )
            })
            .to_rgba8();
        assert_eq!(
            repeated.as_raw(),
            actual.as_raw(),
            "repeated frame {index} must be byte deterministic"
        );
    }
}
