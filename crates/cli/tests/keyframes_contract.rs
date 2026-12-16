#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use motionforge::algorithms::{Exposure, exposure_rgba8};
use motionforge::io::{FrameRate, FrameSequence, FrameStream, Input, PixelFormat};

struct TestDirectory(PathBuf);

static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mforge-keyframes-{}-{nonce}-{}",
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

fn run_cli(arguments: &[String]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
        .args(arguments)
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("mforge process should start")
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

fn fixture_sequence_pattern() -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/animated_exposure/input/frame-%03d.png")
        .to_string_lossy()
        .into_owned()
}

fn base_graph_arguments(directory: &TestDirectory, output_name: &str) -> Vec<String> {
    vec![
        "-i".into(),
        format!("base={}", fixture_sequence_pattern()),
        "-vf".into(),
        "exposure=stops=0".into(),
        "--map".into(),
        "[out]".into(),
        "--output".into(),
        directory
            .path()
            .join(output_name)
            .to_string_lossy()
            .into_owned(),
    ]
}

fn assert_no_published_output_or_staging(directory: &TestDirectory, output_name: &str) {
    let output = directory.path().join(output_name);
    assert!(
        !output.exists(),
        "invalid animation must not publish output {}",
        output.display()
    );
    let output_prefix = output_name.split('%').next().unwrap_or(output_name);
    let leftovers = fs::read_dir(directory.path())
        .expect("test directory should remain readable")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            name.starts_with(output_prefix) || name.contains(".mforge-") || name.contains("staging")
        })
        .collect::<Vec<_>>();
    assert!(
        leftovers.is_empty(),
        "invalid animation left staging artifacts: {leftovers:?}"
    );
}

#[test]
fn cli_help_exposes_both_keyframe_sources_and_documents_stable_ids() {
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .arg("--help")
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("mforge process should start");
    let text = output_text(&output);
    assert!(output.status.success(), "help command failed:\n{text}");
    assert!(
        text.contains("--keyframe"),
        "missing inline keyframe option:\n{text}"
    );
    assert!(
        text.contains("--animation"),
        "missing sidecar option:\n{text}"
    );
    assert!(
        text.contains("node-") || text.contains("stable"),
        "help should explain stable node identity:\n{text}"
    );
}

#[test]
fn versioned_sidecar_is_accepted_for_print_graph_without_opening_media() {
    let directory = TestDirectory::new();
    let sidecar = directory.path().join("valid.mfg.anim.json");
    fs::write(
        &sidecar,
        r#"{
  "schema_version": 1,
  "tracks": [{
    "node_id": "node-000001",
    "param_id": "motionforge.exposure.stops",
    "time_domain": "presentation_time_ns",
    "interpolation": "linear",
    "keys": [
      {"time": 0, "value": 0.0},
      {"time": 2500000000, "value": 1.25}
    ]
  }]
}"#,
    )
    .expect("sidecar fixture should be written");

    let output = run_cli(&[
        "-i".into(),
        "base=missing.png".into(),
        "-vf".into(),
        "exposure=stops=0".into(),
        "--animation".into(),
        sidecar.to_string_lossy().into_owned(),
        "--print-graph".into(),
    ]);
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "valid version-1 sidecar should not open media in print-graph mode:\n{text}"
    );
    assert_eq!(
        output.stdout,
        b"[base]exposure=stops=0[out]\nMapped outputs: [out]\n"
    );
}

#[test]
fn lens_flare_source_tracks_are_accepted_for_a_stable_graph_node() {
    let directory = TestDirectory::new();
    let scene = directory.path().join("scene.json");
    fs::write(
        &scene,
        r#"{"schema_version":1,"sources":[{"x":0.625,"y":0.375}],"elements":[{"id":42,"kind":"glow","radius":0.24,"intensity":0.8,"color":{"r":1.0,"g":0.72,"b":0.42}}]}"#,
    )
    .expect("valid Lens Flare scene should be written");
    let sidecar = directory.path().join("flare.mfg.anim.json");
    fs::write(
        &sidecar,
        r#"{
  "schema_version": 1,
  "tracks": [
    {
      "node_id": "node-000001",
      "param_id": "motionforge.lens_flare.source.x",
      "time_domain": "presentation_time_ns",
      "interpolation": "linear",
      "keys": [{"time": 0, "value": 0.25}, {"time": 1000000000, "value": 0.75}]
    },
    {
      "node_id": "node-000001",
      "param_id": "motionforge.lens_flare.source.y",
      "time_domain": "presentation_time_ns",
      "interpolation": "smooth",
      "keys": [{"time": 0, "value": 0.2}, {"time": 1000000000, "value": 0.8}]
    }
  ]
}"#,
    )
    .expect("Lens Flare animation sidecar should be written");

    let expression = format!("[base]lens-flare=scene={}[flare]", scene.to_string_lossy());
    let output = run_cli(&[
        "-i".into(),
        "base=missing.png".into(),
        "--filter-complex".into(),
        expression,
        "--map".into(),
        "[flare]".into(),
        "--animation".into(),
        sidecar.to_string_lossy().into_owned(),
        "--print-graph".into(),
    ]);
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "valid Lens Flare source tracks should bind to the stable graph node without opening media:\n{text}"
    );
    assert!(text.contains("Mapped outputs: [flare]"));
}

#[test]
fn lens_flare_coordinates_outside_normalized_range_fail_before_output() {
    let directory = TestDirectory::new();
    let scene = directory.path().join("scene.json");
    fs::write(
        &scene,
        r#"{"schema_version":1,"sources":[{"x":0.5,"y":0.5}],"elements":[{"id":42,"kind":"glow","radius":0.24,"intensity":0.8,"color":{"r":1.0,"g":0.72,"b":0.42}}]}"#,
    )
    .expect("valid Lens Flare scene should be written");
    let sidecar = directory.path().join("invalid.mfg.anim.json");
    fs::write(
        &sidecar,
        r#"{"schema_version":1,"tracks":[{"node_id":"node-000001","param_id":"motionforge.lens_flare.source.x","time_domain":"frame_index","interpolation":"linear","keys":[{"time":0,"value":0.5},{"time":1,"value":1.01}]}]}"#,
    )
    .expect("out-of-range Lens Flare sidecar should be written");
    let output = run_cli(&[
        "-i".into(),
        "base=missing.png".into(),
        "--filter-complex".into(),
        format!("[base]lens-flare=scene={}[flare]", scene.display()),
        "--map".into(),
        "[flare]".into(),
        "--animation".into(),
        sidecar.display().to_string(),
        "--print-graph".into(),
    ]);
    let text = output_text(&output);
    assert!(
        !output.status.success(),
        "source coordinates outside normalized bounds must fail before media decode"
    );
    assert!(
        text.contains("[0, 1]"),
        "range diagnostic should identify normalized bounds: {text}"
    );
    assert!(
        !directory.path().join("missing.png").exists(),
        "validation must not create output or source artifacts"
    );
}

#[test]
fn invalid_inline_tracks_fail_before_output_or_staging_artifacts_are_created() {
    let invalid_tracks = [
        (
            "unknown node",
            "node-999999:motionforge.exposure.stops@0s=0.0:linear",
            "node-999999",
        ),
        (
            "unknown parameter",
            "node-000001:motionforge.exposure.unknown@0s=0.0:linear",
            "motionforge.exposure.unknown",
        ),
        (
            "equivalent-time duplicate",
            "node-000001:motionforge.exposure.stops@1s=0.0:linear",
            "duplicate",
        ),
        (
            "mixed time domains",
            "node-000001:motionforge.exposure.stops@1frame=1.0:linear",
            "domain",
        ),
        (
            "out-of-range Exposure",
            "node-000001:motionforge.exposure.stops@0s=33.0:linear",
            "within",
        ),
        (
            "scientific-notation timestamp",
            "node-000001:motionforge.exposure.stops@1e3s=0.0:linear",
            "time",
        ),
    ];

    for (index, (case, keyframe, expected_diagnostic)) in invalid_tracks.into_iter().enumerate() {
        let directory = TestDirectory::new();
        let output_name = format!("invalid-{index}-%03d.png");
        let mut arguments = base_graph_arguments(&directory, &output_name);
        arguments.extend(["--keyframe".into(), keyframe.into()]);
        if case == "equivalent-time duplicate" {
            arguments.extend([
                "--keyframe".into(),
                "node-000001:motionforge.exposure.stops@1000ms=0.5:linear".into(),
            ]);
        }
        if case == "mixed time domains" {
            let last_argument = arguments.len() - 1;
            arguments[last_argument] =
                "node-000001:motionforge.exposure.stops@0s=0.0:linear".into();
            arguments.extend([
                "--keyframe".into(),
                "node-000001:motionforge.exposure.stops@1frame=1.0:linear".into(),
            ]);
        }

        let output = run_cli(&arguments);
        let text = output_text(&output);
        assert!(
            !output.status.success(),
            "{case} must fail before rendering:\n{text}"
        );
        assert!(
            text.to_ascii_lowercase()
                .contains(&expected_diagnostic.to_ascii_lowercase()),
            "{case} should mention {expected_diagnostic:?}:\n{text}"
        );
        assert_no_published_output_or_staging(&directory, &output_name);
    }
}

#[test]
fn unsupported_sidecar_version_fails_before_output_publication() {
    let directory = TestDirectory::new();
    let sidecar = directory.path().join("future.mfg.anim.json");
    fs::write(&sidecar, r#"{"schema_version":99,"tracks":[]}"#)
        .expect("sidecar fixture should be written");
    let output_name = "unsupported-version-%03d.png";
    let mut arguments = base_graph_arguments(&directory, output_name);
    arguments.extend(["--animation".into(), sidecar.to_string_lossy().into_owned()]);

    let output = run_cli(&arguments);
    let text = output_text(&output);
    assert!(
        !output.status.success(),
        "unsupported schema must fail:\n{text}"
    );
    assert!(
        text.to_ascii_lowercase().contains("version"),
        "unsupported schema diagnostic should mention its version:\n{text}"
    );
    assert_no_published_output_or_staging(&directory, output_name);
}

#[test]
fn animated_exposure_sidecar_drives_timestamp_and_frame_tracks_on_metal() {
    let directory = TestDirectory::new();
    let source_pattern = fixture_sequence_pattern();
    let output_name = "animated-%03d.png";
    let output_directory = directory.path().join("rendered");
    let output_pattern = output_directory.join(output_name);
    let sidecar = directory.path().join("animation.mfg.anim.json");
    let graph_document = directory.path().join("animation.mfg");
    fs::write(
        &graph_document,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"exposure-first\",\"output\":\"first\"},{\"id\":\"exposure-second\",\"output\":\"out\"}],\"outputs\":[\"out\"]}\n[base]exposure=stops=0[first];[first]exposure=stops=0[out]\n",
    )
    .expect("versioned graph document fixture should be written");
    fs::write(
        &sidecar,
        r#"{
  "schema_version": 1,
  "tracks": [
    {
      "node_id": "exposure-first",
      "param_id": "motionforge.exposure.stops",
      "time_domain": "presentation_time_ns",
      "interpolation": "linear",
      "keys": [
        {"time": 0, "value": 0.0},
        {"time": 750000000, "value": 1.5}
      ]
    },
    {
      "node_id": "exposure-second",
      "param_id": "motionforge.exposure.stops",
      "time_domain": "frame_index",
      "interpolation": "linear",
      "keys": [
        {"time": 0, "value": 0.0},
        {"time": 3, "value": 0.6}
      ]
    }
  ]
}"#,
    )
    .expect("animation sidecar fixture should be written");

    let arguments = vec![
        "-i".into(),
        format!("base={source_pattern}"),
        "--fps".into(),
        "4/1".into(),
        "--filter-complex-file".into(),
        graph_document.to_string_lossy().into_owned(),
        "--animation".into(),
        sidecar.to_string_lossy().into_owned(),
        "-map".into(),
        "[out]".into(),
        "-o".into(),
        output_pattern.to_string_lossy().into_owned(),
    ];

    let output = run_cli_required_metal(&arguments);
    let text = output_text(&output);
    assert!(
        output.status.success(),
        "required-Metal animated Exposure CLI run failed:\n{text}"
    );

    let frame_rate = FrameRate::new(4, 1).expect("fixture frame rate should be valid");
    let mut inputs = FrameSequence::open_with_format(
        Input::sequence(Path::new(&source_pattern), frame_rate, 1),
        PixelFormat::Rgba8,
        None,
    )
    .expect("checked-in input sequence should decode");
    let mut outputs = FrameSequence::open_with_format(
        Input::sequence(&output_pattern, frame_rate, 1),
        PixelFormat::Rgba8,
        None,
    )
    .expect("required-Metal output sequence should decode");
    assert_eq!(inputs.frame_rate(), Some(frame_rate));
    assert_eq!(outputs.frame_rate(), Some(frame_rate));

    let timestamp_stops = [0.0_f32, 0.5, 1.0, 1.5];
    let frame_stops = [0.0_f32, 0.2, 0.4, 0.6];
    let mut observed_dimensions = None;
    let mut frame_index = 0_usize;
    loop {
        let input = inputs
            .next_envelope()
            .expect("input frame should decode without error");
        let rendered = outputs
            .next_envelope()
            .expect("rendered frame should decode without error");
        let (input, rendered) = match (input, rendered) {
            (Some(input), Some(rendered)) => (input, rendered),
            (None, None) => break,
            _ => panic!("animated CLI output count differs at frame {frame_index}"),
        };
        assert!(
            frame_index < timestamp_stops.len(),
            "unexpected extra frame"
        );
        let expected_timestamp = frame_index as f64 / 4.0;
        assert_eq!(input.index, frame_index as u64, "input frame order");
        assert_eq!(rendered.index, frame_index as u64, "output frame order");
        assert!(
            (input.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "input frame {frame_index} PTS should be {expected_timestamp}, got {}",
            input.pts_seconds
        );
        assert!(
            (rendered.pts_seconds - expected_timestamp).abs() < 1.0e-9,
            "output frame {frame_index} PTS should be {expected_timestamp}, got {}",
            rendered.pts_seconds
        );

        let source = input.packed().expect("input frame should be RGBA8");
        let actual = rendered.packed().expect("output frame should be RGBA8");
        let dimensions = (source.width, source.height);
        assert_eq!(
            dimensions,
            (640, 360),
            "checked-in animated Exposure fixture dimensions"
        );
        assert_eq!(
            (actual.width, actual.height),
            dimensions,
            "output frame {frame_index} dimensions"
        );
        if let Some(first_dimensions) = observed_dimensions {
            assert_eq!(
                dimensions, first_dimensions,
                "input dimensions remain stable"
            );
        } else {
            observed_dimensions = Some(dimensions);
        }

        let time_adjusted = exposure_rgba8(
            &source.pixels,
            source.width,
            source.height,
            Exposure::new(timestamp_stops[frame_index]).expect("timestamp stops are valid"),
        )
        .expect("CPU reference should apply presentation-time Exposure");
        let expected = exposure_rgba8(
            &time_adjusted,
            source.width,
            source.height,
            Exposure::new(frame_stops[frame_index]).expect("frame-index stops are valid"),
        )
        .expect("CPU reference should apply frame-index Exposure");
        let (expected_pixels, expected_tail) = expected.as_chunks::<4>();
        let (actual_pixels, actual_tail) = actual.pixels.as_chunks::<4>();
        assert!(expected_tail.is_empty() && actual_tail.is_empty());
        assert_eq!(expected_pixels.len(), actual_pixels.len());
        for (pixel_index, (expected_pixel, actual_pixel)) in
            expected_pixels.iter().zip(actual_pixels).enumerate()
        {
            assert_eq!(
                actual_pixel[3], expected_pixel[3],
                "frame {frame_index}, pixel {pixel_index}: Exposure must preserve alpha"
            );
            for channel in 0..3 {
                let error = expected_pixel[channel].abs_diff(actual_pixel[channel]);
                assert!(
                    error <= 1,
                    "frame {frame_index}, pixel {pixel_index}, channel {channel}: expected {}, got {}, error {error} exceeds the documented Exposure UNORM tie tolerance",
                    expected_pixel[channel],
                    actual_pixel[channel]
                );
            }
        }
        frame_index += 1;
    }
    assert_eq!(frame_index, 4, "fixture contains exactly four frames");

    let mut artifacts = fs::read_dir(&output_directory)
        .expect("output directory should remain readable")
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with("animated-") && name.ends_with(".png"))
        .collect::<Vec<_>>();
    artifacts.sort();
    assert_eq!(
        artifacts,
        [
            "animated-001.png",
            "animated-002.png",
            "animated-003.png",
            "animated-004.png"
        ],
        "CLI should publish exactly four numbered output artifacts"
    );
}
