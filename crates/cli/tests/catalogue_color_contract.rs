#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::{
    algorithms::{Gamma, Levels, Saturation, gamma_rgba8, levels_rgba8, saturation_rgba8},
    io::{FrameSequence, FrameStream, Input, PixelFormat},
};
use serde_json::Value;

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const FFMPEG_GRAPH: &str = "[base]gamma=gamma=1.35[mid];[mid]saturation=amount=0.55[sat];[sat]levels=black=0.08:white=0.93:gamma=1.2[out]";
const COMPACT_GRAPH: &str = "[base]gamma=gamma:1.35[mid];[mid]saturation=amount:0.55[sat];[sat]levels=black:0.08,white:0.93,gamma:1.2[out]";

struct FixtureDirectory(PathBuf);

impl FixtureDirectory {
    fn new() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let directory = std::env::temp_dir().join(format!(
            "mforge-catalogue-colors-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&directory).expect("reserve an isolated catalogue color fixture directory");
        Self(directory)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_mforge"))
}

fn diagnostic(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn syntax_only(arguments: &[&str]) -> Output {
    cli()
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .args(arguments)
        .output()
        .expect("start CLI syntax or catalogue contract")
}

fn require_success(output: &Output, step: &str) {
    assert!(output.status.success(), "{step}: {}", diagnostic(output));
}

#[test]
fn catalogue_color_details_report_actual_defaults_ranges_and_executable_examples() {
    for (filter, parameters) in [
        ("gamma", &[("gamma", "1", "0.01")][..]),
        ("saturation", &[("amount", "1", "0..=4")][..]),
        (
            "levels",
            &[
                ("black", "0", "0..=1"),
                ("white", "1", "0..=1"),
                ("gamma", "1", "positive"),
            ][..],
        ),
    ] {
        let output = syntax_only(&["filters", filter, "--format", "json"]);
        require_success(&output, filter);
        let records: Value = serde_json::from_slice(&output.stdout).expect("filter details JSON");
        let records = records.as_array().expect("the filter details record array");
        assert_eq!(
            records.len(),
            1,
            "one matching catalogue record for {filter}"
        );
        let record = &records[0];
        assert_eq!(record["name"], filter);
        assert!(record["inputs"][0].as_str().unwrap().contains("RGBA8"));
        assert!(record["outputs"][0].as_str().unwrap().contains("RGBA8"));
        assert!(record["backend"].as_str().unwrap().contains("wgpu"));
        assert!(
            record["example"].as_str().unwrap().contains(filter),
            "{filter}: example should invoke the named operation"
        );
        let actual = record["parameters"]
            .as_array()
            .expect("catalogued parameters");
        for &(name, default, range) in parameters {
            let parameter = actual
                .iter()
                .find(|parameter| parameter["name"] == name)
                .unwrap_or_else(|| panic!("{filter}: missing {name} field"));
            assert_eq!(parameter["default"], default, "{filter}: {name} default");
            let constraint = parameter["constraints"].as_str().unwrap().replace(' ', "");
            assert!(
                constraint.contains(range),
                "{filter}: {name} missing {range:?} in {constraint:?}"
            );
        }
    }
}

#[test]
fn catalogue_color_graph_round_trips_both_dialects_and_default_values() {
    let emit = |dialect, graph| {
        let output = syntax_only(&[
            "-i",
            "base=still:missing.png",
            "--filter-syntax",
            dialect,
            "--filter-complex",
            graph,
            "-map",
            "[out]",
            "--print-graph",
        ]);
        require_success(&output, dialect);
        assert!(
            output.stderr.is_empty(),
            "unexpected diagnostics: {}",
            diagnostic(&output)
        );
        String::from_utf8(output.stdout).expect("canonical filtergraph text")
    };

    let expected = format!("{FFMPEG_GRAPH}\nMapped outputs: [out]\n");
    let ffmpeg = emit("ffmpeg", FFMPEG_GRAPH);
    assert_eq!(ffmpeg, expected);
    assert_eq!(emit("compact", COMPACT_GRAPH), ffmpeg);
    assert_eq!(emit("ffmpeg", ffmpeg.lines().next().unwrap()), ffmpeg);
    assert_eq!(
        emit(
            "ffmpeg",
            "[base]gamma[mid];[mid]saturation[sat];[sat]levels[out]"
        ),
        "[base]gamma=gamma=1[mid];[mid]saturation=amount=1[sat];[sat]levels=black=0:white=1:gamma=1[out]\nMapped outputs: [out]\n"
    );
}

fn render_png(input: &Path, output: &Path, dialect: &str, graph: &str) -> Output {
    let mut command = cli();
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    command
        .args([
            "-i",
            &format!("base=still:{}", input.display()),
            "--filter-syntax",
            dialect,
            "--filter-complex",
            graph,
            "-map",
            "[out]",
            "-o",
        ])
        .arg(output)
        .output()
        .expect("start native CLI color graph")
}

#[test]
fn catalogue_color_graph_matches_independent_cpu_reference_through_png_round_trip() {
    let directory = FixtureDirectory::new();
    let input_path = directory.file("plate.png");
    let output_path = directory.file("adjusted.png");
    let pixels = (0..WIDTH * HEIGHT)
        .flat_map(|index| {
            [
                (13 * index + 17) as u8,
                (41 * index + 63) as u8,
                (29 * index + 117) as u8,
                (47 * index) as u8,
            ]
        })
        .collect::<Vec<_>>();
    image::save_buffer(&input_path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("write deterministic partial-workgroup PNG");
    let output = render_png(&input_path, &output_path, "ffmpeg", FFMPEG_GRAPH);
    if !output.status.success() && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") {
        let message = diagnostic(&output).to_ascii_lowercase();
        if message.contains("failed to acquire a gpu adapter:")
            || message.contains("no suitable gpu adapters")
        {
            eprintln!("SKIP native catalogue color graph: {message}");
            return;
        }
    }
    require_success(&output, "render gamma → saturation → levels graph");

    let gamma = gamma_rgba8(&pixels, WIDTH, HEIGHT, Gamma::new(1.35).unwrap()).unwrap();
    let saturation =
        saturation_rgba8(&gamma, WIDTH, HEIGHT, Saturation::new(0.55).unwrap()).unwrap();
    let expected = levels_rgba8(
        &saturation,
        WIDTH,
        HEIGHT,
        Levels::new(0.08, 0.93, 1.2, 0.0, 1.0).unwrap(),
    )
    .unwrap();
    assert_ne!(expected, pixels, "the reference chain must be nonidentity");
    let mut decoder =
        FrameSequence::open_with_format(Input::video(&output_path), PixelFormat::Rgba8, None)
            .expect("open published native PNG");
    let frame = decoder
        .next_envelope()
        .unwrap()
        .expect("one processed PNG frame");
    let packed = frame.packed().unwrap();
    let compact_path = directory.file("compact.png");
    let compact_output = render_png(&input_path, &compact_path, "compact", COMPACT_GRAPH);
    require_success(&compact_output, "render equivalent compact graph");
    let mut compact_decoder =
        FrameSequence::open_with_format(Input::video(&compact_path), PixelFormat::Rgba8, None)
            .expect("open published compact PNG");
    let compact_frame = compact_decoder.next_envelope().unwrap().unwrap();
    assert_eq!(
        compact_frame.descriptor().unwrap(),
        frame.descriptor().unwrap()
    );
    assert_eq!(compact_frame.packed().unwrap().pixels, packed.pixels);
    assert!(compact_decoder.next_envelope().unwrap().is_none());

    assert_eq!((packed.width, packed.height), (WIDTH, HEIGHT));
    assert_eq!(frame.index, 0);
    assert_eq!(frame.pts_seconds, 0.0);
    assert_eq!(packed.pixels.len(), expected.len());
    for (index, (&actual, &expected)) in packed.pixels.iter().zip(&expected).enumerate() {
        if index % 4 == 3 {
            assert_eq!(actual, pixels[index], "exact alpha at pixel {}", index / 4);
        } else {
            assert!(
                actual.abs_diff(expected) <= 2,
                "native CLI RGB byte {index}: observed {actual}, CPU expected {expected}"
            );
        }
    }
    assert!(
        decoder.next_envelope().unwrap().is_none(),
        "single image output must not contain a second frame"
    );
}

#[test]
fn catalogue_color_invalid_options_fail_before_gpu_and_leave_no_artifacts() {
    let directory = FixtureDirectory::new();
    let target = directory.file("unpublished.png");
    let errors = [
        ("gamma=gamma=0", "gamma"),
        ("gamma=bogus=1", "bogus"),
        ("saturation=amount=4.1", "saturation"),
        ("saturation=amount=NaN", "saturation"),
        ("levels=black=0.7:white=0.3", "levels"),
        ("levels=black=0:white=1:gamma=0", "levels"),
    ];
    for (operation, hint) in errors {
        let expression = format!("[base]{operation}[out]");
        let output = syntax_only(&[
            "-i",
            "base=still:deliberately-missing.png",
            "--filter-complex",
            &expression,
            "-map",
            "[out]",
            "-o",
            target.to_str().unwrap(),
        ]);
        let message = diagnostic(&output).to_ascii_lowercase();
        assert!(
            !output.status.success(),
            "{operation} must reject invalid parameters"
        );
        assert!(
            message.contains(hint) && message.contains("line 1, column"),
            "diagnostic must identify {hint} and original filtergraph position: {message}"
        );
        assert!(
            !message.contains("unknown filter"),
            "known filter should reject its invalid parameters: {message}"
        );
        assert!(
            fs::read_dir(&directory.0).unwrap().next().is_none(),
            "{operation}: no output or stage may be created"
        );
    }
}
