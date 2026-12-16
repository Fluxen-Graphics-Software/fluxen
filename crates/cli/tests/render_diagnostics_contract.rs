#![cfg(feature = "media")]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicU64, Ordering},
};

use motionforge::{
    algorithms::{Exposure, exposure_rgba8},
    io::{FrameRate, FrameSequence, FrameStream, Input, PixelFormat},
};
use serde_json::{Value, json};

const WIDTH: u32 = 17;
const HEIGHT: u32 = 13;
const FRAME_BYTES: u64 = (WIDTH * HEIGHT * 4) as u64;
static NEXT_FIXTURE: AtomicU64 = AtomicU64::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "mforge-render-diagnostics-{}-{id}",
            std::process::id()
        ));
        fs::create_dir(&path).expect("reserve render diagnostics fixture");
        Self(path)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn assert_no_stages(&self) {
        let private_paths = fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name.to_string_lossy().contains(".mforge-"))
            .collect::<Vec<_>>();
        assert!(
            private_paths.is_empty(),
            "leftover private stages: {private_paths:?}"
        );
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source_pixels(ordinal: u8) -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|pixel| {
            let value = (pixel as u8).wrapping_add(ordinal * 19);
            [value, value.wrapping_mul(3), value.wrapping_mul(7), 255]
        })
        .collect()
}

fn write_source(path: &Path, pixels: &[u8]) {
    image::save_buffer(path, pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)
        .expect("write RGBA8 PNG fixture");
}

fn write_sources(fixture: &Fixture, count: u8) -> (PathBuf, Vec<Vec<u8>>) {
    let mut sources = Vec::new();
    for ordinal in 1..=count {
        let pixels = source_pixels(ordinal);
        write_source(
            &fixture.path(&format!("private-source-{ordinal:03}.png")),
            &pixels,
        );
        sources.push(pixels);
    }
    (fixture.path("private-source-%03d.png"), sources)
}

fn command(input: &str, destination: &Path, report: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    command.args([
        "-i",
        &format!("private-source-label={input}"),
        "-r",
        "4/1",
        "--filter-complex",
        "[private-source-label]exposure=stops=0.5[private-node-marker]",
        "--map",
        "[private-node-marker]",
        "--report",
    ]);
    command.arg(report).arg("-o").arg(destination);
    command
}

fn diagnostic(output: &Output) -> String {
    format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn skip_optional_gpu(output: &Output) -> bool {
    let details = diagnostic(output).to_ascii_lowercase();
    let unavailable = !output.status.success()
        && std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1")
        && [
            "failed to acquire a gpu adapter:",
            "no suitable gpu adapters",
            "failed to find a suitable adapter",
        ]
        .iter()
        .any(|message| details.contains(message));
    if unavailable {
        eprintln!("SKIP native render diagnostics: GPU unavailable: {details}");
    }
    unavailable
}

fn read_report(path: &Path, fixture: &Fixture) -> Value {
    let serialized = fs::read_to_string(path).expect("the requested report should be published");
    for secret in [
        fixture.0.to_str().unwrap(),
        "private-source-label",
        "private-node-marker",
        "private-render-output",
        "MultipleFramesForImageOutput",
    ] {
        assert!(
            !serialized.contains(secret),
            "report contains {secret:?}: {serialized}"
        );
    }
    let report: Value = serde_json::from_str(&serialized).expect("render report JSON");
    assert_eq!(report["schema_version"], 1);
    assert_eq!(
        report["graph"],
        json!({"input_count": 1, "node_count": 1, "operations": ["exposure"]})
    );
    assert!(report["elapsed_ms"].is_u64(), "{report}");
    report
}

fn assert_selected_adapter(measurements: &Value) {
    let backend = measurements["backend"]
        .as_str()
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| panic!("expected the actual backend API: {measurements}"));
    assert!(
        measurements["device"]
            .as_str()
            .is_some_and(|value| !value.trim().is_empty()),
        "expected the actual adapter device name: {measurements}"
    );
    if cfg!(target_os = "macos") {
        assert!(
            backend.eq_ignore_ascii_case("metal"),
            "forced Metal must report the actual selected API: {measurements}"
        );
    }
}

fn graph_fingerprint(report: &Value) -> &str {
    let digest = report["graph_fingerprint"]
        .as_str()
        .expect("report contains an opaque graph fingerprint");
    assert!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "expected a lowercase SHA-256 digest: {digest:?}"
    );
    digest
}

fn assert_success_measurements(report: &Value, frames: u64, source_rate: Option<&str>) {
    assert_eq!(report["status"], "succeeded", "{report}");
    assert_eq!(report["completed_frames"], frames, "{report}");
    assert!(report["error_code"].is_null(), "{report}");
    let measurements = &report["measurements"];
    for stage in ["decode_ms", "graph_prepare_ms", "encode_ms"] {
        assert!(
            measurements[stage].is_u64(),
            "expected measured integer duration for {stage}: {measurements}"
        );
    }
    assert_eq!(measurements["execution_engine"], "wgpu");
    assert_eq!(measurements["primary_extent"], json!([WIDTH, HEIGHT]));
    assert_eq!(measurements["nominal_source_rate"], json!(source_rate));
    graph_fingerprint(report);
    assert_selected_adapter(measurements);
    let resources = &measurements["resources"];
    assert_eq!(resources["submissions"], frames, "{resources}");
    assert_eq!(
        resources["host_input_bytes"],
        frames * FRAME_BYTES,
        "{resources}"
    );
    assert_eq!(
        resources["host_output_bytes"],
        frames * FRAME_BYTES,
        "{resources}"
    );
    assert_eq!(resources["gpu_copy_count"], frames, "{resources}");
}

fn assert_output_pixels(output: Input, sources: &[Vec<u8>]) {
    let mut decoded =
        FrameSequence::open_with_format(output, PixelFormat::Rgba8, None).expect("open output");
    let exposure = Exposure::new(0.5).unwrap();
    for (ordinal, input) in sources.iter().enumerate() {
        let frame = decoded
            .next_envelope()
            .expect("decode rendered frame")
            .expect("rendered frame must exist");
        let pixels = frame.packed().expect("packed output frame");
        assert_eq!((pixels.width, pixels.height), (WIDTH, HEIGHT));
        let expected =
            exposure_rgba8(input, WIDTH, HEIGHT, exposure).expect("CPU exposure reference");
        assert_eq!(pixels.pixels.len(), expected.len(), "frame {ordinal}");
        for (byte, (&actual, expected)) in pixels.pixels.iter().zip(expected).enumerate() {
            assert!(
                actual.abs_diff(expected) <= 1,
                "frame {ordinal} byte {byte}: decoded {actual}, CPU {expected}"
            );
        }
    }
    assert!(
        decoded.next_envelope().unwrap().is_none(),
        "extra rendered frames"
    );
}

fn progress_command(input: &str, destination: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    command
        .args([
            "-i",
            &format!("base={input}"),
            "-r",
            "4/1",
            "-vf",
            "exposure=stops=0.5",
            "-o",
        ])
        .arg(destination);
    command
}

fn progress_records(output: &Output) -> Vec<Value> {
    let stderr = std::str::from_utf8(&output.stderr).expect("UTF-8 progress diagnostics");
    stderr
        .lines()
        .map(str::trim)
        .filter(|line| line.starts_with('{'))
        .map(|line| {
            let record: Value = serde_json::from_str(line).expect("one JSON object per line");
            assert_eq!(record["event"], "render_progress", "{record}");
            assert_eq!(record["schema_version"].as_u64(), Some(1), "{record}");
            let phase = record["phase"].as_str().expect("progress phase name");
            assert!(
                matches!(
                    phase,
                    "preparing" | "rendering" | "draining" | "publishing" | "complete"
                ),
                "unexpected progress phase {phase:?}"
            );
            let completed = record["completed_frames"]
                .as_u64()
                .expect("integer completed frame count");
            let total = record.get("total_frames").expect("total_frames field");
            assert!(
                total.is_null() || total.as_u64().is_some_and(|total| total >= completed),
                "invalid total frame count: {record}"
            );
            record
        })
        .collect()
}

#[test]
fn headless_progress_json_emits_one_final_complete_after_still_publication() {
    let fixture = Fixture::new();
    let source = fixture.path("source.png");
    let destination = fixture.path("render.png");
    let pixels = source_pixels(0);
    write_source(&source, &pixels);
    let output = progress_command(&format!("still:{}", source.display()), &destination)
        .args(["--progress", "json"])
        .output()
        .expect("run headless still with piped progress");
    if skip_optional_gpu(&output) {
        return;
    }
    assert!(output.status.success(), "{}", diagnostic(&output));
    assert!(output.stdout.is_empty(), "{}", diagnostic(&output));
    let records = progress_records(&output);
    assert!(!records.is_empty(), "JSON progress was absent");
    assert_eq!(records[0]["phase"], "preparing");
    assert_eq!(records[0]["completed_frames"], 0);
    assert!(records.iter().any(|record| record["phase"] == "rendering"));
    assert!(records.iter().any(|record| record["phase"] == "publishing"));
    assert!(records.windows(2).all(|pair| {
        pair[0]["completed_frames"].as_u64().unwrap()
            <= pair[1]["completed_frames"].as_u64().unwrap()
    }));
    assert_eq!(
        records
            .iter()
            .filter(|record| record["phase"] == "complete")
            .count(),
        1
    );
    let final_record = records.last().unwrap();
    assert_eq!(final_record["phase"], "complete");
    assert_eq!(final_record["completed_frames"], 1);
    assert_eq!(final_record["total_frames"], 1);
    assert_output_pixels(Input::video(&destination), &[pixels]);
    fixture.assert_no_stages();
}

#[test]
fn headless_progress_json_keeps_output_failure_without_complete() {
    let fixture = Fixture::new();
    let (source, _) = write_sources(&fixture, 2);
    let destination = fixture.path("render.png");
    let output = progress_command(source.to_str().unwrap(), &destination)
        .args(["--progress", "json"])
        .output()
        .expect("run moving graph into one incompatible still PNG");
    if skip_optional_gpu(&output) {
        return;
    }
    assert!(!output.status.success());
    assert!(!destination.exists());
    fixture.assert_no_stages();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("MultipleFramesForImageOutput"), "{stderr}");
    let records = progress_records(&output);
    assert!(records.iter().any(|record| record["phase"] == "rendering"));
    assert!(records.iter().all(|record| record["phase"] != "complete"));
}

#[test]
fn headless_progress_json_conflicts_with_quiet_before_rendering() {
    let fixture = Fixture::new();
    let missing = fixture.path("missing.png");
    let destination = fixture.path("render.png");
    let output = progress_command(&format!("still:{}", missing.display()), &destination)
        .args(["--progress", "json", "--quiet"])
        .output()
        .expect("check quiet and JSON progress argument conflict");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--quiet")
            && stderr.contains("--progress")
            && stderr.contains("cannot be used with"),
        "{stderr}"
    );
    assert!(progress_records(&output).is_empty());
    assert!(!destination.exists());
    fixture.assert_no_stages();
}

#[test]
fn headless_subcommand_progress_reports_quick_process_still_publication() {
    let fixture = Fixture::new();
    let source = fixture.path("source.png");
    let destination = fixture.path("render.png");
    let pixels = source_pixels(0);
    write_source(&source, &pixels);
    let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
    if cfg!(target_os = "macos") {
        command.env("WGPU_BACKEND", "metal");
    }
    let output = command
        .args(["process", "-i"])
        .arg(&source)
        .args(["--vf", "exposure=stops=0.5", "--progress", "json", "-o"])
        .arg(&destination)
        .output()
        .expect("run quick process with piped progress");
    if skip_optional_gpu(&output) {
        return;
    }
    assert_subcommand_publication_progress(&output, 1);
    assert_output_pixels(Input::video(&destination), &[pixels]);
    fixture.assert_no_stages();
}

#[test]
fn headless_subcommand_progress_reports_legacy_sequence_publication() {
    let fixture = Fixture::new();
    let (source, pixels) = write_sources(&fixture, 3);
    let destination = fixture.path("legacy-render-%03d.png");
    let output = Command::new(env!("CARGO_BIN_EXE_mforge"))
        .arg("sequence")
        .arg(&source)
        .args(["4/1", "1"])
        .arg(fixture.path("legacy-cache"))
        .args(["--progress", "json", "-o"])
        .arg(&destination)
        .output()
        .expect("run legacy sequence passthrough with piped progress");
    assert_subcommand_publication_progress(&output, 3);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("frame=") && !stderr.contains('\r'),
        "{stderr}"
    );

    let rate = FrameRate::new(4, 1).unwrap();
    let mut decoded = FrameSequence::open_with_format(
        Input::sequence(&destination, rate, 1),
        PixelFormat::Rgba8,
        None,
    )
    .unwrap();
    for (ordinal, expected) in pixels.into_iter().enumerate() {
        let frame = decoded.next_envelope().unwrap().expect("published frame");
        assert_eq!(frame.index, ordinal as u64);
        assert_eq!(frame.pts_seconds, ordinal as f64 / 4.0);
        let packed = frame.packed().unwrap();
        assert_eq!((packed.width, packed.height), (WIDTH, HEIGHT));
        assert_eq!(packed.pixels, expected, "passthrough frame {ordinal}");
    }
    assert!(decoded.next_envelope().unwrap().is_none());
    fixture.assert_no_stages();
}

fn assert_subcommand_publication_progress(output: &Output, frames: u64) {
    assert!(output.status.success(), "{}", diagnostic(output));
    assert!(output.stdout.is_empty(), "{}", diagnostic(output));
    let records = progress_records(output);
    let (final_record, previous) = records.split_last().expect("JSON progress on stderr");
    assert!(
        previous
            .iter()
            .any(|record| record["phase"] == "publishing")
    );
    assert!(previous.iter().all(|record| record["phase"] != "complete"));
    assert_eq!(final_record["phase"], "complete");
    assert_eq!(final_record["completed_frames"].as_u64(), Some(frames));
    assert_eq!(final_record["total_frames"].as_u64(), Some(frames));
    assert!(records.iter().all(|record| {
        record["total_frames"].is_null() || record["total_frames"].as_u64() == Some(frames)
    }));
}

#[test]
fn headless_still_report_contains_observed_stage_and_graph_measurements() {
    let fixture = Fixture::new();
    let source = fixture.path("private-source.png");
    let destination = fixture.path("private-render-output.png");
    let report = fixture.path("diagnostics.json");
    let pixels = source_pixels(0);
    write_source(&source, &pixels);
    let output = command(
        &format!("still:{}", source.display()),
        &destination,
        &report,
    )
    .output()
    .expect("run tagged still graph with diagnostics");
    if skip_optional_gpu(&output) {
        return;
    }
    assert!(output.status.success(), "{}", diagnostic(&output));
    let report = read_report(&report, &fixture);
    assert_success_measurements(&report, 1, None);
    let execution_readback = report["measurements"]["execution_readback_ms"]
        .as_u64()
        .expect("still report must include the observed submit-to-readback duration");
    assert!(execution_readback <= report["elapsed_ms"].as_u64().unwrap());
    assert_output_pixels(Input::video(&destination), &[pixels]);
    fixture.assert_no_stages();
}

#[test]
fn headless_short_sequence_report_aggregates_each_completed_batch_once() {
    let fixture = Fixture::new();
    let (source, pixels) = write_sources(&fixture, 3);
    let destination = fixture.path("private-render-output-%03d.png");
    let report = fixture.path("diagnostics.json");
    let output = command(source.to_str().unwrap(), &destination, &report)
        .output()
        .expect("run short moving graph with diagnostics");
    if skip_optional_gpu(&output) {
        return;
    }
    assert!(output.status.success(), "{}", diagnostic(&output));
    let report = read_report(&report, &fixture);
    assert_success_measurements(&report, 3, Some("4/1"));
    assert_eq!(
        report["measurements"].get("execution_readback_ms"),
        Some(&Value::Null)
    );
    assert_output_pixels(
        Input::sequence(&destination, FrameRate::new(4, 1).unwrap(), 1),
        &pixels,
    );
    fixture.assert_no_stages();
}

#[test]
fn headless_report_preflight_rejects_an_occupied_report_and_output_alias() {
    let fixture = Fixture::new();
    let report = fixture.path("occupied-report.json");
    let media = fixture.path("existing-movie.mkv");
    fs::write(&report, b"previous report sentinel").unwrap();
    fs::write(&media, b"previous movie sentinel").unwrap();

    let occupied = command("missing-input.mkv", &media, &report)
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("run occupied report preflight");
    let message = diagnostic(&occupied).to_ascii_lowercase();
    assert!(!occupied.status.success(), "{message}");
    assert!(message.contains("already exists"), "{message}");
    assert_eq!(fs::read(&report).unwrap(), b"previous report sentinel");
    assert_eq!(fs::read(&media).unwrap(), b"previous movie sentinel");

    let unused = fixture.path("unused-output.png");
    let alias = command("missing-input.mkv", &unused, &unused)
        .env("WGPU_BACKEND", "motionforge-invalid-backend")
        .output()
        .expect("reject a report destination aliasing the media output");
    let message = diagnostic(&alias).to_ascii_lowercase();
    assert!(!alias.status.success(), "{message}");
    assert!(
        message.contains("report") && message.contains("output"),
        "{message}"
    );
    assert!(
        !unused.exists(),
        "no report or media may occupy the aliased path"
    );
    assert_eq!(fs::read_dir(&fixture.0).unwrap().count(), 2);
    fixture.assert_no_stages();
}

#[test]
fn headless_writer_failure_publishes_sanitized_report_without_media_or_stages() {
    let fixture = Fixture::new();
    let (source, _) = write_sources(&fixture, 3);
    let destination = fixture.path("private-render-output.png");
    let report = fixture.path("diagnostics.json");
    let output = command(source.to_str().unwrap(), &destination, &report)
        .output()
        .expect("run short moving graph to an incompatible single PNG output");
    if skip_optional_gpu(&output) {
        return;
    }
    let message = diagnostic(&output);
    assert!(
        !output.status.success(),
        "moving graph accepted one still destination"
    );
    assert!(
        message.contains("MultipleFramesForImageOutput"),
        "{message}"
    );
    let report = read_report(&report, &fixture);
    assert_eq!(report["status"], "failed", "{report}");
    assert_eq!(report["error_code"], "output", "{report}");
    assert_selected_adapter(&report["measurements"]);
    assert!(
        !destination.exists(),
        "failed render must not publish a partial PNG"
    );
    fixture.assert_no_stages();
}

#[test]
fn headless_report_keeps_adapter_unknown_when_no_render_session_started() {
    let fixture = Fixture::new();
    let missing = fixture.path("absent.png");
    let destination = fixture.path("private-render-output.png");
    let report = fixture.path("diagnostics.json");
    let output = command(
        &format!("still:{}", missing.display()),
        &destination,
        &report,
    )
    .env("WGPU_BACKEND", "motionforge-invalid-backend")
    .output()
    .expect("request a report before a failing input preflight");
    assert!(!output.status.success(), "accepted missing input");
    assert!(
        diagnostic(&output).contains("absent.png"),
        "expected source failure before GPU initialization: {}",
        diagnostic(&output)
    );
    let report = read_report(&report, &fixture);
    assert_eq!(report["status"], "failed", "{report}");
    assert_eq!(report["completed_frames"], 0, "{report}");
    assert_eq!(report["measurements"].get("backend"), Some(&Value::Null));
    assert_eq!(report["measurements"].get("device"), Some(&Value::Null));
    assert_eq!(
        report["measurements"].get("primary_extent"),
        Some(&Value::Null)
    );
    assert_eq!(
        report["measurements"].get("nominal_source_rate"),
        Some(&Value::Null)
    );
    assert_eq!(
        report["measurements"].get("execution_readback_ms"),
        Some(&Value::Null)
    );
    assert!(!destination.exists());
    fixture.assert_no_stages();
}

#[test]
fn headless_graph_fingerprint_distinguishes_selected_outputs_without_tracking_source_paths() {
    let fixture = Fixture::new();
    let run = |name: &str, source: &str, graph: &str, maps: &[&str]| {
        let report = fixture.path(&format!("{name}.json"));
        let mut command = Command::new(env!("CARGO_BIN_EXE_mforge"));
        command
            .env("WGPU_BACKEND", "motionforge-invalid-backend")
            .args([
                "-i",
                &format!("base=still:{}", fixture.path(source).display()),
                "--filter-complex",
                graph,
                "--report",
            ])
            .arg(&report);
        for (index, label) in maps.iter().enumerate() {
            command
                .args(["-map", label, "-o"])
                .arg(fixture.path(&format!("{name}-{index}.png")));
        }
        let output = command
            .output()
            .expect("attempt a report with missing media");
        assert!(!output.status.success());
        assert!(
            diagnostic(&output).contains(source),
            "{}",
            diagnostic(&output)
        );
        let text = fs::read_to_string(report).expect("read redacted report after source failure");
        assert!(!text.contains(source), "exposed source path: {text}");
        for name in ["base", "left", "right"] {
            assert!(
                !text.contains(&format!("\"{name}\"")),
                "exposed {name}: {text}"
            );
        }
        let report: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(report["status"], "failed");
        graph_fingerprint(&report).to_owned()
    };
    let graph = "[base]exposure=stops=0.5[left];[base]exposure=stops=1[right]";
    let left = run("select-left", "absent-a.png", graph, &["[left]"]);
    let same = run("renamed-source", "absent-b.png", graph, &["[left]"]);
    let right = run("select-right", "absent-a.png", graph, &["[right]"]);
    let changed = run(
        "changed-settings",
        "absent-a.png",
        "[base]exposure=stops=0.75[left];[base]exposure=stops=1[right]",
        &["[left]"],
    );
    let left_right = run("ordered", "absent-a.png", graph, &["[left]", "[right]"]);
    let right_left = run("reordered", "absent-a.png", graph, &["[right]", "[left]"]);

    assert_eq!(left, same, "input path is outside the graph identity");
    assert_ne!(left, right, "the selected output is part of graph identity");
    assert_ne!(
        left, changed,
        "selected node settings are part of graph identity"
    );
    assert_ne!(
        left_right, right_left,
        "mapped output order is part of graph identity"
    );
    fixture.assert_no_stages();
}
