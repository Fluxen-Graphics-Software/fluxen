use std::{fs, path::PathBuf};

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn umask(mask: u16) -> u16;
}
#[cfg(all(unix, not(target_os = "macos")))]
unsafe extern "C" {
    fn umask(mask: u32) -> u32;
}

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::{App, BenchmarkExportFormat, Modal};
use crate::{
    benchmark::{
        BenchmarkConfig, BenchmarkStopReason, SampleRole, SampleStatus, WorkloadIdentity,
        run_series,
    },
    editor_state::EditorState,
    filtergraph::{self, Syntax},
    graph_document::GraphDocument,
    ui_state::CanvasViewport,
};

#[test]
fn f7_accepts_a_finite_half_open_range_and_rejects_invalid_ranges() {
    let options = super::parse_benchmark_config("1,2, 1..3").unwrap();
    assert_eq!(options.warmups, 1);
    assert_eq!(options.measured_samples, 2);
    let range = options.frame_range.expect("explicit range");
    assert_eq!((range.start(), range.end()), (1, 3));
    assert_eq!(range.workload_label(), "frames_1_3");
    let full = benchmark_record("same-graph");
    let mut ranged = full.clone();
    ranged.config.frame_range = Some(range);
    ranged.workload.range = range.workload_label();
    let comparison = super::compare_records(&full, &ranged);
    assert_eq!(
        comparison.status,
        crate::benchmark::CompatibilityStatus::Incompatible
    );
    assert!(
        comparison
            .reasons
            .iter()
            .any(|reason| reason.field == "range")
    );
    assert!(
        super::parse_benchmark_config("2,10")
            .unwrap()
            .frame_range
            .is_none()
    );
    for invalid in ["0,1,2..2", "0,1,4..2", "0,1,..3", "0,1,3..", "0,1,1..4,5"] {
        assert!(super::parse_benchmark_config(invalid).is_err(), "{invalid}");
    }
}

fn app_with_mapped_output() -> App {
    let graph = filtergraph::parse(
        &["plate=still:plate.png".into()],
        "[plate]sobel[edges]",
        Syntax::Ffmpeg,
        &["[edges]".into()],
        false,
    )
    .expect("benchmark graph fixture should parse");
    App::new(
        EditorState::from_document(GraphDocument::from_filter_graph(graph)),
        None,
        CanvasViewport::default(),
    )
}

fn press(app: &mut App, code: KeyCode, modifiers: KeyModifiers) {
    app.reduce(KeyEvent::new(code, modifiers));
}

fn replace_prompt(app: &mut App, value: &str) {
    press(app, KeyCode::Char('a'), KeyModifiers::CONTROL);
    for character in value.chars() {
        press(app, KeyCode::Char(character), KeyModifiers::NONE);
    }
}

#[test]
fn f7_opens_benchmark_settings_and_acceptance_queues_config_before_output_prompt() {
    let mut app = app_with_mapped_output();
    press(&mut app, KeyCode::F(7), KeyModifiers::NONE);

    assert_eq!(app.modal, Modal::BenchmarkSettings("2,10".into()));
    assert!(app.pending_benchmark_config.is_none());

    press(&mut app, KeyCode::Enter, KeyModifiers::NONE);

    assert_eq!(
        app.pending_benchmark_config,
        Some(BenchmarkConfig::new(2, 10).expect("default benchmark settings are valid"))
    );
    assert_eq!(app.modal, Modal::RunOutput(String::new()));
}

#[test]
fn benchmark_settings_escape_cancels_without_queuing_a_run() {
    let mut app = app_with_mapped_output();
    press(&mut app, KeyCode::F(7), KeyModifiers::NONE);
    press(&mut app, KeyCode::Esc, KeyModifiers::NONE);

    assert_eq!(app.modal, Modal::None);
    assert!(app.pending_benchmark_config.is_none());
    assert!(app.run_requested.is_none());
}

#[test]
fn malformed_benchmark_settings_keep_the_editor_open_with_an_error() {
    let mut app = app_with_mapped_output();
    press(&mut app, KeyCode::F(7), KeyModifiers::NONE);
    replace_prompt(&mut app, "many,ten");
    press(&mut app, KeyCode::Enter, KeyModifiers::NONE);

    assert_eq!(app.modal, Modal::BenchmarkSettings("many,ten".into()));
    assert!(app.message.to_ascii_lowercase().contains("benchmark"));
    assert!(app.pending_benchmark_config.is_none());
}

#[test]
fn out_of_range_benchmark_settings_are_rejected_and_can_be_corrected() {
    let mut app = app_with_mapped_output();
    press(&mut app, KeyCode::F(7), KeyModifiers::NONE);
    replace_prompt(&mut app, "21,101");
    press(&mut app, KeyCode::Enter, KeyModifiers::NONE);

    assert_eq!(app.modal, Modal::BenchmarkSettings("21,101".into()));
    assert!(app.pending_benchmark_config.is_none());

    replace_prompt(&mut app, "0,1");
    press(&mut app, KeyCode::Enter, KeyModifiers::NONE);

    assert_eq!(
        app.pending_benchmark_config,
        Some(BenchmarkConfig::new(0, 1).expect("corrected benchmark settings are valid"))
    );
    assert_eq!(app.modal, Modal::RunOutput(String::new()));
}

fn benchmark_record(graph_fingerprint: &str) -> crate::benchmark::BenchmarkRecord {
    use crate::benchmark::{
        BenchmarkRecord, BenchmarkSample, IdentityConfidence, SampleRole, SampleStatus,
        WorkloadIdentity,
    };

    let mut workload = WorkloadIdentity::test_fixture();
    workload.graph_fingerprint = graph_fingerprint.into();
    workload.identity_confidence = Some(IdentityConfidence::ContentDigest);
    BenchmarkRecord::new(
        BenchmarkConfig::new(0, 1).expect("benchmark protocol should be valid"),
        workload,
        vec![BenchmarkSample::new(
            SampleRole::Measured { index: 0 },
            Some(123_000),
            SampleStatus::Succeeded,
        )],
    )
    .expect("complete benchmark record should be valid")
}

fn app_with_benchmark_history(records: Vec<crate::benchmark::BenchmarkRecord>) -> App {
    let mut app = app_with_mapped_output();
    app.benchmark_history = records;
    app
}

#[test]
fn f8_opens_history_at_newest_record_and_navigation_selects_older_entry() {
    let records = vec![benchmark_record("graph-a"), benchmark_record("graph-b")];
    let mut app = app_with_benchmark_history(records);

    press(&mut app, KeyCode::F(8), KeyModifiers::NONE);

    assert_eq!(app.modal, Modal::BenchmarkHistory);
    assert_eq!(app.benchmark_history_selected, 1);
    press(&mut app, KeyCode::Up, KeyModifiers::NONE);
    assert_eq!(app.benchmark_history_selected, 0);
    press(&mut app, KeyCode::Down, KeyModifiers::NONE);
    assert_eq!(app.benchmark_history_selected, 1);
}

#[test]
fn history_marks_two_records_and_enter_returns_field_specific_comparison() {
    use crate::benchmark::CompatibilityStatus;

    let records = vec![benchmark_record("graph-a"), benchmark_record("graph-b")];
    let mut app = app_with_benchmark_history(records);
    press(&mut app, KeyCode::F(8), KeyModifiers::NONE);
    press(&mut app, KeyCode::Char('a'), KeyModifiers::NONE);
    assert_eq!(app.benchmark_compare_selection[0], Some(1));
    press(&mut app, KeyCode::Up, KeyModifiers::NONE);
    press(&mut app, KeyCode::Char('b'), KeyModifiers::NONE);
    assert_eq!(app.benchmark_compare_selection[1], Some(0));
    press(&mut app, KeyCode::Enter, KeyModifiers::NONE);

    let comparison = app
        .benchmark_comparison
        .as_ref()
        .expect("history comparison should be available");
    assert_eq!(comparison.status, CompatibilityStatus::Incompatible);
    assert!(
        comparison
            .reasons
            .iter()
            .any(|reason| reason.field == "graph_fingerprint")
    );
    assert_eq!(app.modal, Modal::BenchmarkHistory);
}

#[test]
fn history_json_export_prompts_then_queues_selected_record_and_destination() {
    let mut app = app_with_benchmark_history(vec![benchmark_record("graph-a")]);
    press(&mut app, KeyCode::F(8), KeyModifiers::NONE);
    press(&mut app, KeyCode::Char('e'), KeyModifiers::NONE);
    assert!(matches!(
        &app.modal,
        Modal::BenchmarkExport {
            format: BenchmarkExportFormat::Json,
            record_index: 0,
            value
        } if value.is_empty()
    ));
    for character in "/tmp/mforge-benchmark.json".chars() {
        press(&mut app, KeyCode::Char(character), KeyModifiers::NONE);
    }
    press(&mut app, KeyCode::Enter, KeyModifiers::NONE);

    let request = app
        .benchmark_export_requested
        .as_ref()
        .expect("JSON export request should be queued");
    assert_eq!(request.format, BenchmarkExportFormat::Json);
    assert_eq!(
        request.destination,
        PathBuf::from("/tmp/mforge-benchmark.json")
    );
    assert_eq!(request.record.record_id, app.benchmark_history[0].record_id);
}

#[test]
fn history_csv_export_prompts_and_escape_cancels_without_queueing() {
    let mut app = app_with_benchmark_history(vec![benchmark_record("graph-a")]);
    press(&mut app, KeyCode::F(8), KeyModifiers::NONE);
    press(&mut app, KeyCode::Char('c'), KeyModifiers::NONE);
    assert!(matches!(
        &app.modal,
        Modal::BenchmarkExport {
            format: BenchmarkExportFormat::Csv,
            record_index: 0,
            ..
        }
    ));
    press(&mut app, KeyCode::Esc, KeyModifiers::NONE);

    assert_eq!(app.modal, Modal::BenchmarkHistory);
    assert!(app.benchmark_export_requested.is_none());
}

#[cfg(unix)]
#[test]
fn benchmark_scratch_directory_restricts_permissions_with_permissive_umask() {
    const CHILD_TEST_FLAG: &str = "MFORGE_TEST_SCRATCH_UMASK_CHILD";

    if std::env::var_os(CHILD_TEST_FLAG).is_some() {
        benchmark_scratch_permission_child();
        return;
    }

    let executable = std::env::current_exe().expect("current test executable should resolve");
    let mut child = std::process::Command::new(executable)
        .args([
            "--exact",
            "tui::benchmark_tui_contract_tests::benchmark_scratch_directory_restricts_permissions_with_permissive_umask",
            "--nocapture",
        ])
        .env(CHILD_TEST_FLAG, "1")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("scratch permission subprocess should start");
    let started = std::time::Instant::now();
    loop {
        if let Some(status) = child
            .try_wait()
            .expect("scratch permission subprocess status should be readable")
        {
            let output = child
                .wait_with_output()
                .expect("scratch permission subprocess output should be readable");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stdout.contains("running 1 test"),
                "scratch permission subprocess must execute exactly one test; stdout:\n{stdout}\nstderr:\n{stderr}"
            );
            assert!(
                stdout.contains("tui::benchmark_tui_contract_tests::benchmark_scratch_directory_restricts_permissions_with_permissive_umask ... ok"),
                "scratch permission subprocess did not report its target test as passed; status={status}\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
            assert!(
                status.success(),
                "scratch permission subprocess failed: {status}"
            );
            break;
        }
        if started.elapsed() >= std::time::Duration::from_secs(10) {
            let _ = child.kill();
            let _ = child.wait();
            panic!("scratch permission subprocess exceeded ten seconds");
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[cfg(unix)]
fn benchmark_scratch_permission_child() {
    use std::os::unix::fs::PermissionsExt;

    #[cfg(target_os = "macos")]
    let original_umask = unsafe { umask(0) };
    #[cfg(not(target_os = "macos"))]
    let original_umask = unsafe { umask(0) };
    struct RestoreUmask(u32);
    impl Drop for RestoreUmask {
        fn drop(&mut self) {
            #[cfg(target_os = "macos")]
            unsafe {
                umask(self.0 as u16);
            }
            #[cfg(not(target_os = "macos"))]
            unsafe {
                umask(self.0);
            }
        }
    }
    let _restore = RestoreUmask(original_umask as u32);

    let scratch = super::BenchmarkScratch::new().expect("benchmark scratch should be created");
    let path = scratch.path().to_path_buf();
    let mode = fs::metadata(&path)
        .expect("scratch metadata should be available")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode & 0o077, 0, "group/other permissions must be absent");
    assert_eq!(
        mode & 0o700,
        mode,
        "scratch mode must be no broader than 0o700"
    );
    drop(scratch);
    assert!(
        !path.exists(),
        "scratch root should be removed when its owner drops"
    );
}

#[test]
fn cancellation_after_first_measured_sample_preserves_partial_record_and_cleans_scratch() {
    let scratch = super::BenchmarkScratch::new().expect("benchmark scratch should be created");
    let scratch_path = scratch.path().to_path_buf();
    let mut invoked_roles = Vec::new();

    let result = run_series(
        BenchmarkConfig::new(0, 3).expect("test benchmark settings should be valid"),
        WorkloadIdentity::test_fixture(),
        false,
        |role| {
            invoked_roles.push(role);
            match role {
                SampleRole::Measured { index: 0 } => Ok(11),
                SampleRole::Measured { index: 1 } => Err(SampleStatus::Cancelled),
                _ => panic!("unexpected benchmark sample role: {role:?}"),
            }
        },
        || true,
    )
    .expect("cancelled execution should retain a benchmark record");

    assert_eq!(
        invoked_roles,
        [
            SampleRole::Measured { index: 0 },
            SampleRole::Measured { index: 1 }
        ],
        "no sample after the cancellation point should be invoked"
    );
    assert!(result.record.is_partial());
    assert_eq!(
        result.record.stop_reason,
        Some(BenchmarkStopReason::Cancelled)
    );
    assert_eq!(result.record.statistics().sample_count, 1);
    assert_eq!(result.record.samples.len(), 2);
    assert_eq!(
        result.record.samples[0].role,
        SampleRole::Measured { index: 0 }
    );
    assert_eq!(result.record.samples[0].duration_ns, Some(11));
    assert_eq!(result.record.samples[0].status, SampleStatus::Succeeded);
    assert_eq!(
        result.record.samples[1].role,
        SampleRole::Measured { index: 1 }
    );
    assert_eq!(result.record.samples[1].duration_ns, None);
    assert_eq!(result.record.samples[1].status, SampleStatus::Cancelled);

    drop(scratch);
    assert!(
        !scratch_path.exists(),
        "benchmark scratch should be cleaned up when the cancelled series unwinds"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn execute_benchmark_render_recreates_outputs_and_matches_independent_cpu_oracle() {
    use std::{
        fs,
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        time::{SystemTime, UNIX_EPOCH},
    };

    use motionforge::{CancellationToken, Exposure, exposure_rgba8, sobel_rgba8};

    static DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TemporaryDirectory(PathBuf);
    impl TemporaryDirectory {
        fn new() -> Self {
            let nonce = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("clock should be after Unix epoch")
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "motionforge-benchmark-render-oracle-{}-{nonce}-{}",
                std::process::id(),
                DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("GPU oracle directory should be created");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TemporaryDirectory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    assert_eq!(
        std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "benchmark execution oracle requires a mandatory GPU run"
    );

    let directory = TemporaryDirectory::new();
    let input_path = directory.path().join("source.png");
    let pixels = (0..13)
        .flat_map(|y| {
            (0..17).flat_map(move |x| {
                [
                    ((x * 13 + y * 7 + 19) % 211) as u8,
                    ((x * 5 + y * 17 + 31) % 197) as u8,
                    ((x * 23 + y * 3 + 11) % 223) as u8,
                    255,
                ]
            })
        })
        .collect::<Vec<_>>();
    image::save_buffer(&input_path, &pixels, 17, 13, image::ColorType::Rgba8)
        .expect("17x13 source image should be written");
    let graph = crate::filtergraph::parse(
        &[format!("plate=still:{}", input_path.display())],
        "[plate]exposure=stops=0.5[lit];[lit]sobel[edges]",
        crate::filtergraph::Syntax::Ffmpeg,
        &["[edges]".into()],
        false,
    )
    .expect("Exposure-to-Sobel graph should parse");
    let document = crate::graph_document::GraphDocument::from_filter_graph(graph.clone());
    let node_ids = document.node_ids().to_vec();
    let animation = crate::keyframes::AnimationSet::default();
    let mut output_pixels = Vec::new();

    for sample_index in 0..2 {
        let output_directory = directory.path().join(format!("sample-{sample_index}"));
        super::execute_benchmark_render(
            graph.clone(),
            node_ids.clone(),
            animation.clone(),
            super::RenderRequest::Image(output_directory.clone()),
            super::BenchmarkRenderControl {
                cancellation: CancellationToken::new(),
                measurements: None,
                frame_range: None,
            },
            |_| {},
        )
        .expect("benchmark render helper should complete the graph run");

        let output_path = output_directory.join("frame-000001.png");
        let decoded = image::open(&output_path)
            .expect("benchmark worker should produce an encoded PNG output")
            .to_rgba8();
        assert_eq!(decoded.dimensions(), (17, 13));
        output_pixels.push(decoded.into_raw());
    }

    let exposed = exposure_rgba8(
        &pixels,
        17,
        13,
        Exposure::new(0.5).expect("fixture Exposure amount should be valid"),
    )
    .expect("independent CPU Exposure oracle should run");
    let expected = sobel_rgba8(&exposed, 17, 13).expect("independent CPU Sobel oracle should run");
    assert_eq!(
        output_pixels[0], output_pixels[1],
        "fresh samples should match exactly"
    );
    assert_eq!(output_pixels[0].len(), expected.len());
    let (actual_pixels, actual_remainder) = output_pixels[0].as_chunks::<4>();
    let (expected_pixels, expected_remainder) = expected.as_chunks::<4>();
    assert!(actual_remainder.is_empty());
    assert!(expected_remainder.is_empty());
    for (actual, expected) in actual_pixels.iter().zip(expected_pixels) {
        assert_eq!(
            actual[3], expected[3],
            "Sobel alpha should be preserved exactly"
        );
        for channel in 0..3 {
            assert!(
                actual[channel].abs_diff(expected[channel]) <= 2,
                "Exposure→Sobel CPU oracle mismatch at channel {channel}: actual={}, expected={}, maximum tolerance=2",
                actual[channel],
                expected[channel]
            );
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn benchmark_range_writes_exact_timed_packets_and_uses_original_animation_pts() {
    use std::process::Command;

    use motionforge::{
        CancellationToken,
        algorithms::{Exposure, exposure_rgba8},
        io::{
            FrameEnvelope, FramePayload, FrameRate, FrameSequence, FrameStream, Input, PackedImage,
            PixelFormat, VideoPacketWriter,
        },
        prelude::{AlphaMode, ColorMetadata, ColorSpace},
    };

    assert_eq!(std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(), Ok("1"));
    let scratch = super::BenchmarkScratch::new().unwrap();
    let input = scratch.path().join("clocked-source.mkv");
    let output = scratch.path().join("ranged-output.mkv");
    let mut writer =
        VideoPacketWriter::open_timed_ffv1(&input, FrameRate::new(25, 1).unwrap()).unwrap();
    let source_pixels = [21, 45, 64, 93].map(|red| [red, 31, 75, 255].repeat(17 * 13));
    for (index, (pts, end)) in [(0.08, 0.2), (0.2, 0.5), (0.5, 0.71), (0.71, 0.9)]
        .into_iter()
        .enumerate()
    {
        let pixels = PackedImage::rgba8(
            17,
            13,
            source_pixels[index].clone(),
            ColorMetadata {
                color_space: ColorSpace::Srgb,
                alpha_mode: AlphaMode::Straight,
            },
        )
        .unwrap();
        let frame = FrameEnvelope::new(index as u64, pts, FramePayload::Packed(pixels)).unwrap();
        writer.write_envelope_with_end(&frame, end).unwrap();
    }
    writer.finish().unwrap();

    let graph = filtergraph::parse(
        &[format!("plate={}", input.display())],
        "[plate]exposure=stops=0[lit]",
        Syntax::Ffmpeg,
        &["[lit]".into()],
        false,
    )
    .unwrap();
    let document = GraphDocument::from_filter_graph(graph.clone());
    let node_ids = document.node_ids().to_vec();
    let track = format!("{}:motionforge.exposure.stops", node_ids[0].as_str());
    let animation = crate::keyframes::AnimationSet::parse(
        None,
        &[format!("{track}@0s=0:hold"), format!("{track}@0.4s=1:hold")],
    )
    .unwrap();
    super::execute_benchmark_render(
        graph,
        node_ids,
        animation,
        super::RenderRequest::Image(output.clone()),
        super::BenchmarkRenderControl {
            cancellation: CancellationToken::new(),
            measurements: None,
            frame_range: Some(crate::benchmark::BenchmarkFrameRange::new(1, 3).unwrap()),
        },
        |_| {},
    )
    .unwrap();

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,dts,duration:stream=time_base,codec_name:format=duration",
            "-of",
            "json",
        ])
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        probe.status.success(),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert_eq!(probe["streams"][0]["time_base"], "1/1000");
    assert_eq!(probe["streams"][0]["codec_name"], "ffv1");
    assert_eq!(probe["format"]["duration"], "0.710000");
    assert_eq!(
        probe["packets"],
        serde_json::json!([
            {"pts": 200, "dts": 200, "duration": 300},
            {"pts": 500, "dts": 500, "duration": 210}
        ])
    );
    let mut decoded =
        FrameSequence::open_with_format(Input::video(&output), PixelFormat::Rgba8, None).unwrap();
    for (source_index, stops) in [(1, 0.0), (2, 1.0)] {
        let frame = decoded.next_envelope().unwrap().expect("selected frame");
        let pixels = frame.packed().unwrap();
        let expected = exposure_rgba8(
            &source_pixels[source_index],
            17,
            13,
            Exposure::new(stops).unwrap(),
        )
        .unwrap();
        assert_eq!(pixels.pixels.len(), expected.len());
        assert!(
            pixels
                .pixels
                .iter()
                .zip(&expected)
                .all(|(&actual, &expected)| actual.abs_diff(expected) <= 1),
            "source ordinal {source_index} must use the original PTS for Exposure"
        );
    }
    assert!(decoded.next_envelope().unwrap().is_none());
}
