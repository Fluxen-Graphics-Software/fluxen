#![cfg(all(feature = "media", target_os = "macos"))]

use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

static BENCHMARK_TUI: Mutex<()> = Mutex::new(());

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "motionforge-tui-benchmark-{}-{nonce}",
            std::process::id()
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

fn deterministic_rgba(width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.extend_from_slice(&[
                ((x * 13 + y * 7 + 19) % 211) as u8,
                ((x * 5 + y * 17 + 31) % 197) as u8,
                ((x * 23 + y * 3 + 11) % 223) as u8,
                255,
            ]);
        }
    }
    pixels
}

fn strip_terminal_control(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut characters = text.chars().peekable();
    while let Some(character) = characters.next() {
        if character != '\u{1b}' {
            cleaned.push(character);
            continue;
        }
        if characters.next() == Some('[') {
            for control in characters.by_ref() {
                if ('@'..='~').contains(&control) {
                    break;
                }
            }
        } else {
            let _ = characters.next();
        }
    }
    cleaned
}

struct InteractiveTui {
    child: Option<Child>,
    input: Option<std::process::ChildStdin>,
    captured: Arc<Mutex<Vec<u8>>>,
    reader: Option<thread::JoinHandle<Vec<u8>>>,
}

impl InteractiveTui {
    fn spawn(graph_path: &Path, input_binding: &str, home: &Path) -> Self {
        let graph_path = graph_path.to_string_lossy().into_owned();
        let mut child = Command::new("script")
            .args([
                "-q",
                "/dev/null",
                "/bin/sh",
                "-c",
                "stty rows 32 columns 120; exec \"$1\" tui \"$2\" -i \"$3\"",
                "sh",
                env!("CARGO_BIN_EXE_mforge"),
                &graph_path,
                input_binding,
            ])
            .env("HOME", home)
            .env("XDG_STATE_HOME", home.join("state"))
            .env("WGPU_BACKEND", "metal")
            .env("MOTIONFORGE_REQUIRE_GPU", "1")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("macOS script should start an interactive TUI PTY");
        let stdout = child.stdout.take().expect("PTY stdout should be piped");
        let captured = Arc::new(Mutex::new(Vec::new()));
        let reader_capture = Arc::clone(&captured);
        let reader = thread::spawn(move || {
            let mut stdout = stdout;
            let mut bytes = Vec::new();
            let mut chunk = [0; 4096];
            loop {
                let bytes_read = stdout
                    .read(&mut chunk)
                    .expect("PTY stdout should be readable");
                if bytes_read == 0 {
                    break;
                }
                bytes.extend_from_slice(&chunk[..bytes_read]);
                reader_capture
                    .lock()
                    .expect("PTY capture mutex should not be poisoned")
                    .extend_from_slice(&chunk[..bytes_read]);
            }
            bytes
        });
        Self {
            input: Some(child.stdin.take().expect("PTY stdin should be piped")),
            child: Some(child),
            captured,
            reader: Some(reader),
        }
    }

    fn wait_for_text(&self, marker: &str, timeout: Duration) -> bool {
        self.wait_for_text_after(marker, 0, timeout)
    }

    fn wait_for_text_after(&self, marker: &str, offset: usize, timeout: Duration) -> bool {
        let started = Instant::now();
        loop {
            let captured = self
                .captured
                .lock()
                .expect("PTY capture mutex should not be poisoned")
                .clone();
            if strip_terminal_control(&String::from_utf8_lossy(&captured[offset..]))
                .contains(marker)
            {
                return true;
            }
            if started.elapsed() >= timeout {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn terminal_tail(&self) -> String {
        let captured = self
            .captured
            .lock()
            .expect("PTY capture mutex should not be poisoned")
            .clone();
        strip_terminal_control(&String::from_utf8_lossy(&captured))
            .chars()
            .rev()
            .take(1400)
            .collect::<String>()
            .chars()
            .rev()
            .collect()
    }

    fn send(&mut self, bytes: &[u8]) {
        let input = self.input.as_mut().expect("PTY stdin should remain open");
        input.write_all(bytes).expect("PTY should accept input");
        input.flush().expect("PTY input should flush");
    }

    fn close(mut self) -> Output {
        let mut child = self.child.take().expect("TUI child should exist");
        let started = Instant::now();
        loop {
            if child
                .try_wait()
                .expect("TUI status should be readable")
                .is_some()
            {
                break;
            }
            if started.elapsed() >= Duration::from_secs(10) {
                let _ = child.kill();
                let _ = child.wait();
                panic!("TUI did not exit within ten seconds");
            }
            thread::sleep(Duration::from_millis(10));
        }
        drop(self.input.take());
        let mut output = child
            .wait_with_output()
            .expect("TUI output should be collected");
        output.stdout = self
            .reader
            .take()
            .expect("PTY reader should exist")
            .join()
            .expect("PTY reader should finish after TUI exits");
        output
    }
}

impl Drop for InteractiveTui {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
        drop(self.input.take());
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

fn benchmark_scratch_roots() -> Vec<PathBuf> {
    fs::read_dir(std::env::temp_dir())
        .expect("temporary directory should be readable")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.starts_with("motionforge-benchmark-"))
        })
        .collect()
}

fn wait_for_history_record(
    directory: &Path,
    timeout: Duration,
    predicate: impl Fn(&serde_json::Value) -> bool,
) -> Option<(PathBuf, String)> {
    let started = Instant::now();
    loop {
        if let Ok(entries) = fs::read_dir(directory) {
            for entry in entries.filter_map(Result::ok) {
                let path = entry.path();
                if !path
                    .extension()
                    .is_some_and(|extension| extension == "json")
                {
                    continue;
                }
                let Ok(serialized) = fs::read_to_string(&path) else {
                    continue;
                };
                let Ok(record) = serde_json::from_str::<serde_json::Value>(&serialized) else {
                    continue;
                };
                if predicate(&record) {
                    return Some((path, serialized));
                }
            }
        }
        if started.elapsed() >= timeout {
            return None;
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn required_metal_tui_benchmark_runs_fresh_composed_graph_samples_and_persists_sanitized_history() {
    let _serial = BENCHMARK_TUI
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "this integration contract requires Metal and must not silently skip GPU execution"
    );

    let directory = TestDirectory::new();
    let home = directory.path().join("home");
    fs::create_dir_all(&home).expect("isolated HOME should be created");
    let source_path = directory.path().join("private-source.png");
    let graph_path = directory.path().join("composed.mfg");
    let history_directory = home
        .join("Library")
        .join("Application Support")
        .join("motionforge")
        .join("benchmark-history");
    fs::create_dir_all(&history_directory)
        .expect("legacy benchmark history should have a directory");
    let legacy_id = "00000000000000000000000000000000-42-0000000000000001";
    let legacy_path = history_directory.join(format!("{legacy_id}.json"));
    let legacy = serde_json::json!({
        "schema_version": 1,
        "record_id": legacy_id,
        "config": {"warmups": 0, "measured_samples": 1},
        "workload": {
            "graph_fingerprint": "legacy-graph",
            "input_metadata_fingerprint": "legacy-input",
            "identity_confidence": null,
            "dimensions": null,
            "rate": null,
            "range": "full_input",
            "output_fingerprint": "legacy-output",
            "output_codec": null,
            "boundary": "full_worker_with_output",
            "build_mode": null,
            "backend": null,
            "device": null
        },
        "samples": [{
            "role": {"kind": "measured", "index": 0},
            "duration_ns": 123456,
            "status": "succeeded"
        }],
        "stop_reason": null
    })
    .to_string();
    fs::write(&legacy_path, &legacy).expect("seed a v1 record without measurements");
    let requested_output = directory.path().join("user-output.png");
    let source = deterministic_rgba(17, 13);
    image::save_buffer(&source_path, &source, 17, 13, image::ColorType::Rgba8)
        .expect("17x13 deterministic input should be written");
    fs::write(
        &graph_path,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"plate\"],\"nodes\":[{\"id\":\"exposure-node\",\"output\":\"lit\"},{\"id\":\"sobel-node\",\"output\":\"edges\"}],\"outputs\":[\"edges\"]}\n[plate]exposure=stops=0.5[lit];[lit]sobel[edges]\n",
    )
    .expect("composed benchmark graph should be written");
    let scratch_before = benchmark_scratch_roots();
    let input_binding = format!("plate=still:{}", source_path.display());
    let mut tui = InteractiveTui::spawn(&graph_path, &input_binding, &home);
    assert!(
        tui.wait_for_text("Canvas", Duration::from_secs(10)),
        "TUI did not reach the graph canvas: {}",
        tui.terminal_tail()
    );

    tui.send(b"\x1b[18~");
    assert!(
        tui.wait_for_text("2,10", Duration::from_secs(5)),
        "F7 should open benchmark settings: {}",
        tui.terminal_tail()
    );
    tui.send(b"\x01");
    tui.send(b"1,2\r");
    assert!(
        tui.wait_for_text("Output path", Duration::from_secs(5)),
        "valid benchmark settings should advance to the output format/path prompt: {}",
        tui.terminal_tail()
    );
    tui.send(requested_output.to_string_lossy().as_bytes());
    tui.send(b"\r");
    let completed_history =
        wait_for_history_record(&history_directory, Duration::from_secs(90), |record| {
            record["partial"] == false && record["statistics"]["sample_count"] == 2
        });
    assert!(
        completed_history.is_some(),
        "benchmark history should persist a complete two-sample record; terminal tail: {}",
        tui.terminal_tail()
    );
    tui.send(b"q");
    let output = tui.close();
    assert!(
        output.status.success(),
        "TUI should exit cleanly:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let (completed_record_path, serialized) =
        completed_history.expect("complete history was observed");
    let record_paths = fs::read_dir(&history_directory)
        .expect("benchmark history directory should be created")
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.extension()
                .is_some_and(|extension| extension == "json")
        })
        .collect::<Vec<_>>();
    assert_eq!(
        record_paths.len(),
        2,
        "the new series should be appended beside the readable legacy record"
    );
    assert!(record_paths.contains(&completed_record_path));
    assert_eq!(
        fs::read_to_string(&legacy_path).expect("the legacy record should remain available"),
        legacy,
        "reading legacy history should preserve the original JSON"
    );
    let record: serde_json::Value =
        serde_json::from_str(&serialized).expect("persisted benchmark history should be JSON");
    assert_eq!(record["schema_version"], 1);
    assert_eq!(record["partial"], false);
    assert_eq!(record["config"]["warmups"], 1);
    assert_eq!(record["config"]["measured_samples"], 2);
    assert_eq!(record["workload"]["boundary"], "full_worker_with_output");
    assert_eq!(record["statistics"]["sample_count"], 2);
    let samples = record["samples"]
        .as_array()
        .expect("benchmark history should retain every raw sample");
    assert_eq!(
        samples.len(),
        4,
        "one first-run, one warmup, and two measured samples expected"
    );
    assert_eq!(samples[0]["role"]["kind"], "first_run");
    assert_eq!(samples[0]["status"], "succeeded");
    assert!(samples[0]["duration_ns"].as_u64().unwrap_or(0) > 0);
    assert_eq!(samples[1]["role"]["kind"], "warmup");
    assert_eq!(samples[1]["role"]["index"], 0);
    assert_eq!(samples[1]["status"], "succeeded");
    assert!(samples[1]["duration_ns"].as_u64().unwrap_or(0) > 0);
    for (index, sample) in samples.iter().skip(2).enumerate() {
        assert_eq!(sample["role"]["kind"], "measured");
        assert_eq!(sample["role"]["index"], index as u64);
        assert_eq!(sample["status"], "succeeded");
        assert!(sample["duration_ns"].as_u64().unwrap_or(0) > 0);
    }
    const RGBA_BYTES: u64 = 17 * 13 * 4;
    for sample in samples {
        let measurements = &sample["measurements"];
        for stage in ["decode_ms", "graph_prepare_ms", "encode_ms"] {
            assert!(
                measurements[stage].is_u64(),
                "{stage} must be measured: {sample}"
            );
        }
        assert_eq!(measurements["execution_engine"], "wgpu");
        assert_eq!(measurements["backend"], "Metal");
        assert!(
            measurements["device"]
                .as_str()
                .is_some_and(|name| !name.trim().is_empty())
        );
        assert_eq!(record["workload"]["backend"], measurements["backend"]);
        assert_eq!(record["workload"]["device"], measurements["device"]);
        let resources = &measurements["resources"];
        assert_eq!(resources["submissions"], 1, "{sample}");
        assert_eq!(resources["host_input_bytes"], RGBA_BYTES, "{sample}");
        assert_eq!(resources["host_output_bytes"], RGBA_BYTES, "{sample}");
        assert_eq!(resources["gpu_copy_count"], 1, "{sample}");
    }
    for private_value in [
        source_path.to_string_lossy().as_ref(),
        "exposure-node",
        "sobel-node",
    ] {
        assert!(
            !serialized.contains(private_value),
            "benchmark history leaked private value {private_value:?}"
        );
    }
    assert!(
        !requested_output.exists(),
        "benchmark samples must use isolated scratch outputs instead of publishing to the user path"
    );
    assert_eq!(
        benchmark_scratch_roots(),
        scratch_before,
        "temporary benchmark output roots must be removed after the series"
    );
}

fn write_vfr_source(directory: &TestDirectory) -> PathBuf {
    let raw = directory.path().join("private-frames.rgba");
    let cfr = directory.path().join("fixture-cfr.mkv");
    let vfr = directory.path().join("private-vfr.mkv");
    let mut pixels = Vec::new();
    for ordinal in 0..4_u8 {
        let mut frame = deterministic_rgba(17, 13);
        for pixel in frame.as_chunks_mut::<4>().0 {
            pixel[0] = pixel[0].wrapping_add(ordinal * 19);
        }
        pixels.extend(frame);
    }
    fs::write(&raw, pixels).expect("write test input planes");
    let encoded = Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            "17x13",
            "-framerate",
            "25",
            "-i",
        ])
        .arg(&raw)
        .args(["-c:v", "ffv1", "-pix_fmt", "bgra"])
        .arg(&cfr)
        .output()
        .expect("start FFmpeg fixture encoder");
    assert!(
        encoded.status.success(),
        "{}",
        String::from_utf8_lossy(&encoded.stderr)
    );

    let remuxed = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&cfr)
        .args([
            "-map", "0:v", "-c:v", "copy", "-bsf:v",
            "setts=pts='if(eq(N,0),80,if(eq(N,1),200,if(eq(N,2),500,710)))':dts='if(eq(N,0),80,if(eq(N,1),200,if(eq(N,2),500,710)))':duration='if(eq(N,0),120,if(eq(N,1),300,if(eq(N,2),210,190)))'",
        ])
        .arg(&vfr)
        .output()
        .expect("start exact-clock FFmpeg remux");
    assert!(
        remuxed.status.success(),
        "{}",
        String::from_utf8_lossy(&remuxed.stderr)
    );

    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts:stream=time_base",
            "-of",
            "json",
        ])
        .arg(&vfr)
        .output()
        .expect("check source packet clock with ffprobe");
    assert!(
        probe.status.success(),
        "{}",
        String::from_utf8_lossy(&probe.stderr)
    );
    let probe: serde_json::Value = serde_json::from_slice(&probe.stdout).unwrap();
    assert_eq!(probe["streams"][0]["time_base"], "1/1000");
    let pts = probe["packets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|packet| packet["pts"].as_i64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(pts, [80, 200, 500, 710]);
    vfr
}

fn enter_range_job(tui: &mut InteractiveTui, settings: &[u8], output: &Path) {
    let start = tui.captured.lock().unwrap().len();
    tui.send(b"\x1b[18~");
    assert!(
        tui.wait_for_text_after("2,10", start, Duration::from_secs(5)),
        "F7 should open benchmark settings: {}",
        tui.terminal_tail()
    );
    tui.send(b"\x01");
    tui.send(settings);
    assert!(
        tui.wait_for_text_after("Output path", start, Duration::from_secs(5)),
        "ranged benchmark settings should advance to output selection: {}",
        tui.terminal_tail()
    );
    tui.send(output.to_string_lossy().as_bytes());
    tui.send(b"\r");
}

#[test]
fn required_metal_tui_benchmark_range_preserves_original_ordinals_and_pts() {
    let _serial = BENCHMARK_TUI
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert_eq!(
        std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "this integration contract requires Metal"
    );

    let directory = TestDirectory::new();
    let source = write_vfr_source(&directory);
    let home = directory.path().join("home");
    fs::create_dir_all(&home).unwrap();
    let history = home
        .join("Library")
        .join("Application Support")
        .join("motionforge")
        .join("benchmark-history");
    let graph = directory.path().join("range.mfg");
    fs::write(
        &graph,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"plate\"],\"nodes\":[{\"id\":\"private-exposure-node\",\"output\":\"lit\"}],\"outputs\":[\"lit\"]}\n[plate]exposure=stops=0.5[lit]\n",
    )
    .unwrap();
    let scratch_before = benchmark_scratch_roots();
    let mut tui = InteractiveTui::spawn(&graph, &format!("plate={}", source.display()), &home);
    assert!(
        tui.wait_for_text("Canvas", Duration::from_secs(10)),
        "{}",
        tui.terminal_tail()
    );

    let destination = directory.path().join("user-sequence");
    enter_range_job(&mut tui, b"0,2,1..3\r", &destination);
    let (_, serialized) = wait_for_history_record(&history, Duration::from_secs(40), |record| {
        record["workload"]["range"] == "frames_1_3"
    })
    .unwrap_or_else(|| panic!("missing completed range history: {}", tui.terminal_tail()));
    let record: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(record["schema_version"], 1);
    assert_eq!(record["partial"], false, "{record}");
    assert_eq!(record["statistics"]["sample_count"], 2);
    assert!(!serialized.contains(source.to_str().unwrap()));
    assert!(!serialized.contains("private-exposure-node"));
    let samples = record["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 3, "{record}");
    for sample in samples {
        assert_eq!(sample["status"], "succeeded", "{sample}");
        let measurements = &sample["measurements"];
        assert_eq!(measurements["first_frame_index"], 1, "{sample}");
        assert_eq!(measurements["last_frame_index"], 2, "{sample}");
        assert_eq!(measurements["first_frame_pts_seconds"], 0.2, "{sample}");
        assert_eq!(measurements["last_frame_pts_seconds"], 0.5, "{sample}");
        let resources = &measurements["resources"];
        assert_eq!(resources["submissions"], 2, "{sample}");
        assert_eq!(resources["host_input_bytes"], 2 * 17 * 13 * 4, "{sample}");
        assert_eq!(resources["host_output_bytes"], 2 * 17 * 13 * 4, "{sample}");
        assert_eq!(resources["gpu_copy_count"], 2, "{sample}");
    }
    assert!(!destination.exists(), "F7 should discard its PNG artifacts");
    tui.send(b"q");
    assert!(tui.close().status.success(), "TUI should exit cleanly");

    let mut tui = InteractiveTui::spawn(&graph, &format!("plate={}", source.display()), &home);
    assert!(
        tui.wait_for_text("Canvas", Duration::from_secs(10)),
        "{}",
        tui.terminal_tail()
    );
    let unavailable_destination = directory.path().join("incomplete-user-sequence");
    enter_range_job(&mut tui, b"0,1,2..5\r", &unavailable_destination);
    let (_, serialized) = wait_for_history_record(&history, Duration::from_secs(40), |record| {
        record["workload"]["range"] == "frames_2_5"
    })
    .unwrap_or_else(|| panic!("missing failed range history: {}", tui.terminal_tail()));
    let record: serde_json::Value = serde_json::from_str(&serialized).unwrap();
    assert_eq!(record["partial"], true, "{record}");
    assert_eq!(record["stop_reason"], "sample_failed", "{record}");
    assert_eq!(record["statistics"]["sample_count"], 0, "{record}");
    let samples = record["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 1, "a failed first run must stop the series");
    assert_eq!(samples[0]["role"]["kind"], "first_run");
    assert_eq!(samples[0]["status"], "failed");
    assert!(samples[0]["duration_ns"].is_null());
    assert!(!unavailable_destination.exists());

    tui.send(b"q");
    assert!(tui.close().status.success(), "TUI should exit cleanly");
    assert_eq!(
        benchmark_scratch_roots(),
        scratch_before,
        "F7 scratch transactions must not escape"
    );
}
