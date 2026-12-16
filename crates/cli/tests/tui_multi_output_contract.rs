#![cfg(feature = "media")]

use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use motionforge::{Exposure, exposure_rgba8, sobel_rgba8};

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "motionforge-tui-multi-output-{}-{nonce}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("temporary fixture directory should be created");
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
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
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

fn write_graph_with_two_branched_outputs(directory: &Path, input: &Path, graph: &Path) {
    let pixels = deterministic_rgba(17, 13);
    image::save_buffer(input, &pixels, 17, 13, image::ColorType::Rgba8)
        .expect("17x13 RGBA8 source fixture should be written");

    fs::write(
        graph,
        "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"bright-node\",\"output\":\"bright\"},{\"id\":\"edges-node\",\"output\":\"edges\"}],\"outputs\":[\"edges\",\"bright\"]}\n[base]exposure=stops=0.75[bright];[base]sobel[edges]\n",
    )
    .expect("two-output graph document should be written");

    assert!(directory.is_dir());
}

fn send_and_flush(input: &mut impl Write, bytes: &[u8]) {
    input.write_all(bytes).expect("PTY should accept TUI input");
    input.flush().expect("PTY input should flush");
}

struct InteractiveTui {
    child: Option<Child>,
    input: Option<std::process::ChildStdin>,
    captured: Arc<Mutex<Vec<u8>>>,
    reader: Option<thread::JoinHandle<Vec<u8>>>,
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

impl InteractiveTui {
    fn spawn(graph_path: &Path, input_binding: &str) -> Self {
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
            .env("WGPU_BACKEND", "metal")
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
        let started = Instant::now();
        loop {
            let captured = self
                .captured
                .lock()
                .expect("PTY capture mutex should not be poisoned")
                .clone();
            if strip_terminal_control(&String::from_utf8_lossy(&captured)).contains(marker) {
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
            .take(1200)
            .collect::<String>()
            .chars()
            .rev()
            .collect()
    }

    fn send(&mut self, bytes: &[u8]) {
        send_and_flush(
            self.input.as_mut().expect("PTY stdin should remain open"),
            bytes,
        );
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

#[cfg(target_os = "macos")]
#[test]
fn tui_f5_renders_branched_image_outputs_in_map_order_with_cpu_parity() {
    assert_eq!(
        std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "this is a required-GPU integration contract and must run with MOTIONFORGE_REQUIRE_GPU=1"
    );

    let directory = TestDirectory::new();
    let input_path = directory.path().join("source.png");
    let graph_path = directory.path().join("branches.mfg");
    let first_output_directory = directory.path().join("first-output");
    let second_output_directory = directory.path().join("second-output");
    write_graph_with_two_branched_outputs(directory.path(), &input_path, &graph_path);
    let source = deterministic_rgba(17, 13);

    let graph_path = graph_path.to_string_lossy().into_owned();
    let input_binding = format!("base=still:{}", input_path.display());
    let first_output = first_output_directory.to_string_lossy().into_owned();
    let second_output = second_output_directory.to_string_lossy().into_owned();
    let mut tui = InteractiveTui::spawn(Path::new(&graph_path), &input_binding);
    assert!(
        tui.wait_for_text("Canvas", Duration::from_secs(5)),
        "TUI canvas did not start"
    );
    tui.send(b"\x1b[15~");
    let first_prompt = tui.wait_for_text("output 1/2", Duration::from_secs(3));
    let terminal_tail = {
        let captured = tui
            .captured
            .lock()
            .expect("PTY capture mutex should not be poisoned")
            .clone();
        let stripped = strip_terminal_control(&String::from_utf8_lossy(&captured));
        stripped
            .chars()
            .rev()
            .take(1200)
            .collect::<String>()
            .chars()
            .rev()
            .collect::<String>()
    };
    assert!(
        first_prompt,
        "F5 should prompt for the first mapped image path. PTY tail:\n{terminal_tail}"
    );
    tui.send(first_output.as_bytes());
    tui.send(b"\r");
    assert!(
        tui.wait_for_text("bright:", Duration::from_secs(3)),
        "F5 should prompt for the second mapped image path. PTY tail:\n{}",
        tui.terminal_tail()
    );
    tui.send(second_output.as_bytes());
    tui.send(b"\r");

    let started = Instant::now();
    let output_files_exist = loop {
        if first_output_directory.join("frame-000001.png").is_file()
            && second_output_directory.join("frame-000001.png").is_file()
        {
            break true;
        }
        if started.elapsed() >= Duration::from_secs(45) {
            break false;
        }
        thread::sleep(Duration::from_millis(10));
    };
    tui.send(b"q");
    let output = tui.close();
    assert!(
        output.status.success(),
        "TUI should exit cleanly after F5 render:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let first_png = first_output_directory.join("frame-000001.png");
    let second_png = second_output_directory.join("frame-000001.png");
    assert!(
        first_png.is_file(),
        "F5 must publish the first mapped output before the second; expected {}. TUI output:\n{}",
        first_png.display(),
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(
        output_files_exist,
        "both mapped outputs should publish before TUI shutdown"
    );
    assert!(
        second_png.is_file(),
        "F5 must publish the second mapped output in declared map order; expected {}",
        second_png.display()
    );

    let actual_first = image::open(&first_png)
        .expect("first mapped output should decode as PNG")
        .to_rgba8();
    let actual_second = image::open(&second_png)
        .expect("second mapped output should decode as PNG")
        .to_rgba8();
    let expected_first = sobel_rgba8(&source, 17, 13).expect("CPU Sobel oracle should run");
    let expected_second = exposure_rgba8(
        &source,
        17,
        13,
        Exposure::new(0.75).expect("fixture exposure is valid"),
    )
    .expect("CPU Exposure oracle should run");

    for (label, actual, expected) in [
        ("edges", actual_first.as_raw(), expected_first.as_slice()),
        ("bright", actual_second.as_raw(), expected_second.as_slice()),
    ] {
        assert_eq!(actual.len(), expected.len(), "{label} RGBA8 byte length");
        let maximum_error = actual
            .iter()
            .zip(expected)
            .map(|(actual, expected)| actual.abs_diff(*expected))
            .max()
            .unwrap_or(0);
        assert!(
            maximum_error <= 2,
            "{label} output differs from its independent MotionForge CPU oracle by {maximum_error} byte levels (maximum 2 allowed)"
        );
    }
}
