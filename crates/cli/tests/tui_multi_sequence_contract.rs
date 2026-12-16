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
            "motionforge-tui-multi-sequence-{}-{nonce}",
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

fn deterministic_rgba(frame: u32, width: u32, height: u32) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width as usize * height as usize * 4);
    for y in 0..height {
        for x in 0..width {
            let impulse = x == 8 && y == 6;
            pixels.extend_from_slice(&[
                if impulse {
                    255
                } else {
                    ((x * 11 + y * 3 + frame * 31) % 251) as u8
                },
                ((x * 5 + y * 17 + frame * 23) % 241) as u8,
                ((x * 19 + y * 7 + frame * 13) % 239) as u8,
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

    fn wait_for(&self, marker: &str, timeout: Duration) -> bool {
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

    fn tail(&self) -> String {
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
        let input = self.input.as_mut().expect("PTY stdin should remain open");
        input.write_all(bytes).expect("PTY should accept TUI input");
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

#[cfg(target_os = "macos")]
#[test]
fn tui_f5_renders_each_frame_to_both_branched_image_outputs() {
    assert_eq!(
        std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref(),
        Ok("1"),
        "this is a required-GPU integration contract and must run with MOTIONFORGE_REQUIRE_GPU=1"
    );

    let directory = TestDirectory::new();
    let input_pattern = directory.path().join("source-%06d.png");
    let graph_path = directory.path().join("branches.mfg");
    let first_output = directory.path().join("edges");
    let second_output = directory.path().join("bright");
    let graph = "# mforge-document: {\"schema_version\":1,\"inputs\":[\"base\"],\"nodes\":[{\"id\":\"bright-node\",\"output\":\"bright\"},{\"id\":\"edges-node\",\"output\":\"edges\"}],\"outputs\":[\"edges\",\"bright\"]}\n[base]exposure=stops=0.75[bright];[base]sobel[edges]\n";
    fs::write(&graph_path, graph).expect("branched graph document should be written");

    let source_frames = [deterministic_rgba(0, 17, 13), deterministic_rgba(1, 17, 13)];
    for (index, pixels) in source_frames.iter().enumerate() {
        let path = directory
            .path()
            .join(format!("source-{:06}.png", index + 1));
        image::save_buffer(&path, pixels, 17, 13, image::ColorType::Rgba8)
            .expect("source sequence frame should be written");
    }

    let input_binding = format!("base={}", input_pattern.display());
    let mut tui = InteractiveTui::spawn(&graph_path, &input_binding);
    assert!(
        tui.wait_for("Canvas", Duration::from_secs(5)),
        "TUI canvas did not start"
    );
    tui.send(b"\x1b[15~");
    assert!(
        tui.wait_for("output 1/2", Duration::from_secs(3)),
        "first output prompt missing:\n{}",
        tui.tail()
    );
    tui.send(first_output.to_string_lossy().as_bytes());
    tui.send(b"\r");
    assert!(
        tui.wait_for("bright:", Duration::from_secs(3)),
        "second output prompt missing:\n{}",
        tui.tail()
    );
    tui.send(second_output.to_string_lossy().as_bytes());
    tui.send(b"\r");

    let started = Instant::now();
    let complete = loop {
        let files_exist = (1..=2).all(|index| {
            let name = format!("frame-{index:06}.png");
            first_output.join(&name).is_file() && second_output.join(name).is_file()
        });
        if files_exist {
            break true;
        }
        if started.elapsed() >= Duration::from_secs(45) {
            break false;
        }
        thread::sleep(Duration::from_millis(10));
    };
    tui.send(b"q");
    let output = tui.close();
    let diagnostics = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success(),
        "TUI should exit cleanly:\n{diagnostics}"
    );
    assert!(
        complete,
        "both outputs should publish both frames:\n{diagnostics}"
    );

    for (index, source) in source_frames.iter().enumerate() {
        let frame_name = format!("frame-{:06}.png", index + 1);
        let actual_edges = image::open(first_output.join(&frame_name))
            .expect("Sobel output frame should decode")
            .to_rgba8();
        let actual_bright = image::open(second_output.join(&frame_name))
            .expect("Exposure output frame should decode")
            .to_rgba8();
        let expected_edges = sobel_rgba8(source, 17, 13).expect("CPU Sobel oracle should run");
        let expected_bright = exposure_rgba8(
            source,
            17,
            13,
            Exposure::new(0.75).expect("fixture exposure is valid"),
        )
        .expect("CPU Exposure oracle should run");

        for (label, actual, expected) in [
            ("edges", actual_edges.as_raw(), expected_edges.as_slice()),
            ("bright", actual_bright.as_raw(), expected_bright.as_slice()),
        ] {
            let maximum_error = actual
                .iter()
                .zip(expected)
                .map(|(actual, expected)| actual.abs_diff(*expected))
                .max()
                .unwrap_or(0);
            assert_eq!(
                actual.len(),
                expected.len(),
                "{label} frame {index} byte length"
            );
            assert!(
                maximum_error <= 2,
                "{label} frame {index} differs from its independent CPU oracle by {maximum_error} levels"
            );
        }
    }

    for output_directory in [&first_output, &second_output] {
        let files = fs::read_dir(output_directory)
            .expect("published sequence output directory should exist")
            .map(|entry| {
                entry
                    .expect("output directory entry should be readable")
                    .file_name()
            })
            .collect::<Vec<_>>();
        assert_eq!(
            files.len(),
            2,
            "each mapped output contains exactly two frames"
        );
    }
}
